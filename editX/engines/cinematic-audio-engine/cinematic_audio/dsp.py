"""
Core deterministic DSP primitives:
  - Dialogue processing (HPF, gentle RMS compressor, split-band de-esser, asymmetric pauses)
  - Dynamic EQ presence-band frequency carving (1.5–4.5 kHz configurable, zero pumping)
  - Mid/Side stereo imaging + mono compatibility validation
  - EBU R128 loudness & true-peak measurement via FFmpeg + gentle mastering
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, resample_poly

from .io_utils import db_to_linear, ensure_mono, ensure_stereo, linear_to_db, probe_audio, read_audio


# ------------------------------------------------------------------
# Filtering primitives (Butterworth SOS, numerically stable)
# ------------------------------------------------------------------
def highpass_filter(audio: np.ndarray, sr: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    norm = min(max(cutoff_hz / nyq, 1e-4), 0.99)
    sos = butter(order, norm, btype="highpass", output="sos")
    return sosfilt(sos, audio, axis=0)


def lowpass_filter(audio: np.ndarray, sr: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    norm = min(max(cutoff_hz / nyq, 1e-4), 0.99)
    sos = butter(order, norm, btype="lowpass", output="sos")
    return sosfilt(sos, audio, axis=0)


def bandpass_filter(audio: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    lo = min(max(low_hz / nyq, 1e-4), 0.98)
    hi = min(max(high_hz / nyq, lo + 1e-3), 0.99)
    sos = butter(order, [lo, hi], btype="bandpass", output="sos")
    return sosfilt(sos, audio, axis=0)


# ------------------------------------------------------------------
# Smooth Envelope Follower (attack / release in ms)
# ------------------------------------------------------------------
def compute_envelope(
    signal_mono: np.ndarray,
    sr: int,
    attack_ms: float = 15.0,
    release_ms: float = 180.0,
) -> np.ndarray:
    """Block-accelerated smooth attack/release RMS envelope follower."""
    x = np.abs(np.asarray(signal_mono, dtype=np.float64))
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    # Downsample envelope calculation to ~1000 Hz control rate for fast long-form processing
    hop = max(1, int(round(sr / 1000.0)))
    n_blocks = (n + hop - 1) // hop
    pad = n_blocks * hop - n
    if pad > 0:
        x_pad = np.pad(x, (0, pad))
    else:
        x_pad = x
    block_rms = np.sqrt(np.mean(x_pad.reshape(n_blocks, hop) ** 2, axis=1))

    ctrl_sr = sr / hop
    a_att = np.exp(-1.0 / max(1e-6, (attack_ms / 1000.0) * ctrl_sr))
    a_rel = np.exp(-1.0 / max(1e-6, (release_ms / 1000.0) * ctrl_sr))

    env_ctrl = np.empty(n_blocks, dtype=np.float64)
    cur = 0.0
    for i in range(n_blocks):
        v = block_rms[i]
        if v > cur:
            cur = a_att * cur + (1.0 - a_att) * v
        else:
            cur = a_rel * cur + (1.0 - a_rel) * v
        env_ctrl[i] = cur

    # Linearly interpolate back to exact sample resolution
    idx = np.linspace(0, n_blocks - 1, n, dtype=np.float64)
    return np.interp(idx, np.arange(n_blocks, dtype=np.float64), env_ctrl)


# ------------------------------------------------------------------
# A. Dialogue Processing Chain
# ------------------------------------------------------------------
def gentle_compress(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -20.0,
    ratio: float = 2.2,
    attack_ms: float = 18.0,
    release_ms: float = 160.0,
    makeup_db: float = 1.5,
) -> np.ndarray:
    """Gentle documentary vocal compressor that preserves natural dynamic range."""
    mono = ensure_mono(audio)
    env = compute_envelope(mono, sr, attack_ms=attack_ms, release_ms=release_ms)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-8))
    over_db = np.maximum(0.0, env_db - threshold_db)
    # Soft-knee transition (4 dB knee)
    knee = 4.0
    in_knee = (env_db > (threshold_db - knee / 2.0)) & (env_db < (threshold_db + knee / 2.0))
    gain_red_db = np.where(
        in_knee,
        (1.0 - 1.0 / ratio) * ((env_db - threshold_db + knee / 2.0) ** 2) / (2.0 * knee),
        over_db * (1.0 - 1.0 / ratio),
    )
    gain_lin = db_to_linear(makeup_db) * (10.0 ** (-gain_red_db / 20.0))
    if audio.ndim == 2:
        return audio * gain_lin[:, None]
    return audio * gain_lin


def split_band_deess(
    audio: np.ndarray,
    sr: int,
    freq_low_hz: float = 5500.0,
    freq_high_hz: float = 9500.0,
    threshold_db: float = -28.0,
    max_reduction_db: float = 4.5,
) -> np.ndarray:
    """Split-band sibilance attenuation preserving vocal air outside harsh peaks."""
    if sr < 22050:
        return audio
    sib = bandpass_filter(audio, sr, freq_low_hz, min(freq_high_hz, sr * 0.45), order=2)
    env = compute_envelope(ensure_mono(sib), sr, attack_ms=4.0, release_ms=45.0)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-8))
    excess = np.clip((env_db - threshold_db) * 0.65, 0.0, max_reduction_db)
    atten = 1.0 - (10.0 ** (-excess / 20.0))
    if audio.ndim == 2:
        return audio - sib * atten[:, None]
    return audio - sib * atten


def insert_asymmetric_pauses(
    dialogue: np.ndarray,
    sr: int,
    pauses: List[Dict[str, Any]],
    crossfade_ms: float = 8.0,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """
    Insert sample-accurate asymmetric pauses at specified source timestamps
    with micro-fade edges so there are zero splicing clicks.
    Returns (spliced_audio, mapping_log).
    """
    if not pauses:
        return dialogue.copy(), []

    sorted_pauses = sorted(pauses, key=lambda p: float(p["source_time"]))
    xfade = max(4, int(round(sr * (crossfade_ms / 1000.0))))
    chunks = []
    log = []
    cursor = 0
    timeline_offset = 0.0
    n = len(dialogue)
    is_stereo = dialogue.ndim == 2

    for p in sorted_pauses:
        src_t = float(p["source_time"])
        dur = float(p["duration"])
        cut = int(round(src_t * sr))
        cut = max(cursor, min(cut, n))
        seg = dialogue[cursor:cut].copy()
        if len(seg) > xfade:
            ramp = np.linspace(1.0, 0.0, xfade)
            if is_stereo:
                seg[-xfade:] *= ramp[:, None]
            else:
                seg[-xfade:] *= ramp
        chunks.append(seg)

        pause_samples = int(round(dur * sr))
        silence = np.zeros((pause_samples, 2) if is_stereo else pause_samples, dtype=np.float64)
        chunks.append(silence)

        log.append(
            {
                "source_time": src_t,
                "timeline_start": src_t + timeline_offset,
                "duration": dur,
                "label": p.get("label", ""),
            }
        )
        timeline_offset += dur
        cursor = cut

    tail = dialogue[cursor:].copy()
    if len(tail) > xfade and chunks:
        ramp = np.linspace(0.0, 1.0, xfade)
        if is_stereo:
            tail[:xfade] *= ramp[:, None]
        else:
            tail[:xfade] *= ramp
    chunks.append(tail)

    return np.concatenate(chunks, axis=0), log


def apply_sentence_automation(
    dialogue: np.ndarray,
    sr: int,
    sentences: List[Dict[str, Any]],
    ramp_ms: float = 40.0,
) -> np.ndarray:
    """Apply smooth per-sentence gain automation (e.g., quieter ominous clauses)."""
    if not sentences:
        return dialogue
    n = len(dialogue)
    gain = np.ones(n, dtype=np.float64)
    ramp = max(1, int(round(sr * (ramp_ms / 1000.0))))

    for sent in sentences:
        gdb = float(sent.get("gain_db", 0.0))
        if abs(gdb) < 1e-4:
            continue
        target = db_to_linear(gdb)
        s = max(0, min(n, int(round(float(sent["start"]) * sr))))
        e = max(s, min(n, int(round(float(sent["end"]) * sr))))
        if e <= s:
            continue
        r_in = min(ramp, (e - s) // 2)
        r_out = min(ramp, (e - s) // 2)
        gain[s + r_in : e - r_out] *= target
        if r_in > 0:
            gain[s : s + r_in] *= np.linspace(1.0, target, r_in)
        if r_out > 0:
            gain[e - r_out : e] *= np.linspace(target, 1.0, r_out)

    return dialogue * gain[:, None] if dialogue.ndim == 2 else dialogue * gain


# ------------------------------------------------------------------
# G. Dynamic EQ Presence-Band Frequency Carving
# ------------------------------------------------------------------
def apply_dynamic_eq_carve(
    bed_stereo: np.ndarray,
    dialogue_mono: np.ndarray,
    sr: int,
    freq_low_hz: float = 1500.0,
    freq_high_hz: float = 4500.0,
    max_attenuation_db: float = 3.5,
    attack_ms: float = 25.0,
    release_ms: float = 260.0,
    threshold_db: float = -34.0,
    enabled: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Voice-triggered dynamic attenuation strictly within [freq_low_hz, freq_high_hz].
    Preserves low-frequency music weight and stereo air outside the vocal pocket.
    """
    bed = ensure_stereo(bed_stereo)
    if not enabled or max_attenuation_db <= 0.0:
        return bed.copy(), {"enabled": False, "max_gr_db": 0.0, "avg_active_gr_db": 0.0}

    n = min(len(bed), len(dialogue_mono))
    bed = bed[:n]
    env = compute_envelope(dialogue_mono[:n], sr, attack_ms=attack_ms, release_ms=release_ms)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-8))

    # Map voice envelope above threshold smoothly to [0, max_attenuation_db]
    span_db = 22.0
    activity = np.clip((env_db - threshold_db) / span_db, 0.0, 1.0)
    gr_db = activity * max_attenuation_db

    # Isolate competing presence band and subtract only the attenuated portion
    presence = bandpass_filter(bed, sr, freq_low_hz, freq_high_hz, order=2)
    scale_subtract = 1.0 - (10.0 ** (-gr_db / 20.0))
    carved = bed - presence * scale_subtract[:, None]

    active_mask = activity > 0.1
    stats = {
        "enabled": True,
        "max_gr_db": float(np.max(gr_db)) if len(gr_db) else 0.0,
        "avg_active_gr_db": float(np.mean(gr_db[active_mask])) if np.any(active_mask) else 0.0,
    }
    return carved, stats


# ------------------------------------------------------------------
# H. Mid/Side Stereo Processing & Mono Compatibility Validation
# ------------------------------------------------------------------
def apply_mid_side_width(audio: np.ndarray, width: float = 1.0) -> np.ndarray:
    """
    Mid/Side width control:
      width = 0.0 -> centered mono
      width = 1.0 -> unchanged stereo
      width > 1.0 -> wider stereo image (safely gain-compensated to prevent clipping)
    """
    st = ensure_stereo(audio)
    mid = 0.5 * (st[:, 0] + st[:, 1])
    side = 0.5 * (st[:, 0] - st[:, 1]) * float(width)
    left = mid + side
    right = mid - side
    out = np.column_stack([left, right])
    # Prevent accidental overshoot if width > 1
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.99:
        out *= 0.99 / peak
    return out


def compute_stereo_metrics(audio: np.ndarray) -> Dict[str, float]:
    """Compute phase correlation, L/R channel balance (dB), and mono-sum energy retention."""
    st = ensure_stereo(audio)
    L, R = st[:, 0], st[:, 1]
    eL = float(np.sum(L * L))
    eR = float(np.sum(R * R))
    denom = np.sqrt(max(eL * eR, 1e-18))
    corr = float(np.sum(L * R) / denom) if denom > 1e-12 else 1.0
    balance_db = linear_to_db(np.sqrt(eL + 1e-18) / np.sqrt(eR + 1e-18))
    mono = 0.5 * (L + R)
    mono_rms = float(np.sqrt(np.mean(mono * mono))) if len(mono) else 0.0
    stereo_rms = float(np.sqrt(0.5 * (np.mean(L * L) + np.mean(R * R)))) if len(L) else 0.0
    mono_retention = (mono_rms / stereo_rms) if stereo_rms > 1e-12 else 1.0
    return {
        "phase_correlation": round(corr, 4),
        "lr_balance_db": round(balance_db, 3),
        "mono_energy_retention": round(mono_retention, 4),
    }


# ------------------------------------------------------------------
# 7. Mastering & EBU R128 Loudness / True-Peak Analysis
# ------------------------------------------------------------------
@dataclass
class AudioAnalysis:
    path: str
    duration_sec: float
    sample_rate: int
    channels: int
    integrated_lufs: float
    loudness_range_lu: float
    short_term_max_lufs: float
    momentary_max_lufs: float
    true_peak_dbtp: float
    sample_peak_dbfs: float
    clipped_samples: int
    phase_correlation: float
    lr_balance_db: float
    mono_energy_retention: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def measure_ebur128(audio_path: str | Path) -> Dict[str, float]:
    """Run single-pass FFmpeg EBU R128 loudness & true-peak measurement."""
    cmd = [
        "ffmpeg", "-v", "info", "-nostats",
        "-i", str(audio_path),
        "-af", "ebur128=peak=true:framelog=verbose",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg ebur128 failed on '{audio_path}': {proc.stderr[-400:]}")
    log = proc.stderr

    def _find(pattern: str, default: float = -70.0) -> float:
        m = re.findall(pattern, log)
        return float(m[-1]) if m else default

    integrated = _find(r"I:\s*(-?\d+\.\d+)\s*LUFS")
    lra = _find(r"LRA:\s*(-?\d+\.\d+)\s*LU", 0.0)
    true_peak = _find(r"Peak:\s*(-?\d+\.\d+)\s*dBFS", -70.0)
    m_vals = [float(x) for x in re.findall(r"M:\s*(-?\d+\.\d+)", log)]
    s_vals = [float(x) for x in re.findall(r"S:\s*(-?\d+\.\d+)", log)]

    return {
        "integrated_lufs": integrated,
        "loudness_range_lu": lra,
        "true_peak_dbtp": true_peak,
        "momentary_max_lufs": max(m_vals) if m_vals else integrated,
        "short_term_max_lufs": max(s_vals) if s_vals else integrated,
    }


def analyze_audio_file(path: str | Path) -> AudioAnalysis:
    """Complete broadcast QA analysis of a rendered WAV or MP3."""
    p = Path(path)
    meta = probe_audio(p)
    arr, _ = read_audio(p, target_sr=meta["sample_rate"], mono=False)
    sample_peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    clipped = int(np.sum(np.abs(arr) >= 0.9995))
    ebur = measure_ebur128(p)
    st_metrics = compute_stereo_metrics(arr)
    return AudioAnalysis(
        path=str(p),
        duration_sec=round(meta["duration"], 3),
        sample_rate=meta["sample_rate"],
        channels=meta["channels"],
        integrated_lufs=round(ebur["integrated_lufs"], 2),
        loudness_range_lu=round(ebur["loudness_range_lu"], 2),
        short_term_max_lufs=round(ebur["short_term_max_lufs"], 2),
        momentary_max_lufs=round(ebur["momentary_max_lufs"], 2),
        true_peak_dbtp=round(ebur["true_peak_dbtp"], 2),
        sample_peak_dbfs=round(linear_to_db(sample_peak), 2),
        clipped_samples=clipped,
        phase_correlation=st_metrics["phase_correlation"],
        lr_balance_db=st_metrics["lr_balance_db"],
        mono_energy_retention=st_metrics["mono_energy_retention"],
    )


def estimate_true_peak_linear(audio: np.ndarray) -> float:
    """4x oversampled true-peak estimator in pure NumPy/SciPy."""
    st = ensure_stereo(audio)
    if len(st) < 16:
        return float(np.max(np.abs(st))) if len(st) else 0.0
    p0 = float(np.max(np.abs(resample_poly(st[:, 0], 4, 1))))
    p1 = float(np.max(np.abs(resample_poly(st[:, 1], 4, 1))))
    return max(p0, p1)


def soft_true_peak_limiter(audio: np.ndarray, sr: int, ceiling_dbtp: float = -1.0) -> np.ndarray:
    """
    Gentle lookahead peak limiter that only catches rare transients exceeding ceiling_dbtp,
    leaving quiet sections and macro-dynamics completely untouched.
    """
    st = ensure_stereo(audio)
    ceiling = db_to_linear(ceiling_dbtp - 0.15)  # 0.15 dB inter-sample safety margin
    abs_peak = np.max(np.abs(st), axis=1)
    if float(np.max(abs_peak)) <= ceiling:
        return st.copy()

    # Smooth peak envelope with short attack & clean release
    env = compute_envelope(abs_peak, sr, attack_ms=1.5, release_ms=75.0)
    # Use max(instantaneous, smoothed) so transients never slip past ceiling
    det = np.maximum(abs_peak, env)
    gain = np.where(det > ceiling, ceiling / np.maximum(det, 1e-12), 1.0)
    limited = st * gain[:, None]

    # Final 4x true-peak safety trim if inter-sample peak still exceeds ceiling_dbtp
    tp = estimate_true_peak_linear(limited)
    hard_ceil = db_to_linear(ceiling_dbtp - 0.05)
    if tp > hard_ceil:
        limited *= hard_ceil / tp
    return limited


def master_audio(
    mix: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    max_true_peak_dbtp: float = -1.0,
    tmp_wav: Path | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Two-pass linear loudness alignment + gentle true-peak ceiling limiter.
    Preserves cinematic dynamic contrast (never brickwall-crushes quiet rooms).
    """
    from .io_utils import write_wav
    import tempfile

    st = ensure_stereo(mix)
    cleanup = False
    if tmp_wav is None:
        fd, name = tempfile.mkstemp(suffix=".wav", prefix="cinematic_master_")
        import os
        os.close(fd)
        tmp_wav = Path(name)
        cleanup = True

    try:
        # Pass 1: measure unmastered integrated loudness via EBU R128
        write_wav(tmp_wav, st, sr, subtype="PCM_24")
        pre = measure_ebur128(tmp_wav)
        pre_i = pre["integrated_lufs"]

        # Compute linear makeup gain (clamped to sane range so silence isn't boosted to noise)
        delta_db = float(np.clip(target_lufs - pre_i, -18.0, 18.0)) if pre_i > -60.0 else 0.0
        scaled = st * db_to_linear(delta_db)

        # Gentle true-peak ceiling protection
        mastered = soft_true_peak_limiter(scaled, sr, ceiling_dbtp=max_true_peak_dbtp)

        # Pass 2: verify final integrated loudness & trim residual within ±0.3 LU
        write_wav(tmp_wav, mastered, sr, subtype="PCM_24")
        post = measure_ebur128(tmp_wav)
        residual = target_lufs - post["integrated_lufs"]
        if abs(residual) > 0.35 and post["integrated_lufs"] > -60.0:
            mastered = soft_true_peak_limiter(
                mastered * db_to_linear(np.clip(residual, -4.0, 4.0)),
                sr,
                ceiling_dbtp=max_true_peak_dbtp,
            )
            write_wav(tmp_wav, mastered, sr, subtype="PCM_24")
            post = measure_ebur128(tmp_wav)

        return mastered, {
            "pre_lufs": round(pre_i, 2),
            "applied_gain_db": round(delta_db, 2),
            "post_lufs": round(post["integrated_lufs"], 2),
            "post_true_peak_dbtp": round(post["true_peak_dbtp"], 2),
            "post_lra_lu": round(post["loudness_range_lu"], 2),
        }
    finally:
        if cleanup and tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
