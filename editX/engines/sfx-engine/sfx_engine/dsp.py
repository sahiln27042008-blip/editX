"""DSP utilities (Tier 2): pitch/filter variation, distance EQ, 32-band spectral voice carver, air pockets."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .schema import Direction, Distance, SilenceWindow


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def linear_to_db(val: float, floor_db: float = -120.0) -> float:
    if val <= 1e-12:
        return floor_db
    return float(max(floor_db, 20.0 * math.log10(val)))


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.column_stack([arr, arr]).astype(np.float32)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1).astype(np.float32)
    return arr[:, :2].astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    audio = ensure_stereo(audio)
    if orig_sr == target_sr or len(audio) == 0:
        return audio
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    left = signal.resample_poly(audio[:, 0], up, down)
    right = signal.resample_poly(audio[:, 1], up, down)
    return np.column_stack([left, right]).astype(np.float32)


def pitch_shift_resample(audio: np.ndarray, semitones: float) -> tuple[np.ndarray, float]:
    """Resampling pitch shift returning (shifted_audio, pitch_ratio)."""
    audio = ensure_stereo(audio)
    if abs(semitones) < 1e-4 or len(audio) < 4:
        return audio.copy(), 1.0
    pitch_ratio = float(2.0 ** (semitones / 12.0))
    n_in = len(audio)
    n_out = max(4, int(round(n_in / pitch_ratio)))
    x_old = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    left = np.interp(x_new, x_old, audio[:, 0])
    right = np.interp(x_new, x_old, audio[:, 1])
    return np.column_stack([left, right]).astype(np.float32), pitch_ratio


def _peaking_eq_biquad(sr: int, fc: float, q: float, gain_db: float) -> tuple[np.ndarray, np.ndarray]:
    """RBJ audio EQ cookbook peaking filter."""
    fc = float(np.clip(fc, 40.0, sr * 0.45))
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.1, q))

    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a


def apply_filter_shift(
    audio: np.ndarray, sr: int, shift_factor: float, freq_band: str = "mid"
) -> np.ndarray:
    """Apply subtle timbral variation (+/-10% filter tilt) for anti-repetition."""
    audio = ensure_stereo(audio)
    if abs(shift_factor - 1.0) < 1e-3 or len(audio) < 16:
        return audio
    if freq_band == "sub":
        fc = float(np.clip(140.0 * shift_factor, 70.0, 260.0))
        sos = signal.butter(2, fc, btype="low", fs=sr, output="sos")
        return signal.sosfilt(sos, audio, axis=0).astype(np.float32)

    base_fc = 4200.0 if freq_band == "high" else 2200.0
    fc = float(np.clip(base_fc * shift_factor, 400.0, sr * 0.42))
    tilt_db = float(np.clip((shift_factor - 1.0) * 18.0, -2.5, 2.5))
    b, a = _peaking_eq_biquad(sr, fc=fc, q=0.8, gain_db=tilt_db)
    return signal.lfilter(b, a, audio, axis=0).astype(np.float32)


def apply_distance_air_rolloff(
    audio: np.ndarray, sr: int, distance: Distance
) -> np.ndarray:
    """Simulate physical air absorption and level tuck by source distance."""
    audio = ensure_stereo(audio)
    if distance == "near" or len(audio) < 16:
        return audio
    if distance == "mid":
        fc = min(10500.0, sr * 0.43)
        sos = signal.butter(1, fc, btype="low", fs=sr, output="sos")
        return signal.sosfilt(sos, audio, axis=0).astype(np.float32)
    # far: stronger air absorption + slight dry level drop
    fc = min(5600.0, sr * 0.35)
    sos = signal.butter(2, fc, btype="low", fs=sr, output="sos")
    return (signal.sosfilt(sos, audio, axis=0) * db_to_linear(-2.5)).astype(np.float32)


def apply_directional_pan(
    audio: np.ndarray, direction: Direction, strength: float = 0.78
) -> np.ndarray:
    """Equal-power static or motion-matched stereo panning."""
    audio = ensure_stereo(audio)
    n = len(audio)
    if n == 0 or direction == "center":
        return audio

    strength = float(np.clip(strength, 0.0, 1.0))
    if direction == "left":
        pan = np.full(n, -strength, dtype=np.float32)
    elif direction == "right":
        pan = np.full(n, strength, dtype=np.float32)
    elif direction == "left_to_right":
        pan = np.linspace(-strength, strength, n, dtype=np.float32)
    elif direction == "right_to_left":
        pan = np.linspace(strength, -strength, n, dtype=np.float32)
    else:
        return audio

    angle = (pan + 1.0) * (math.pi / 4.0)
    g_l = np.cos(angle) * math.sqrt(2.0)
    g_r = np.sin(angle) * math.sqrt(2.0)

    mono_sum = 0.5 * (audio[:, 0] + audio[:, 1])
    out = np.empty_like(audio)
    out[:, 0] = mono_sum * g_l
    out[:, 1] = mono_sum * g_r
    return out


def load_mono_voice_signal(
    voice_wav_path: str | Path, target_sr: int, target_len: int
) -> np.ndarray:
    """Load narration WAV as mono float32 aligned to target_sr and target_len."""
    sr, data = wavfile.read(str(voice_wav_path))
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float32) - 128.0) / 128.0
    else:
        x = data.astype(np.float32)

    if x.ndim == 2:
        x = np.mean(x, axis=1)
    if sr != target_sr:
        gcd = math.gcd(sr, target_sr)
        x = signal.resample_poly(x, target_sr // gcd, sr // gcd).astype(np.float32)

    if len(x) < target_len:
        x = np.pad(x, (0, target_len - len(x)))
    else:
        x = x[:target_len]
    return x.astype(np.float32)


def compute_voice_envelope_from_wav(
    voice_wav_path: str | Path, target_sr: int, target_len: int
) -> np.ndarray:
    x = load_mono_voice_signal(voice_wav_path, target_sr, target_len)
    win = max(1, int(target_sr * 0.020))
    rms = np.sqrt(np.convolve(x * x, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-9)
    raw_act = np.clip((rms_db + 38.0) / 16.0, 0.0, 1.0).astype(np.float32)
    return _smooth_envelope(raw_act, target_sr, attack_ms=15.0, release_ms=120.0)


def compute_voice_envelope_from_vad(
    segments: Iterable[dict[str, float]], target_sr: int, target_len: int
) -> np.ndarray:
    raw = np.zeros(target_len, dtype=np.float32)
    for seg in segments:
        s = max(0, int(round(float(seg["start_ms"]) * target_sr / 1000.0)))
        e = min(target_len, int(round(float(seg["end_ms"]) * target_sr / 1000.0)))
        if e > s:
            raw[s:e] = 1.0
    return _smooth_envelope(raw, target_sr, attack_ms=15.0, release_ms=120.0)


def _smooth_envelope(
    raw: np.ndarray, sr: int, attack_ms: float = 15.0, release_ms: float = 120.0
) -> np.ndarray:
    ctrl_step = max(1, sr // 200)
    ctrl_sr = sr / ctrl_step
    ctrl = raw[::ctrl_step]
    a_att = math.exp(-1.0 / max(1.0, ctrl_sr * attack_ms / 1000.0))
    a_rel = math.exp(-1.0 / max(1.0, ctrl_sr * release_ms / 1000.0))

    env = np.empty_like(ctrl)
    cur = 0.0
    for i, v in enumerate(ctrl):
        vf = float(v)
        coeff = a_att if vf > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * vf
        env[i] = cur

    x_ctrl = np.arange(len(env), dtype=np.float64) * ctrl_step
    x_full = np.arange(len(raw), dtype=np.float64)
    return np.interp(x_full, x_ctrl, env).astype(np.float32)


def apply_voice_carving(
    sfx_bus: np.ndarray,
    sr: int,
    voice_env: np.ndarray,
    speech_dip_db: float = -4.5,
    broadband_duck_db: float = -1.5,
) -> np.ndarray:
    """Tier 1 fallback: single peaking dip at 2.2 kHz + gentle broadband tuck."""
    sfx_bus = ensure_stereo(sfx_bus)
    if len(sfx_bus) == 0 or np.max(voice_env) < 1e-4:
        return sfx_bus

    b, a = _peaking_eq_biquad(sr, fc=2200.0, q=0.95, gain_db=speech_dip_db)
    carved = signal.lfilter(b, a, sfx_bus, axis=0).astype(np.float32)
    carved *= db_to_linear(broadband_duck_db)

    env = np.clip(voice_env[: len(sfx_bus)], 0.0, 1.0)[:, None]
    return ((1.0 - env) * sfx_bus + env * carved).astype(np.float32)


def apply_spectral_voice_carving(
    sfx_bus: np.ndarray,
    sr: int,
    voice_mono: np.ndarray | None = None,
    voice_env: np.ndarray | None = None,
    n_bands: int = 32,
    max_duck_db: float = -7.5,
    n_fft: int = 1024,
    hop: int = 256,
) -> np.ndarray:
    """Tier 2 Trackspacer-style 32-band STFT dynamic spectral voice carver.

    Attenuates only the narrow frequency bins actively occupied by narration,
    leaving sub-bass (< 90 Hz) and non-conflicting highs intact.
    """
    sfx_bus = ensure_stereo(sfx_bus)
    n = len(sfx_bus)
    if n < n_fft:
        return sfx_bus

    freqs, times, stft_l = signal.stft(
        sfx_bus[:, 0], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros"
    )
    _, _, stft_r = signal.stft(
        sfx_bus[:, 1], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros"
    )
    n_freqs, n_frames = stft_l.shape

    # Build 32 log-spaced band masks across 110 Hz .. 9.5 kHz
    band_edges = np.geomspace(110.0, min(9500.0, sr * 0.45), n_bands + 1)
    band_masks = np.zeros((n_bands, n_freqs), dtype=np.float32)
    for b in range(n_bands):
        mask = (freqs >= band_edges[b]) & (freqs < band_edges[b + 1])
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(freqs - 0.5 * (band_edges[b] + band_edges[b + 1]))))
            band_masks[b, nearest] = 1.0
        else:
            band_masks[b, mask] = 1.0

    # Per-band activity [0..1] across time frames
    band_act = np.zeros((n_bands, n_frames), dtype=np.float32)
    if voice_mono is not None and np.max(np.abs(voice_mono)) > 1e-5:
        v = voice_mono[:n]
        if len(v) < n:
            v = np.pad(v, (0, n - len(v)))
        _, _, stft_v = signal.stft(
            v, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros"
        )
        mag_v = np.abs(stft_v)[:, :n_frames]
        # Compute band energy in dB normalized against each frame's noise floor
        for b in range(n_bands):
            bins = band_masks[b] > 0.5
            e = np.sqrt(np.mean(mag_v[bins, :] ** 2, axis=0) + 1e-12)
            e_db = 20.0 * np.log10(e + 1e-9)
            # Active above -62 dBFS STFT bin RMS, saturates around -30 dBFS
            raw = np.clip((e_db + 62.0) / 30.0, 0.0, 1.0)
            band_act[b, :] = raw
    elif voice_env is not None and np.max(voice_env) > 1e-4:
        # VAD-only fallback: weight 32 bands with a typical speech formant curve (300 Hz - 4 kHz)
        sample_idx = np.clip(np.round(times * sr).astype(np.int64), 0, len(voice_env) - 1)
        frame_env = np.clip(voice_env[sample_idx], 0.0, 1.0)
        centers = np.sqrt(band_edges[:-1] * band_edges[1:])
        speech_weight = np.exp(-0.5 * ((np.log2(centers / 1800.0)) / 1.15) ** 2).astype(np.float32)
        band_act = speech_weight[:, None] * frame_env[None, :]
    else:
        return sfx_bus

    # Asymmetric smoothing per band (fast ~15 ms attack, smooth ~110 ms release)
    frame_dt = hop / sr
    a_att = math.exp(-frame_dt / 0.015)
    a_rel = math.exp(-frame_dt / 0.110)
    smoothed = np.zeros_like(band_act)
    cur = np.zeros(n_bands, dtype=np.float32)
    for t_idx in range(n_frames):
        target = band_act[:, t_idx]
        coeff = np.where(target > cur, a_att, a_rel).astype(np.float32)
        cur = coeff * cur + (1.0 - coeff) * target
        smoothed[:, t_idx] = cur

    # Map band ducking back onto STFT frequency bins
    duck_lin_matrix = np.ones((n_freqs, n_frames), dtype=np.float32)
    for b in range(n_bands):
        bins = band_masks[b] > 0.5
        gain_db = max_duck_db * smoothed[b, :]
        duck_lin_matrix[bins, :] = 10.0 ** (gain_db / 20.0)

    # Protect sub-bass (< 95 Hz) completely
    duck_lin_matrix[freqs < 95.0, :] = 1.0

    _, out_l = signal.istft(stft_l * duck_lin_matrix, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, out_r = signal.istft(stft_r * duck_lin_matrix, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    out = np.column_stack([out_l[:n], out_r[:n]]).astype(np.float32)
    if len(out) < n:
        out = np.pad(out, ((0, n - len(out)), (0, 0)))
    return out


def apply_air_pockets(
    audio: np.ndarray, sr: int, windows: Iterable[SilenceWindow]
) -> np.ndarray:
    """Apply smooth micro-mute pockets (35-80 ms pre-impact or upstream silence windows)."""
    audio = ensure_stereo(audio)
    n = len(audio)
    if n == 0:
        return audio

    gain_env = np.ones(n, dtype=np.float32)
    for w in windows:
        s = max(0, int(round(w.start_ms * sr / 1000.0)))
        e = min(n, int(round(w.end_ms * sr / 1000.0)))
        if e <= s:
            continue
        floor = db_to_linear(w.depth_db)
        fade_n = min((e - s) // 2, max(4, int(round(w.fade_ms * sr / 1000.0))))
        win_env = np.full(e - s, floor, dtype=np.float32)
        if fade_n > 1:
            t_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            win_env[:fade_n] = 1.0 + (floor - 1.0) * (0.5 - 0.5 * np.cos(math.pi * t_in))
            win_env[-fade_n:] = floor + (1.0 - floor) * (0.5 - 0.5 * np.cos(math.pi * t_in))
        gain_env[s:e] = np.minimum(gain_env[s:e], win_env)

    return (audio * gain_env[:, None]).astype(np.float32)


def soft_peak_limiter(audio: np.ndarray, ceiling_db: float = -1.0) -> np.ndarray:
    """Transparent soft-knee safety limiter preventing digital clipping."""
    audio = ensure_stereo(audio)
    ceiling = db_to_linear(ceiling_db)
    knee = ceiling * 0.80
    abs_x = np.abs(audio)
    mask = abs_x > knee
    if not np.any(mask):
        return audio
    out = audio.copy()
    excess = (abs_x[mask] - knee) / max(1e-6, ceiling - knee)
    compressed = knee + (ceiling - knee) * np.tanh(excess)
    out[mask] = np.sign(audio[mask]) * compressed
    return np.clip(out, -ceiling, ceiling).astype(np.float32)


def enforce_mono_sub(audio: np.ndarray, sr: int, cutoff_hz: float = 90.0) -> np.ndarray:
    """Zero-phase crossover keeping < cutoff_hz strictly mono (+1.0 correlation) while preserving stereo highs."""
    audio = ensure_stereo(audio)
    if len(audio) < 64:
        return audio
    sos_lp = signal.butter(4, cutoff_hz, btype="low", fs=sr, output="sos")
    sos_hp = signal.butter(4, cutoff_hz, btype="high", fs=sr, output="sos")
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    low_mono = signal.sosfiltfilt(sos_lp, mono).astype(np.float32)
    hi_l = signal.sosfiltfilt(sos_hp, audio[:, 0]).astype(np.float32)
    hi_r = signal.sosfiltfilt(sos_hp, audio[:, 1]).astype(np.float32)
    return np.column_stack([hi_l + low_mono, hi_r + low_mono]).astype(np.float32)


def measure_sub_mono_correlation(audio: np.ndarray, sr: int, cutoff_hz: float = 90.0) -> float:
    """Measure Pearson correlation of L/R below cutoff_hz (+1.0 = perfectly mono-safe)."""
    audio = ensure_stereo(audio)
    if len(audio) < 64:
        return 1.0
    sos_lp = signal.butter(4, cutoff_hz, btype="low", fs=sr, output="sos")
    l_sub = signal.sosfiltfilt(sos_lp, audio[:, 0])
    r_sub = signal.sosfiltfilt(sos_lp, audio[:, 1])
    denom = float(np.sqrt(np.sum(l_sub * l_sub) * np.sum(r_sub * r_sub)))
    if denom < 1e-12:
        return 1.0
    return round(float(np.clip(np.sum(l_sub * r_sub) / denom, -1.0, 1.0)), 4)
