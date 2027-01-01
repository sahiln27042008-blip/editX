#!/usr/bin/env python3
"""Fern-style documentary voice processing & quantitative before/after benchmark.

Processes available real speech recordings through a restrained, Fern-inspired
documentary vocal chain (and optionally the full cinematic_audio_engine mix)
and scores objectively what improves, what stays unchanged, and what DSP cannot fix.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call
import soundfile as sf

import sys
ENGINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_ROOT))
from cinematic_audio.dsp import analyze_audio_file


OUT_DIR = ENGINE_ROOT / "outputs" / "fern_benchmark"
ARTIFACT_OUT = ENGINE_ROOT.parent / "artifacts" / "file_generation" / "ttl=63d" / "output"

SAMPLES = [
    ("01_Normal", Path("/tmp/audiooo_audit/audio_harness_project/layer3_personal/01_Normal.wav")),
    ("narration_demo_30s", ENGINE_ROOT / "examples" / "mumbai_vault" / "assets" / "narration_demo_30s.wav"),
    ("senpai_reference", Path("/tmp/audiooo_audit/audio_harness_project/layer3_personal/senpai_reference.wav")),
]


def measure_acoustic_profile(wav_path: Path) -> Dict[str, Any]:
    """Measure broadcast loudness, noise floor, spectral tilt, pitch, and voice quality."""
    ebur = analyze_audio_file(str(wav_path)).to_dict()
    y, sr = librosa.load(str(wav_path), sr=48000, mono=True)
    y = np.asarray(y, dtype=np.float64)

    # Frame RMS for crest factor & noise floor proxy
    frame_len = int(0.05 * sr)
    hop_len = int(0.025 * sr)
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop_len)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    noise_floor_db = float(np.percentile(rms_db, 10))
    speech_level_db = float(np.percentile(rms_db, 90))
    snr_proxy_db = round(speech_level_db - noise_floor_db, 2)

    peak = float(np.max(np.abs(y)))
    overall_rms = float(np.sqrt(np.mean(y ** 2)))
    crest_db = round(20.0 * np.log10(max(peak, 1e-12) / max(overall_rms, 1e-12)), 2)

    # STFT band energy ratios (%)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    total_power = float(np.sum(S)) + 1e-15

    def band_pct(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        return round(100.0 * float(np.sum(S[mask])) / total_power, 2)

    # Praat pitch & voice quality
    snd = parselmouth.Sound(y, sampling_frequency=float(sr))
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=500.0)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    f0_median = round(float(np.median(voiced)), 1) if len(voiced) else None
    f0_range_st = round(float(12.0 * np.log2(np.percentile(voiced, 95) / max(np.percentile(voiced, 5), 1e-6))), 2) if len(voiced) >= 10 else None

    hnr_obj = call(snd, "To Harmonicity (cc)", 0.01, 65.0, 0.1, 1.0)
    hnr_db = round(float(call(hnr_obj, "Get mean", 0, 0)), 2)
    if np.isnan(hnr_db):
        hnr_db = None

    point_proc = call(snd, "To PointProcess (periodic, cc)", 65.0, 500.0)
    jitter_pct = round(float(call(point_proc, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)) * 100.0, 3)
    shimmer_pct = round(float(call([snd, point_proc], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)) * 100.0, 3)
    if np.isnan(jitter_pct):
        jitter_pct = None
    if np.isnan(shimmer_pct):
        shimmer_pct = None

    return {
        "integrated_lufs": ebur["integrated_lufs"],
        "loudness_range_lu": ebur["loudness_range_lu"],
        "true_peak_dbtp": ebur["true_peak_dbtp"],
        "clipped_samples": ebur["clipped_samples"],
        "crest_factor_db": crest_db,
        "noise_floor_p10_dbfs": round(noise_floor_db, 2),
        "snr_proxy_db": snr_proxy_db,
        "band_50_120_warmth_pct": band_pct(50, 120),
        "band_120_250_body_pct": band_pct(120, 250),
        "band_250_500_mud_pct": band_pct(250, 500),
        "band_2000_5000_presence_pct": band_pct(2000, 5000),
        "band_5000_10000_sibilance_pct": band_pct(5000, 10000),
        "f0_median_hz": f0_median,
        "f0_p5_p95_semitones": f0_range_st,
        "hnr_db": hnr_db,
        "jitter_local_pct": jitter_pct,
        "shimmer_local_pct": shimmer_pct,
    }


def apply_fern_voice_chain(src_wav: Path, dst_wav: Path) -> None:
    """Apply restrained Fern-style documentary voice chain via FFmpeg (48 kHz mono PCM)."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    # Two-pass loudnorm after surgical EQ + soft de-ess + gentle opto compression + soft floor gate
    pre_chain = ",".join([
        "highpass=f=75:poles=2",
        "equalizer=f=125:t=q:w=1.2:g=1.8",
        "equalizer=f=320:t=q:w=1.4:g=-2.6",
        "equalizer=f=3200:t=q:w=1.1:g=1.2",
        "equalizer=f=7200:t=q:w=2.0:g=-2.2",
        "acompressor=threshold=-20dB:ratio=2.2:attack=18:release=165:makeup=2:knee=6",
        "agate=threshold=0.012:ratio=2.0:attack=15:release=180:range=0.25",
    ])
    tmp_wav = dst_wav.with_suffix(".pre_norm.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_wav),
            "-af", pre_chain,
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s24le",
            str(tmp_wav),
        ],
        check=True,
    )
    # Pass 1 measure loudnorm
    p1 = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner",
            "-i", str(tmp_wav),
            "-af", "loudnorm=I=-14.0:TP=-1.0:LRA=7.0:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, check=True,
    )
    raw = p1.stderr
    js_start = raw.rfind("{")
    js_end = raw.rfind("}") + 1
    stats = json.loads(raw[js_start:js_end])
    norm_filter = (
        f"loudnorm=I=-14.0:TP=-1.0:LRA=7.0:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(tmp_wav),
            "-af", norm_filter,
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
            str(dst_wav),
        ],
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


def score_improvement(before: Dict[str, Any], after: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
    """Objectively score which metrics moved toward Fern/reference targets vs unchanged vs degraded."""
    scores: Dict[str, Any] = {}

    def eval_target(key: str, target: float, label: str, tol: float = 0.3) -> None:
        b, a = before.get(key), after.get(key)
        if b is None or a is None:
            scores[key] = {"before": b, "after": a, "target": target, "verdict": "UNMEASURED"}
            return
        db, da = abs(b - target), abs(a - target)
        if da + tol < db:
            verdict = "IMPROVED"
        elif da > db + tol:
            verdict = "DEGRADED"
        else:
            verdict = "UNCHANGED"
        scores[key] = {"label": label, "before": b, "after": a, "target": target, "verdict": verdict}

    eval_target("integrated_lufs", -14.0, "Broadcast Loudness (LUFS)", tol=0.2)
    eval_target("true_peak_dbtp", -1.0, "True Peak Ceiling (dBTP)", tol=0.2)
    eval_target("loudness_range_lu", 5.5, "Documentary Dynamic Range (LRA)", tol=0.3)

    # Higher SNR proxy is better
    sb, sa = before["snr_proxy_db"], after["snr_proxy_db"]
    scores["snr_proxy_db"] = {
        "label": "Noise-Floor Separation (SNR proxy dB)",
        "before": sb, "after": sa, "delta": round(sa - sb, 2),
        "verdict": "IMPROVED" if sa > sb + 1.0 else ("DEGRADED" if sa < sb - 1.0 else "UNCHANGED"),
    }

    # Lower mud (250-500 Hz) relative to before is better for untreated mic clarity
    mb, ma = before["band_250_500_mud_pct"], after["band_250_500_mud_pct"]
    scores["band_250_500_mud_pct"] = {
        "label": "Boxiness/Mud (250-500 Hz %)",
        "before": mb, "after": ma, "delta": round(ma - mb, 2),
        "verdict": "IMPROVED" if ma < mb - 1.0 else ("DEGRADED" if ma > mb + 1.0 else "UNCHANGED"),
    }

    # Presence closer to reference target
    eval_target("band_2000_5000_presence_pct", ref["band_2000_5000_presence_pct"], "Presence Band vs Ref (2-5 kHz %)", tol=0.3)
    eval_target("band_5000_10000_sibilance_pct", ref["band_5000_10000_sibilance_pct"], "Sibilance/Air vs Ref (5-10 kHz %)", tol=0.3)

    # Intrinsic vocal traits (DSP honestly cannot change performance/anatomy much)
    for k, lbl in [
        ("hnr_db", "Harmonic-to-Noise Ratio (dB)"),
        ("jitter_local_pct", "Vocal Jitter (%)"),
        ("shimmer_local_pct", "Vocal Shimmer (%)"),
        ("f0_p5_p95_semitones", "Pitch Expressiveness (p5-p95 st)"),
    ]:
        b, a = before.get(k), after.get(k)
        if b is None or a is None:
            v = "UNMEASURED"
        elif k == "hnr_db":
            v = "IMPROVED" if a > b + 0.5 else ("DEGRADED" if a < b - 0.5 else "UNCHANGED")
        elif k in ("jitter_local_pct", "shimmer_local_pct"):
            v = "IMPROVED" if a < b - 0.2 else ("DEGRADED" if a > b + 0.2 else "UNCHANGED")
        else:
            v = "UNCHANGED"
        scores[k] = {"label": lbl, "before": b, "after": a, "verdict": v}

    return scores


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_OUT.mkdir(parents=True, exist_ok=True)

    profiles: Dict[str, Any] = {}
    for name, path in SAMPLES:
        profiles[name] = {
            "path": str(path),
            "before": measure_acoustic_profile(path),
        }

    ref_profile = profiles["senpai_reference"]["before"]
    results: Dict[str, Any] = {"reference_baseline": {"name": "senpai_reference", "metrics": ref_profile}, "benchmarks": {}}

    for name, path in SAMPLES:
        if name == "senpai_reference":
            continue
        out_wav = OUT_DIR / f"{name}_fern_voice.wav"
        out_mp3 = OUT_DIR / f"{name}_fern_voice.mp3"
        apply_fern_voice_chain(path, out_wav)
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(out_wav), "-b:a", "192k", str(out_mp3)],
            check=True,
        )
        after = measure_acoustic_profile(out_wav)
        score = score_improvement(profiles[name]["before"], after, ref_profile)
        results["benchmarks"][name] = {
            "source_wav": str(path),
            "processed_wav": str(out_wav),
            "processed_mp3": str(out_mp3),
            "before": profiles[name]["before"],
            "after": after,
            "scores": score,
        }
        # Copy playable MP3 to artifacts output
        subprocess.run(["cp", str(out_mp3), str(ARTIFACT_OUT / out_mp3.name)], check=True)

    report_path = OUT_DIR / "fern_style_benchmark_report.json"
    report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    subprocess.run(["cp", str(report_path), str(ARTIFACT_OUT / report_path.name)], check=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
