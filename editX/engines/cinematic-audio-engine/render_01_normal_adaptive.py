#!/usr/bin/env python3
"""Render 01_Normal.wav through an adaptive Fern-style vocal chain inside the full
cinematic_audio_engine multitrack mix and re-score before/after benchmarks.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfiltfilt

ENGINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_ROOT))

from cinematic_audio.dsp import analyze_audio_file
from cinematic_audio.engine import render_project
from cinematic_audio.schema import load_timeline, validate_timeline
from fern_style_benchmark import measure_acoustic_profile


SRC_WAV = Path("/tmp/audiooo_audit/audio_harness_project/layer3_personal/01_Normal.wav")
REF_WAV = Path("/tmp/audiooo_audit/audio_harness_project/layer3_personal/senpai_reference.wav")
FIXED_WAV = ENGINE_ROOT / "outputs" / "fern_benchmark" / "01_Normal_fern_voice.wav"

OUT_DIR = ENGINE_ROOT / "outputs" / "fern_adaptive"
ARTIFACT_OUT = ENGINE_ROOT.parent / "artifacts" / "file_generation" / "ttl=63d" / "output"


def build_dark_room_ir(sr: int = 48000, decay_sec: float = 0.35, lp_hz: float = 4000.0, seed: int = 1337) -> np.ndarray:
    """Deterministic dark dead-room early-reflections impulse response."""
    rng = np.random.default_rng(seed)
    n = int(sr * decay_sec)
    t = np.arange(n, dtype=np.float64) / sr
    # Pre-delay 12ms so dry consonants remain completely intimate and clear
    pre_delay = int(0.012 * sr)
    noise = rng.standard_normal(n)
    env = np.exp(-t / 0.085)
    ir = noise * env
    ir[:pre_delay] = 0.0
    # Add a few subtle discrete early reflections
    for delay_ms, amp in [(16, 0.35), (27, 0.25), (41, 0.18), (63, 0.12)]:
        idx = int(delay_ms * sr / 1000.0)
        if idx < n:
            ir[idx] += amp
    # Dark low-pass @ 4 kHz so reverb glues without brightening/sizzling
    sos = butter(2, lp_hz / (sr / 2.0), btype="low", output="sos")
    ir = sosfiltfilt(sos, ir)
    # Normalize IR energy
    ir = ir / (np.sqrt(np.sum(ir ** 2)) + 1e-12)
    return ir


def apply_adaptive_fern_voice_chain(src_wav: Path, raw_profile: Dict[str, Any], dst_wav: Path) -> Dict[str, Any]:
    """Apply adaptive Fern-style EQ + light 1.5:1 compression + NO gate + dark room glue."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    filters = ["highpass=f=75:poles=2"]
    decisions: Dict[str, Any] = {}

    # 1. Adaptive warmth (gentle chest authority)
    warmth_pct = raw_profile["band_50_120_warmth_pct"]
    if warmth_pct < 12.0:
        filters.append("equalizer=f=125:t=q:w=1.2:g=1.6")
        decisions["warmth_125hz_db"] = 1.6
    else:
        decisions["warmth_125hz_db"] = 0.0

    # 2. Adaptive mud cut (only when boxy)
    mud_pct = raw_profile["band_250_500_mud_pct"]
    if mud_pct > 30.0:
        cut_db = -3.0 if mud_pct > 50.0 else -1.8
        filters.append(f"equalizer=f=320:t=q:w=1.4:g={cut_db}")
        decisions["mud_cut_320hz_db"] = cut_db
    else:
        decisions["mud_cut_320hz_db"] = 0.0

    # 3. Adaptive presence boost (ONLY when starved, prevents overshooting warm narrations)
    pres_pct = raw_profile["band_2000_5000_presence_pct"]
    if pres_pct < 1.2:
        filters.append("equalizer=f=3200:t=q:w=1.0:g=1.8")
        decisions["presence_3200hz_db"] = 1.8
    else:
        decisions["presence_3200hz_db"] = 0.0

    # 4. Adaptive de-ess (only if actual sibilance energy exists)
    sib_pct = raw_profile["band_5000_10000_sibilance_pct"]
    if sib_pct > 2.5:
        filters.append("equalizer=f=7200:t=q:w=2.0:g=-2.0")
        decisions["deess_7200hz_db"] = -2.0
    else:
        decisions["deess_7200hz_db"] = 0.0

    # 5. Light opto-style compression (1.5:1) to preserve dynamics & HNR
    filters.append("acompressor=threshold=-20dB:ratio=1.5:attack=18:release=165:makeup=1.0:knee=6")
    decisions["compression_ratio"] = "1.5:1"

    # 6. NO gate when raw SNR > 50 dB
    if raw_profile["snr_proxy_db"] > 50.0:
        decisions["gate_enabled"] = False
    else:
        filters.append("agate=threshold=0.010:ratio=1.8:attack=15:release=180:range=0.35")
        decisions["gate_enabled"] = True

    pre_reverb_wav = dst_wav.with_suffix(".pre_glue.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_wav),
            "-af", ",".join(filters),
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le",
            str(pre_reverb_wav),
        ],
        check=True,
    )

    # 7. Subtle dark room glue (-26 dB wet, 0.35s decay, LP @ 4 kHz)
    dry, sr = sf.read(str(pre_reverb_wav), dtype="float64")
    ir = build_dark_room_ir(sr=sr, decay_sec=0.35, lp_hz=4000.0, seed=1337)
    wet = fftconvolve(dry, ir, mode="full")[: len(dry)]
    wet_gain = 10.0 ** (-26.0 / 20.0)
    blended = dry + wet * wet_gain
    peak = float(np.max(np.abs(blended)))
    if peak > 0.98:
        blended = blended * (0.98 / peak)
    sf.write(str(pre_reverb_wav), blended, sr, subtype="FLOAT")
    decisions["dark_room_glue"] = {"decay_sec": 0.35, "lowpass_hz": 4000.0, "wet_db": -26.0}

    # Two-pass loudnorm to -14.0 LUFS / -1.0 dBTP for clean solo A/B comparison
    p1 = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner",
            "-i", str(pre_reverb_wav),
            "-af", "loudnorm=I=-14.0:TP=-1.0:LRA=8.0:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, check=True,
    )
    raw = p1.stderr
    stats = json.loads(raw[raw.rfind("{"): raw.rfind("}") + 1])
    norm_filter = (
        f"loudnorm=I=-14.0:TP=-1.0:LRA=8.0:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(pre_reverb_wav),
            "-af", norm_filter,
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
            str(dst_wav),
        ],
        check=True,
    )
    pre_reverb_wav.unlink(missing_ok=True)
    return decisions


def build_project_timeline(adaptive_voice_wav: Path, timeline_path: Path) -> None:
    """Create schema-valid cinematic_audio_engine timeline anchored to 01_Normal.wav boundaries."""
    timeline = {
        "project": {
            "name": "01_Normal_Fern_Adaptive_Full",
            "sample_rate": 48000,
            "channels": 2,
            "duration": 20.0,
            "seed": 4201,
            "export_stems": True,
            "export_mp3": True,
            "mp3_bitrate": "192k",
        },
        "dialogue": {
            "asset": str(adaptive_voice_wav.resolve()),
            "gain_db": 0.0,
            "highpass_hz": 70.0,
            "compression": {
                "enabled": False,
                "threshold_db": -20.0,
                "ratio": 1.5,
                "attack_ms": 18.0,
                "release_ms": 165.0,
                "makeup_db": 0.0,
            },
            "deesser": {
                "enabled": False,
                "freq_low_hz": 5500.0,
                "freq_high_hz": 9500.0,
                "threshold_db": -28.0,
                "max_reduction_db": 3.0,
            },
            "pauses": [],
            "sentences": [
                {
                    "id": "sent_01_intro",
                    "start": 2.90,
                    "end": 9.30,
                    "gain_db": 0.0,
                },
                {
                    "id": "sent_02_question",
                    "start": 10.24,
                    "end": 12.34,
                    "gain_db": 0.2,
                    "music_overrides": {
                        "pulse": -21.0,
                    },
                },
                {
                    "id": "sent_03_pre_reveal_dropout",
                    "start": 12.34,
                    "end": 13.74,
                    "gain_db": 0.0,
                    "music_overrides": {
                        "motif": None,
                        "pulse": None,
                    },
                },
                {
                    "id": "sent_04_closing",
                    "start": 13.74,
                    "end": 16.24,
                    "gain_db": -0.6,
                    "music_overrides": {
                        "motif": -24.0,
                    },
                },
            ],
        },
        "scenes": [
            {
                "id": "scene_01_quiet_studio",
                "start": 0.0,
                "end": 10.0,
                "ambience": {
                    "procedural": "server_room",
                    "gain_db": -28.0,
                    "transition": "hard_cut",
                    "stereo_width": 1.25,
                    "hum_hz": 50.0,
                    "seed": 101,
                },
                "music": {
                    "drone": -22.5,
                    "pulse": -24.5,
                    "motif": None,
                    "air_texture": -30.5,
                },
            },
            {
                "id": "scene_02_intimate_close",
                "start": 10.0,
                "end": 20.0,
                "ambience": {
                    "procedural": "underground_vault",
                    "gain_db": -29.0,
                    "transition": "crossfade",
                    "crossfade_ms": 450,
                    "stereo_width": 1.30,
                    "hum_hz": 50.0,
                    "seed": 202,
                },
                "music": {
                    "drone": -21.5,
                    "pulse": -22.0,
                    "motif": -24.0,
                    "air_texture": -30.0,
                },
            },
        ],
        "music_stems": {
            "drone": {"procedural": "drone", "stereo_width": 1.28, "fade_in_ms": 500, "fade_out_ms": 600, "seed": 801},
            "pulse": {"procedural": "pulse", "stereo_width": 1.05, "fade_in_ms": 220, "fade_out_ms": 240, "seed": 802},
            "motif": {"procedural": "motif", "stereo_width": 1.22, "fade_in_ms": 300, "fade_out_ms": 350, "seed": 803},
            "air_texture": {"procedural": "air_texture", "stereo_width": 1.45, "fade_in_ms": 650, "fade_out_ms": 700, "seed": 804},
        },
        "events": [
            {
                "type": "foley",
                "procedural": "relay_click",
                "time": 2.45,
                "gain_db": -21.0,
                "lowpass_hz": 3200.0,
                "pan": -0.25,
                "scene_id": "scene_01_quiet_studio",
            },
            {
                "type": "sub_bass",
                "time": 2.85,
                "duration": 2.4,
                "freq_hz": 45.0,
                "gain_db": -17.5,
                "fade_in_ms": 250,
                "fade_out_ms": 900,
                "scene_id": "scene_01_quiet_studio",
            },
            {
                "type": "foley",
                "procedural": "wind_sweep",
                "time": 9.85,
                "duration": 1.0,
                "gain_db": -24.5,
                "lowpass_hz": 2400.0,
                "pan": 0.2,
                "scene_id": "scene_02_intimate_close",
            },
            {
                "type": "music_dropout",
                "time": 12.34,
                "duration": 1.35,
                "stems": ["pulse", "motif"],
                "fade_out_ms": 90,
                "fade_in_ms": 220,
                "scene_id": "scene_02_intimate_close",
            },
            {
                "type": "sub_bass",
                "time": 13.70,
                "duration": 3.0,
                "freq_hz": 42.0,
                "gain_db": -15.5,
                "fade_in_ms": 180,
                "fade_out_ms": 1200,
                "scene_id": "scene_02_intimate_close",
            },
        ],
        "dynamic_eq": {
            "enabled": True,
            "freq_low_hz": 1500.0,
            "freq_high_hz": 4500.0,
            "max_reduction_db": 4.5,
            "attack_ms": 18.0,
            "release_ms": 160.0,
            "threshold_db": -28.0,
        },
        "mid_side": {
            "enabled": True,
            "dialogue_width": 0.0,
            "sub_bass_width": 0.0,
            "ambience_width": 1.25,
            "music_width": 1.22,
            "master_width": 1.0,
        },
        "mastering": {
            "target_lufs": -14.0,
            "max_true_peak_dbtp": -1.0,
            "preserve_dynamics": True,
        },
    }
    timeline_path.parent.mkdir(parents=True, exist_ok=True)
    timeline_path.write_text(json.dumps(timeline, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_OUT.mkdir(parents=True, exist_ok=True)

    raw_profile = measure_acoustic_profile(SRC_WAV)
    ref_profile = measure_acoustic_profile(REF_WAV)
    fixed_profile = measure_acoustic_profile(FIXED_WAV) if FIXED_WAV.exists() else None

    adaptive_wav = OUT_DIR / "01_Normal_adaptive_voice.wav"
    adaptive_mp3 = OUT_DIR / "01_Normal_adaptive_voice.mp3"
    decisions = apply_adaptive_fern_voice_chain(SRC_WAV, raw_profile, adaptive_wav)
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(adaptive_wav), "-b:a", "192k", str(adaptive_mp3)],
        check=True,
    )
    adaptive_profile = measure_acoustic_profile(adaptive_wav)

    # Build & validate full multitrack timeline
    timeline_path = OUT_DIR / "project_01_normal_fern_full.json"
    build_project_timeline(adaptive_wav, timeline_path)
    data = load_timeline(timeline_path)
    warnings = validate_timeline(data, base_dir=timeline_path.parent, check_assets=True)

    full_wav = OUT_DIR / "01_Normal_fern_full_mix.wav"
    stems_dir = OUT_DIR / "stems"
    res = render_project(str(timeline_path), output_wav=str(full_wav), stems_dir=str(stems_dir))
    full_mix_analysis = analyze_audio_file(str(res.wav_path)).to_dict()

    # Copy playable outputs to artifacts output folder
    for p in [adaptive_mp3, res.mp3_path]:
        if p and Path(p).exists():
            subprocess.run(["cp", str(p), str(ARTIFACT_OUT / Path(p).name)], check=True)

    report = {
        "adaptive_decisions": decisions,
        "timeline_warnings": warnings,
        "stages": {
            "raw_01_Normal": raw_profile,
            "fixed_2_2_with_gate": fixed_profile,
            "adaptive_1_5_no_gate_room_glue": adaptive_profile,
            "full_multitrack_fern_mix": full_mix_analysis,
            "senpai_reference": ref_profile,
        },
        "artifacts": {
            "adaptive_solo_wav": str(adaptive_wav),
            "adaptive_solo_mp3": str(adaptive_mp3),
            "full_mix_wav": str(res.wav_path),
            "full_mix_mp3": str(res.mp3_path),
            "stems_count": len(res.stems),
            "timeline_json": str(timeline_path),
        },
    }
    rep_path = OUT_DIR / "01_Normal_adaptive_benchmark_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    subprocess.run(["cp", str(rep_path), str(ARTIFACT_OUT / rep_path.name)], check=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
