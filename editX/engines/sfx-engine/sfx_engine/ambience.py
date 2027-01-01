"""Seamless ambience / room-tone bed generator and equal-power scene crossfader."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from .dsp import db_to_linear, ensure_stereo
from .library import read_wav_float32
from .schema import AmbienceZone, SfxTimeline


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    out = np.fft.irfft(spec * scale, n=n)
    out /= np.max(np.abs(out)) + 1e-9
    return out


def _brown_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.maximum(freqs[1:], 1e-4)
    out = np.fft.irfft(spec * scale, n=n)
    out /= np.max(np.abs(out)) + 1e-9
    return out


def _make_seamless_loop(bed: np.ndarray, sr: int, overlap_ms: float = 500.0) -> np.ndarray:
    """Overlap-add crossfade the tail into the head so looping has zero seam click."""
    bed = ensure_stereo(bed)
    ov = min(len(bed) // 4, max(64, int(sr * overlap_ms / 1000.0)))
    if ov < 16 or len(bed) <= 2 * ov:
        return bed
    body = bed[:-ov].copy()
    tail = bed[-ov:]
    t = np.linspace(0.0, math.pi / 2.0, ov, dtype=np.float32)[:, None]
    body[:ov] = body[:ov] * np.sin(t) + tail * np.cos(t)
    return body


def synthesize_ambience_bed(
    bed_name: str, length_samples: int, sr: int, seed: int
) -> np.ndarray:
    """Generate a seamless procedural room-tone bed (dark_room, office_hum, rain, server_room, wind)."""
    rng = np.random.default_rng(seed)
    # Synthesize a 6-second seamless tile and loop cleanly to target length
    tile_n = max(sr * 4, min(length_samples + sr, sr * 6))
    t = np.arange(tile_n, dtype=np.float64) / sr
    name = bed_name.lower().strip()

    if name == "office_hum":
        l_n = _pink_noise(tile_n, rng)
        r_n = _pink_noise(tile_n, rng)
        sos = signal.butter(2, [80.0, 900.0], btype="band", fs=sr, output="sos")
        hum = 0.22 * np.sin(2.0 * np.pi * 60.0 * t) + 0.12 * np.sin(2.0 * np.pi * 120.0 * t)
        left = signal.sosfilt(sos, l_n) * 0.65 + hum
        right = signal.sosfilt(sos, r_n) * 0.65 + hum * 0.96
    elif name == "server_room":
        l_n = _pink_noise(tile_n, rng)
        r_n = _pink_noise(tile_n, rng)
        sos_fan = signal.butter(2, [180.0, 2600.0], btype="band", fs=sr, output="sos")
        whine = 0.10 * np.sin(2.0 * np.pi * 360.0 * t) + 0.08 * np.sin(2.0 * np.pi * 720.0 * t)
        left = signal.sosfilt(sos_fan, l_n) * 0.8 + whine
        right = signal.sosfilt(sos_fan, r_n) * 0.8 + whine * 0.92
    elif name == "rain":
        l_n = _pink_noise(tile_n, rng)
        r_n = _pink_noise(tile_n, rng)
        sos_wash = signal.butter(2, [500.0, 7200.0], btype="band", fs=sr, output="sos")
        # Gentle droplet texture modulation
        mod_l = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.35 * t)
        mod_r = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.41 * t + 1.1)
        left = signal.sosfilt(sos_wash, l_n) * mod_l
        right = signal.sosfilt(sos_wash, r_n) * mod_r
    elif name == "wind":
        l_n = _brown_noise(tile_n, rng)
        r_n = _brown_noise(tile_n, rng)
        sos_w = signal.butter(2, [90.0, 680.0], btype="band", fs=sr, output="sos")
        gust_l = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.22 * t)
        gust_r = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.19 * t + 0.8)
        left = signal.sosfilt(sos_w, l_n) * gust_l
        right = signal.sosfilt(sos_w, r_n) * gust_r
    else:
        # Default: dark_room (cinematic low-end air bed)
        l_n = _brown_noise(tile_n, rng)
        r_n = _brown_noise(tile_n, rng)
        sos_dark = signal.butter(2, [35.0, 260.0], btype="band", fs=sr, output="sos")
        drone = 0.12 * np.sin(2.0 * np.pi * 55.0 * t)
        left = signal.sosfilt(sos_dark, l_n) * 0.85 + drone
        right = signal.sosfilt(sos_dark, r_n) * 0.85 + drone

    tile = np.column_stack([left, right]).astype(np.float32)
    tile /= np.max(np.abs(tile)) + 1e-9
    seamless = _make_seamless_loop(tile, sr, overlap_ms=500.0)

    reps = int(math.ceil(length_samples / max(1, len(seamless))))
    tiled = np.tile(seamless, (reps, 1))[:length_samples]
    return tiled.astype(np.float32)


def render_ambience_bus(
    timeline: SfxTimeline,
    ambience_wav_dir: str | Path | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Render continuous scene-crossfaded ambience_bus.wav buffer."""
    sr = timeline.sample_rate
    total_samples = max(1, int(round(timeline.duration_ms * sr / 1000.0)))
    bus = np.zeros((total_samples, 2), dtype=np.float32)
    audit: list[dict[str, Any]] = []

    if not timeline.ambience:
        return bus, audit

    wav_dir = Path(ambience_wav_dir) if ambience_wav_dir else None

    for idx, zone in enumerate(timeline.ambience):
        s_ms = max(0.0, min(zone.start_ms, timeline.duration_ms))
        e_ms = max(s_ms, min(zone.end_ms, timeline.duration_ms))
        if e_ms <= s_ms:
            continue

        # Extend slightly into crossfade margin for smooth overlap between consecutive zones
        half_xfade_ms = zone.crossfade_ms * 0.5
        ext_start_ms = max(0.0, s_ms - (half_xfade_ms if idx > 0 else 0.0))
        ext_end_ms = min(timeline.duration_ms, e_ms + (half_xfade_ms if idx < len(timeline.ambience) - 1 else 0.0))

        s_idx = int(round(ext_start_ms * sr / 1000.0))
        e_idx = min(total_samples, int(round(ext_end_ms * sr / 1000.0)))
        seg_len = e_idx - s_idx
        if seg_len <= 0:
            continue

        source_label = f"procedural:{zone.bed}"
        bed_audio: np.ndarray | None = None
        if wav_dir is not None:
            candidate = wav_dir / f"{zone.bed}.wav"
            if candidate.exists():
                loaded = _make_seamless_loop(read_wav_float32(candidate, sr), sr)
                reps = int(math.ceil(seg_len / max(1, len(loaded))))
                bed_audio = np.tile(loaded, (reps, 1))[:seg_len]
                source_label = f"asset:{candidate.name}"

        if bed_audio is None:
            bed_audio = synthesize_ambience_bed(
                zone.bed, seg_len, sr, seed=timeline.seed + 1000 + idx
            )

        # Apply equal-power fade-in and fade-out ramps
        fade_in_samples = min(
            seg_len // 2,
            int(round((zone.crossfade_ms if idx > 0 else min(400.0, zone.crossfade_ms)) * sr / 1000.0)),
        )
        fade_out_samples = min(
            seg_len // 2,
            int(round((zone.crossfade_ms if idx < len(timeline.ambience) - 1 else min(600.0, zone.crossfade_ms)) * sr / 1000.0)),
        )
        env = np.ones(seg_len, dtype=np.float32)
        if fade_in_samples > 1:
            t_in = np.linspace(0.0, math.pi / 2.0, fade_in_samples, dtype=np.float32)
            env[:fade_in_samples] *= np.sin(t_in)
        if fade_out_samples > 1:
            t_out = np.linspace(0.0, math.pi / 2.0, fade_out_samples, dtype=np.float32)
            env[-fade_out_samples:] *= np.cos(t_out)

        gain = db_to_linear(zone.gain_db)
        bus[s_idx:e_idx] += bed_audio * env[:, None] * gain

        audit.append(
            {
                "zone_index": idx,
                "bed": zone.bed,
                "source": source_label,
                "start_ms": round(s_ms, 2),
                "end_ms": round(e_ms, 2),
                "gain_db": zone.gain_db,
                "crossfade_ms": zone.crossfade_ms,
            }
        )

    return bus, audit
