"""Procedural sub-bass drops, punches, compound impacts, and redaction stamps."""

from __future__ import annotations

import numpy as np
from scipy import signal

from ..dsp import ensure_stereo


def _intensity_scale(intensity: int) -> float:
    return float(0.45 + 0.13 * max(1, min(5, intensity)))


def generate_sub_drop(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(64, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr
    dur = n / sr

    f_start = float(rng.uniform(105.0, 128.0))
    f_end = float(rng.uniform(28.0, 38.0))
    # Exponential pitch drop for cinematic weight
    freq = f_end + (f_start - f_end) * np.exp(-t * 9.5)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr

    body = np.sin(phase) + 0.25 * np.sin(2.0 * phase)
    attack = np.clip(t / 0.004, 0.0, 1.0)
    decay = np.exp(-t / max(0.08, dur * 0.38))
    env = attack * decay

    wave = np.tanh(body * 1.45) * env * _intensity_scale(intensity) * 0.85
    sos = signal.butter(2, 180.0, btype="low", fs=sr, output="sos")
    wave = signal.sosfilt(sos, wave)
    return GeneratedClip(
        audio=ensure_stereo(wave),
        peak_offset_ms=4.0,
        tail_ms=max(80.0, duration_ms - 4.0),
        freq_band="sub",
    )


def generate_mid_punch(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(64, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr

    # Snappy 260 Hz -> 85 Hz body thump + bandpass noise transient
    freq = 85.0 + 210.0 * np.exp(-t * 38.0)
    tone = np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-t * 18.0)

    noise = rng.standard_normal(n)
    sos = signal.butter(2, [350.0, 2600.0], btype="band", fs=sr, output="sos")
    crack = signal.sosfilt(sos, noise) * np.exp(-t * 42.0)

    attack = np.clip(t / 0.0025, 0.0, 1.0)
    wave = np.tanh((tone * 0.8 + crack * 0.7) * 1.6) * attack * _intensity_scale(intensity) * 0.82
    return GeneratedClip(
        audio=ensure_stereo(wave),
        peak_offset_ms=3.0,
        tail_ms=max(40.0, duration_ms - 3.0),
        freq_band="mid",
    )


def generate_high_tail(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(64, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr
    dur = n / sr

    # Stereo metallic air shimmer
    left_n = rng.standard_normal(n)
    right_n = rng.standard_normal(n)
    sos = signal.butter(2, [3200.0, 11000.0], btype="band", fs=sr, output="sos")
    left = signal.sosfilt(sos, left_n)
    right = signal.sosfilt(sos, right_n)

    attack = np.clip(t / 0.006, 0.0, 1.0)
    decay = np.exp(-t / max(0.06, dur * 0.28))
    env = attack * decay * _intensity_scale(intensity) * 0.48
    stereo = np.column_stack([left * env, right * env]).astype(np.float32)
    return GeneratedClip(
        audio=stereo,
        peak_offset_ms=6.0,
        tail_ms=max(80.0, duration_ms - 6.0),
        freq_band="high",
    )


def generate_impact(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    sub = generate_sub_drop(intensity, duration_ms, sr, rng)
    mid = generate_mid_punch(intensity, min(duration_ms, 240.0), sr, rng)
    n = len(sub.audio)
    mix = sub.audio.copy() * 0.78
    m_len = min(n, len(mid.audio))
    mix[:m_len] += mid.audio[:m_len] * 0.65
    return GeneratedClip(
        audio=np.tanh(mix).astype(np.float32),
        peak_offset_ms=4.0,
        tail_ms=max(80.0, duration_ms - 4.0),
        freq_band="full",
    )


def generate_redaction_stamp(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(64, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr

    # Heavy muted rubber/ink stamp thud + paper slap
    freq = 62.0 + 130.0 * np.exp(-t * 48.0)
    thud = np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-t * 22.0)

    slap_n = rng.standard_normal(n)
    sos = signal.butter(2, [220.0, 1400.0], btype="band", fs=sr, output="sos")
    slap = signal.sosfilt(sos, slap_n) * np.exp(-t * 55.0)

    attack = np.clip(t / 0.003, 0.0, 1.0)
    wave = np.tanh((thud * 0.95 + slap * 0.55) * 1.4) * attack * _intensity_scale(intensity) * 0.85
    return GeneratedClip(
        audio=ensure_stereo(wave),
        peak_offset_ms=3.5,
        tail_ms=max(50.0, duration_ms - 3.5),
        freq_band="mid",
    )
