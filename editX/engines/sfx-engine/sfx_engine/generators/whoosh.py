"""Procedural noise-swept whooshes and highlighter marker swipes."""

from __future__ import annotations

import numpy as np
from scipy import signal


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    # Voss-like 1/f spectral shaping via FFT
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * scale, n=n)
    pink /= np.max(np.abs(pink)) + 1e-9
    return pink


def generate_whoosh(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(128, int(sr * duration_ms / 1000.0))
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    peak_pos = 0.48

    # Asymmetric bell envelope peaking sharply at peak_pos
    rise = np.clip(t / peak_pos, 0.0, 1.0) ** 2.2
    fall = np.clip((1.0 - t) / (1.0 - peak_pos), 0.0, 1.0) ** 1.8
    env = np.where(t <= peak_pos, rise, fall)

    # Multi-band blend simulating a swept resonant bandpass whoosh
    pink_l = _pink_noise(n, rng)
    pink_r = _pink_noise(n, rng)
    low_sos = signal.butter(2, [140.0, 650.0], btype="band", fs=sr, output="sos")
    mid_sos = signal.butter(2, [650.0, 2400.0], btype="band", fs=sr, output="sos")
    hi_sos = signal.butter(2, [2400.0, 6500.0], btype="band", fs=sr, output="sos")

    # Crossfade from low -> mid+high at peak -> low on tail
    w_mid = env ** 1.4
    w_hi = env ** 2.6
    w_low = np.sqrt(np.clip(env, 0.0, 1.0))

    left = (
        signal.sosfilt(low_sos, pink_l) * w_low * 0.7
        + signal.sosfilt(mid_sos, pink_l) * w_mid * 0.85
        + signal.sosfilt(hi_sos, pink_l) * w_hi * 0.55
    )
    right = (
        signal.sosfilt(low_sos, pink_r) * w_low * 0.7
        + signal.sosfilt(mid_sos, pink_r) * w_mid * 0.85
        + signal.sosfilt(hi_sos, pink_r) * w_hi * 0.55
    )

    scale = float(0.45 + 0.12 * max(1, min(5, intensity)))
    stereo = np.column_stack([left, right])
    stereo /= np.max(np.abs(stereo)) + 1e-9
    stereo = (stereo * scale * 0.82).astype(np.float32)

    peak_offset_ms = float(duration_ms * peak_pos)
    return GeneratedClip(
        audio=stereo,
        peak_offset_ms=round(peak_offset_ms, 2),
        tail_ms=round(duration_ms - peak_offset_ms, 2),
        freq_band="mid",
    )


def generate_marker_swipe(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(128, int(sr * duration_ms / 1000.0))
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Felt-tip highlighter / paper friction scrape
    white = rng.standard_normal(n)
    sos = signal.butter(2, [1400.0, 5200.0], btype="band", fs=sr, output="sos")
    scrape = signal.sosfilt(sos, white)

    # Subtle paper grain modulation
    grain = 0.75 + 0.25 * np.sin(2.0 * np.pi * (28.0 + 14.0 * t) * t)
    attack = np.clip(t / 0.10, 0.0, 1.0)
    release = np.clip((1.0 - t) / 0.22, 0.0, 1.0) ** 1.5
    env = attack * release * grain

    wave = scrape * env
    wave /= np.max(np.abs(wave)) + 1e-9
    scale = float(0.38 + 0.11 * max(1, min(5, intensity)))
    stereo = np.column_stack([wave, wave * 0.96]).astype(np.float32) * scale
    return GeneratedClip(
        audio=stereo,
        peak_offset_ms=round(duration_ms * 0.12, 2),
        tail_ms=round(duration_ms * 0.25, 2),
        freq_band="high",
    )
