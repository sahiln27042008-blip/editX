"""Procedural pitch- and filter-swept tension risers with exact peak pre-roll."""

from __future__ import annotations

import numpy as np
from scipy import signal


def generate_riser(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    # Clamp riser pre-roll to 400..1200 ms plus a tight 45 ms post-impact cut decay
    swell_ms = float(np.clip(duration_ms, 400.0, 1200.0))
    cut_decay_ms = 45.0
    total_ms = swell_ms + cut_decay_ms

    n_swell = max(64, int(round(sr * swell_ms / 1000.0)))
    n_decay = max(16, int(round(sr * cut_decay_ms / 1000.0)))
    n = n_swell + n_decay

    t_swell = np.linspace(0.0, 1.0, n_swell, dtype=np.float64)
    t_decay = np.linspace(0.0, 1.0, n_decay, dtype=np.float64)

    # Exponential tension pitch sweep (110 Hz -> 880 Hz)
    f0 = float(rng.uniform(95.0, 130.0))
    f1 = float(rng.uniform(760.0, 1080.0))
    freqs = np.concatenate([f0 * ((f1 / f0) ** (t_swell ** 1.7)), np.full(n_decay, f1)])
    phase = 2.0 * np.pi * np.cumsum(freqs) / sr
    tone = 0.55 * np.sin(phase) + 0.25 * np.sin(1.5 * phase) + 0.15 * np.sin(2.0 * phase)

    # Filtered noise air layer swelling toward impact
    noise_l = rng.standard_normal(n)
    noise_r = rng.standard_normal(n)
    sos_mid = signal.butter(2, [400.0, 3200.0], btype="band", fs=sr, output="sos")
    sos_hi = signal.butter(2, [2400.0, 8500.0], btype="band", fs=sr, output="sos")
    n_mid_l = signal.sosfilt(sos_mid, noise_l)
    n_mid_r = signal.sosfilt(sos_mid, noise_r)
    n_hi_l = signal.sosfilt(sos_hi, noise_l)
    n_hi_r = signal.sosfilt(sos_hi, noise_r)

    swell_env = (t_swell ** 2.1)
    decay_env = np.exp(-t_decay * 6.5)
    env = np.concatenate([swell_env, decay_env])
    hi_weight = np.concatenate([t_swell ** 3.2, decay_env])

    left = (tone * 0.55 + n_mid_l * 0.65 + n_hi_l * hi_weight * 0.75) * env
    right = (tone * 0.55 + n_mid_r * 0.65 + n_hi_r * hi_weight * 0.75) * env

    stereo = np.column_stack([left, right])
    stereo /= np.max(np.abs(stereo)) + 1e-9
    scale = float(0.45 + 0.11 * max(1, min(5, intensity)))
    return GeneratedClip(
        audio=(stereo * scale * 0.80).astype(np.float32),
        peak_offset_ms=round(swell_ms, 2),
        tail_ms=cut_decay_ms,
        freq_band="mid",
    )
