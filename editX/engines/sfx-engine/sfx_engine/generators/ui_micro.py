"""Procedural UI ticks, mechanical clicks, blips, glitch bursts, and heartbeats."""

from __future__ import annotations

import numpy as np
from scipy import signal

from ..dsp import ensure_stereo


def _scale(intensity: int) -> float:
    return float(0.42 + 0.12 * max(1, min(5, intensity)))


def generate_ui_tick(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(32, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr

    # Crisp mechanical typewriter tick
    f = float(rng.uniform(2200.0, 3400.0))
    ping = np.sin(2.0 * np.pi * f * t) * np.exp(-t * 240.0)
    click_n = rng.standard_normal(n)
    sos = signal.butter(2, [1800.0, 7500.0], btype="band", fs=sr, output="sos")
    burst = signal.sosfilt(sos, click_n) * np.exp(-t * 320.0)

    wave = (ping * 0.65 + burst * 0.85) * _scale(intensity)
    wave /= np.max(np.abs(wave)) + 1e-9
    return GeneratedClip(
        audio=ensure_stereo(wave * 0.68),
        peak_offset_ms=1.5,
        tail_ms=max(12.0, duration_ms - 1.5),
        freq_band="high",
    )


def generate_ui_click(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(48, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr

    f1 = float(rng.uniform(1150.0, 1650.0))
    f2 = f1 * 2.15
    body = (0.7 * np.sin(2.0 * np.pi * f1 * t) + 0.35 * np.sin(2.0 * np.pi * f2 * t)) * np.exp(-t * 95.0)
    attack = np.clip(t / 0.0015, 0.0, 1.0)
    wave = body * attack * _scale(intensity)
    wave /= np.max(np.abs(wave)) + 1e-9
    return GeneratedClip(
        audio=ensure_stereo(wave * 0.72),
        peak_offset_ms=2.0,
        tail_ms=max(20.0, duration_ms - 2.0),
        freq_band="high",
    )


def generate_ui_blip(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(64, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr
    dur = n / sr

    f_start = float(rng.uniform(820.0, 1180.0))
    f_end = f_start * 1.25
    freq = np.linspace(f_start, f_end, n)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.clip(t / 0.005, 0.0, 1.0) * np.exp(-t / max(0.02, dur * 0.35))
    wave = np.sin(phase) * env * _scale(intensity) * 0.70
    return GeneratedClip(
        audio=ensure_stereo(wave),
        peak_offset_ms=5.0,
        tail_ms=max(25.0, duration_ms - 5.0),
        freq_band="mid",
    )


def generate_glitch(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(128, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr

    # Digital stutter + bitcrushed CRT pop
    n_slices = int(rng.integers(5, 10))
    slice_len = max(16, n // n_slices)
    out_l = np.zeros(n, dtype=np.float64)
    out_r = np.zeros(n, dtype=np.float64)

    for i in range(n_slices):
        s = i * slice_len
        e = min(n, s + slice_len)
        if e <= s:
            break
        mode = int(rng.integers(0, 3))
        seg_t = np.arange(e - s, dtype=np.float64) / sr
        if mode == 0:
            # Sample-and-hold stepped noise (bitcrush)
            hold = max(4, int(rng.integers(6, 26)))
            raw = rng.uniform(-1.0, 1.0, size=(e - s + hold - 1) // hold)
            seg = np.repeat(raw, hold)[: e - s]
        elif mode == 1:
            # Harsh square-ish digital buzz
            f = float(rng.uniform(240.0, 1800.0))
            seg = np.sign(np.sin(2.0 * np.pi * f * seg_t)) * 0.65
        else:
            # Micro dropout / CRT pop
            seg = rng.standard_normal(e - s) * np.exp(-seg_t * 180.0)
        pan = float(rng.uniform(-0.6, 0.6))
        out_l[s:e] = seg * (0.7 - 0.3 * pan)
        out_r[s:e] = seg * (0.7 + 0.3 * pan)

    # Overall envelope peaking near the front-middle
    env = np.clip(t / 0.004, 0.0, 1.0) * np.exp(-t / max(0.05, (n / sr) * 0.55))
    stereo = np.column_stack([out_l * env, out_r * env])
    stereo /= np.max(np.abs(stereo)) + 1e-9
    return GeneratedClip(
        audio=(stereo * _scale(intensity) * 0.78).astype(np.float32),
        peak_offset_ms=round(min(22.0, duration_ms * 0.12), 2),
        tail_ms=round(duration_ms * 0.75, 2),
        freq_band="high",
    )


def generate_heartbeat(
    intensity: int, duration_ms: float, sr: int, rng: np.random.Generator
) -> "GeneratedClip":
    from . import GeneratedClip

    n = max(128, int(sr * max(duration_ms, 380.0) / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr

    def _pulse(t_arr: np.ndarray, offset_s: float, f0: float, amp: float) -> np.ndarray:
        dt = t_arr - offset_s
        mask = dt >= 0.0
        out = np.zeros_like(t_arr)
        d = dt[mask]
        freq = 36.0 + (f0 - 36.0) * np.exp(-d * 30.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = np.clip(d / 0.008, 0.0, 1.0) * np.exp(-d * 18.0)
        out[mask] = np.sin(phase) * env * amp
        return out

    # Lub-dub double pulse
    gap = float(rng.uniform(0.15, 0.20))
    wave = _pulse(t, 0.0, 72.0, 0.95) + _pulse(t, gap, 62.0, 0.65)
    sos = signal.butter(2, 160.0, btype="low", fs=sr, output="sos")
    wave = np.tanh(signal.sosfilt(sos, wave) * 1.4) * _scale(intensity) * 0.85
    return GeneratedClip(
        audio=ensure_stereo(wave),
        peak_offset_ms=8.0,
        tail_ms=max(160.0, duration_ms - 8.0),
        freq_band="sub",
    )
