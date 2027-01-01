"""Continuous domain-specific Foley & mechanical beds with automation curves.

Supports both indexed `.wav` loops and physically inspired procedural beds:
  - ``engine_v12_w16_rumble``: firing-order harmonic stack + exhaust burble + sub weight
  - ``highway_passby_doppler``: stereo left->right velocity sweep with Doppler pitch drop
  - ``mechanical_ticks``: crisp damped metallic ratchet / watchwork ticks
  - ``crowd_murmur``: formant-filtered pink/brown noise bed with slow organic swells
  - ``wav_loop``: seamless crossfaded loop from a local audio file

Every bed accepts ``automation: [{time_ms, gain_db, pitch_semitones}]`` curves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class FoleyAutomationPoint:
    time_ms: float
    gain_db: float = 0.0
    pitch_semitones: float = 0.0


@dataclass(frozen=True)
class FoleyBed:
    id: str
    kind: str
    gain_db: float = -12.0
    start_ms: float = 0.0
    end_ms: float | None = None
    wav_path: str | None = None
    automation: tuple[FoleyAutomationPoint, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, data: dict[str, Any], idx: int = 0) -> "FoleyBed":
        pts = tuple(
            FoleyAutomationPoint(
                time_ms=max(0.0, float(p["time_ms"])),
                gain_db=float(p.get("gain_db", 0.0)),
                pitch_semitones=float(p.get("pitch_semitones", 0.0)),
            )
            for p in data.get("automation", [])
        )
        return cls(
            id=str(data.get("id") or f"foley_{idx:03d}"),
            kind=str(data.get("kind", "engine_v12_w16_rumble")).strip().lower(),
            gain_db=float(data.get("gain_db", -12.0)),
            start_ms=max(0.0, float(data.get("start_ms", 0.0))),
            end_ms=float(data["end_ms"]) if data.get("end_ms") is not None else None,
            wav_path=str(data["wav_path"]) if data.get("wav_path") else None,
            automation=pts,
        )


def _eval_curve(
    num_samples: int,
    sr: int,
    points: tuple[FoleyAutomationPoint, ...],
    attr: str,
    default: float = 0.0,
) -> np.ndarray:
    if not points:
        return np.full(num_samples, default, dtype=np.float32)
    ordered = sorted(points, key=lambda p: p.time_ms)
    xs = np.array([p.time_ms * sr / 1000.0 for p in ordered], dtype=np.float64)
    ys = np.array([float(getattr(p, attr)) for p in ordered], dtype=np.float64)
    idx = np.arange(num_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def _db_to_lin(db: np.ndarray | float) -> np.ndarray | float:
    return np.power(10.0, np.asarray(db, dtype=np.float32) / 20.0)


def _fade_edges(stereo: np.ndarray, sr: int, fade_ms: float = 60.0) -> np.ndarray:
    n = stereo.shape[0]
    f = min(n // 2, max(1, int(sr * fade_ms / 1000.0)))
    if f > 0:
        env = np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
        stereo[:f] *= env
        stereo[-f:] *= env[::-1]
    return stereo


def _synth_engine_rumble(n: int, sr: int, pitch_st: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ratio = np.power(2.0, pitch_st / 12.0).astype(np.float64)
    # Base firing fundamental around 68 Hz (W16/V12 deep idle-to-pull)
    freq_inst = 68.0 * ratio
    phase = 2.0 * np.pi * np.cumsum(freq_inst) / sr

    # Firing-order harmonic stack (fundamental + 1.5x, 2x, 3x, 4x, sub 0.5x)
    core = (
        0.42 * np.sin(0.5 * phase)
        + 0.55 * np.sin(phase)
        + 0.28 * np.sin(1.5 * phase + 0.4)
        + 0.22 * np.sin(2.0 * phase + 0.9)
        + 0.12 * np.sin(3.0 * phase + 1.3)
    )
    # Soft exhaust saturation
    core = np.tanh(core * 1.45).astype(np.float32)

    # Filtered exhaust rasp noise
    noise = rng.standard_normal(n).astype(np.float32)
    sos = signal.butter(3, [90.0 / (sr * 0.5), 420.0 / (sr * 0.5)], btype="bandpass", output="sos")
    rasp = signal.sosfilt(sos, noise).astype(np.float32) * 0.25

    # Slight stereo exhaust dual-pipe decorrelation
    left = core + rasp
    delay = max(1, int(sr * 0.0018))
    right = np.roll(core, delay) * 0.96 + np.roll(rasp, -delay) * 1.04
    return np.stack([left, right], axis=-1).astype(np.float32)


def _synth_highway_passby_doppler(n: int, sr: int, pitch_st: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    # Classic Doppler approach (+2.5 st) -> pass center -> recede (-3.0 st)
    doppler_st = pitch_st + (2.5 - 5.5 / (1.0 + np.exp(-10.0 * (t - 0.5))))
    ratio = np.power(2.0, doppler_st / 12.0).astype(np.float64)
    phase = 2.0 * np.pi * np.cumsum(95.0 * ratio) / sr
    tone = 0.35 * np.sin(phase) + 0.18 * np.sin(2.0 * phase)

    noise = rng.standard_normal(n).astype(np.float32)
    sos = signal.butter(3, [140.0 / (sr * 0.5), 1400.0 / (sr * 0.5)], btype="bandpass", output="sos")
    tire_air = signal.sosfilt(sos, noise).astype(np.float32) * 0.7

    # Proximity envelope peaks at center pass
    prox = np.exp(-14.0 * np.square(t - 0.5)).astype(np.float32)
    mono = (tone + tire_air) * (0.15 + 0.85 * prox)

    # Smooth constant-power left -> right pan
    pan = np.clip(t, 0.0, 1.0)
    gl = np.cos(pan * np.pi * 0.5)
    gr = np.sin(pan * np.pi * 0.5)
    return np.stack([mono * gl, mono * gr], axis=-1).astype(np.float32)


def _synth_mechanical_ticks(n: int, sr: int, pitch_st: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros(n, dtype=np.float32)
    step = max(1, int(sr * 0.125))  # 8 Hz mechanical pulse
    tick_len = max(8, int(sr * 0.018))
    tt = np.arange(tick_len, dtype=np.float32) / sr
    env = np.exp(-tt * 280.0).astype(np.float32)
    for pos in range(0, n - tick_len, step):
        st = float(pitch_st[pos])
        f0 = 2400.0 * (2.0 ** (st / 12.0))
        click = (0.7 * np.sin(2.0 * np.pi * f0 * tt) + 0.3 * rng.standard_normal(tick_len)) * env
        out[pos : pos + tick_len] += click.astype(np.float32) * 0.65
    delay = max(1, int(sr * 0.0007))
    return np.stack([out, np.roll(out, delay) * 0.92], axis=-1).astype(np.float32)


def _synth_crowd_murmur(n: int, sr: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise_l = rng.standard_normal(n).astype(np.float32)
    noise_r = rng.standard_normal(n).astype(np.float32)
    sos = signal.butter(3, [220.0 / (sr * 0.5), 1150.0 / (sr * 0.5)], btype="bandpass", output="sos")
    l = signal.sosfilt(sos, noise_l).astype(np.float32)
    r = signal.sosfilt(sos, noise_r).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    swell = (0.72 + 0.28 * np.sin(2.0 * np.pi * 0.23 * t + 0.5)).astype(np.float32)
    return np.stack([l * swell, r * swell], axis=-1).astype(np.float32)


def _load_wav_loop(path: str, n: int, sr: int) -> np.ndarray:
    import soundfile as sf

    data, file_sr = sf.read(path, dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if file_sr != sr:
        target_len = max(1, int(round(data.shape[0] * sr / file_sr)))
        data = signal.resample(data, target_len, axis=0).astype(np.float32)
    reps = int(np.ceil(n / max(1, data.shape[0])))
    looped = np.tile(data, (reps, 1))[:n]
    return looped.astype(np.float32)


def render_foley_bed(
    bed: FoleyBed | dict[str, Any],
    *,
    duration_ms: float,
    sample_rate: int = 48000,
    seed: int = 1337,
) -> np.ndarray:
    """Render a single continuous Foley bed into a stereo float32 buffer (N, 2)."""
    b = FoleyBed.from_dict(bed) if isinstance(bed, dict) else bed
    total_samples = max(1, int(round(duration_ms * sample_rate / 1000.0)))
    start_idx = max(0, min(total_samples, int(round(b.start_ms * sample_rate / 1000.0))))
    end_idx = total_samples if b.end_ms is None else max(start_idx, min(total_samples, int(round(b.end_ms * sample_rate / 1000.0))))
    seg_len = end_idx - start_idx
    out = np.zeros((total_samples, 2), dtype=np.float32)
    if seg_len <= 16:
        return out

    gain_curve_db = b.gain_db + _eval_curve(seg_len, sample_rate, b.automation, "gain_db", default=0.0)
    pitch_curve_st = _eval_curve(seg_len, sample_rate, b.automation, "pitch_semitones", default=0.0)

    if b.kind == "wav_loop" and b.wav_path and Path(b.wav_path).is_file():
        seg = _load_wav_loop(b.wav_path, seg_len, sample_rate)
    elif b.kind == "highway_passby_doppler":
        seg = _synth_highway_passby_doppler(seg_len, sample_rate, pitch_curve_st, seed)
    elif b.kind == "mechanical_ticks":
        seg = _synth_mechanical_ticks(seg_len, sample_rate, pitch_curve_st, seed)
    elif b.kind == "crowd_murmur":
        seg = _synth_crowd_murmur(seg_len, sample_rate, seed)
    else:
        seg = _synth_engine_rumble(seg_len, sample_rate, pitch_curve_st, seed)

    # Normalize segment peak gently before applying requested dB automation
    peak = float(np.max(np.abs(seg)))
    if peak > 1e-6:
        seg = seg / peak

    seg = seg * _db_to_lin(gain_curve_db)[:, None]
    seg = _fade_edges(seg, sample_rate, fade_ms=60.0)
    out[start_idx:end_idx] = seg
    return out


def render_foley_bus(
    beds: list[FoleyBed | dict[str, Any]],
    *,
    duration_ms: float,
    sample_rate: int = 48000,
    seed: int = 1337,
) -> np.ndarray:
    """Mix multiple continuous Foley beds into a single stereo float32 bus (N, 2)."""
    total_samples = max(1, int(round(duration_ms * sample_rate / 1000.0)))
    bus = np.zeros((total_samples, 2), dtype=np.float32)
    for idx, bed in enumerate(beds):
        bus += render_foley_bed(bed, duration_ms=duration_ms, sample_rate=sample_rate, seed=seed + idx * 97)
    peak = float(np.max(np.abs(bus)))
    if peak > 0.95:
        bus = bus * (0.95 / peak)
    return bus.astype(np.float32)
