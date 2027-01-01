"""Tier 2 per-scene convolution reverb ('worldizing') and shared acoustic spaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from .dsp import db_to_linear, ensure_stereo
from .library import read_wav_float32
from .schema import Distance


@dataclass(frozen=True)
class AcousticProfileSpec:
    name: str
    rt60_s: float
    predelay_ms: float
    damping_hz: float
    early_reflections_ms: tuple[float, ...]
    stereo_width: float = 0.85


ACOUSTIC_PROFILES: dict[str, AcousticProfileSpec] = {
    "tight_booth": AcousticProfileSpec(
        name="tight_booth",
        rt60_s=0.18,
        predelay_ms=4.0,
        damping_hz=5500.0,
        early_reflections_ms=(6.0, 11.0, 18.0),
        stereo_width=0.45,
    ),
    "office": AcousticProfileSpec(
        name="office",
        rt60_s=0.42,
        predelay_ms=9.0,
        damping_hz=4400.0,
        early_reflections_ms=(11.0, 19.0, 29.0, 41.0),
        stereo_width=0.68,
    ),
    "concrete_hall": AcousticProfileSpec(
        name="concrete_hall",
        rt60_s=1.45,
        predelay_ms=22.0,
        damping_hz=3800.0,
        early_reflections_ms=(18.0, 33.0, 52.0, 79.0, 112.0),
        stereo_width=0.95,
    ),
    "metallic_tunnel": AcousticProfileSpec(
        name="metallic_tunnel",
        rt60_s=1.90,
        predelay_ms=16.0,
        damping_hz=6400.0,
        early_reflections_ms=(14.0, 28.0, 42.0, 61.0, 89.0, 134.0),
        stereo_width=1.0,
    ),
    "outdoor_open": AcousticProfileSpec(
        name="outdoor_open",
        rt60_s=0.28,
        predelay_ms=34.0,
        damping_hz=3200.0,
        early_reflections_ms=(38.0, 76.0),
        stereo_width=0.80,
    ),
}

DISTANCE_REVERB_SEND_DB: dict[Distance, float] = {
    "near": -20.0,
    "mid": -12.0,
    "far": -5.5,
}


def generate_impulse_response(
    profile_name: str, sr: int, seed: int = 1337
) -> np.ndarray:
    """Synthesize a clean, decorrelated stereo room impulse response."""
    spec = ACOUSTIC_PROFILES.get(profile_name.lower(), ACOUSTIC_PROFILES["tight_booth"])
    rng = np.random.default_rng(seed)
    n = max(256, int(round(sr * (spec.rt60_s + spec.predelay_ms / 1000.0))))
    t = np.arange(n, dtype=np.float64) / sr

    ir_l = np.zeros(n, dtype=np.float64)
    ir_r = np.zeros(n, dtype=np.float64)

    # Discrete early reflections with alternating stereo polarity
    for idx, er_ms in enumerate(spec.early_reflections_ms):
        pos = int(round(sr * er_ms / 1000.0))
        if 0 <= pos < n:
            amp = 0.55 * (0.72 ** idx)
            if idx % 2 == 0:
                ir_l[pos] += amp
                ir_r[pos] += amp * (1.0 - 0.5 * spec.stereo_width)
            else:
                ir_l[pos] += amp * (1.0 - 0.5 * spec.stereo_width)
                ir_r[pos] += amp

    # Late diffuse exponentially decaying tail (RT60 => -60 dB at rt60_s)
    predelay_n = int(round(sr * spec.predelay_ms / 1000.0))
    tail_len = max(1, n - predelay_n)
    t_tail = np.arange(tail_len, dtype=np.float64) / sr
    decay = np.exp(-6.907755 * t_tail / max(0.05, spec.rt60_s))  # ln(1000) ~= 6.908
    fade_in = np.clip(t_tail / 0.012, 0.0, 1.0)
    noise_l = rng.standard_normal(tail_len)
    noise_r = rng.standard_normal(tail_len)
    # Cross-mix slightly according to stereo_width
    mid_n = 0.5 * (noise_l + noise_r)
    side_l = noise_l - mid_n
    side_r = noise_r - mid_n
    tail_l = (mid_n + side_l * spec.stereo_width) * decay * fade_in * 0.22
    tail_r = (mid_n + side_r * spec.stereo_width) * decay * fade_in * 0.22

    ir_l[predelay_n:] += tail_l
    ir_r[predelay_n:] += tail_r

    # Damping low-pass (simulates wall absorption & air)
    sos_lp = signal.butter(2, min(spec.damping_hz, sr * 0.42), btype="low", fs=sr, output="sos")
    sos_hp = signal.butter(1, 140.0, btype="high", fs=sr, output="sos")
    ir_l = signal.sosfilt(sos_hp, signal.sosfilt(sos_lp, ir_l))
    ir_r = signal.sosfilt(sos_hp, signal.sosfilt(sos_lp, ir_r))

    ir = np.column_stack([ir_l, ir_r]).astype(np.float32)
    # RMS energy normalize so switching rooms doesn't swing loudness wildly
    energy = float(np.sqrt(np.sum(ir * ir) * 0.5 + 1e-12))
    if energy > 1e-9:
        ir /= energy
    return ir


class ReverbEngine:
    """Caches custom or procedural IRs and applies shared per-scene convolution reverb."""

    def __init__(self, sr: int, ir_dir: str | Path | None = None) -> None:
        self.sr = sr
        self.ir_dir = Path(ir_dir) if ir_dir else None
        self._cache: dict[str, np.ndarray] = {}

    def get_ir(self, profile_name: str) -> np.ndarray:
        key = profile_name.lower().strip()
        if key in self._cache:
            return self._cache[key]
        if self.ir_dir is not None:
            candidate = self.ir_dir / f"{key}.wav"
            if candidate.exists():
                ir = ensure_stereo(read_wav_float32(candidate, self.sr))
                energy = float(np.sqrt(np.sum(ir * ir) * 0.5 + 1e-12))
                if energy > 1e-9:
                    ir /= energy
                self._cache[key] = ir
                return ir
        ir = generate_impulse_response(key, self.sr)
        self._cache[key] = ir
        return ir

    def convolve_send(
        self, audio: np.ndarray, profile_name: str, send_db: float
    ) -> np.ndarray:
        """Return stereo wet reverb return buffer (may extend past dry clip length)."""
        audio = ensure_stereo(audio)
        if len(audio) == 0:
            return audio
        ir = self.get_ir(profile_name)
        gain = db_to_linear(send_db)
        wet_l = signal.fftconvolve(audio[:, 0], ir[:, 0], mode="full") * gain
        wet_r = signal.fftconvolve(audio[:, 1], ir[:, 1], mode="full") * gain
        return np.column_stack([wet_l, wet_r]).astype(np.float32)
