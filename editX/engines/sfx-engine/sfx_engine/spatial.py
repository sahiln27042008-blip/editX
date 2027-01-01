"""Tier 4 3D Spatializer: (azimuth, elevation, distance) trajectories, Doppler pitch, binaural ITD/ILD, and 5.1 export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
from scipy import signal

from .dsp import ensure_stereo
from .schema import Direction, Distance

SPEED_OF_SOUND_MS = 343.0


@dataclass(frozen=True)
class SpatialPose:
    azimuth_deg: float = 0.0    # -180 (rear-L) .. 0 (front) .. +180 (rear-R)
    elevation_deg: float = 0.0  # -30 (below) .. 0 (ear level) .. +60 (above)
    distance_m: float = 3.0     # meters from listener


@dataclass(frozen=True)
class SpatialTrajectory:
    start: SpatialPose
    end: SpatialPose
    doppler_enabled: bool = True

    def to_keyframes(self, start_ms: float, end_ms: float) -> list[dict[str, Any]]:
        return [
            {"time_ms": round(start_ms, 2), **asdict(self.start)},
            {"time_ms": round(end_ms, 2), **asdict(self.end)},
        ]


def trajectory_from_direction(
    direction: Direction,
    distance: Distance,
    explicit_start: dict[str, float] | None = None,
    explicit_end: dict[str, float] | None = None,
) -> SpatialTrajectory:
    """Build a 3D SpatialTrajectory from explicit coordinates or legacy 2D direction/distance."""
    dist_map = {"near": 1.2, "mid": 3.5, "far": 9.0}
    d_m = dist_map.get(distance, 3.5)

    if explicit_start is not None:
        s_pose = SpatialPose(
            azimuth_deg=float(explicit_start.get("azimuth_deg", 0.0)),
            elevation_deg=float(explicit_start.get("elevation_deg", 0.0)),
            distance_m=max(0.3, float(explicit_start.get("distance_m", d_m))),
        )
        e_raw = explicit_end or explicit_start
        e_pose = SpatialPose(
            azimuth_deg=float(e_raw.get("azimuth_deg", s_pose.azimuth_deg)),
            elevation_deg=float(e_raw.get("elevation_deg", s_pose.elevation_deg)),
            distance_m=max(0.3, float(e_raw.get("distance_m", s_pose.distance_m))),
        )
        return SpatialTrajectory(start=s_pose, end=e_pose, doppler_enabled=True)

    if direction == "left_to_right":
        return SpatialTrajectory(SpatialPose(-65.0, 0.0, d_m), SpatialPose(65.0, 0.0, d_m), doppler_enabled=True)
    if direction == "right_to_left":
        return SpatialTrajectory(SpatialPose(65.0, 0.0, d_m), SpatialPose(-65.0, 0.0, d_m), doppler_enabled=True)
    if direction == "left":
        return SpatialTrajectory(SpatialPose(-55.0, 0.0, d_m), SpatialPose(-55.0, 0.0, d_m), doppler_enabled=False)
    if direction == "right":
        return SpatialTrajectory(SpatialPose(55.0, 0.0, d_m), SpatialPose(55.0, 0.0, d_m), doppler_enabled=False)
    return SpatialTrajectory(SpatialPose(0.0, 0.0, d_m), SpatialPose(0.0, 0.0, d_m), doppler_enabled=False)


def apply_doppler_shift(
    audio: np.ndarray,
    sr: int,
    traj: SpatialTrajectory,
    max_shift_ratio: float = 0.08,
) -> tuple[np.ndarray, float]:
    """Apply subtle physical Doppler pitch bend based on radial velocity along trajectory.

    Returns (processed_audio, mean_doppler_ratio).
    """
    audio = ensure_stereo(audio)
    n = len(audio)
    if not traj.doppler_enabled or n < 32:
        return audio, 1.0

    # Check if azimuth or distance actually moves
    az_delta = traj.end.azimuth_deg - traj.start.azimuth_deg
    dist_delta = traj.end.distance_m - traj.start.distance_m
    if abs(az_delta) < 15.0 and abs(dist_delta) < 0.5:
        return audio, 1.0

    dur_s = max(0.05, n / sr)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Approximate source Cartesian position (x=right, y=front)
    az = np.radians(traj.start.azimuth_deg + t * az_delta)
    dist = np.maximum(0.4, traj.start.distance_m + t * dist_delta)
    x = dist * np.sin(az)
    y = dist * np.cos(az)
    r = np.sqrt(x * x + y * y)
    # Radial velocity dr/dt (negative approaching = pitch up, positive receding = pitch down)
    v_r = np.gradient(r, dur_s / n)
    # Scale moderately so passing whips sound cinematic rather than cartoonish
    ratio = np.clip(SPEED_OF_SOUND_MS / np.maximum(SPEED_OF_SOUND_MS * 0.5, SPEED_OF_SOUND_MS + v_r * 0.35), 1.0 - max_shift_ratio, 1.0 + max_shift_ratio)

    # Time-warp via cumulative instantaneous playback rate
    phase = np.cumsum(ratio)
    phase = (phase - phase[0]) / max(1e-9, phase[-1] - phase[0]) * (n - 1)
    idx_orig = np.arange(n, dtype=np.float64)
    out_l = np.interp(phase, idx_orig, audio[:, 0])
    out_r = np.interp(phase, idx_orig, audio[:, 1])
    return np.column_stack([out_l, out_r]).astype(np.float32), float(np.mean(ratio))


def _fractional_delay(x: np.ndarray, delay_samples: np.ndarray) -> np.ndarray:
    n = len(x)
    idx = np.arange(n, dtype=np.float64) - delay_samples
    idx = np.clip(idx, 0.0, n - 1.0)
    return np.interp(idx, np.arange(n, dtype=np.float64), x).astype(np.float32)


def render_binaural_3d(
    audio: np.ndarray,
    sr: int,
    traj: SpatialTrajectory,
) -> np.ndarray:
    """Render stereo headphone binaural cues: ITD (0..0.65ms), head-shadow ILD, and elevation shelf."""
    audio = ensure_stereo(audio)
    n = len(audio)
    if n < 16:
        return audio

    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    az_deg = traj.start.azimuth_deg + t * (traj.end.azimuth_deg - traj.start.azimuth_deg)
    el_deg = float(0.5 * (traj.start.elevation_deg + traj.end.elevation_deg))
    az_rad = np.radians(az_deg)

    # Equal-power pan component
    pan = np.sin(az_rad)
    angle = (pan + 1.0) * (math.pi / 4.0)
    g_l = (np.cos(angle) * math.sqrt(2.0)).astype(np.float32)
    g_r = (np.sin(angle) * math.sqrt(2.0)).astype(np.float32)

    # Subtle ITD up to 0.62 ms for realistic headphone localization
    max_itd_s = 0.00062
    itd_samples = pan * max_itd_s * sr
    delay_l = np.maximum(0.0, itd_samples)
    delay_r = np.maximum(0.0, -itd_samples)

    out_l = _fractional_delay(mono, delay_l) * g_l
    out_r = _fractional_delay(mono, delay_r) * g_r
    out = np.column_stack([out_l, out_r]).astype(np.float32)

    # Subtle pinna elevation cue around 7.5 kHz
    if abs(el_deg) >= 8.0:
        fc = min(7500.0, sr * 0.40)
        sos = signal.butter(1, fc, btype="high", fs=sr, output="sos")
        hi = signal.sosfilt(sos, out, axis=0).astype(np.float32)
        el_gain = float(np.clip(el_deg / 60.0, -0.35, 0.45))
        out = (out + hi * el_gain).astype(np.float32)

    return out


def render_surround_5_1_from_stereo(
    stereo_bus: np.ndarray,
    sr: int,
    lfe_cutoff_hz: float = 90.0,
) -> np.ndarray:
    """Emit a phase-safe 6-channel 5.1 bed [L, R, C, LFE, Ls, Rs] from the rendered stereo SFX bus."""
    stereo_bus = ensure_stereo(stereo_bus)
    n = len(stereo_bus)
    if n == 0:
        return np.zeros((0, 6), dtype=np.float32)

    # Zero-phase crossover splitting < 90 Hz to LFE
    sos_lp = signal.butter(4, lfe_cutoff_hz, btype="low", fs=sr, output="sos")
    sos_hp = signal.butter(4, lfe_cutoff_hz, btype="high", fs=sr, output="sos")

    mono_low = signal.sosfiltfilt(sos_lp, 0.5 * (stereo_bus[:, 0] + stereo_bus[:, 1])).astype(np.float32)
    hi_l = signal.sosfiltfilt(sos_hp, stereo_bus[:, 0]).astype(np.float32)
    hi_r = signal.sosfiltfilt(sos_hp, stereo_bus[:, 1]).astype(np.float32)

    # Center anchor (subtle phantom-center extraction, side stays wide in L/R + surrounds)
    mid = 0.5 * (hi_l + hi_r)
    side_l = hi_l - mid
    side_r = hi_r - mid

    out = np.zeros((n, 6), dtype=np.float32)
    out[:, 0] = mid * 0.55 + side_l * 0.85   # L
    out[:, 1] = mid * 0.55 + side_r * 0.85   # R
    out[:, 2] = mid * 0.45                    # C
    out[:, 3] = mono_low * 0.90               # LFE (< 90 Hz, strictly mono)
    out[:, 4] = side_l * 0.48                 # Ls
    out[:, 5] = side_r * 0.48                 # Rs
    return np.clip(out, -1.0, 1.0).astype(np.float32)
