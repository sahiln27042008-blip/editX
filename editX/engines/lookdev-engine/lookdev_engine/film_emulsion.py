"""Tier 4/5 Spectral Film Emulsion & Lens Optics (`film_emulsion.py`).

Models:
  1. **Tabulated 16-stop Kodak Vision3 5219 -> 2383 H&D Densitometry Curves**
     (independent R/G/B negative-to-print lookup curves with DIR coupler
     inter-image edge inhibition and shadow dye crosstalk).
  2. **Gate-to-gate subtle organic exposure/density breathing** (micro +/-0.3%
     real projector/camera shutter variance).
  3. **Subtle Lens Lateral Chromatic Aberration (CA).**
"""

from __future__ import annotations

import cv2
import numpy as np

# 16-stop log-exposure knots (log10(E / 0.18)) from -3.5 to +2.0 EV equivalent
_LOG_E_KNOTS = np.array(
    [-3.5, -2.8, -2.2, -1.7, -1.2, -0.8, -0.4, -0.1, 0.15, 0.45, 0.8, 1.15, 1.55, 2.0],
    dtype=np.float32,
)

# Characteristic print transmission curves modeled after Kodak Vision3 5219 -> 2383
_KODAK_2383_R = np.array([0.018, 0.024, 0.042, 0.088, 0.178, 0.295, 0.448, 0.568, 0.662, 0.775, 0.868, 0.928, 0.966, 0.985], dtype=np.float32)
_KODAK_2383_G = np.array([0.020, 0.026, 0.046, 0.092, 0.180, 0.290, 0.435, 0.550, 0.645, 0.758, 0.855, 0.918, 0.958, 0.980], dtype=np.float32)
_KODAK_2383_B = np.array([0.024, 0.033, 0.058, 0.112, 0.205, 0.308, 0.440, 0.542, 0.625, 0.730, 0.822, 0.890, 0.938, 0.968], dtype=np.float32)

_KODAK_2383_DYE_MATRIX = np.array(
    [
        [1.072, -0.046, -0.026],
        [-0.020, 1.036, -0.016],
        [-0.028, -0.038, 1.066],
    ],
    dtype=np.float32,
)

_FORENSIC_DYE_MATRIX = np.array(
    [
        [0.982, 0.018, 0.000],
        [0.010, 1.006, -0.016],
        [-0.022, 0.024, 0.998],
    ],
    dtype=np.float32,
)


def _eval_hd_table(exposure_rgb: np.ndarray, table: np.ndarray, mid_pivot: float = 0.18) -> np.ndarray:
    x = np.maximum(exposure_rgb.astype(np.float32), 1e-6)
    log_e = np.log10(x / max(mid_pivot, 1e-4))
    return np.interp(log_e, _LOG_E_KNOTS, table).astype(np.float32)


def _apply_dir_coupler_inhibition(rgb: np.ndarray, strength: float = 0.16) -> np.ndarray:
    """Development Inhibitor Releasing (DIR) coupler micro-edge acutance."""
    if strength <= 0.0 or rgb.ndim != 3:
        return rgb
    blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.3, sigmaY=1.3)
    # Subtle chemical edge acutance without harsh digital USM halos
    detail = rgb - blur
    return np.clip(rgb + detail * float(strength), 0.0, 1.0).astype(np.float32)


def apply_film_emulsion_2383(
    linear_rgb: np.ndarray,
    *,
    profile: str = "kodak_2383",
    strength: float = 0.55,
    exposure_bias: float = 1.0,
    dir_acutance: float = 0.14,
    frame_idx: int = 0,
    gate_breathing: float = 0.003,
) -> np.ndarray:
    """Apply tabulated Kodak 5219 -> 2383 densitometry + dye crosstalk + DIR acutance."""
    s = float(np.clip(strength, 0.0, 1.0))
    breath = 1.0 + float(gate_breathing) * float(np.sin(frame_idx * 0.41) * 0.6 + np.sin(frame_idx * 1.13) * 0.4)
    lin = np.maximum(linear_rgb.astype(np.float32) * float(exposure_bias) * breath, 0.0)

    ref = np.where(
        lin <= 0.0031308,
        lin * 12.92,
        1.055 * np.power(np.maximum(lin, 0.0), 1.0 / 2.4) - 0.055,
    )
    ref = np.clip(ref, 0.0, 1.0).astype(np.float32)
    if s <= 0.0:
        return ref

    if profile.lower() in ("forensic", "forensic_cold"):
        mat = _FORENSIC_DYE_MATRIX
        printed = np.stack(
            [
                _eval_hd_table(lin[..., 0], _KODAK_2383_B),  # cooler red response
                _eval_hd_table(lin[..., 1], _KODAK_2383_G),
                _eval_hd_table(lin[..., 2], _KODAK_2383_R),  # stronger blue retention
            ],
            axis=-1,
        )
    else:
        mat = _KODAK_2383_DYE_MATRIX
        printed = np.stack(
            [
                _eval_hd_table(lin[..., 0], _KODAK_2383_R),
                _eval_hd_table(lin[..., 1], _KODAK_2383_G),
                _eval_hd_table(lin[..., 2], _KODAK_2383_B),
            ],
            axis=-1,
        )

    coupled = np.clip(np.matmul(printed, mat.T), 0.0, 1.0).astype(np.float32)
    if dir_acutance > 0.0:
        coupled = _apply_dir_coupler_inhibition(coupled, strength=dir_acutance)
    return np.clip(ref * (1.0 - s) + coupled * s, 0.0, 1.0).astype(np.float32)


def apply_lateral_chromatic_aberration(
    rgb_frame: np.ndarray,
    *,
    strength: float = 0.0018,
) -> np.ndarray:
    """Subtle optical radial lateral chromatic aberration (R expands, B contracts)."""
    s = float(np.clip(strength, 0.0, 0.01))
    arr = np.asarray(rgb_frame)
    f32 = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    if s <= 1e-6:
        return f32

    h, w = f32.shape[:2]
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    r2 = (dx / max(cx, 1.0)) ** 2 + (dy / max(cy, 1.0)) ** 2

    map_rx = (cx + dx * (1.0 + s * r2)).astype(np.float32)
    map_ry = (cy + dy * (1.0 + s * r2)).astype(np.float32)
    map_bx = (cx + dx * (1.0 - s * r2)).astype(np.float32)
    map_by = (cy + dy * (1.0 - s * r2)).astype(np.float32)

    r_ch = cv2.remap(f32[..., 0], map_rx, map_ry, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    g_ch = f32[..., 1]
    b_ch = cv2.remap(f32[..., 2], map_bx, map_by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(np.stack([r_ch, g_ch, b_ch], axis=-1), 0.0, 1.0).astype(np.float32)
