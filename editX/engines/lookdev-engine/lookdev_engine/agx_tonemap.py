"""AgX-Inspired Wide-Gamut Inset/Outset Tone Mapping (`agx_tonemap.py`).

Prevents extreme digital primaries (neon signs, LEDs, bright sky/window whites)
from clipping into harsh yellow/cyan hue skews before the creative film LUT runs:
  1. AgX Inset matrix (Rec.709 linear -> slightly rotated/compressed gamut)
  2. Log2 encoding over a generous EV dynamic range (-12.47393 .. +4.026069 EV)
  3. Smooth filmic sigmoid contrast
  4. AgX Outset matrix back to Rec.709 display space with punchy look preservation
"""

from __future__ import annotations

import numpy as np

# Standard Troy Sobotka AgX Rec.709 Inset & Outset matrices (row-major)
_AGX_INSET = np.array(
    [
        [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
        [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
        [0.0423756549057051, 0.0784336, 0.879142973793104],
    ],
    dtype=np.float32,
)

_AGX_OUTSET = np.linalg.inv(_AGX_INSET).astype(np.float32)

_MIN_EV = -12.47393
_MAX_EV = 4.026069


def _agx_default_contrast_approx(x: np.ndarray) -> np.ndarray:
    """Troy Sobotka's 6th-order polynomial AgX base sigmoid curve."""
    x = np.clip(x, 0.0, 1.0)
    x2 = x * x
    x4 = x2 * x2
    return (
        +15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232
    ).astype(np.float32)


def agx_log_encode(linear_rgb: np.ndarray) -> np.ndarray:
    """Map linear Rec.709 RGB into AgX log2 [0, 1] working space."""
    x = np.maximum(linear_rgb.astype(np.float32), 0.0)
    x = np.matmul(x, _AGX_INSET.T)
    x = np.clip(x, 1e-10, None)
    log_x = (np.log2(x) - _MIN_EV) / (_MAX_EV - _MIN_EV)
    return np.clip(log_x, 0.0, 1.0).astype(np.float32)


def agx_tonemap(
    linear_rgb: np.ndarray,
    *,
    exposure_ev: float = 0.0,
    look_power: float = 1.05,
    saturation: float = 1.08,
    strength: float = 0.55,
) -> np.ndarray:
    """Apply AgX-inspired inset -> log2 -> sigmoid -> outset tone mapping.

    Args:
        linear_rgb: Float32 linear RGB in [0, +inf) (values > 1.0 roll off cleanly).
        exposure_ev: Pre-tonemap exposure shift in stops.
        look_power: Subtle AgX Punch power contrast (>1.0 adds crisp filmic depth).
        saturation: Post-sigmoid chroma recovery before outset.
        strength: Blend between direct Rec.709 display encode (0.0) and full AgX (1.0).
    """
    s = float(np.clip(strength, 0.0, 1.0))
    lin = np.maximum(linear_rgb.astype(np.float32), 0.0)
    if exposure_ev != 0.0:
        lin = lin * (2.0 ** float(exposure_ev))

    # Reference linear->sRGB clip path for blending
    base = np.where(
        lin <= 0.0031308,
        lin * 12.92,
        1.055 * np.power(np.maximum(lin, 0.0), 1.0 / 2.4) - 0.055,
    )
    base = np.clip(base, 0.0, 1.0).astype(np.float32)
    if s <= 0.0:
        return base

    # AgX inset -> log2 -> sigmoid -> power/sat look -> outset
    log_x = agx_log_encode(lin)
    val = _agx_default_contrast_approx(log_x)
    val = np.clip(val, 0.0, 1.0)

    # Apply subtle punchy filmic look in log-sigmoid space
    luma_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    val = np.power(np.maximum(val, 0.0), float(look_power))
    luma = np.sum(val * luma_w, axis=-1, keepdims=True)
    val = np.clip(luma + (val - luma) * float(saturation), 0.0, 1.0)

    # Outset back to linear-ish display, then clamp cleanly
    out_agx = np.matmul(val, _AGX_OUTSET.T)
    out_agx = np.clip(out_agx, 0.0, 1.0).astype(np.float32)

    return np.clip(base * (1.0 - s) + out_agx * s, 0.0, 1.0).astype(np.float32)


def apply_agx_tonemap(
    linear_rgb: np.ndarray,
    *,
    exposure_ev: float = 0.0,
    look_power: float = 1.05,
    saturation: float = 1.08,
    strength: float = 0.55,
) -> np.ndarray:
    """Public wrapper around ``agx_tonemap`` matching documented contract."""
    return agx_tonemap(
        linear_rgb,
        exposure_ev=exposure_ev,
        look_power=look_power,
        saturation=saturation,
        strength=strength,
    )
