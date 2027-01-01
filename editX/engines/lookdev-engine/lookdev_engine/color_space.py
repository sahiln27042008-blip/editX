"""Tier 4 Scene-Referred Wide-Gamut Color Management (`color_space.py`).

Implements:
  - Camera Log Input Device Transforms (IDTs) to scene-linear:
      * ``rec709`` / ``srgb``
      * ``slog3`` (Sony S-Log3)
      * ``clog`` (Canon Log)
      * ``logc3`` (ARRI LogC3 EI800)
      * ``vlog`` (Panasonic V-Log)
  - Wide-gamut working space transforms: Rec.709 <-> DaVinci Wide Gamut (DWG)
    and Rec.709 <-> ACEScg (AP1).
  - ACES 1.3-style Reference Gamut Compression (RGC) to tame extreme neon LEDs
    and out-of-gamut primaries cleanly before film emulsion / tone mapping.
"""

from __future__ import annotations

import numpy as np

# Rec.709 linear -> DaVinci Wide Gamut (DWG) linear (approximate standard D65 matrix)
_REC709_TO_DWG = np.array(
    [
        [0.493280, 0.256460, 0.250260],
        [0.068180, 0.858890, 0.072930],
        [0.017630, 0.089760, 0.892610],
    ],
    dtype=np.float32,
)
_DWG_TO_REC709 = np.linalg.inv(_REC709_TO_DWG).astype(np.float32)

# Rec.709 linear -> ACEScg (AP1) linear (D65->D60 adapted standard matrix)
_REC709_TO_ACESCG = np.array(
    [
        [0.613097, 0.339523, 0.047379],
        [0.070194, 0.916354, 0.013452],
        [0.020616, 0.109570, 0.869815],
    ],
    dtype=np.float32,
)
_ACESCG_TO_REC709 = np.linalg.inv(_REC709_TO_ACESCG).astype(np.float32)

SUPPORTED_IDTS = ("rec709", "srgb", "slog3", "clog", "logc3", "vlog")


def _to_f32(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535.0
    return a.astype(np.float32)


def decode_idt_to_linear(frame_rgb: np.ndarray, idt: str = "rec709") -> np.ndarray:
    """Decode camera log / display encoding into scene-linear float32."""
    x = np.clip(_to_f32(frame_rgb), 0.0, 1.0)
    key = idt.strip().lower()

    if key in ("rec709", "srgb"):
        return np.where(
            x <= 0.04045,
            x / 12.92,
            np.power(np.maximum((x + 0.055) / 1.055, 0.0), 2.4),
        ).astype(np.float32)

    if key == "slog3":
        # Sony S-Log3 official transfer function
        cut = 171.2102946929 / 1023.0
        lin_low = (x * 1023.0 - 95.0) * 0.01125000 / (171.2102946929 - 95.0)
        lin_high = np.power(10.0, (x * 1023.0 - 420.0) / 261.5) * (0.18 + 0.01) - 0.01
        return np.maximum(np.where(x < cut, lin_low, lin_high), 0.0).astype(np.float32)

    if key == "clog":
        # Canon Log official decode
        cut = 0.12512219
        lin_low = (0.12512219 - x) / 1.9754798 * -1.0
        lin_high = (np.power(10.0, (x - 0.0730597) / 0.529136) - 1.0) / 10.1596
        return np.maximum(np.where(x < cut, lin_low, lin_high), 0.0).astype(np.float32)

    if key == "logc3":
        # ARRI LogC3 EI 800
        cut = 0.1496582
        lin_low = (x - 0.092809) / 5.367655
        lin_high = (np.power(10.0, (x - 0.385537) / 0.247190) - 0.052272) / 5.555556
        return np.maximum(np.where(x < cut, lin_low, lin_high), 0.0).astype(np.float32)

    if key == "vlog":
        # Panasonic V-Log
        cut = 0.181
        lin_low = (x - 0.125) / 5.6
        lin_high = np.power(10.0, (x - 0.598206) / 0.241514) - 0.00873
        return np.maximum(np.where(x < cut, lin_low, lin_high), 0.0).astype(np.float32)

    raise ValueError(f"Unsupported IDT '{idt}'. Choose from: {', '.join(SUPPORTED_IDTS)}")


def rec709_to_dwg(linear_rgb: np.ndarray) -> np.ndarray:
    """Transform Rec.709 linear RGB into DaVinci Wide Gamut linear."""
    return np.matmul(linear_rgb.astype(np.float32), _REC709_TO_DWG.T).astype(np.float32)


def dwg_to_rec709(dwg_rgb: np.ndarray) -> np.ndarray:
    """Transform DaVinci Wide Gamut linear back to Rec.709 linear."""
    return np.matmul(dwg_rgb.astype(np.float32), _DWG_TO_REC709.T).astype(np.float32)


def rec709_to_acescg(linear_rgb: np.ndarray) -> np.ndarray:
    """Transform Rec.709 linear RGB into ACEScg (AP1) linear."""
    return np.matmul(linear_rgb.astype(np.float32), _REC709_TO_ACESCG.T).astype(np.float32)


def acescg_to_rec709(aces_rgb: np.ndarray) -> np.ndarray:
    """Transform ACEScg (AP1) linear back to Rec.709 linear."""
    return np.matmul(aces_rgb.astype(np.float32), _ACESCG_TO_REC709.T).astype(np.float32)


def aces_gamut_compress(
    linear_rgb: np.ndarray,
    *,
    threshold: tuple[float, float, float] = (0.815, 0.803, 0.880),
    limit: tuple[float, float, float] = (1.147, 1.264, 1.312),
    power: float = 1.2,
) -> np.ndarray:
    """ACES 1.3 Reference Gamut Compression (RGC).

    Smoothly pulls negative or extreme-chroma wide-gamut values back inside the
    target gamut boundary without hue bending or neon clipping.
    """
    x = linear_rgb.astype(np.float32)
    achromatic = np.maximum(np.max(x, axis=-1, keepdims=True), 1e-6)
    dist = (achromatic - x) / achromatic

    thr = np.asarray(threshold, dtype=np.float32).reshape(1, 1, 3)
    lim = np.asarray(limit, dtype=np.float32).reshape(1, 1, 3)

    # Smooth hyperbolic roll-off beyond threshold
    s = (lim - thr) / np.power(np.maximum(np.power(1.0 / np.maximum(1.0 - thr, 1e-4), power) - 1.0, 1e-6), 1.0 / power)
    over = np.maximum(dist - thr, 0.0)
    nd = thr + over / np.power(1.0 + np.power(over / np.maximum(s, 1e-4), power), 1.0 / power)
    compressed_dist = np.where(dist > thr, nd, dist)

    out = achromatic - compressed_dist * achromatic
    return np.maximum(out, 0.0).astype(np.float32)
