"""Physical FFT / Lens PSF Optics (`lens_psf.py`).

Replaces basic 2D Gaussian blur approximations with physically grounded optics:
  1. **Anti-halation backing PSF (FFT convolution):** sharp inner red-orange
     scatter core + faint wide secondary reflection bounce.
  2. **Directional anamorphic flare/streak:** horizontal blue-cyan / warm
     optical streak kernel triggered only by intense practical highlights.
  3. **Spatial Lens MTF corner roll-off:** sharp center, subtly softer edges.
  4. **Subtle radial lens distortion:** authentic optical barrel character.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.signal import fftconvolve


def _to_f32(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def build_halation_psf(size: int = 33, r_core: float = 2.6, r_veil: float = 11.0) -> np.ndarray:
    """Build normalized 2D radial anti-halation backing Point Spread Function."""
    half = size // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    r = np.sqrt(xx * xx + yy * yy)
    # Sharp exponential inner scatter + faint wider film-base reflection ring
    core = np.exp(-r / max(r_core, 0.5))
    veil = 0.28 * np.exp(-((r - r_veil * 0.45) ** 2) / (2.0 * (r_veil * 0.55) ** 2))
    psf = core + veil
    psf /= float(np.sum(psf)) + 1e-8
    return psf.astype(np.float32)


def apply_fft_halation(
    rgb_frame: np.ndarray,
    *,
    strength: float = 0.24,
    threshold: float = 0.62,
    psf_size: int = 33,
    channel_weights: tuple[float, float, float] = (1.0, 0.21, 0.045),
) -> np.ndarray:
    """True 2D FFT convolution halation with red-orange anti-halation scatter."""
    x = _to_f32(rgb_frame)
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return x

    luma = _luma(x)
    mask = np.clip((luma - threshold) / max(1.0 - threshold, 1e-4), 0.0, 1.0)
    src = (luma * mask).astype(np.float32)
    if float(np.max(src)) <= 1e-5:
        return x

    psf = build_halation_psf(size=psf_size)
    scatter = np.clip(fftconvolve(src, psf, mode="same"), 0.0, 1.0).astype(np.float32)
    weights = np.asarray(channel_weights, dtype=np.float32).reshape(1, 1, 3)
    halo = np.clip(scatter[..., None] * weights * (s * 1.45), 0.0, 1.0)
    return np.clip(1.0 - (1.0 - x) * (1.0 - halo), 0.0, 1.0).astype(np.float32)


def apply_anamorphic_streak(
    rgb_frame: np.ndarray,
    *,
    strength: float = 0.16,
    threshold: float = 0.80,
    streak_width_px: int = 65,
    tint: tuple[float, float, float] = (0.45, 0.78, 1.0),
) -> np.ndarray:
    """Subtle horizontal anamorphic optical streak on intense practical lights."""
    x = _to_f32(rgb_frame)
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return x

    luma = _luma(x)
    src = np.clip((luma - threshold) / max(1.0 - threshold, 1e-4), 0.0, 1.0) ** 1.6
    if float(np.max(src)) <= 1e-5:
        return x

    k = max(5, int(streak_width_px) | 1)
    half = k // 2
    xx = np.arange(-half, half + 1, dtype=np.float32)
    kernel_1d = np.exp(-np.abs(xx) / max(half * 0.38, 1.0))
    kernel_1d /= float(np.sum(kernel_1d)) + 1e-8

    streak = cv2.sepFilter2D(src, -1, kernel_1d, np.array([1.0], dtype=np.float32))
    streak = cv2.GaussianBlur(streak, (1, 5), sigmaX=0.1, sigmaY=1.2)
    tint_arr = np.asarray(tint, dtype=np.float32).reshape(1, 1, 3)
    flare = np.clip(streak[..., None] * tint_arr * (s * 1.8), 0.0, 1.0)
    return np.clip(1.0 - (1.0 - x) * (1.0 - flare), 0.0, 1.0).astype(np.float32)


def apply_lens_mtf_rolloff(
    rgb_frame: np.ndarray,
    *,
    edge_softness: float = 0.28,
    blur_sigma: float = 1.15,
) -> np.ndarray:
    """Spatial lens MTF roll-off: preserves crisp center, subtly softens corners."""
    x = _to_f32(rgb_frame)
    s = float(np.clip(edge_softness, 0.0, 1.0))
    if s <= 0.0:
        return x

    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - (w - 1) * 0.5) / max(w * 0.5, 1.0)
    ny = (yy - (h - 1) * 0.5) / max(h * 0.5, 1.0)
    r = np.sqrt(nx * nx + ny * ny)
    weight = np.clip((r - 0.35) / 0.95, 0.0, 1.0) ** 1.7 * s

    soft = cv2.GaussianBlur(x, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return np.clip(x * (1.0 - weight[..., None]) + soft * weight[..., None], 0.0, 1.0).astype(np.float32)


def apply_lens_distortion(
    rgb_frame: np.ndarray,
    *,
    k1: float = -0.018,
) -> np.ndarray:
    """Subtle optical barrel (k1 < 0) or pincushion (k1 > 0) lens distortion."""
    x = _to_f32(rgb_frame)
    k = float(np.clip(k1, -0.15, 0.15))
    if abs(k) <= 1e-5:
        return x

    h, w = x.shape[:2]
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - cx) / max(cx, 1.0)
    ny = (yy - cy) / max(cy, 1.0)
    r2 = nx * nx + ny * ny
    scale = 1.0 + k * r2

    map_x = (cx + (nx * scale) * cx).astype(np.float32)
    map_y = (cy + (ny * scale) * cy).astype(np.float32)
    return cv2.remap(x, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
