"""Module 1: Input Normalization & Highlight Roll-Off.

Converts incoming Rec.709/sRGB 8-bit or float frames into a float32 linear
working space (0..1), applies balanced auto-exposure and Shades-of-Gray white
balance correction, and compresses harsh digital highlights using a smooth
soft-shoulder curve above ``knee`` (default 0.85 luma).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

# Rec.709 luminance weights (R, G, B order)
REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _ensure_float01_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert uint8/uint16/float RGB image to float32 in [0, 1]."""
    arr = np.asarray(frame)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def linearize_rec709(frame_rgb: np.ndarray) -> np.ndarray:
    """Linearize a Rec.709/sRGB-encoded RGB frame to float32 linear [0, 1]."""
    x = _ensure_float01_rgb(frame_rgb)
    low = x / 12.92
    high = np.power(np.maximum((x + 0.055) / 1.055, 0.0), 2.4)
    return np.where(x <= 0.04045, low, high).astype(np.float32)


def encode_rec709(linear_rgb: np.ndarray) -> np.ndarray:
    """Encode float32 linear [0, 1] RGB back to display-referred Rec.709/sRGB [0, 1]."""
    x = np.clip(linear_rgb.astype(np.float32), 0.0, 1.0)
    low = x * 12.92
    high = 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055
    return np.clip(np.where(x <= 0.0031308, low, high), 0.0, 1.0).astype(np.float32)


def compute_luma(rgb: np.ndarray) -> np.ndarray:
    """Compute Rec.709 luminance channel (H, W) from RGB image."""
    return (
        rgb[..., 0] * REC709_LUMA[0]
        + rgb[..., 1] * REC709_LUMA[1]
        + rgb[..., 2] * REC709_LUMA[2]
    ).astype(np.float32)


def auto_exposure(
    linear_rgb: np.ndarray,
    target_mid_gray: float = 0.18,
    max_gain: float = 2.4,
    min_gain: float = 0.45,
    highlight_ceiling: float = 0.98,
    strength: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Scale linear exposure toward ``target_mid_gray`` without blowing highlights.

    Returns:
        Tuple of (exposed_linear_rgb, applied_gain).
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return linear_rgb.astype(np.float32), 1.0

    luma = compute_luma(linear_rgb)
    # Exclude near-zero blacks and specular highlights for stable midtone estimation
    valid = (luma > 0.01) & (luma < 0.92)
    sample = luma[valid] if np.any(valid) else luma.ravel()

    current_mid = float(np.median(sample)) if sample.size > 0 else target_mid_gray
    current_mid = max(current_mid, 1e-4)
    raw_gain = float(np.clip(target_mid_gray / current_mid, min_gain, max_gain))

    # Guard against blowing highlights (p99.5 cap)
    p995 = float(np.percentile(luma, 99.5))
    if p995 > 1e-4:
        safe_gain = highlight_ceiling / p995
        raw_gain = min(raw_gain, max(safe_gain, 1.0) if raw_gain > 1.0 else raw_gain)

    gain = 1.0 + (raw_gain - 1.0) * strength
    out = np.clip(linear_rgb * gain, 0.0, 1.0).astype(np.float32)
    return out, float(gain)


def shades_of_gray_wb(
    linear_rgb: np.ndarray,
    p: float = 6.0,
    max_correction: float = 0.35,
    strength: float = 1.0,
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Shades-of-Gray Minkowski-norm white balance correction in linear space.

    Uses ``p=6`` by default (balanced between Gray-World p=1 and White-Patch p=inf).
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return linear_rgb.astype(np.float32), (1.0, 1.0, 1.0)

    eps = 1e-6
    x = np.maximum(linear_rgb.astype(np.float32), eps)
    # Exclude severely clipped or dead-black pixels from illuminant estimation
    luma = compute_luma(x)
    mask = (luma > 0.02) & (luma < 0.95)
    pixels = x[mask] if np.count_nonzero(mask) > 64 else x.reshape(-1, 3)

    # Minkowski norm per channel
    illum = np.power(np.mean(np.power(pixels, p), axis=0), 1.0 / p)
    illum_mean = float(np.mean(illum))
    gains = illum_mean / np.maximum(illum, eps)

    # Clamp extreme illuminant shifts so intentional mood lighting isn't destroyed
    gains = np.clip(gains, 1.0 - max_correction, 1.0 + max_correction)
    # Re-normalize luminance neutrality of WB gains
    gains /= float(np.dot(gains, REC709_LUMA))
    # Blend by strength
    gains = 1.0 + (gains - 1.0) * strength

    out = np.clip(linear_rgb * gains.reshape(1, 1, 3), 0.0, 1.0).astype(np.float32)
    return out, (float(gains[0]), float(gains[1]), float(gains[2]))


def soft_shoulder_rolloff(
    frame_rgb: np.ndarray,
    knee: float = 0.85,
    strength: float = 0.75,
) -> np.ndarray:
    """Smooth filmic soft-shoulder highlight compression above ``knee``.

    Values <= ``knee`` are untouched. Values above ``knee`` asymptotically
    approach ``1.0`` via a C1-continuous hyperbolic shoulder while preserving
    hue ratios across RGB channels.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    knee = float(np.clip(knee, 0.50, 0.96))
    if strength <= 0.0:
        return np.clip(frame_rgb, 0.0, 1.0).astype(np.float32)

    x = np.maximum(frame_rgb.astype(np.float32), 0.0)
    luma = compute_luma(x)
    headroom = max(1.0 - knee, 1e-4)

    over = np.maximum(luma - knee, 0.0)
    # Hyperbolic soft compression: maps [knee, inf) -> [knee, 1.0)
    compressed_over = headroom * (over / (over + headroom))
    target_luma = np.where(luma > knee, knee + compressed_over, luma)
    blended_luma = luma + (target_luma - luma) * strength

    scale = np.where(luma > 1e-5, blended_luma / np.maximum(luma, 1e-5), 1.0)
    out = x * scale[..., np.newaxis]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def normalize_frame(
    frame_rgb: np.ndarray,
    *,
    auto_exp: bool = True,
    target_mid_gray: float = 0.18,
    exposure_strength: float = 0.70,
    white_balance: bool = True,
    wb_strength: float = 0.65,
    highlight_knee: float = 0.85,
    rolloff_strength: float = 0.75,
    return_linear: bool = False,
) -> np.ndarray:
    """Full Module 1 pipeline: linearize -> AE -> Shades-of-Gray WB -> highlight roll-off.

    Args:
        frame_rgb: RGB uint8 or float32 [0, 1] image.
        return_linear: If True, returns float32 linear [0, 1]. Otherwise returns
            display-referred float32 Rec.709/sRGB [0, 1].
    """
    lin = linearize_rec709(frame_rgb)
    if auto_exp:
        lin, _ = auto_exposure(
            lin,
            target_mid_gray=target_mid_gray,
            strength=exposure_strength,
        )
    if white_balance:
        lin, _ = shades_of_gray_wb(lin, strength=wb_strength)

    # Apply soft-shoulder highlight roll-off in display-referred domain so knee=0.85
    # matches perceptual Rec.709 white levels.
    if return_linear:
        encoded = encode_rec709(lin)
        rolled = soft_shoulder_rolloff(encoded, knee=highlight_knee, strength=rolloff_strength)
        return linearize_rec709(rolled)

    encoded = encode_rec709(lin)
    return soft_shoulder_rolloff(encoded, knee=highlight_knee, strength=rolloff_strength)
