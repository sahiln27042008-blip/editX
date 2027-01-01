"""Tier 3 Optical Plate-Matching & Scene Lighting Estimation.

Bridges the gap between clean cutouts and documentary/cinema realism:
- Automatic scene key-light estimation (direction, elevation, color) from the plate
- Depth-driven edge defocus / circle-of-confusion matching
- Directional 180-degree shutter optical-flow motion blur matching
- Plate-matched high-frequency film/sensor grain matching on composite boundaries
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from compositing_engine.color_math import linear_to_uint8


@dataclass(frozen=True)
class SceneLightEstimate:
    """Automatically estimated dominant directional light from a background plate."""

    azimuth_deg: float
    elevation_deg: float
    color_rgb: tuple[int, int, int]
    key_strength: float


def estimate_scene_lighting(bg_linear: np.ndarray) -> SceneLightEstimate:
    """Estimate dominant key-light direction and color from plate highlights.

    Finds the top 5% brightest linear luminance regions in the upper 75% of the
    plate, computes their intensity-weighted centroid relative to frame center,
    and derives azimuth, elevation, and chromaticity for automatic 2.5D rim light.
    """
    bg = np.asarray(bg_linear, dtype=np.float32)
    h, w = bg.shape[:2]
    luma = 0.2126 * bg[..., 0] + 0.7152 * bg[..., 1] + 0.0722 * bg[..., 2]

    # Focus on upper 75% of frame (sky, practicals, windows, key lights)
    upper_h = max(1, int(round(h * 0.75)))
    luma_upper = luma[:upper_h, :]
    thresh = float(np.percentile(luma_upper, 95))
    mask = luma_upper >= max(thresh, 1e-4)

    if not np.any(mask):
        return SceneLightEstimate(
            azimuth_deg=45.0,
            elevation_deg=25.0,
            color_rgb=(255, 240, 220),
            key_strength=0.6,
        )

    weights = luma_upper[mask]
    yy, xx = np.where(mask)
    w_sum = float(weights.sum()) + 1e-8
    cx = float((xx * weights).sum() / w_sum)
    cy = float((yy * weights).sum() / w_sum)

    # Vector from frame center to highlight centroid (+X right, -Y up)
    dx = (cx - w * 0.5) / max(1.0, w * 0.5)
    dy = (h * 0.5 - cy) / max(1.0, h * 0.5)
    azimuth_deg = math.degrees(math.atan2(dy, dx)) % 360.0
    elevation_deg = float(np.clip(15.0 + max(0.0, dy) * 35.0, 10.0, 60.0))

    # Dominant highlight color normalized to peak 1.0 in linear, then encoded to sRGB uint8
    hi_rgb = (bg[:upper_h, :][mask] * weights[:, None]).sum(axis=0) / w_sum
    peak = float(max(hi_rgb.max(), 1e-5))
    norm_col = np.clip(hi_rgb / peak, 0.0, 1.0).reshape(1, 1, 3)
    col_u8 = linear_to_uint8(norm_col)[0, 0]

    contrast_ratio = float(np.clip((thresh / (float(np.median(luma)) + 1e-4) - 1.0) / 4.0, 0.35, 1.0))
    return SceneLightEstimate(
        azimuth_deg=round(azimuth_deg, 2),
        elevation_deg=round(elevation_deg, 2),
        color_rgb=(int(col_u8[0]), int(col_u8[1]), int(col_u8[2])),
        key_strength=round(contrast_ratio, 3),
    )


def match_edge_defocus(
    fg_rgba_linear: np.ndarray,
    depth: np.ndarray,
    *,
    focus_z: float = 0.75,
    max_blur_px: float = 6.0,
    dof_zone: float = 0.12,
) -> np.ndarray:
    """Apply depth-driven circle-of-confusion defocus to premultiplied linear RGBA.

    Uses a 4-band depth-layered Gaussian pyramid so out-of-focus foregrounds and
    soft edges match camera lens bokeh instead of looking razor-sharp.
    """
    rgba = np.asarray(fg_rgba_linear, dtype=np.float32)
    d = np.clip(np.asarray(depth, dtype=np.float32), 0.0, 1.0)
    h, w = rgba.shape[:2]
    if d.shape[:2] != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    # Normalized circle of confusion [0..1]
    coc = np.clip((np.abs(d - float(focus_z)) - float(dof_zone)) / max(1e-4, 1.0 - float(dof_zone)), 0.0, 1.0)
    if float(coc.max()) < 1e-3 or max_blur_px <= 0.1:
        return rgba.copy()

    sigmas = [0.0, max_blur_px * 0.33, max_blur_px * 0.66, max_blur_px]
    levels = [rgba]
    for s in sigmas[1:]:
        levels.append(cv2.GaussianBlur(rgba, (0, 0), sigmaX=float(s), borderType=cv2.BORDER_REPLICATE))

    # Piecewise-linear interpolation across the 4 CoC blur bands
    scaled = coc * (len(levels) - 1)
    idx0 = np.floor(scaled).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, len(levels) - 1)
    frac = (scaled - idx0)[..., None]

    stacked = np.stack(levels, axis=0)  # (4, H, W, 4)
    yy, xx = np.indices((h, w))
    out = (1.0 - frac) * stacked[idx0, yy, xx] + frac * stacked[idx1, yy, xx]
    out[..., 3] = np.clip(out[..., 3], 0.0, 1.0)
    return out.astype(np.float32, copy=False)


def match_motion_blur(
    fg_rgba_linear: np.ndarray,
    flow_uv: np.ndarray,
    *,
    shutter_angle_deg: float = 180.0,
    samples: int = 7,
    max_vector_px: float = 24.0,
) -> np.ndarray:
    """Apply directional optical-flow motion blur (180-deg cinema shutter) to premultiplied RGBA.

    Blurs both premultiplied RGB and alpha along the local motion vector so fast-moving
    subjects integrate seamlessly into 24fps documentary plates.
    """
    rgba = np.asarray(fg_rgba_linear, dtype=np.float32)
    flow = np.asarray(flow_uv, dtype=np.float32)
    h, w = rgba.shape[:2]
    n = max(3, int(samples) | 1)  # odd number of symmetric shutter taps
    shutter_scale = float(np.clip(shutter_angle_deg, 0.0, 360.0)) / 360.0

    if shutter_scale <= 1e-4:
        return rgba.copy()

    # Clamp extreme outlier flow vectors
    mag = np.hypot(flow[..., 0], flow[..., 1])
    clamp_scale = np.where(mag > max_vector_px, max_vector_px / np.maximum(mag, 1e-6), 1.0)
    vx = flow[..., 0] * clamp_scale * shutter_scale
    vy = flow[..., 1] * clamp_scale * shutter_scale

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    offsets = np.linspace(-0.5, 0.5, n, dtype=np.float32)

    accum = np.zeros_like(rgba, dtype=np.float32)
    for t in offsets:
        mx = grid_x + vx * float(t)
        my = grid_y + vy * float(t)
        sampled = cv2.remap(
            rgba, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        accum += sampled

    out = accum / float(n)
    out[..., 3] = np.clip(out[..., 3], 0.0, 1.0)
    return out.astype(np.float32, copy=False)


def match_plate_grain(
    fg_linear: np.ndarray,
    fg_alpha: np.ndarray,
    plate_linear: np.ndarray,
    *,
    strength: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Measure high-frequency sensor/film grain on the plate and match it on composite edges.

    Prevents decontaminated or relit foreground edges from looking overly smooth/digital
    against organic 24fps documentary footage.
    """
    fg = np.asarray(fg_linear, dtype=np.float32)
    plate = np.asarray(plate_linear, dtype=np.float32)
    a = np.clip(np.asarray(fg_alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]

    # High-pass filter on plate to isolate fine sensor/film grain std per channel
    plate_smooth = cv2.GaussianBlur(plate, (5, 5), sigmaX=1.0, borderType=cv2.BORDER_REFLECT)
    high_freq = plate - plate_smooth
    grain_std = np.std(high_freq, axis=(0, 1)).astype(np.float32)
    grain_std = np.clip(grain_std, 0.0, 0.03)

    # Apply subtle matched grain primarily along the semi-transparent/decontaminated edge band
    edge_band = np.clip(4.0 * a * (1.0 - a), 0.0, 1.0)[..., None]
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, 1.0, size=fg.shape).astype(np.float32)
    matched_noise = noise * grain_std[None, None, :] * float(np.clip(strength, 0.0, 2.0))

    return np.maximum(fg + matched_noise * edge_band, 0.0).astype(np.float32, copy=False)
