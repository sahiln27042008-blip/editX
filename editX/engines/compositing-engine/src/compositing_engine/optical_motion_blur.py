"""Gap 6: Vector-Separated Scatter/Gather Cinema Motion Blur & Calibrated Optical Flare.

- vector_motion_blur_separated(): Separates foreground and background velocity
  fields (using alpha + depth order) and runs tile-max scatter/gather directional
  blur (McGuire et al. cinema motion-blur model) so fast-moving foreground limbs
  blur cleanly over a static background without background color bleeding into
  the foreground silhouette.
- apply_calibrated_lens_flare(): Synthesizes physically modeled optical ghosts
  (symmetric inverted lens reflections across the optical axis) + anamorphic
  streak halation + optional focus-breathing FOV scale.
"""

from __future__ import annotations

import cv2
import numpy as np

from compositing_engine.color_math import over, premultiply


def _tile_dilate_velocity(flow_uv: np.ndarray, tile_px: int) -> np.ndarray:
    """Compute local max-magnitude velocity neighborhood (McGuire NeighborMax)."""
    k = max(3, int(tile_px) | 1)
    mag = np.hypot(flow_uv[..., 0], flow_uv[..., 1])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # Dilate velocity components weighted by local max speed so fast edges scatter outward
    max_mag = cv2.dilate(mag, kernel)
    is_dom = (mag >= max_mag * 0.85) & (mag > 1e-4)
    # Propagate dominant vectors into neighborhood via normalized box filter
    w = is_dom.astype(np.float32)
    w_blur = cv2.GaussianBlur(w, (k, k), sigmaX=k * 0.35, borderType=cv2.BORDER_REPLICATE)
    vx = cv2.GaussianBlur(flow_uv[..., 0] * w, (k, k), sigmaX=k * 0.35, borderType=cv2.BORDER_REPLICATE)
    vy = cv2.GaussianBlur(flow_uv[..., 1] * w, (k, k), sigmaX=k * 0.35, borderType=cv2.BORDER_REPLICATE)
    safe_w = np.maximum(w_blur, 1e-5)
    out_x = np.where(w_blur > 1e-4, vx / safe_w, flow_uv[..., 0])
    out_y = np.where(w_blur > 1e-4, vy / safe_w, flow_uv[..., 1])
    return np.stack([out_x, out_y], axis=-1).astype(np.float32, copy=False)


def _gather_blur_layer(
    rgba_premult: np.ndarray,
    velocity_uv: np.ndarray,
    *,
    shutter_angle_deg: float = 180.0,
    samples: int = 9,
    max_px: float = 32.0,
) -> np.ndarray:
    """Gather directional motion-blur samples along a layer's isolated velocity field."""
    h, w = rgba_premult.shape[:2]
    shutter = float(np.clip(shutter_angle_deg, 0.0, 360.0)) / 360.0
    if shutter <= 1e-4:
        return rgba_premult.copy()

    mag = np.hypot(velocity_uv[..., 0], velocity_uv[..., 1])
    scale = np.where(mag > max_px, max_px / np.maximum(mag, 1e-6), 1.0)
    vx = velocity_uv[..., 0] * scale * shutter
    vy = velocity_uv[..., 1] * scale * shutter

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    n = max(3, int(samples) | 1)
    offsets = np.linspace(-0.5, 0.5, n, dtype=np.float32)

    accum = np.zeros_like(rgba_premult, dtype=np.float32)
    for t in offsets:
        mx = grid_x + vx * float(t)
        my = grid_y + vy * float(t)
        accum += cv2.remap(
            rgba_premult, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    out = accum / float(n)
    out[..., 3] = np.clip(out[..., 3], 0.0, 1.0)
    return out.astype(np.float32, copy=False)


def vector_motion_blur_separated(
    fg_linear_rgb: np.ndarray,
    fg_alpha: np.ndarray,
    bg_linear_rgb: np.ndarray,
    flow_fg_uv: np.ndarray,
    flow_bg_uv: np.ndarray,
    *,
    shutter_angle_deg: float = 180.0,
    samples: int = 9,
    scatter_tile_px: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite foreground over background with strictly separated FG/BG vector motion blur.

    Prevents background pixels from smearing into the moving foreground cutout
    and prevents foreground velocity from dragging static background pixels.

    Returns:
        (composited_linear_rgb, blurred_fg_premult_rgba)
    """
    fg_a = np.clip(np.asarray(fg_alpha, dtype=np.float32), 0.0, 1.0)
    if fg_a.ndim == 3:
        fg_a = fg_a[..., 0]

    # 1. Dilate foreground velocity outward so moving silhouette edges scatter cleanly
    fg_vel_scattered = _tile_dilate_velocity(
        np.asarray(flow_fg_uv, dtype=np.float32) * (fg_a > 0.1)[..., None].astype(np.float32),
        tile_px=scatter_tile_px,
    )
    fg_pm = premultiply(np.asarray(fg_linear_rgb, dtype=np.float32), fg_a)
    fg_blurred = _gather_blur_layer(
        fg_pm, fg_vel_scattered, shutter_angle_deg=shutter_angle_deg, samples=samples
    )

    # 2. Blur background strictly with its own isolated background velocity field
    h, w = fg_a.shape
    bg_pm = premultiply(np.asarray(bg_linear_rgb, dtype=np.float32), np.ones((h, w), dtype=np.float32))
    bg_blurred = _gather_blur_layer(
        bg_pm, np.asarray(flow_bg_uv, dtype=np.float32), shutter_angle_deg=shutter_angle_deg, samples=samples
    )

    # 3. Linear premultiplied OVER so blurred semi-transparent FG edges integrate cleanly over BG
    comp = over(fg_blurred, bg_blurred)
    return comp[..., :3].astype(np.float32, copy=False), fg_blurred


def apply_calibrated_lens_flare(
    hdr_linear: np.ndarray,
    *,
    threshold: float = 0.90,
    anamorphic_strength: float = 0.35,
    ghost_strength: float = 0.18,
    focus_breathing_scale: float = 1.0,
) -> np.ndarray:
    """Apply optical lens ghosts (axis-inverted reflections), anamorphic streaks & breathing."""
    img = np.maximum(np.asarray(hdr_linear, dtype=np.float32), 0.0)
    h, w = img.shape[:2]

    # Optional cinema focus breathing (subtle FoV scale shift during rack focus)
    if abs(focus_breathing_scale - 1.0) > 1e-4:
        s = float(np.clip(focus_breathing_scale, 0.92, 1.08))
        M = np.array(
            [[s, 0.0, (1.0 - s) * w * 0.5], [0.0, s, (1.0 - s) * h * 0.5]],
            dtype=np.float32,
        )
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    hi = np.maximum(img - float(threshold), 0.0)
    if float(hi.max()) <= 1e-5:
        return img.copy()

    # 1. Anamorphic horizontal streak halation (subtle warm-amber / cyan-blue optical coating)
    streak = cv2.GaussianBlur(hi, (0, 0), sigmaX=max(12.0, w * 0.045), sigmaY=2.5, borderType=cv2.BORDER_CONSTANT)

    # 2. Optical lens ghosts: point-reflected across optical center at 2 conjugate scales
    flipped = cv2.flip(hi, -1)
    ghost1 = cv2.GaussianBlur(flipped, (0, 0), sigmaX=max(6.0, w * 0.02), borderType=cv2.BORDER_CONSTANT)
    # Second smaller ghost at 0.5x scale around center with slight cool optical coating tint
    M_g2 = np.array([[0.55, 0.0, 0.225 * w], [0.0, 0.55, 0.225 * h]], dtype=np.float32)
    ghost2 = cv2.warpAffine(ghost1, M_g2, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ghost_tint = np.array([0.65, 0.85, 1.25], dtype=np.float32)

    flare = (
        streak * float(anamorphic_strength)
        + (ghost1 * 0.55 + ghost2 * 0.45 * ghost_tint[None, None, :]) * float(ghost_strength)
    )
    return np.maximum(img + flare, 0.0).astype(np.float32, copy=False)
