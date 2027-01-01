"""Module 7: Physical 2.5D Integration — Light Wrap, Rim Light & Contact Shadows.

All optical blending runs in linear light with premultiplied RGBA passes ready
for hybrid-render-orchestrator z-layering (z=25 contact shadow, z=35 rim/wrap).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from compositing_engine.color_math import premultiply, screen, to_linear
from compositing_engine.depth_engine import depth_to_normals


def apply_light_wrap(
    fg_linear: np.ndarray,
    fg_alpha: np.ndarray,
    bg_linear: np.ndarray,
    *,
    wrap_px: int = 8,
    strength: float = 0.35,
    proxy_scale: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear-light multi-radius background wrap optically screened inward on foreground edge.

    Args:
        fg_linear: Straight linear float32 foreground RGB (H, W, 3).
        fg_alpha: Foreground alpha matte float32 (H, W) in [0, 1].
        bg_linear: Straight linear float32 behind-subject layer RGB (H, W, 3).
        wrap_px: Wrap reach inward from silhouette edge (typical 4..16).
        strength: Wrap intensity multiplier [0..1].
        proxy_scale: Compute wide Gaussian blurs at reduced resolution when < 1.0.

    Returns:
        (wrapped_fg_linear_rgb, wrap_pass_premult_rgba)
    """
    fg = np.asarray(fg_linear, dtype=np.float32)
    bg = np.asarray(bg_linear, dtype=np.float32)
    a = np.clip(np.asarray(fg_alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]

    h, w = a.shape
    if bg.shape[:2] != (h, w):
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)

    radius = max(1.0, float(wrap_px))
    ps = float(np.clip(proxy_scale, 0.25, 1.0))
    if ps < 0.999 and min(h, w) >= 64:
        ph, pw = max(16, int(round(h * ps))), max(16, int(round(w * ps)))
        bg_s = cv2.resize(bg, (pw, ph), interpolation=cv2.INTER_AREA)
        a_s = cv2.resize(a, (pw, ph), interpolation=cv2.INTER_AREA)
        r_s = max(0.5, radius * ps)
        bg_b1 = cv2.GaussianBlur(bg_s, (0, 0), sigmaX=max(0.5, r_s * 0.5), borderType=cv2.BORDER_REFLECT)
        bg_b2 = cv2.GaussianBlur(bg_s, (0, 0), sigmaX=r_s, borderType=cv2.BORDER_REFLECT)
        bg_b3 = cv2.GaussianBlur(bg_s, (0, 0), sigmaX=r_s * 2.0, borderType=cv2.BORDER_REFLECT)
        bg_glow = cv2.resize(0.50 * bg_b1 + 0.35 * bg_b2 + 0.15 * bg_b3, (w, h), interpolation=cv2.INTER_LINEAR)
        blurred_a = cv2.resize(cv2.GaussianBlur(a_s, (0, 0), sigmaX=r_s, borderType=cv2.BORDER_CONSTANT), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg_b1 = cv2.GaussianBlur(bg, (0, 0), sigmaX=max(0.5, radius * 0.5), borderType=cv2.BORDER_REFLECT)
        bg_b2 = cv2.GaussianBlur(bg, (0, 0), sigmaX=radius, borderType=cv2.BORDER_REFLECT)
        bg_b3 = cv2.GaussianBlur(bg, (0, 0), sigmaX=radius * 2.0, borderType=cv2.BORDER_REFLECT)
        bg_glow = 0.50 * bg_b1 + 0.35 * bg_b2 + 0.15 * bg_b3
        blurred_a = cv2.GaussianBlur(a, (0, 0), sigmaX=radius, borderType=cv2.BORDER_CONSTANT)

    inner_edge = np.clip(a * (1.0 - blurred_a) * 2.0, 0.0, 1.0)

    wrap_alpha = np.clip(inner_edge * float(np.clip(strength, 0.0, 1.0)), 0.0, 1.0)
    wrap_premult = premultiply(bg_glow, wrap_alpha)

    fg_premult = premultiply(fg, a)
    screened = screen(wrap_premult, fg_premult)
    # Recover straight RGB on foreground pixels
    safe_a = np.where(a[..., None] > 1e-5, a[..., None], 1.0)
    wrapped_straight = np.where(a[..., None] > 1e-5, screened[..., :3] / safe_a, fg)
    return wrapped_straight.astype(np.float32, copy=False), wrap_premult.astype(np.float32, copy=False)


def generate_rim_light(
    fg_alpha: np.ndarray,
    *,
    depth: np.ndarray | None = None,
    light_angle_deg: float = 45.0,
    elevation_deg: float = 25.0,
    rim_color_rgb: tuple[int, int, int] = (245, 197, 66),
    rim_strength: float = 0.85,
    rim_width_px: int = 6,
) -> np.ndarray:
    """Render a feathered, normal-aware 2.5D directional rim-light pass.

    Combines alpha silhouette gradient normals with optional depth-map surface
    normals, dotted against the directional light vector.

    Returns:
        Premultiplied linear float32 RGBA (H, W, 4) ready for z=35 screen pass.
    """
    a = np.clip(np.asarray(fg_alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]

    width = max(1.0, float(rim_width_px))
    # Smooth alpha slightly to obtain clean silhouette outward normals
    a_smooth = cv2.GaussianBlur(a, (0, 0), sigmaX=max(1.0, width * 0.6), borderType=cv2.BORDER_CONSTANT)
    # Gradient of alpha points inward; negate to point outward from silhouette
    gx = -cv2.Scharr(a_smooth, cv2.CV_32F, 1, 0, scale=1.0 / 32.0)
    gy = -cv2.Scharr(a_smooth, cv2.CV_32F, 0, 1, scale=1.0 / 32.0)
    g_norm = np.hypot(gx, gy) + 1e-6
    sx = gx / g_norm
    sy = gy / g_norm
    sz = np.full_like(a, 0.35, dtype=np.float32)

    if depth is not None:
        d_normals = depth_to_normals(depth, strength=4.0, smooth_sigma=1.5)
        nx = 0.65 * sx + 0.35 * d_normals[..., 0]
        ny = 0.65 * sy + 0.35 * d_normals[..., 1]
        nz = 0.45 * sz + 0.55 * d_normals[..., 2]
    else:
        nx, ny, nz = sx, sy, sz

    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

    # Directional light vector (0 deg = +X right, 90 deg = -Y top in image coords)
    az = math.radians(float(light_angle_deg))
    el = math.radians(float(elevation_deg))
    lx = math.cos(el) * math.cos(az)
    ly = -math.cos(el) * math.sin(az)
    lz = math.sin(el)

    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    # Crisp directional highlight falloff
    dir_mask = np.power(ndotl, 1.4)

    # Inner silhouette band of width rim_width_px
    eroded_a = cv2.GaussianBlur(a, (0, 0), sigmaX=width, borderType=cv2.BORDER_CONSTANT)
    inner_band = np.clip(a * (1.0 - eroded_a) * 2.5, 0.0, 1.0)

    rim_alpha = np.clip(inner_band * dir_mask * float(np.clip(rim_strength, 0.0, 2.0)), 0.0, 1.0)

    # Convert rim color to linear light
    col_u8 = np.array([[rim_color_rgb]], dtype=np.uint8)
    col_lin = to_linear(col_u8)[0, 0]
    rim_rgb = np.broadcast_to(col_lin, (*a.shape, 3)).astype(np.float32)
    return premultiply(rim_rgb, rim_alpha)


def generate_contact_shadow(
    fg_alpha: np.ndarray,
    *,
    light_angle_deg: float = 45.0,
    shadow_length_px: int = 24,
    shadow_opacity: float = 0.65,
    softness_px: int = 12,
    vertical_squash: float = 0.25,
) -> np.ndarray:
    """Project a perspective ground contact shadow + ambient occlusion beneath the subject.

    Returns:
        Premultiplied linear float32 RGBA (H, W, 4) (black RGB, shadow alpha) for z=25.
    """
    a = np.clip(np.asarray(fg_alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]
    h, w = a.shape

    fg_bin = a >= 0.5
    if not np.any(fg_bin):
        return np.zeros((h, w, 4), dtype=np.float32)

    # Find lowest foreground contact line per column
    ys, xs = np.where(fg_bin)
    y_max = int(ys.max())
    y_min = int(ys.min())
    subj_h = max(1, y_max - y_min)

    # Build tight ambient occlusion strip along bottom 8% of subject silhouette
    bottom_band_y = max(y_min, y_max - max(2, int(round(0.08 * subj_h))))
    contact_seed = np.zeros((h, w), dtype=np.float32)
    contact_seed[bottom_band_y : y_max + 1, :] = a[bottom_band_y : y_max + 1, :]

    # Ambient occlusion core centered along and immediately beneath the ground contact line
    ao_shift = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, max(2.0, float(softness_px) * 0.35)]], dtype=np.float32)
    ao_seed = cv2.warpAffine(contact_seed, ao_shift, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ao_sigma_x = max(2.0, float(softness_px) * 0.75)
    ao_sigma_y = max(1.5, float(softness_px) * 0.35)
    ao_mask = cv2.GaussianBlur(
        ao_seed, (0, 0), sigmaX=ao_sigma_x, sigmaY=ao_sigma_y, borderType=cv2.BORDER_CONSTANT
    )
    if ao_mask.max() > 1e-6:
        ao_mask = ao_mask / float(ao_mask.max())

    # Directional squashed cast shadow shifted opposite the light azimuth
    az = math.radians(float(light_angle_deg))
    dx = -math.cos(az) * float(shadow_length_px)
    dy = max(2.0, abs(math.sin(az)) * float(shadow_length_px) * float(vertical_squash))

    # Squash the foreground silhouette vertically around the ground plane y_max
    squash = float(np.clip(vertical_squash, 0.08, 0.6))
    M = np.array(
        [
            [1.0, 0.0, dx],
            [0.0, squash, (1.0 - squash) * float(y_max) + dy],
        ],
        dtype=np.float32,
    )
    cast = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # Distance-attenuate cast shadow farther from contact line
    y_grid = np.arange(h, dtype=np.float32)[:, None]
    dist_from_ground = np.abs(y_grid - float(y_max))
    atten = np.exp(-dist_from_ground / max(4.0, float(shadow_length_px) * 1.25))
    cast = cast * atten
    cast = cv2.GaussianBlur(
        cast,
        (0, 0),
        sigmaX=max(2.0, float(softness_px)),
        sigmaY=max(1.5, float(softness_px) * 0.5),
        borderType=cv2.BORDER_CONSTANT,
    )

    combined = np.clip(0.70 * ao_mask + 0.55 * cast, 0.0, 1.0)
    # Keep shadow beneath/outside the opaque foreground cutout
    shadow_alpha = np.clip(combined * (1.0 - a * 0.85) * float(np.clip(shadow_opacity, 0.0, 1.0)), 0.0, 1.0)

    black_rgb = np.zeros((h, w, 3), dtype=np.float32)
    return premultiply(black_rgb, shadow_alpha)
