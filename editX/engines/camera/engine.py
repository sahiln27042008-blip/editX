"""Programmatic Fern-style Documentary Camera Engine (2D, 2.5D, 3D Plane).

Supports both still images (numpy/BGR) and video frame sequences.
All transforms use floating-point sub-pixel coordinates with automatic
edge-overshoot scale clamping so black borders are never exposed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Easing Curves
# ---------------------------------------------------------------------------

def clamp01(t: float) -> float:
    return max(0.0, min(1.0, float(t)))


def ease_linear(t: float) -> float:
    return clamp01(t)


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_expo(t: float) -> float:
    t = clamp01(t)
    return 1.0 if t == 1.0 else 1.0 - (2.0 ** (-10.0 * t))


def ease_in_expo(t: float) -> float:
    t = clamp01(t)
    return 0.0 if t == 0.0 else 2.0 ** (10.0 * t - 10.0)


def ease_silence_lock(t: float, hold_start: float = 0.35, hold_end: float = 0.68) -> float:
    """Creep forward, nearly freeze during silence/dropout, then resume smoothly."""
    t = clamp01(t)
    if t < hold_start:
        u = t / max(hold_start, 1e-6)
        return 0.42 * ease_in_out_cubic(u)
    if t <= hold_end:
        u = (t - hold_start) / max(hold_end - hold_start, 1e-6)
        return 0.42 + 0.03 * u
    u = (t - hold_end) / max(1.0 - hold_end, 1e-6)
    return 0.45 + 0.55 * ease_in_out_cubic(u)


def damped_impulse(t: float, freq_hz: float = 14.0, decay: float = 8.5) -> float:
    """Exponentially decaying recoil impulse for sub-hits / stamps."""
    t = clamp01(t)
    return math.exp(-decay * t) * math.sin(2.0 * math.pi * freq_hz * t)


def organic_noise(t: float, seed_phase: float = 0.0) -> float:
    """Smooth deterministic multi-octave pseudo-Perlin breathing wave in [-1, 1]."""
    return (
        0.55 * math.sin(t * 1.7 + seed_phase)
        + 0.30 * math.sin(t * 3.1 + seed_phase * 1.7 + 1.1)
        + 0.15 * math.sin(t * 5.9 + seed_phase * 2.3 + 2.4)
    )


# ---------------------------------------------------------------------------
# Transform Helpers & Edge-Overshoot Clamping
# ---------------------------------------------------------------------------

def min_safe_scale_for_rotation(w: int, h: int, angle_deg: float) -> float:
    """Minimum uniform scale required to hide black corners after Z-rotation."""
    rad = abs(math.radians(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    return max((w * c + h * s) / max(w, 1), (h * c + w * s) / max(h, 1))


def apply_2d_camera(
    img: np.ndarray,
    out_w: int,
    out_h: int,
    scale: float = 1.0,
    tx_frac: float = 0.0,
    ty_frac: float = 0.0,
    angle_deg: float = 0.0,
    anchor_frac: Tuple[float, float] = (0.5, 0.5),
    edge_clamp: bool = True,
) -> np.ndarray:
    """Apply float sub-pixel 2D affine camera transform with automatic edge clamping."""
    src_h, src_w = img.shape[:2]
    base_scale = max(out_w / src_w, out_h / src_h)

    if edge_clamp:
        rot_safe = min_safe_scale_for_rotation(out_w, out_h, angle_deg)
        tx_safe = 1.0 + 2.0 * abs(tx_frac)
        ty_safe = 1.0 + 2.0 * abs(ty_frac)
        min_scale = max(rot_safe, tx_safe, ty_safe) * 1.01
        effective_scale = max(scale, min_scale)
    else:
        effective_scale = scale

    s = base_scale * effective_scale
    cx = src_w * anchor_frac[0]
    cy = src_h * anchor_frac[1]
    ocx = out_w * anchor_frac[0] + tx_frac * out_w
    ocy = out_h * anchor_frac[1] + ty_frac * out_h

    rad = math.radians(angle_deg)
    alpha = s * math.cos(rad)
    beta = s * math.sin(rad)

    M = np.array([
        [alpha, beta, ocx - (alpha * cx + beta * cy)],
        [-beta, alpha, ocy - (-beta * cx + alpha * cy)],
    ], dtype=np.float32)

    return cv2.warpAffine(
        img,
        M,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def apply_motion_blur_linear(img: np.ndarray, ksize: int, angle_deg: float = 0.0) -> np.ndarray:
    """Directional motion blur kernel for whip pans."""
    k = max(1, int(ksize) | 1)
    if k <= 1:
        return img
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    s = float(np.sum(kernel))
    if s > 1e-6:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def apply_zoom_blur(img: np.ndarray, strength: float = 0.0, samples: int = 5) -> np.ndarray:
    """Subtle radial zoom blur for snap zooms and Z-axis dive-throughs."""
    if strength <= 0.002:
        return img
    h, w = img.shape[:2]
    acc = np.zeros_like(img, dtype=np.float32)
    for i in range(samples):
        f = 1.0 + strength * (i / max(samples - 1, 1))
        scaled = apply_2d_camera(img, w, h, scale=f, edge_clamp=False)
        acc += scaled.astype(np.float32)
    return np.clip(acc / samples, 0, 255).astype(np.uint8)


def make_synthetic_depth_map(w: int, h: int) -> np.ndarray:
    """Clean fallback depth map (foreground bottom/center = 1.0, sky/far = 0.0)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / max(h - 1, 1)
    xn = (xx / max(w - 1, 1)) - 0.5
    # Center subject bump + lower-ground proximity
    radial = np.exp(-((xn / 0.34) ** 2 + ((yn - 0.58) / 0.32) ** 2))
    ground = np.clip((yn - 0.15) / 0.85, 0.0, 1.0) ** 1.35
    depth = np.clip(0.55 * ground + 0.55 * radial, 0.0, 1.0)
    return cv2.GaussianBlur(depth, (0, 0), sigmaX=max(w, h) * 0.03)


def apply_depth_parallax(
    img: np.ndarray,
    depth: np.ndarray,
    shift_x_px: float = 0.0,
    shift_y_px: float = 0.0,
    zoom_fg: float = 0.0,
) -> np.ndarray:
    """2.5D depth-map displacement remap (foreground moves faster than background)."""
    h, w = img.shape[:2]
    d = depth if depth.shape[:2] == (h, w) else cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    # Center depth around 0.5 so midplane stays anchored
    disp = d - 0.5
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cx, cy = w * 0.5, h * 0.5
    scale_factor = 1.0 + zoom_fg * d
    map_x = cx + (xx - cx) / np.maximum(scale_factor, 0.5) - disp * shift_x_px
    map_y = cy + (yy - cy) / np.maximum(scale_factor, 0.5) - disp * shift_y_px
    return cv2.remap(
        img,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def apply_rack_focus(
    img: np.ndarray,
    depth: np.ndarray,
    focus_plane: float,
    max_blur_sigma: float = 9.0,
    focus_band: float = 0.18,
) -> np.ndarray:
    """Simulated depth-of-field rack focus using a depth map."""
    h, w = img.shape[:2]
    d = depth if depth.shape[:2] == (h, w) else cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    blur_weight = np.clip((np.abs(d - focus_plane) - focus_band) / 0.45, 0.0, 1.0)
    blur_weight = cv2.GaussianBlur(blur_weight, (0, 0), sigmaX=7.0)[..., None]
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=max_blur_sigma)
    out = img.astype(np.float32) * (1.0 - blur_weight) + blurred.astype(np.float32) * blur_weight
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_tabletop_3d(
    img: np.ndarray,
    out_w: int,
    out_h: int,
    tilt_x_deg: float = 28.0,
    pan_y_frac: float = 0.0,
    yaw_deg: float = 0.0,
    zoom: float = 1.25,
) -> np.ndarray:
    """3D perspective homography simulating a tabletop dossier/map flyover."""
    src_h, src_w = img.shape[:2]
    base = apply_2d_camera(img, out_w, out_h, scale=zoom, ty_frac=pan_y_frac, edge_clamp=True)

    # Project corners around center with perspective foreshortening
    t = math.radians(tilt_x_deg)
    yw = math.radians(yaw_deg)
    top_inset = out_w * 0.18 * math.sin(t)
    side_shift = out_w * 0.08 * math.sin(yw)
    top_y = out_h * 0.06 * math.sin(t)

    src_pts = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
    dst_pts = np.float32([
        [top_inset + side_shift, top_y],
        [out_w - top_inset + side_shift, top_y],
        [out_w + side_shift * 0.25, out_h],
        [-side_shift * 0.25, out_h],
    ])
    # Slightly overscale inward to prevent border exposure
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        base, H, (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return warped


def build_atmosphere_particles(count: int = 42, seed: int = 77) -> np.ndarray:
    """Generate deterministic floating dust motes (x, y, radius, speed, alpha)."""
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(0.0, 1.0, count),
        rng.uniform(0.0, 1.0, count),
        rng.uniform(1.2, 3.8, count),
        rng.uniform(0.015, 0.055, count),
        rng.uniform(0.10, 0.38, count),
    ])


def overlay_atmosphere(img: np.ndarray, particles: np.ndarray, t: float) -> np.ndarray:
    """Overlay subtle drifting dust motes and soft vignette on a separate depth plane."""
    h, w = img.shape[:2]
    layer = np.zeros_like(img, dtype=np.float32)
    for x0, y0, r, spd, alpha in particles:
        px = int(((x0 + spd * t) % 1.0) * w)
        py = int(((y0 - spd * 0.35 * t + 0.02 * math.sin(t * 2.0 + x0 * 9.0)) % 1.0) * h)
        color = (210 * alpha, 220 * alpha, 235 * alpha)
        cv2.circle(layer, (px, py), max(1, int(r)), color, -1, lineType=cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=1.6)
    return np.clip(img.astype(np.float32) + layer, 0, 255).astype(np.uint8)


def apply_subtle_vignette(img: np.ndarray, strength: float = 0.28) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w * 0.5) / (w * 0.5)
    yn = (yy - h * 0.5) / (h * 0.5)
    r2 = xn * xn + yn * yn
    mask = np.clip(1.0 - strength * np.clip((r2 - 0.25) / 1.4, 0.0, 1.0), 0.35, 1.0)[..., None]
    return np.clip(img.astype(np.float32) * mask, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Named Camera Move Registry
# ---------------------------------------------------------------------------

def render_move_frame(
    move_id: str,
    src_img: np.ndarray,
    depth: np.ndarray,
    particles: np.ndarray,
    out_w: int,
    out_h: int,
    t_norm: float,
    t_abs_sec: float,
) -> Tuple[np.ndarray, str]:
    """Render a single frame for the requested named camera move.

    Returns ``(frame_bgr, live_telemetry_text)``.
    """
    e = ease_in_out_cubic(t_norm)

    if move_id == "push_in":
        scale = 1.02 + 0.20 * e
        return apply_2d_camera(src_img, out_w, out_h, scale=scale), f"scale {scale:.3f}x"

    if move_id == "pull_out":
        scale = 1.24 - 0.22 * e
        return apply_2d_camera(src_img, out_w, out_h, scale=scale), f"scale {scale:.3f}x"

    if move_id == "pan_tilt":
        tx = -0.07 + 0.14 * e
        ty = 0.04 - 0.08 * e
        return apply_2d_camera(src_img, out_w, out_h, scale=1.18, tx_frac=tx, ty_frac=ty), f"tx {tx:+.3f}  ty {ty:+.3f}"

    if move_id == "diagonal_drift":
        tx = -0.05 + 0.10 * e
        ty = 0.04 - 0.08 * e
        scale = 1.12 + 0.10 * e
        return apply_2d_camera(src_img, out_w, out_h, scale=scale, tx_frac=tx, ty_frac=ty), f"s {scale:.2f}x  d({tx:+.2f},{ty:+.2f})"

    if move_id == "dutch_roll":
        ang = -3.8 + 7.6 * e
        return apply_2d_camera(src_img, out_w, out_h, scale=1.12, angle_deg=ang), f"roll {ang:+.2f} deg"

    if move_id == "handheld_shake":
        tx = 0.012 * organic_noise(t_abs_sec * 1.35, 0.3)
        ty = 0.010 * organic_noise(t_abs_sec * 1.15, 2.1)
        ang = 0.45 * organic_noise(t_abs_sec * 0.9, 4.2)
        return apply_2d_camera(src_img, out_w, out_h, scale=1.08, tx_frac=tx, ty_frac=ty, angle_deg=ang), f"dx {tx*out_w:+.1f}px  roll {ang:+.2f}°"

    if move_id == "whip_pan":
        # Smooth fast sweep in the middle with velocity-coupled blur
        w_e = ease_in_out_cubic(t_norm)
        vel = 4.0 * t_norm * (1.0 - t_norm)
        tx = -0.14 + 0.28 * w_e
        frame = apply_2d_camera(src_img, out_w, out_h, scale=1.30, tx_frac=tx)
        k = int(1 + vel * 26)
        frame = apply_motion_blur_linear(frame, ksize=k, angle_deg=0.0)
        return frame, f"tx {tx:+.2f}  blur {k}px"

    if move_id == "snap_zoom":
        if t_norm < 0.25:
            u = ease_out_expo(t_norm / 0.25)
            scale = 1.02 + 0.28 * u
            blur = 0.045 * (1.0 - u)
        else:
            u = ease_in_out_cubic((t_norm - 0.25) / 0.75)
            scale = 1.30 + 0.04 * u
            blur = 0.0
        frame = apply_2d_camera(src_img, out_w, out_h, scale=scale)
        frame = apply_zoom_blur(frame, strength=blur)
        return frame, f"scale {scale:.3f}x  radBlur {blur:.3f}"

    if move_id == "impact_recoil":
        # Sharp recoil hit at t=0.20s normalized
        if t_norm < 0.20:
            return apply_2d_camera(src_img, out_w, out_h, scale=1.08), "armed (pre-hit)"
        u = (t_norm - 0.20) / 0.80
        imp = damped_impulse(u, freq_hz=11.0, decay=6.0)
        scale = 1.08 + 0.06 * math.exp(-5.0 * u)
        tx = 0.022 * imp
        ty = 0.014 * damped_impulse(u, freq_hz=9.0, decay=6.5)
        ang = 1.4 * imp
        return apply_2d_camera(src_img, out_w, out_h, scale=scale, tx_frac=tx, ty_frac=ty, angle_deg=ang), f"impulse {imp:+.3f}"

    if move_id == "parallax_dolly":
        base = apply_2d_camera(src_img, out_w, out_h, scale=1.10)
        d_res = cv2.resize(depth, (out_w, out_h))
        z_fg = 0.16 * e
        frame = apply_depth_parallax(base, d_res, shift_x_px=18.0 * (e - 0.5), zoom_fg=z_fg)
        return frame, f"fgZoom +{z_fg:.3f}"

    if move_id == "parallax_arc":
        base = apply_2d_camera(src_img, out_w, out_h, scale=1.16, angle_deg=1.8 * (e - 0.5))
        d_res = cv2.resize(depth, (out_w, out_h))
        sx = 48.0 * (e - 0.5)
        frame = apply_depth_parallax(base, d_res, shift_x_px=sx, shift_y_px=8.0 * math.sin(math.pi * t_norm))
        return frame, f"arcShift {sx:+.1f}px"

    if move_id == "rack_focus":
        base = apply_2d_camera(src_img, out_w, out_h, scale=1.08 + 0.05 * e)
        d_res = cv2.resize(depth, (out_w, out_h))
        focus_p = 0.15 + 0.78 * e
        frame = apply_rack_focus(base, d_res, focus_plane=focus_p, max_blur_sigma=9.5, focus_band=0.14)
        return frame, f"focus {focus_p:.2f} (bg→fg)"

    if move_id == "tabletop_flyover":
        tilt = 22.0 + 14.0 * e
        pan_y = 0.08 - 0.16 * e
        yaw = -6.0 + 12.0 * e
        frame = apply_tabletop_3d(src_img, out_w, out_h, tilt_x_deg=tilt, pan_y_frac=pan_y, yaw_deg=yaw, zoom=1.28)
        return frame, f"tilt {tilt:.1f}°  yaw {yaw:+.1f}°"

    if move_id == "silence_lock":
        se = ease_silence_lock(t_norm, hold_start=0.35, hold_end=0.68)
        scale = 1.04 + 0.18 * se
        phase = "LOCKED (silence)" if 0.35 <= t_norm <= 0.68 else "drifting"
        frame = apply_2d_camera(src_img, out_w, out_h, scale=scale)
        frame = overlay_atmosphere(frame, particles, t_abs_sec)
        return frame, f"scale {scale:.3f}x  [{phase}]"

    if move_id == "dive_through":
        de = ease_in_expo(t_norm)
        scale = 1.04 + 0.85 * de
        blur = 0.055 * de
        frame = apply_2d_camera(src_img, out_w, out_h, scale=scale)
        frame = apply_zoom_blur(frame, strength=blur)
        return frame, f"Z-dive {scale:.2f}x"

    if move_id == "corner_pivot":
        ang = -3.2 + 6.4 * e
        scale = 1.16 + 0.06 * e
        return apply_2d_camera(src_img, out_w, out_h, scale=scale, angle_deg=ang, anchor_frac=(0.28, 0.36)), f"pivot (0.28,0.36)  {ang:+.2f}°"

    raise ValueError(f"Unknown camera move: {move_id}")


SHOWCASE_MOVES = [
    ("push_in", "2D", "Slow Push-In (Tension)"),
    ("pull_out", "2D", "Slow Pull-Out (Scale Reveal)"),
    ("pan_tilt", "2D", "Smooth Pan + Tilt"),
    ("diagonal_drift", "2D", "Diagonal Cinematic Drift"),
    ("dutch_roll", "2D", "Dutch Roll (Unease)"),
    ("handheld_shake", "2D", "Handheld Breathing Micro-Shake"),
    ("whip_pan", "2D + BLUR", "Whip Pan (Transition)"),
    ("snap_zoom", "2D + BLUR", "Snap Zoom (Reveal Punch)"),
    ("impact_recoil", "DYNAMICS", "Damped Impact Recoil"),
    ("parallax_dolly", "2.5D DEPTH", "Parallax Dolly-In"),
    ("parallax_arc", "2.5D DEPTH", "Parallax Arc / Orbit"),
    ("rack_focus", "2.5D DEPTH", "Simulated Rack Focus (DoF)"),
    ("tabletop_flyover", "3D PLANE", "Tabletop Perspective Flyover"),
    ("dive_through", "3D PLANE", "Z-Axis Dive-Through"),
    ("corner_pivot", "3D PLANE", "Corner Pivot Swing"),
    ("silence_lock", "FERN SIGNATURE", "Silence-Lock Creep + Atmosphere"),
]
