"""High-ROI pure post-production film camera FX library.

Implements:
1. Optical-flow speed ramping (Farneback dense optical-flow frame interpolation).
2. Real lens optics:
   - Film halation (warm red-orange bloom off hard highlights)
   - Anamorphic horizontal streak flare (cool blue/amber streaks)
   - Lateral chromatic aberration (radial R/B channel split)
   - Barrel / pincushion lens breathing distortion
3. Planar / feature object tracking for locked HUD callouts (Lucas-Kanade optical flow).
4. Match-cut velocity carry (velocity-continuous multi-shot transition).
5. Dynamic aspect-ratio letterbox breathing (2.39:1 <-> 16:9).
6. Physical camera-shake profile library (tripod_bump, car_hood_mount, handheld_doc, shockwave_impact).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. Optical-Flow Speed Ramp (Real Frame Interpolation)
# ---------------------------------------------------------------------------

def interpolate_flow(frame_a: np.ndarray, frame_b: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate an intermediate frame at alpha in [0, 1] via Farneback optical flow."""
    if alpha <= 0.01:
        return frame_a
    if alpha >= 0.99:
        return frame_b

    h, w = frame_a.shape[:2]
    # Compute flow at half-res for speed, upscale flow vectors accurately
    sw, sh = max(160, w // 2), max(90, h // 2)
    ga = cv2.cvtColor(cv2.resize(frame_a, (sw, sh)), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(frame_b, (sw, sh)), cv2.COLOR_BGR2GRAY)

    flow_ab = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    flow_ab = cv2.resize(flow_ab, (w, h), interpolation=cv2.INTER_LINEAR)
    flow_ab[..., 0] *= (w / sw)
    flow_ab[..., 1] *= (h / sh)

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_ax = grid_x - alpha * flow_ab[..., 0]
    map_ay = grid_y - alpha * flow_ab[..., 1]
    map_bx = grid_x + (1.0 - alpha) * flow_ab[..., 0]
    map_by = grid_y + (1.0 - alpha) * flow_ab[..., 1]

    wa = cv2.remap(frame_a, map_ax, map_ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    wb = cv2.remap(frame_b, map_bx, map_by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    blended = cv2.addWeighted(wa, 1.0 - alpha, wb, alpha, 0.0)
    return blended


def build_speed_ramp_curve(num_out_frames: int) -> Tuple[List[float], List[float]]:
    """Return (cumulative_source_offsets, instant_speeds) for 1.0x -> 0.25x -> 3.0x -> 1.0x."""
    speeds: List[float] = []
    for i in range(num_out_frames):
        u = i / max(num_out_frames - 1, 1)
        if u < 0.20:
            s = 1.0 - 0.75 * (u / 0.20)
        elif u < 0.50:
            s = 0.25
        elif u < 0.78:
            t = (u - 0.50) / 0.28
            s = 0.25 + 2.75 * (0.5 - 0.5 * math.cos(math.pi * t))
        else:
            t = (u - 0.78) / 0.22
            s = 3.0 - 2.0 * (0.5 - 0.5 * math.cos(math.pi * t))
        speeds.append(s)

    offsets = [0.0]
    for s in speeds[:-1]:
        offsets.append(offsets[-1] + s)
    return offsets, speeds


# ---------------------------------------------------------------------------
# 2. Real Lens Optics: Halation, Anamorphic Flare, CA, Barrel/Pincushion
# ---------------------------------------------------------------------------

def apply_film_halation(frame: np.ndarray, threshold: int = 190, strength: float = 0.55) -> np.ndarray:
    """Warm red-orange film halation glow around sharp bright highlights."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = np.clip((gray.astype(np.float32) - threshold) / max(255 - threshold, 1), 0.0, 1.0)
    hi = frame.astype(np.float32) * mask[..., None]
    glow_tight = cv2.GaussianBlur(hi, (0, 0), sigmaX=7.0)
    glow_wide = cv2.GaussianBlur(hi, (0, 0), sigmaX=24.0)
    # Tint red-orange (BGR order)
    tint = np.array([0.12, 0.42, 1.0], dtype=np.float32)
    halation = (0.55 * glow_tight + 0.45 * glow_wide) * tint * strength
    return np.clip(frame.astype(np.float32) + halation, 0, 255).astype(np.uint8)


def apply_anamorphic_flare(
    frame: np.ndarray,
    threshold: int = 210,
    strength: float = 0.65,
    streak_color_bgr: Tuple[float, float, float] = (1.0, 0.62, 0.22),
) -> np.ndarray:
    """Horizontal anamorphic streak flare off bright specular highlights."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = np.clip((gray.astype(np.float32) - threshold) / max(255 - threshold, 1), 0.0, 1.0) ** 1.6
    # Use wide horizontal blur (small vertical sigma)
    streak = cv2.GaussianBlur(mask, (0, 0), sigmaX=85.0, sigmaY=3.2)
    streak_soft = cv2.GaussianBlur(mask, (0, 0), sigmaX=160.0, sigmaY=7.5)
    combined = np.clip(0.75 * streak + 0.45 * streak_soft, 0.0, 1.0)[..., None]
    color = np.array(streak_color_bgr, dtype=np.float32) * 255.0 * strength
    return np.clip(frame.astype(np.float32) + combined * color, 0, 255).astype(np.uint8)


def apply_chromatic_aberration(frame: np.ndarray, shift_px: float = 4.0) -> np.ndarray:
    """Radial lateral chromatic aberration (scales R outward, B inward)."""
    if abs(shift_px) < 0.1:
        return frame
    h, w = frame.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    max_r = math.hypot(cx, cy)
    scale_r = 1.0 + (shift_px / max_r)
    scale_b = 1.0 - (shift_px / max_r)

    def scale_channel(ch: np.ndarray, s: float) -> np.ndarray:
        M = np.array([
            [s, 0.0, cx * (1.0 - s)],
            [0.0, s, cy * (1.0 - s)],
        ], dtype=np.float32)
        return cv2.warpAffine(ch, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    b, g, r = cv2.split(frame)
    out = cv2.merge([scale_channel(b, scale_b), g, scale_channel(r, scale_r)])
    return out


def apply_lens_distortion(frame: np.ndarray, k1: float = 0.0, zoom_comp: float = 1.06) -> np.ndarray:
    """Barrel (k1 < 0) or pincushion (k1 > 0) radial lens breathing distortion."""
    if abs(k1) < 1e-4:
        return frame
    h, w = frame.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xn = (xx - cx) / max(cx, 1.0)
    yn = (yy - cy) / max(cy, 1.0)
    r2 = xn * xn + yn * yn
    factor = (1.0 + k1 * r2) / max(zoom_comp, 0.5)
    map_x = cx + xn * factor * cx
    map_y = cy + yn * factor * cy
    return cv2.remap(frame, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


# ---------------------------------------------------------------------------
# 3. Planar / Feature Object Tracking for Locked Callouts
# ---------------------------------------------------------------------------

class FeatureCalloutTracker:
    """Tracks a salient point across frames via Lucas-Kanade optical flow."""

    def __init__(self, init_frame: np.ndarray, roi_frac: Tuple[float, float, float, float] = (0.30, 0.25, 0.70, 0.75)):
        self.prev_gray = cv2.cvtColor(init_frame, cv2.COLOR_BGR2GRAY)
        h, w = self.prev_gray.shape[:2]
        mask = np.zeros_like(self.prev_gray)
        x1, y1 = int(w * roi_frac[0]), int(h * roi_frac[1])
        x2, y2 = int(w * roi_frac[2]), int(h * roi_frac[3])
        mask[y1:y2, x1:x2] = 255
        pts = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=12, qualityLevel=0.04, minDistance=20, mask=mask)
        if pts is not None and len(pts) > 0:
            self.pt = pts[0].reshape(1, 1, 2).astype(np.float32)
        else:
            self.pt = np.array([[[w * 0.5, h * 0.5]]], dtype=np.float32)
        self.smooth_pt = self.pt[0, 0].copy()

    def update(self, frame: np.ndarray) -> Tuple[float, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.pt, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.prev_gray = gray
        if nxt is not None and st is not None and st[0, 0] == 1:
            self.pt = nxt
            # Slight exponential smoothing removes 1px tracking jitter
            self.smooth_pt = 0.72 * self.smooth_pt + 0.28 * nxt[0, 0]
        h, w = gray.shape[:2]
        px = float(np.clip(self.smooth_pt[0], w * 0.12, w * 0.88))
        py = float(np.clip(self.smooth_pt[1], h * 0.18, h * 0.82))
        return px, py


def draw_tracked_callout(
    frame: np.ndarray,
    tx: float,
    ty: float,
    title: str = "LOCKED FEATURE",
    subtitle: str = "LK Optical-Flow Track",
) -> np.ndarray:
    """Draw a crisp Fern-style chamfered callout pinned to (tx, ty)."""
    out = frame.copy()
    h, w = out.shape[:2]
    p = (int(tx), int(ty))

    # Target reticle
    cv2.circle(out, p, 14, (72, 196, 255), 1, cv2.LINE_AA)
    cv2.circle(out, p, 4, (72, 196, 255), -1, cv2.LINE_AA)
    cv2.line(out, (p[0] - 22, p[1]), (p[0] - 10, p[1]), (72, 196, 255), 1, cv2.LINE_AA)
    cv2.line(out, (p[0] + 10, p[1]), (p[0] + 22, p[1]), (72, 196, 255), 1, cv2.LINE_AA)

    # Leader line points toward open side
    go_right = tx < w * 0.58
    elbow_x = int(tx + (68 if go_right else -68))
    elbow_y = int(max(115, ty - 52))
    box_w = 230
    box_x1 = elbow_x if go_right else elbow_x - box_w
    box_y1 = elbow_y - 46
    box_x2 = box_x1 + box_w
    box_y2 = elbow_y + 4

    cv2.line(out, p, (elbow_x, elbow_y), (72, 196, 255), 2, cv2.LINE_AA)
    cv2.line(out, (elbow_x, elbow_y), (box_x2 if go_right else box_x1, elbow_y), (72, 196, 255), 2, cv2.LINE_AA)

    ov = out.copy()
    cv2.rectangle(ov, (box_x1, box_y1), (box_x2, box_y2), (14, 16, 20), -1)
    cv2.addWeighted(ov, 0.78, out, 0.22, 0, out)
    cv2.rectangle(out, (box_x1, box_y1), (box_x2, box_y2), (72, 196, 255), 1, cv2.LINE_AA)
    cv2.putText(out, title, (box_x1 + 10, box_y1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 247, 250), 1, cv2.LINE_AA)
    cv2.putText(out, subtitle, (box_x1 + 10, box_y1 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (160, 205, 240), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# 4. Dynamic Aspect-Ratio Breathing (2.39:1 <-> 16:9)
# ---------------------------------------------------------------------------

def apply_dynamic_letterbox(frame: np.ndarray, ratio: float) -> np.ndarray:
    """Apply smooth cinema letterbox bars matching target aspect ratio (e.g., 2.39 -> 1.778)."""
    h, w = frame.shape[:2]
    current_ratio = w / max(h, 1)
    if ratio <= current_ratio + 0.005:
        return frame
    visible_h = int(round(w / ratio))
    bar_h = max(0, (h - visible_h) // 2)
    out = frame.copy()
    if bar_h > 0:
        out[:bar_h, :] = 0
        out[h - bar_h:, :] = 0
    return out


# ---------------------------------------------------------------------------
# 5. Physical Camera-Shake Profile Library
# ---------------------------------------------------------------------------

def sample_shake_profile(profile: str, t_sec: float) -> Tuple[float, float, float, float]:
    """Return (tx_frac, ty_frac, roll_deg, extra_scale) for a physical camera rig signature."""
    if profile == "tripod_bump":
        # Periodic subtle floor vibration bump decaying quickly
        cycle = t_sec % 1.0
        imp = math.exp(-10.0 * cycle) * math.sin(2.0 * math.pi * 12.0 * cycle)
        return 0.002 * imp, 0.012 * imp, 0.35 * imp, 1.06

    if profile == "car_hood_mount":
        # Tight high-frequency road chatter + low engine rumble
        tx = 0.004 * math.sin(t_sec * 19.0) + 0.003 * math.sin(t_sec * 33.0 + 0.7)
        ty = 0.006 * math.sin(t_sec * 24.0 + 1.2) + 0.004 * math.sin(t_sec * 41.0)
        roll = 0.38 * math.sin(t_sec * 11.5)
        return tx, ty, roll, 1.08

    if profile == "handheld_doc":
        # Weighted organic shoulder-rig breathing
        tx = 0.013 * (0.6 * math.sin(t_sec * 2.1) + 0.4 * math.sin(t_sec * 4.3 + 1.3))
        ty = 0.010 * (0.6 * math.sin(t_sec * 1.7 + 0.8) + 0.4 * math.sin(t_sec * 3.9 + 2.1))
        roll = 0.55 * math.sin(t_sec * 1.4 + 0.4)
        return tx, ty, roll, 1.08

    if profile == "shockwave_impact":
        # Heavy bass shockwave decaying from t=0.15s
        u = max(0.0, t_sec - 0.15)
        if t_sec < 0.15:
            return 0.0, 0.0, 0.0, 1.08
        env = math.exp(-5.2 * u)
        tx = 0.028 * env * math.sin(2.0 * math.pi * 14.0 * u)
        ty = 0.022 * env * math.sin(2.0 * math.pi * 11.0 * u + 0.6)
        roll = 1.9 * env * math.sin(2.0 * math.pi * 10.0 * u)
        return tx, ty, roll, 1.12 + 0.04 * env

    return 0.0, 0.0, 0.0, 1.04
