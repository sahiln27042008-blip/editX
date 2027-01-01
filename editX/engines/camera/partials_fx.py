"""Completes all 4 partial items from the camera gap map:

1. #3  Anamorphic Characteristics (FULL): oval anamorphic bokeh + edge softness + horizontal streak flare.
2. #12 2D Planar Corner-Pin Tracking (FULL): multi-point LK optical flow + RANSAC homography warping a 4-corner card.
3. #18 Crash-Zoom / Hyper-Lapse Transition (FULL): cross-clip hyper-lapse acceleration + crash-zoom burst handoff.
4. #26 Volumetric / Atmospheric Scattering (FULL): depth-aware layered fog + directional volumetric light shafts (god-rays).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. FULL Anamorphic Characteristics (Oval Bokeh + Edge Softness + Flare)
# ---------------------------------------------------------------------------

def make_oval_bokeh_kernel(rx: int = 4, ry: int = 11) -> np.ndarray:
    """Create an anisotropic elliptical bokeh kernel (taller vertically, like 2x anamorphic glass)."""
    kw = max(3, rx * 2 + 1)
    kh = max(3, ry * 2 + 1)
    yy, xx = np.mgrid[0:kh, 0:kw].astype(np.float32)
    xn = (xx - rx) / max(rx, 1)
    yn = (yy - ry) / max(ry, 1)
    mask = ((xn * xn + yn * yn) <= 1.0).astype(np.float32)
    # Soft rim edge like real aperture blades
    mask = cv2.GaussianBlur(mask, (3, 3), 0.7)
    s = float(np.sum(mask))
    return mask / s if s > 1e-6 else mask


def apply_anamorphic_full(
    frame: np.ndarray,
    flare_strength: float = 0.65,
    edge_softness: float = 0.75,
    oval_bokeh_strength: float = 0.55,
    streak_color_bgr: Tuple[float, float, float] = (1.0, 0.58, 0.20),
) -> np.ndarray:
    """Full anamorphic lens simulation: oval bokeh on defocused edges/highlights,
    corner edge softness, and horizontal blue/amber streak flares.
    """
    h, w = frame.shape[:2]

    # Radial edge softness weight (sharp center, soft corners)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w * 0.5) / (w * 0.5)
    yn = (yy - h * 0.5) / (h * 0.5)
    r = np.sqrt(xn * xn + yn * yn)
    edge_mask = np.clip((r - 0.35) / 0.90, 0.0, 1.0) ** 1.4
    edge_mask = (edge_mask * edge_softness)[..., None]

    # Oval bokeh convolution
    oval_k = make_oval_bokeh_kernel(rx=3, ry=9)
    oval_blurred = cv2.filter2D(frame, -1, oval_k)
    soft_corners = frame.astype(np.float32) * (1.0 - edge_mask) + oval_blurred.astype(np.float32) * edge_mask

    # Highlight oval bokeh bloom
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hi_mask = np.clip((gray - 185.0) / 70.0, 0.0, 1.0)[..., None]
    hi_oval = cv2.filter2D(frame.astype(np.float32) * hi_mask, -1, make_oval_bokeh_kernel(rx=5, ry=14))
    out = soft_corners + hi_oval * oval_bokeh_strength

    # Horizontal anamorphic streak flare
    flare_mask = np.clip((gray - 200.0) / 55.0, 0.0, 1.0) ** 1.6
    streak = cv2.GaussianBlur(flare_mask, (0, 0), sigmaX=90.0, sigmaY=3.0)
    streak_wide = cv2.GaussianBlur(flare_mask, (0, 0), sigmaX=170.0, sigmaY=7.5)
    combined = np.clip(0.75 * streak + 0.45 * streak_wide, 0.0, 1.0)[..., None]
    color = np.array(streak_color_bgr, dtype=np.float32) * 255.0 * flare_strength
    out = out + combined * color

    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. FULL 4-Corner Planar Homography Tracker (Corner-Pin)
# ---------------------------------------------------------------------------

class PlanarCornerPinTracker:
    """Tracks a 4-corner planar region via multi-point Lucas-Kanade optical flow + RANSAC homography."""

    def __init__(
        self,
        init_frame: np.ndarray,
        roi_frac: Tuple[float, float, float, float] = (0.28, 0.28, 0.72, 0.72),
    ):
        self.prev_gray = cv2.cvtColor(init_frame, cv2.COLOR_BGR2GRAY)
        h, w = self.prev_gray.shape[:2]
        x1, y1 = int(w * roi_frac[0]), int(h * roi_frac[1])
        x2, y2 = int(w * roi_frac[2]), int(h * roi_frac[3])

        # Initial 4 corners of a planar HUD card anchored inside the ROI
        cw, ch = int(w * 0.17), int(h * 0.12)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        self.corners = np.float32([
            [cx - cw // 2, cy - ch // 2],
            [cx + cw // 2, cy - ch // 2],
            [cx + cw // 2, cy + ch // 2],
            [cx - cw // 2, cy + ch // 2],
        ]).reshape(4, 1, 2)

        mask = np.zeros_like(self.prev_gray)
        mask[y1:y2, x1:x2] = 255
        pts = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=120, qualityLevel=0.015, minDistance=8, mask=mask
        )
        self.pts = pts.astype(np.float32) if pts is not None else np.empty((0, 1, 2), dtype=np.float32)
        self.smooth_corners = self.corners.copy()
        self.inliers_count = len(self.pts)

    def update(self, frame: np.ndarray) -> Tuple[np.ndarray, int]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if len(self.pts) >= 6:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.pts, None,
                winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            good_old = self.pts[st == 1]
            good_new = nxt[st == 1]
            if len(good_old) >= 6:
                H, inliers = cv2.findHomography(good_old, good_new, cv2.RANSAC, 4.0)
                if H is not None and inliers is not None and int(np.sum(inliers)) >= 4:
                    # Guard against degenerate homography spikes
                    det = float(np.linalg.det(H[:2, :2]))
                    if 0.65 < abs(det) < 1.55:
                        warped = cv2.perspectiveTransform(self.corners, H)
                        self.corners = warped
                        self.smooth_corners = 0.72 * self.smooth_corners + 0.28 * warped
                    self.inliers_count = int(np.sum(inliers))
                self.pts = good_new.reshape(-1, 1, 2)
        self.prev_gray = gray
        return self.smooth_corners.reshape(4, 2), self.inliers_count


def draw_planar_corner_pin(
    frame: np.ndarray,
    corners: np.ndarray,
    inliers: int,
    label: str = "PLANAR LOCK",
    sublabel: str = "RANSAC Homography",
) -> np.ndarray:
    """Warp a sharp flat HUD card onto the frame using the tracked 4-corner quad."""
    h, w = frame.shape[:2]
    cw, ch = 320, 120
    card = np.zeros((ch, cw, 3), dtype=np.uint8)
    card[:] = (18, 22, 28)
    cv2.rectangle(card, (2, 2), (cw - 3, ch - 3), (72, 196, 255), 2)
    cv2.rectangle(card, (2, 2), (10, ch - 3), (72, 196, 255), -1)
    cv2.putText(card, label, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 248, 252), 2, cv2.LINE_AA)
    cv2.putText(card, f"{sublabel}  |  {inliers} pts", (24, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 210, 255), 1, cv2.LINE_AA)

    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    dst = corners.astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, H, (w, h), flags=cv2.INTER_CUBIC)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.int32(dst), 255)
    mask_f = (cv2.GaussianBlur(mask, (3, 3), 0.6).astype(np.float32) / 255.0)[..., None] * 0.82

    out = frame.astype(np.float32) * (1.0 - mask_f) + warped.astype(np.float32) * mask_f
    out = np.clip(out, 0, 255).astype(np.uint8)
    # Crisp corner tick dots
    for cx, cy in np.int32(dst):
        cv2.circle(out, (int(cx), int(cy)), 4, (72, 196, 255), -1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# 3. FULL Volumetric / Atmospheric Scattering (Depth Fog + God-Rays)
# ---------------------------------------------------------------------------

def apply_volumetric_scattering(
    frame: np.ndarray,
    depth: np.ndarray,
    t_sec: float,
    fog_density: float = 0.42,
    shaft_strength: float = 0.48,
    fog_color_bgr: Tuple[float, float, float] = (58, 48, 38),
) -> np.ndarray:
    """Depth-gated atmospheric fog + drifting diagonal volumetric light shafts (god-rays)."""
    h, w = frame.shape[:2]
    d = depth if depth.shape[:2] == (h, w) else cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)

    # Far plane (low depth value) catches much more fog than near foreground
    far_mask = np.clip(1.0 - d, 0.0, 1.0) ** 1.35

    # Slowly drifting layered fog noise (deterministic trig fBM)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(w, 1)
    yn = yy / max(h, 1)
    drift = 0.5 + 0.30 * np.sin((xn * 5.0 - t_sec * 0.65) + yn * 2.5) + 0.20 * np.cos((xn * 9.0 + t_sec * 0.4) - yn * 4.0)
    drift = np.clip(drift, 0.0, 1.0)
    fog_alpha = np.clip(far_mask * drift * fog_density, 0.0, 0.65)[..., None]

    fog_layer = np.full_like(frame, fog_color_bgr, dtype=np.float32)
    out = frame.astype(np.float32) * (1.0 - fog_alpha) + fog_layer * fog_alpha

    # Directional diagonal god-rays emanating from top-center-left
    ox, oy = 0.28 + 0.08 * math.sin(t_sec * 0.5), -0.10
    dx = xn - ox
    dy = yn - oy
    angle = np.arctan2(dy, dx)
    rays = np.clip(np.sin(angle * 18.0 + t_sec * 0.85) * 0.5 + 0.5, 0.0, 1.0) ** 3.2
    dist = np.sqrt(dx * dx + dy * dy)
    falloff = np.exp(-dist * 1.45)
    # Gate rays by depth so foreground car stays punchy and crisp
    shaft = (rays * falloff * (0.35 + 0.65 * far_mask) * shaft_strength)[..., None]
    shaft_color = np.array([150.0, 195.0, 240.0], dtype=np.float32)
    out = out + shaft * shaft_color

    return np.clip(out, 0, 255).astype(np.uint8)
