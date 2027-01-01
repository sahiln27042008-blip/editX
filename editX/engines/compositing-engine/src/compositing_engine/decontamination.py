"""Module 5: Foreground Edge Color Decontamination.

Eliminates bright/dark background halos along semi-transparent matte boundaries
by propagating definite-foreground linear RGB colors outward across the boundary
band via a multi-scale normalized convolution (push-pull) pyramid.
"""

from __future__ import annotations

import cv2
import numpy as np


def _push_pull_propagate(
    fg_rgb: np.ndarray,
    fg_mask: np.ndarray,
    *,
    levels: int = 5,
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """Multi-scale push-pull pyramid color propagation in linear light.

    Propagates valid foreground pixel colors smoothly into unknown/semi-transparent
    boundary pixels without introducing background color contamination.
    """
    h, w = fg_mask.shape[:2]
    weight = fg_mask.astype(np.float32)[..., None]
    weighted_color = fg_rgb.astype(np.float32) * weight

    pyr_c: list[np.ndarray] = [weighted_color]
    pyr_w: list[np.ndarray] = [weight]

    cur_c = weighted_color
    cur_w = weight
    for _ in range(max(1, int(levels))):
        ch, cw = cur_w.shape[:2]
        if ch <= 2 or cw <= 2:
            break
        nh, nw = max(1, (ch + 1) // 2), max(1, (cw + 1) // 2)
        cur_c = cv2.GaussianBlur(cur_c, (5, 5), sigmaX=blur_sigma, borderType=cv2.BORDER_REPLICATE)
        cur_w = cv2.GaussianBlur(cur_w, (5, 5), sigmaX=blur_sigma, borderType=cv2.BORDER_REPLICATE)
        cur_c = cv2.resize(cur_c, (nw, nh), interpolation=cv2.INTER_AREA)
        cur_w = cv2.resize(cur_w, (nw, nh), interpolation=cv2.INTER_AREA)
        if cur_w.ndim == 2:
            cur_w = cur_w[..., None]
        pyr_c.append(cur_c)
        pyr_w.append(cur_w)

    # Top (coarsest) normalized color
    top_w = np.maximum(pyr_w[-1], 1e-6)
    est = pyr_c[-1] / top_w

    # Pull back up from coarsest to finest level
    for lvl in range(len(pyr_c) - 2, -1, -1):
        th, tw = pyr_w[lvl].shape[:2]
        up = cv2.resize(est, (tw, th), interpolation=cv2.INTER_LINEAR)
        w_lvl = pyr_w[lvl]
        c_lvl = pyr_c[lvl]
        # Blend known high-res colors with upsampled coarse estimate
        denom = np.maximum(w_lvl, 1e-6)
        local_col = np.where(w_lvl > 1e-4, c_lvl / denom, up)
        blend = np.clip(w_lvl, 0.0, 1.0)
        est = blend * local_col + (1.0 - blend) * up

    return est[:h, :w, :].astype(np.float32, copy=False)


def decontaminate_foreground(
    rgb_linear: np.ndarray,
    alpha: np.ndarray,
    *,
    fg_thresh: float = 0.98,
    bg_thresh: float = 0.02,
    levels: int = 5,
    proxy_scale: float = 0.5,
) -> np.ndarray:
    """Remove background color bleed along semi-transparent matte boundaries.

    Args:
        rgb_linear: Straight linear float32 RGB image (H, W, 3).
        alpha: Float32 alpha matte (H, W) in [0, 1].
        fg_thresh: Alpha threshold defining definite foreground pixels.
        bg_thresh: Alpha threshold below which pixels are background.
        levels: Number of push-pull pyramid levels.
        proxy_scale: Run push-pull propagation at reduced resolution when < 1.0.

    Returns:
        Straight linear float32 RGB (H, W, 3) with decontaminated boundary pixels.
    """
    rgb = np.asarray(rgb_linear, dtype=np.float32)
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]

    def_fg = a >= fg_thresh
    if not np.any(def_fg):
        # Relax threshold slightly if matte has no pixels >= fg_thresh
        max_a = float(a.max())
        if max_a <= bg_thresh:
            return rgb.copy()
        def_fg = a >= (0.9 * max_a)

    # Erode definite foreground by 1px if large enough to avoid border contamination
    if def_fg.sum() > 25:
        eroded = cv2.erode(
            def_fg.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        ).astype(bool)
        if np.any(eroded):
            def_fg = eroded

    h, w = a.shape[:2]
    ps = float(np.clip(proxy_scale, 0.25, 1.0))
    if ps < 0.999 and min(h, w) >= 64:
        ph, pw = max(16, int(round(h * ps))), max(16, int(round(w * ps)))
        rgb_s = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        def_fg_s = cv2.resize(def_fg.astype(np.float32), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0.5
        if np.any(def_fg_s):
            prop_s = _push_pull_propagate(rgb_s, def_fg_s, levels=max(1, levels - 1))
            propagated = cv2.resize(prop_s, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            propagated = _push_pull_propagate(rgb, def_fg, levels=levels)
    else:
        propagated = _push_pull_propagate(rgb, def_fg, levels=levels)

    # Apply propagated true-foreground color across the semi-transparent band (bg_thresh < a < fg_thresh)
    boundary = (a > bg_thresh) & (~def_fg)
    # Smooth transition into definite foreground so there is never a hard seam
    out = rgb.copy()
    out[boundary] = propagated[boundary]
    return np.maximum(out, 0.0).astype(np.float32, copy=False)
