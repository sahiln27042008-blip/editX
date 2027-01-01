"""Module 4: Broadcast Core+Edge Chroma Keying, Luma Keying & Despill.

Implements dual-matte (Core + Edge) chroma keying, luma-preserving despill
(average, max_other, blue_red_limit), luma keying for fire/smoke/particles,
and difference keying against a static clean plate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from compositing_engine.color_math import to_linear

ScreenColor = Literal["green", "blue"]
DespillMethod = Literal["average", "max_other", "blue_red_limit"]


@dataclass(frozen=True)
class ChromaKeyConfig:
    """Broadcast dual-matte chroma keyer configuration."""

    screen_color: ScreenColor = "green"
    clip_black: float = 0.08
    clip_white: float = 0.42
    core_erode_px: int = 3
    core_threshold: float = 0.72
    edge_softness: float = 1.0
    despill_method: DespillMethod = "average"
    despill_strength: float = 1.0
    luma_preserve: float = 1.0


def despill(
    rgb_linear: np.ndarray,
    *,
    screen_color: ScreenColor = "green",
    method: DespillMethod = "average",
    strength: float = 1.0,
    luma_preserve: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Neutralize green/blue screen spill while preserving Rec.709 luminance.

    Args:
        rgb_linear: Linear float32 RGB image (H, W, 3).
        screen_color: 'green' or 'blue'.
        method: 'average', 'max_other', or 'blue_red_limit'.
        strength: Spill suppression strength in [0, 1].
        luma_preserve: Fraction of Rec.709 luma restored to non-screen channels [0, 1].

    Returns:
        (despilled_rgb_linear, spill_map)
    """
    img = np.asarray(rgb_linear, dtype=np.float32)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]

    # Rec.709 luma weights
    w_r, w_g, w_b = 0.2126, 0.7152, 0.0722
    orig_luma = w_r * r + w_g * g + w_b * b

    if screen_color == "green":
        if method == "average":
            limit = 0.5 * (r + b)
        elif method == "max_other":
            limit = np.maximum(r, b)
        elif method == "blue_red_limit":
            # Weighted towards red to keep warm skin tones natural
            limit = 0.65 * r + 0.35 * b
        else:
            raise ValueError(f"Unknown despill method: {method!r}")

        spill = np.maximum(0.0, g - limit) * float(np.clip(strength, 0.0, 1.0))
        new_g = g - spill
        # Restore lost luminance into R and B proportionally without re-introducing green
        new_luma = w_r * r + w_g * new_g + w_b * b
        luma_delta = (orig_luma - new_luma) * float(np.clip(luma_preserve, 0.0, 1.0))
        rb_weight_sum = w_r + w_b
        add_rb = luma_delta / rb_weight_sum
        new_r = r + add_rb
        new_b = b + add_rb
    elif screen_color == "blue":
        if method == "average":
            limit = 0.5 * (r + g)
        elif method == "max_other":
            limit = np.maximum(r, g)
        elif method == "blue_red_limit":
            limit = 0.55 * r + 0.45 * g
        else:
            raise ValueError(f"Unknown despill method: {method!r}")

        spill = np.maximum(0.0, b - limit) * float(np.clip(strength, 0.0, 1.0))
        new_b = b - spill
        new_luma = w_r * r + w_g * g + w_b * new_b
        luma_delta = (orig_luma - new_luma) * float(np.clip(luma_preserve, 0.0, 1.0))
        rg_weight_sum = w_r + w_g
        add_rg = luma_delta / rg_weight_sum
        new_r = r + add_rg
        new_g = g + add_rg
    else:
        raise ValueError(f"Unsupported screen_color: {screen_color!r}")

    out = np.stack([new_r, new_g, new_b], axis=-1)
    out = np.maximum(out, 0.0).astype(np.float32, copy=False)
    return out, spill.astype(np.float32, copy=False)


def chroma_key(
    frame_rgb: np.ndarray,
    config: ChromaKeyConfig | None = None,
    *,
    is_linear: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dual-matte broadcast chroma keyer (Core Matte + Edge Matte + Despill).

    Returns:
        (despilled_rgb_linear, combined_alpha, core_matte, edge_matte)
    """
    cfg = config or ChromaKeyConfig()
    rgb_lin = np.asarray(frame_rgb, dtype=np.float32) if is_linear else to_linear(frame_rgb)
    r, g, b = rgb_lin[..., 0], rgb_lin[..., 1], rgb_lin[..., 2]

    if cfg.screen_color == "green":
        key_diff = g - np.maximum(r, b)
    elif cfg.screen_color == "blue":
        key_diff = b - np.maximum(r, g)
    else:
        raise ValueError(f"Unsupported screen_color: {cfg.screen_color!r}")

    # Soft Edge Matte: 0 where strong screen color, 1 where foreground
    denom = max(1e-4, cfg.clip_white - cfg.clip_black)
    screen_strength = np.clip((key_diff - cfg.clip_black) / denom, 0.0, 1.0)
    edge_matte = np.clip(1.0 - screen_strength, 0.0, 1.0)
    if cfg.edge_softness != 1.0:
        edge_matte = np.power(edge_matte, max(0.1, float(cfg.edge_softness)))

    # Tight Core Matte: 100% opaque interior with zero chatter
    core_bin = (edge_matte >= cfg.core_threshold).astype(np.float32)
    if cfg.core_erode_px > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * cfg.core_erode_px + 1, 2 * cfg.core_erode_px + 1)
        )
        core_matte = cv2.erode(core_bin, k)
        core_matte = cv2.GaussianBlur(core_matte, (3, 3), sigmaX=0.8)
    else:
        core_matte = core_bin

    # Clean merge: core guarantees solid opaque interior, edge preserves hair/motion blur
    combined_alpha = np.clip(np.maximum(core_matte, edge_matte), 0.0, 1.0).astype(np.float32)

    despilled_rgb, _ = despill(
        rgb_lin,
        screen_color=cfg.screen_color,
        method=cfg.despill_method,
        strength=cfg.despill_strength,
        luma_preserve=cfg.luma_preserve,
    )
    return despilled_rgb, combined_alpha, core_matte.astype(np.float32), edge_matte.astype(np.float32)


def luma_key(
    frame_rgb: np.ndarray,
    *,
    clip_black: float = 0.05,
    clip_white: float = 0.85,
    gamma: float = 1.0,
    invert: bool = False,
    is_linear: bool = False,
) -> np.ndarray:
    """Extract clean alpha from luminance (ideal for black-background fire/smoke/particles)."""
    rgb_lin = np.asarray(frame_rgb, dtype=np.float32) if is_linear else to_linear(frame_rgb)
    luma = 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]
    denom = max(1e-4, clip_white - clip_black)
    alpha = np.clip((luma - clip_black) / denom, 0.0, 1.0)
    if gamma != 1.0:
        alpha = np.power(alpha, max(0.05, float(gamma)))
    if invert:
        alpha = 1.0 - alpha
    return alpha.astype(np.float32, copy=False)


def difference_key(
    frame_rgb: np.ndarray,
    clean_plate_rgb: np.ndarray,
    *,
    threshold: float = 0.08,
    softness: float = 0.10,
    is_linear: bool = False,
) -> np.ndarray:
    """Extract foreground alpha by comparing a frame against a static clean plate."""
    fg_lin = np.asarray(frame_rgb, dtype=np.float32) if is_linear else to_linear(frame_rgb)
    bg_lin = np.asarray(clean_plate_rgb, dtype=np.float32) if is_linear else to_linear(clean_plate_rgb)
    if fg_lin.shape != bg_lin.shape:
        raise ValueError(f"Frame shape {fg_lin.shape} != clean plate shape {bg_lin.shape}")

    diff = np.linalg.norm(fg_lin - bg_lin, axis=-1)
    alpha = np.clip((diff - threshold) / max(1e-4, softness), 0.0, 1.0)
    return alpha.astype(np.float32, copy=False)


def additive_key(
    fg_rgb: np.ndarray,
    clean_screen_rgb: np.ndarray,
    new_bg_rgb: np.ndarray,
    *,
    screen_color: ScreenColor = "green",
    despill_method: DespillMethod = "average",
    bright_gain: float = 1.0,
    dark_gain: float = 1.0,
    is_linear: bool = False,
) -> np.ndarray:
    """Tier 3 Additive Keyer for sub-pixel hair strands, glass reflections, and smoke.

    Computes the despilled luminance/color delta between the shot plate and a
    despilled clean screen plate, then adds bright details and multiplies/subtracts
    dark details directly onto new_bg_rgb in linear light.
    """
    fg_lin = np.asarray(fg_rgb, dtype=np.float32) if is_linear else to_linear(fg_rgb)
    sc_lin = np.asarray(clean_screen_rgb, dtype=np.float32) if is_linear else to_linear(clean_screen_rgb)
    bg_lin = np.asarray(new_bg_rgb, dtype=np.float32) if is_linear else to_linear(new_bg_rgb)

    fg_desp, _ = despill(fg_lin, screen_color=screen_color, method=despill_method, luma_preserve=1.0)
    sc_desp, _ = despill(sc_lin, screen_color=screen_color, method=despill_method, luma_preserve=1.0)

    delta = fg_desp - sc_desp
    bright = np.maximum(delta, 0.0) * float(bright_gain)
    dark = np.minimum(delta, 0.0) * float(dark_gain)
    return np.maximum(bg_lin + bright + dark, 0.0).astype(np.float32, copy=False)


def ibk_clean_screen(
    frame_rgb: np.ndarray,
    *,
    screen_color: ScreenColor = "green",
    levels: int = 6,
    is_linear: bool = False,
) -> np.ndarray:
    """Tier 4 Nuke-style IBK Clean Screen synthesizer for unevenly lit chroma screens.

    Identifies pure screen pixels (excluding the foreground subject) and uses
    multi-scale push-pull pyramid propagation to reconstruct the local uneven
    lighting/gradient of the green/blue screen behind the subject.
    """
    from compositing_engine.decontamination import _push_pull_propagate

    lin = np.asarray(frame_rgb, dtype=np.float32) if is_linear else to_linear(frame_rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    if screen_color == "green":
        screen_dom = g - np.maximum(r, b)
    else:
        screen_dom = b - np.maximum(r, g)

    # Pure screen mask: any pixel where screen channel clearly dominates (handles uneven brightness)
    screen_mask = (screen_dom >= 0.06).astype(np.float32)
    # Erode slightly to avoid foreground boundary spill leaking into the clean screen
    if screen_mask.sum() > 25:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        screen_mask = cv2.erode(screen_mask, k)

    return _push_pull_propagate(lin, screen_mask > 0.5, levels=levels)


def ibk_key(
    frame_rgb: np.ndarray,
    *,
    clean_screen_linear: np.ndarray | None = None,
    screen_color: ScreenColor = "green",
    despill_method: DespillMethod = "average",
    is_linear: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tier 4 Image-Based Keyer (IBK): keys per-pixel against a locally synthesized clean screen.

    Handles uneven studio lighting, wrinkles, and vignette falloff that break
    global-threshold chroma keyers.

    Returns:
        (despilled_rgb_linear, alpha, clean_screen_linear)
    """
    lin = np.asarray(frame_rgb, dtype=np.float32) if is_linear else to_linear(frame_rgb)
    c_screen = (
        np.asarray(clean_screen_linear, dtype=np.float32)
        if clean_screen_linear is not None
        else ibk_clean_screen(lin, screen_color=screen_color, is_linear=True)
    )

    if screen_color == "green":
        fg_diff = lin[..., 1] - np.maximum(lin[..., 0], lin[..., 2])
        sc_diff = np.maximum(c_screen[..., 1] - np.maximum(c_screen[..., 0], c_screen[..., 2]), 0.05)
    else:
        fg_diff = lin[..., 2] - np.maximum(lin[..., 0], lin[..., 1])
        sc_diff = np.maximum(c_screen[..., 2] - np.maximum(c_screen[..., 0], c_screen[..., 1]), 0.05)

    # Local ratio against the uneven screen gradient
    screen_ratio = np.clip(fg_diff / sc_diff, 0.0, 1.0)
    alpha = np.clip(1.0 - screen_ratio, 0.0, 1.0).astype(np.float32)
    despilled, _ = despill(lin, screen_color=screen_color, method=despill_method, luma_preserve=1.0)
    return despilled, alpha, c_screen
