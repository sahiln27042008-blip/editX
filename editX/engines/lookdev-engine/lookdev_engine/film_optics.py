"""Module 5: Optical Film Physics (CPU NumPy/OpenCV implementation).

Implements physically inspired photochemical film artifacts:
  - True Emulsion Halation (dual-radius warm red-orange highlight scatter)
  - Black Pro-Mist Diffusion (neutral highlight bloom without midtone mush)
  - Luma-Weighted Organic Film Grain (scanned 50%-gray loop or deterministic
    multi-scale clumped synthesizer with bell-shaped luma response curve)
  - Cosine-Fourth Optical Vignette
  - Optional subtle Gate Weave (+/-0.25 px sub-pixel drift)
"""

from __future__ import annotations

import cv2
import numpy as np

REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _to_f32(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (
        rgb[..., 0] * REC709_LUMA[0]
        + rgb[..., 1] * REC709_LUMA[1]
        + rgb[..., 2] * REC709_LUMA[2]
    ).astype(np.float32)


def _screen_blend(base: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - (1.0 - base) * (1.0 - overlay), 0.0, 1.0).astype(np.float32)


def _softlight_blend(base: np.ndarray, blend: np.ndarray) -> np.ndarray:
    """Pegtop soft-light blend centered at 0.5 gray (ideal for film grain loops)."""
    return np.clip(
        (1.0 - 2.0 * blend) * np.square(base) + 2.0 * blend * base,
        0.0,
        1.0,
    ).astype(np.float32)


def apply_halation(
    rgb_frame: np.ndarray,
    strength: float = 0.22,
    threshold: float = 0.78,
    sigma_tight: float = 3.5,
    sigma_wide: float = 16.0,
    channel_weights: tuple[float, float, float] = (1.0, 0.22, 0.04),
    proxy_scale: float = 0.5,
) -> np.ndarray:
    """True red-orange film emulsion halation.

    Extracts highlights above ``threshold``, scatters with dual-radius Gaussian
    blur (tight core + wide veil), weights channels warm red-orange
    (R: 1.0, G: 0.22, B: 0.04), and screen-blends back subtly.
    When ``proxy_scale < 1.0``, the wide Gaussian scatter is computed at
    reduced resolution and bilinearly upsampled onto the full-res float32 plate.
    """
    x = _to_f32(rgb_frame)
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return x

    h, w = x.shape[:2]
    luma = _luma(x)
    # Smooth highlight energy mask above threshold
    mask = np.clip((luma - threshold) / max(1.0 - threshold, 1e-4), 0.0, 1.0)
    highlights = (luma * mask).astype(np.float32)

    ps = float(np.clip(proxy_scale, 0.25, 1.0))
    if ps < 0.999 and min(h, w) >= 64:
        ph, pw = max(16, int(round(h * ps))), max(16, int(round(w * ps)))
        hl_small = cv2.resize(highlights, (pw, ph), interpolation=cv2.INTER_AREA)
        tight_s = cv2.GaussianBlur(hl_small, (0, 0), sigmaX=max(0.5, sigma_tight * ps), sigmaY=max(0.5, sigma_tight * ps))
        wide_s = cv2.GaussianBlur(hl_small, (0, 0), sigmaX=max(0.5, sigma_wide * ps), sigmaY=max(0.5, sigma_wide * ps))
        scatter_s = 0.62 * tight_s + 0.38 * wide_s
        scatter = cv2.resize(scatter_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        tight = cv2.GaussianBlur(highlights, (0, 0), sigmaX=sigma_tight, sigmaY=sigma_tight)
        wide = cv2.GaussianBlur(highlights, (0, 0), sigmaX=sigma_wide, sigmaY=sigma_wide)
        scatter = 0.62 * tight + 0.38 * wide

    weights = np.asarray(channel_weights, dtype=np.float32).reshape(1, 1, 3)
    halo = np.clip(scatter[..., np.newaxis] * weights * strength, 0.0, 1.0)
    return _screen_blend(x, halo)


def apply_black_pro_mist(
    rgb_frame: np.ndarray,
    strength: float = 0.14,
    threshold: float = 0.62,
    sigma: float = 12.0,
    proxy_scale: float = 0.5,
) -> np.ndarray:
    """Neutral Black Pro-Mist diffusion that softens digital highlight crunch.

    When ``proxy_scale < 1.0``, computes the wide bloom field at reduced
    resolution and bilinearly upsamples onto the full-res float32 plate.
    """
    x = _to_f32(rgb_frame)
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return x

    h, w = x.shape[:2]
    luma = _luma(x)
    gate = np.clip((luma - threshold) / max(1.0 - threshold, 1e-4), 0.0, 1.0)
    src = x * gate[..., np.newaxis]
    ps = float(np.clip(proxy_scale, 0.25, 1.0))
    if ps < 0.999 and min(h, w) >= 64:
        ph, pw = max(16, int(round(h * ps))), max(16, int(round(w * ps)))
        src_small = cv2.resize(src, (pw, ph), interpolation=cv2.INTER_AREA)
        bloom_small = cv2.GaussianBlur(src_small, (0, 0), sigmaX=max(0.5, sigma * ps), sigmaY=max(0.5, sigma * ps))
        bloom = cv2.resize(bloom_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bloom = cv2.GaussianBlur(src, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return _screen_blend(x, bloom * strength)


def synthesize_organic_grain(
    height: int,
    width: int,
    frame_idx: int = 0,
    seed: int = 1337,
    clump_sigma: float = 0.75,
) -> np.ndarray:
    """Deterministic multi-scale Gaussian-clumped monochrome film grain in [-1, 1]."""
    rng = np.random.default_rng(int(seed) + int(frame_idx) * 7919)
    fine = rng.standard_normal((height, width), dtype=np.float32)
    coarse_h = max(1, height // 2)
    coarse_w = max(1, width // 2)
    coarse = rng.standard_normal((coarse_h, coarse_w), dtype=np.float32)
    coarse = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)

    combined = 0.65 * fine + 0.35 * coarse
    if clump_sigma > 0.0:
        combined = cv2.GaussianBlur(combined, (0, 0), sigmaX=clump_sigma, sigmaY=clump_sigma)

    std = float(np.std(combined)) + 1e-6
    return np.clip(combined / (2.5 * std), -1.0, 1.0).astype(np.float32)


def luma_grain_weight(luma: np.ndarray) -> np.ndarray:
    """Bell-shaped luminance response curve for silver-halide film grain.

    Peaks in midtones (0.25..0.75) and smoothly tapers near 0.0 (pure blacks)
    and 1.0 (pure whites) so grain never looks like harsh TV static.
    """
    y = np.clip(luma, 0.0, 1.0)
    # Clamp sin() to >= 0 because float32 sin(pi * 1.0) can be -8.7e-8
    return np.power(np.maximum(np.sin(np.pi * y), 0.0), 1.3).astype(np.float32)


def apply_film_grain(
    rgb_frame: np.ndarray,
    strength: float = 0.16,
    frame_idx: int = 0,
    seed: int = 1337,
    grain_loop_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Apply luma-weighted organic film grain (scanned loop or synthesizer)."""
    x = _to_f32(rgb_frame)
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return x

    h, w = x.shape[:2]
    luma = _luma(x)
    weight = luma_grain_weight(luma)

    if grain_loop_frame is not None:
        g = _to_f32(grain_loop_frame)
        if g.shape[:2] != (h, w):
            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
        if g.ndim == 2:
            g = np.repeat(g[..., np.newaxis], 3, axis=-1)
        # Center around 0.5, scale by strength * luma response
        delta = (g - 0.5) * (weight[..., np.newaxis] * strength * 1.6)
        grain_layer = np.clip(0.5 + delta, 0.0, 1.0)
        return _softlight_blend(x, grain_layer)

    noise = synthesize_organic_grain(h, w, frame_idx=frame_idx, seed=seed)
    # Organic amplitude scaling (subtle photochemical feel)
    delta = noise * weight * (strength * 0.14)
    return np.clip(x + delta[..., np.newaxis], 0.0, 1.0).astype(np.float32)


def apply_optical_vignette(
    rgb_frame: np.ndarray,
    strength: float = 0.22,
    falloff_power: float = 4.0,
) -> np.ndarray:
    """Cosine-fourth natural lens optical vignette."""
    x = _to_f32(rgb_frame)
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return x

    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - (w - 1) * 0.5) / max(w * 0.5, 1.0)
    ny = (yy - (h - 1) * 0.5) / max(h * 0.5, 1.0)
    # Normalize corner radius to theta ~ 0.65 rad for natural lens roll-off
    r = np.sqrt(nx * nx + ny * ny)
    theta = np.clip(r * 0.52, 0.0, np.pi * 0.45)
    cos4 = np.power(np.cos(theta), falloff_power).astype(np.float32)
    mask = 1.0 - strength * (1.0 - cos4)
    return np.clip(x * mask[..., np.newaxis], 0.0, 1.0).astype(np.float32)


def apply_gate_weave(
    rgb_frame: np.ndarray,
    frame_idx: int = 0,
    amplitude_px: float = 0.25,
    seed: int = 1337,
) -> np.ndarray:
    """Subtle +/-amplitude_px organic sub-pixel film gate weave."""
    x = _to_f32(rgb_frame)
    amp = float(np.clip(amplitude_px, 0.0, 1.5))
    if amp <= 0.0:
        return x

    # Smooth pseudo-organic dual-sine + tiny jitter drift
    rng = np.random.default_rng(int(seed) + int(frame_idx) * 3571)
    t = float(frame_idx)
    dx = amp * (0.55 * np.sin(t * 0.73) + 0.30 * np.sin(t * 1.91) + 0.15 * rng.uniform(-1.0, 1.0))
    dy = amp * (0.55 * np.cos(t * 0.61) + 0.30 * np.sin(t * 2.17) + 0.15 * rng.uniform(-1.0, 1.0))

    h, w = x.shape[:2]
    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        x,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    ).astype(np.float32)


def apply_film_optics(
    rgb_frame: np.ndarray,
    *,
    frame_idx: int = 0,
    halation: float = 0.20,
    promist: float = 0.12,
    grain: float = 0.16,
    vignette: float = 0.22,
    gate_weave: float = 0.0,
    seed: int = 1337,
    grain_loop_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the complete optical film physics chain in physically ordered sequence."""
    out = _to_f32(rgb_frame)
    if halation > 0.0:
        out = apply_halation(out, strength=halation)
    if promist > 0.0:
        out = apply_black_pro_mist(out, strength=promist)
    if vignette > 0.0:
        out = apply_optical_vignette(out, strength=vignette)
    if grain > 0.0:
        out = apply_film_grain(
            out,
            strength=grain,
            frame_idx=frame_idx,
            seed=seed,
            grain_loop_frame=grain_loop_frame,
        )
    if gate_weave > 0.0:
        out = apply_gate_weave(out, frame_idx=frame_idx, amplitude_px=gate_weave, seed=seed)
    return out
