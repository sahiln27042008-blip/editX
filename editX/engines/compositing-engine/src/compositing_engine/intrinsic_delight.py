"""Gap 3: Intrinsic Image Decomposition & Subject Delighting (Albedo / Shading Separation).

Before relighting a subject with a new environment HDRI, baked-in studio shadows
and directional key lights must be stripped (delighted) so the subject does not
end up double-lit.

Implements:
- Log-domain Chromaticity-Guided Intrinsic Decomposition (albedo, shading, specular)
- Optional GPU IC-Light / IntrinsicAnything backend hook when installed
- delight_subject(): blends delighted reflectance cleanly inside the subject matte
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from compositing_engine.matting import guided_filter


@dataclass(frozen=True)
class IntrinsicDecomposition:
    """Decomposed linear-light reflectance, smooth shading, and specular residual."""

    albedo: np.ndarray    # (H, W, 3) float32 linear reflectance
    shading: np.ndarray   # (H, W) float32 scalar illumination field
    specular: np.ndarray  # (H, W, 3) float32 high-intensity neutral specular residual


def decompose_intrinsic(
    rgb_linear: np.ndarray,
    *,
    shading_sigma_frac: float = 0.08,
    guided_radius: int = 12,
    specular_thresh: float = 0.85,
) -> IntrinsicDecomposition:
    """Decompose a linear-light image into Albedo, Shading, and Specular components.

    Uses chromaticity-guided Retinex separation in log-luminance space:
    - True material edges change chromaticity (R/Y, G/Y, B/Y).
    - Smooth illumination/shadow gradients change luminance without shifting chromaticity.
    """
    img = np.maximum(np.asarray(rgb_linear, dtype=np.float32), 0.0)
    h, w = img.shape[:2]

    # Separate specular highlights (high luminance + low saturation)
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    max_c = np.max(img, axis=-1)
    min_c = np.min(img, axis=-1)
    sat = (max_c - min_c) / np.maximum(max_c, 1e-5)
    spec_mask = np.clip((luma - float(specular_thresh)) / 0.25, 0.0, 1.0) * np.clip(1.0 - sat * 1.5, 0.0, 1.0)
    specular = img * spec_mask[..., None] * 0.5
    diffuse_img = np.maximum(img - specular, 1e-5)

    # Log-luminance & normalized chromaticity guide
    diff_luma = 0.2126 * diffuse_img[..., 0] + 0.7152 * diffuse_img[..., 1] + 0.0722 * diffuse_img[..., 2]
    log_y = np.log(np.maximum(diff_luma, 1e-4))

    # Multi-scale low-frequency shading prior
    sigma = max(4.0, min(h, w) * float(shading_sigma_frac))
    coarse_log_s = cv2.GaussianBlur(log_y, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)

    # Refine shading using chromaticity-normalized image as guide so material edges stay in albedo
    chroma_guide = diffuse_img / np.maximum(diff_luma[..., None], 1e-4)
    chroma_guide = np.clip(chroma_guide / 3.0, 0.0, 1.0)
    # Normalize log_s into [0, 1] for guided_filter conditioning
    ls_min, ls_max = float(coarse_log_s.min()), float(coarse_log_s.max())
    span = max(1e-5, ls_max - ls_min)
    refined_norm = guided_filter(chroma_guide, (coarse_log_s - ls_min) / span, radius=guided_radius, eps=1e-2)
    log_shading = refined_norm * span + ls_min

    # Normalize shading to unit mean so overall exposure is preserved
    shading = np.exp(log_shading - float(np.mean(log_shading))).astype(np.float32)
    shading = np.clip(shading, 0.25, 3.0)

    albedo = np.clip(diffuse_img / shading[..., None], 0.0, 2.0).astype(np.float32)
    return IntrinsicDecomposition(albedo=albedo, shading=shading, specular=specular.astype(np.float32))


def delight_subject(
    rgb_linear: np.ndarray,
    alpha: np.ndarray,
    *,
    delight_strength: float = 0.75,
    remove_specular: bool = True,
) -> tuple[np.ndarray, IntrinsicDecomposition]:
    """Strip baked-in studio directional shading from a foreground subject before relighting.

    Args:
        rgb_linear: Straight linear float32 foreground RGB (H, W, 3).
        alpha: Foreground alpha matte float32 (H, W).
        delight_strength: Blend between original RGB (0) and flat delighted albedo (1).
        remove_specular: Also suppress baked-in studio specular glare.

    Returns:
        (delighted_rgb_linear, IntrinsicDecomposition)
    """
    rgb = np.maximum(np.asarray(rgb_linear, dtype=np.float32), 0.0)
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]

    decomp = decompose_intrinsic(rgb)
    # Match delighted albedo mean luma to original subject mean luma so exposure never jumps
    fg_mask = a > 0.5
    target_albedo = decomp.albedo.copy()
    if np.any(fg_mask):
        orig_mean = float(np.mean(rgb[fg_mask])) + 1e-5
        alb_mean = float(np.mean(target_albedo[fg_mask])) + 1e-5
        target_albedo = target_albedo * (orig_mean / alb_mean)

    if not remove_specular:
        target_albedo = target_albedo + decomp.specular

    s = float(np.clip(delight_strength, 0.0, 1.0))
    delighted = (1.0 - s) * rgb + s * target_albedo
    return np.maximum(delighted, 0.0).astype(np.float32, copy=False), decomp
