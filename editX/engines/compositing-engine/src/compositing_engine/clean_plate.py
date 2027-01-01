"""Module 8: Clean Plate Synthesis & Mask-Driven Inpainting Utility.

Builds static/stabilized clean plates via temporal median or percentile
aggregation across video frames and removes stray logos/watermarks/distractions
via Telea or Navier-Stokes inpainting.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

CleanPlateMethod = Literal["median", "percentile"]
InpaintMethod = Literal["telea", "ns"]


def _align_to_reference(frame_rgb: np.ndarray, ref_gray: np.ndarray) -> np.ndarray:
    """Align a frame to ref_gray via Euclidean ECC warp for handheld clean-plate shots."""
    curr_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    warp_mat = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)
    try:
        cv2.findTransformECC(ref_gray, curr_gray, warp_mat, cv2.MOTION_EUCLIDEAN, criteria)
        h, w = ref_gray.shape[:2]
        return cv2.warpAffine(
            frame_rgb,
            warp_mat,
            (w, h),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except cv2.error:
        return frame_rgb


def build_clean_plate(
    frames_rgb: list[np.ndarray],
    *,
    method: CleanPlateMethod = "median",
    percentile: float = 50.0,
    align: bool = False,
    max_samples: int = 60,
) -> np.ndarray:
    """Synthesize a clean background plate via temporal median/percentile aggregation."""
    if not frames_rgb:
        raise ValueError("frames_rgb cannot be empty")
    if len(frames_rgb) == 1:
        return frames_rgb[0].copy()

    # Subsample evenly if shot is very long to keep memory lean on CPU runners
    if len(frames_rgb) > max_samples:
        indices = np.linspace(0, len(frames_rgb) - 1, max_samples, dtype=int)
        selected = [frames_rgb[i] for i in indices]
    else:
        selected = list(frames_rgb)

    if align:
        ref_gray = cv2.cvtColor(selected[0], cv2.COLOR_RGB2GRAY)
        selected = [selected[0]] + [_align_to_reference(fr, ref_gray) for fr in selected[1:]]

    stack = np.stack(selected, axis=0)
    if method == "median":
        plate = np.median(stack, axis=0)
    elif method == "percentile":
        plate = np.percentile(stack, float(np.clip(percentile, 0.0, 100.0)), axis=0)
    else:
        raise ValueError(f"Unknown clean plate method: {method!r}")

    return np.rint(np.clip(plate, 0.0, 255.0)).astype(np.uint8)


def inpaint_mask(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    method: InpaintMethod = "telea",
    radius: int = 5,
    dilate_px: int = 1,
) -> np.ndarray:
    """Remove masked distractions/logos/watermarks via Telea or Navier-Stokes inpainting."""
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    mask_u8 = (m > (0.5 if m.dtype.kind == "f" else 127)).astype(np.uint8) * 255
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask_u8 = cv2.dilate(mask_u8, k)

    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(bgr, mask_u8, float(max(1, radius)), flag)
    return cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
