"""Tier 4: ACEScg Scene-Referred Color Pipeline, Filmic RRT+ODT & Optical Lens Distortion.

Provides:
- Exact Bradford-adapted Linear Rec.709/sRGB <-> ACEScg (AP1, D60) 3x3 matrices
- ACES Filmic RRT+ODT tone mapping (Stephen Hill / Krzysztof Narkowicz fitted curve)
- Brown-Conrady radial/tangential optical lens undistort & redistort
- 32-bit float HDR plate archival I/O (EXR when OpenCV EXR is enabled, lossless NPZ fallback)
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

# Bradford-adapted Linear Rec.709/sRGB (D65) -> ACEScg (AP1, D60) 3x3 matrix
_SRGB_TO_ACESCG = np.array(
    [
        [0.613097, 0.339523, 0.047379],
        [0.070194, 0.916354, 0.013452],
        [0.020616, 0.109570, 0.869815],
    ],
    dtype=np.float32,
)

# Inverse: ACEScg (AP1, D60) -> Linear Rec.709/sRGB (D65)
_ACESCG_TO_SRGB = np.linalg.inv(_SRGB_TO_ACESCG).astype(np.float32)


def linear_srgb_to_acescg(rgb_linear: np.ndarray) -> np.ndarray:
    """Convert Linear Rec.709/sRGB float32 RGB (or RGBA) to ACEScg (AP1) scene-linear."""
    arr = np.asarray(rgb_linear, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = linear_srgb_to_acescg(arr[..., :3])
        return np.concatenate([rgb, arr[..., 3:4]], axis=-1)
    return np.einsum("...c,dc->...d", arr, _SRGB_TO_ACESCG).astype(np.float32, copy=False)


def acescg_to_linear_srgb(rgb_acescg: np.ndarray) -> np.ndarray:
    """Convert ACEScg (AP1) scene-linear float32 RGB (or RGBA) back to Linear Rec.709/sRGB."""
    arr = np.asarray(rgb_acescg, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = acescg_to_linear_srgb(arr[..., :3])
        return np.concatenate([rgb, arr[..., 3:4]], axis=-1)
    return np.einsum("...c,dc->...d", arr, _ACESCG_TO_SRGB).astype(np.float32, copy=False)


def aces_filmic_tonemap(
    rgb_acescg: np.ndarray,
    *,
    exposure_ev: float = 0.0,
    input_is_acescg: bool = True,
) -> np.ndarray:
    """Apply ACES Filmic RRT+ODT tone mapping to HDR scene-linear float32 RGB.

    Preserves cinema highlight roll-off on HDR (>1.0) rim lights, sun glows,
    and volumetric light wrap without harsh channel clipping.
    Returns display-referred linear Rec.709/sRGB in [0, 1] (ready for to_srgb/to_rec709).
    """
    arr = np.asarray(rgb_acescg, dtype=np.float32)
    if exposure_ev != 0.0:
        arr = arr * float(2.0 ** exposure_ev)

    x = arr if input_is_acescg else linear_srgb_to_acescg(arr)
    x = np.maximum(x, 0.0)

    # Stephen Hill RRT+ODT rational approximation in AP1 space
    a = x * (x + 0.0245786) - 0.000090537
    b = x * (0.983729 * x + 0.4329510) + 0.238081
    tonemapped_ap1 = np.clip(a / np.maximum(b, 1e-6), 0.0, 1.0)

    # Convert back to linear Rec.709/sRGB display gamut
    out_srgb_lin = acescg_to_linear_srgb(tonemapped_ap1)
    return np.clip(out_srgb_lin, 0.0, 1.0).astype(np.float32, copy=False)


def apply_lens_distortion(
    img: np.ndarray,
    *,
    k1: float = -0.06,
    k2: float = 0.01,
    p1: float = 0.0,
    p2: float = 0.0,
    chromatic_aberration_px: float = 0.0,
) -> np.ndarray:
    """Apply Brown-Conrady optical lens distortion (or undistortion with opposite sign).

    Optionally adds subtle radial lateral chromatic aberration (cinema glass R/B
    fringe scaling) on RGB/RGBA frames.
    """
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    fx = fy = float(max(w, h))

    camera_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.array([k1, k2, p1, p2, 0.0], dtype=np.float64)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - cx) / fx
    yn = (yy - cy) / fy
    r2 = xn * xn + yn * yn
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    map_x = (xd * fx + cx).astype(np.float32)
    map_y = (yd * fy + cy).astype(np.float32)
    _ = (camera_mat, dist_coeffs)  # kept for exact parameter parity

    warped = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if chromatic_aberration_px > 1e-4 and warped.ndim == 3 and warped.shape[2] >= 3:
        scale_r = 1.0 + float(chromatic_aberration_px) / max(w, h)
        scale_b = 1.0 - float(chromatic_aberration_px) / max(w, h)
        mx_r = ((xx - cx) * scale_r + cx).astype(np.float32)
        my_r = ((yy - cy) * scale_r + cy).astype(np.float32)
        mx_b = ((xx - cx) * scale_b + cx).astype(np.float32)
        my_b = ((yy - cy) * scale_b + cy).astype(np.float32)
        out = warped.copy()
        out[..., 0] = cv2.remap(warped[..., 0], mx_r, my_r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[..., 2] = cv2.remap(warped[..., 2], mx_b, my_b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out.astype(np.float32, copy=False)

    return warped.astype(np.float32, copy=False)


def save_float32_plate(img_float32: np.ndarray, out_path: str | Path) -> Path:
    """Save a 32-bit float scene-linear HDR plate (.exr if enabled, else lossless .npz)."""
    arr = np.asarray(img_float32, dtype=np.float32)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if p.suffix.lower() == ".exr":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        try:
            if arr.ndim == 3 and arr.shape[2] == 3:
                bgr = arr[..., ::-1]
            elif arr.ndim == 3 and arr.shape[2] == 4:
                bgr = arr[..., [2, 1, 0, 3]]
            else:
                bgr = arr
            ok = cv2.imwrite(str(p), bgr)
            if ok and p.exists():
                return p
        except cv2.error:
            pass
        # Clean fallback if OpenCV binary was compiled without OpenEXR
        p = p.with_suffix(".npz")

    np.savez_compressed(str(p), data=arr)
    return p


def load_float32_plate(path: str | Path) -> np.ndarray:
    """Load a 32-bit float scene-linear HDR plate (.exr or .npz)."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        return np.load(str(p))["data"].astype(np.float32, copy=False)
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    arr = cv2.imread(str(p), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if arr is None:
        raise FileNotFoundError(f"Could not read float32 plate: {p}")
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr[..., ::-1].copy()
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr[..., [2, 1, 0, 3]].copy()
    return arr
