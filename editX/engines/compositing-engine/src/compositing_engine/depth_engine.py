"""Module 6: Shot-Normalized, Edge-Aligned Depth & Z-Slicing.

Convention (consumed by engines/camera/):
    1.0 (8-bit 255 / 16-bit 65535) = nearest foreground
    0.0 (8-bit 0   / 16-bit 0)     = farthest background

Includes DepthBackend protocol (depth_anything_v2_onnx, depth_anything_v2_torch,
focus_edge_fallback), RGB-guided joint upsampling, shot-level p2..p98 calibration
with optical-flow temporal anti-pump, Z-depth plane slicing, and surface normal
estimation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from compositing_engine.matting import guided_filter
from compositing_engine.temporal_stabilizer import TemporalStabilizer, TemporalStabilizerConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DepthCalibrationMeta:
    """Global shot-level depth calibration bounds."""

    p_low_raw: float
    p_high_raw: float
    low_percentile: float = 2.0
    high_percentile: float = 98.0
    convention: str = "255_near_0_far"


@runtime_checkable
class DepthBackend(Protocol):
    """Protocol implemented by all monocular depth backends."""

    name: str

    def predict_depth(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Return raw relative depth float32 (H, W) where larger = nearer."""
        ...


class FocusEdgeDepthFallback:
    """Deterministic offline depth fallback combining sharpness, contrast, and ground prior."""

    name: str = "focus_edge_fallback"

    def predict_depth(self, frame_rgb: np.ndarray) -> np.ndarray:
        h, w = frame_rgb.shape[:2]
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        # Local focus / high-frequency detail energy
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        focus = cv2.GaussianBlur(lap, (0, 0), sigmaX=max(3.0, min(h, w) * 0.04))
        focus = focus / (float(focus.max()) + 1e-6)

        # Border-contrast foreground salience
        border = np.concatenate(
            [frame_rgb[0, :], frame_rgb[-1, :], frame_rgb[:, 0], frame_rgb[:, -1]], axis=0
        ).astype(np.float32)
        bg_med = np.median(border, axis=0)
        sal = np.linalg.norm(frame_rgb.astype(np.float32) - bg_med, axis=-1)
        sal = cv2.GaussianBlur(sal, (0, 0), sigmaX=max(2.0, min(h, w) * 0.02))
        sal = sal / (float(sal.max()) + 1e-6)

        # Vertical ground-plane prior (bottom of frame is closer)
        y_prior = np.linspace(0.1, 0.9, h, dtype=np.float32)[:, None]
        y_prior = np.broadcast_to(y_prior, (h, w))

        raw = 0.45 * sal + 0.30 * focus + 0.25 * y_prior
        return raw.astype(np.float32, copy=False)


class DepthAnythingV2OnnxBackend:
    """Depth Anything V2 Small ONNX backend (CPU/GPU) with clean offline fallback."""

    name: str = "depth_anything_v2_onnx"

    def __init__(self, model_path: str | Path | None = None, input_size: int = 518) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.input_size = int(input_size)
        self._session = None
        self._fallback = FocusEdgeDepthFallback()

        if self.model_path is not None and self.model_path.exists():
            try:
                import onnxruntime as ort  # type: ignore[import-untyped]

                avail = ort.get_available_providers()
                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if "CUDAExecutionProvider" in avail
                    else ["CPUExecutionProvider"]
                )
                self._session = ort.InferenceSession(str(self.model_path), providers=providers)
            except Exception as exc:  # pragma: no cover - optional runtime
                logger.warning("Failed to load Depth Anything V2 ONNX %s: %s", self.model_path, exc)

    def predict_depth(self, frame_rgb: np.ndarray) -> np.ndarray:
        if self._session is not None:
            h, w = frame_rgb.shape[:2]
            resized = cv2.resize(
                frame_rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_CUBIC
            )
            inp = resized.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            inp = np.transpose((inp - mean) / std, (2, 0, 1))[None, ...]
            input_name = self._session.get_inputs()[0].name
            out = self._session.run(None, {input_name: inp})[0]
            depth = np.squeeze(out).astype(np.float32)
            return cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return self._fallback.predict_depth(frame_rgb)


class DepthAnythingV2TorchBackend:
    """High-resolution PyTorch/CUDA Depth Anything V2 backend (Kaggle/Colab)."""

    name: str = "depth_anything_v2_torch"

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf") -> None:
        self.model_id = model_id
        self._pipe = None
        self._fallback = FocusEdgeDepthFallback()
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():  # pragma: no cover - GPU runtime
                from transformers import pipeline  # type: ignore[import-not-found]

                self._pipe = pipeline("depth-estimation", model=self.model_id, device=0)
        except Exception:
            self._pipe = None

    def predict_depth(self, frame_rgb: np.ndarray) -> np.ndarray:
        if self._pipe is not None:  # pragma: no cover - GPU runtime
            from PIL import Image

            pil_img = Image.fromarray(frame_rgb)
            pred = self._pipe(pil_img)["predicted_depth"]
            arr = pred.squeeze().detach().cpu().numpy().astype(np.float32)
            h, w = frame_rgb.shape[:2]
            return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        return self._fallback.predict_depth(frame_rgb)


def create_depth_backend(
    backend: str = "depth_anything_v2_onnx",
    *,
    model_path: str | Path | None = None,
) -> DepthBackend:
    """Factory returning a concrete DepthBackend instance."""
    key = backend.strip().lower()
    if key == "depth_anything_v2_onnx":
        return DepthAnythingV2OnnxBackend(model_path=model_path)
    if key == "depth_anything_v2_torch":
        return DepthAnythingV2TorchBackend()
    if key == "focus_edge_fallback":
        return FocusEdgeDepthFallback()
    raise ValueError(
        f"Unknown depth backend {backend!r}. "
        "Choose from: depth_anything_v2_onnx, depth_anything_v2_torch, focus_edge_fallback"
    )


def guided_depth_upsample(
    frame_rgb: np.ndarray,
    coarse_depth: np.ndarray,
    *,
    radius: int = 8,
    eps: float = 1e-3,
) -> np.ndarray:
    """Snap coarse neural depth sharply to full-resolution RGB object edges."""
    h, w = frame_rgb.shape[:2]
    d = np.asarray(coarse_depth, dtype=np.float32)
    if d.shape[:2] != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    # Normalize temporarily for numerical conditioning in guided filter, then restore scale
    d_min = float(d.min())
    d_max = float(d.max())
    span = d_max - d_min
    if span < 1e-6:
        return d.copy()
    d_norm = (d - d_min) / span
    refined_norm = guided_filter(frame_rgb, d_norm, radius=radius, eps=eps)
    return (refined_norm * span + d_min).astype(np.float32, copy=False)


def estimate_shot_depth(
    frames_rgb: list[np.ndarray],
    backend: DepthBackend | None = None,
    *,
    guided_upsample: bool = True,
    temporal_stabilize: bool = True,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
    sample_stride: int = 1,
) -> tuple[list[np.ndarray], DepthCalibrationMeta]:
    """Extract shot-normalized, edge-aligned, anti-pump depth sequence.

    Locks global p2..p98 bounds across the shot (never per-frame min/max) so
    downstream camera parallax, rack focus, and volumetric fog never pump.

    Returns:
        (normalized_depths_0_to_1, calibration_meta)
    """
    if not frames_rgb:
        raise ValueError("frames_rgb cannot be empty")
    eng = backend or FocusEdgeDepthFallback()

    raw_depths: list[np.ndarray] = []
    for fr in frames_rgb:
        d = eng.predict_depth(fr)
        if guided_upsample:
            d = guided_depth_upsample(fr, d)
        raw_depths.append(d)

    # Shot-level global percentile calibration across sampled frames
    stride = max(1, int(sample_stride))
    sampled = np.concatenate([d.ravel() for d in raw_depths[::stride]])
    p_low = float(np.percentile(sampled, low_percentile))
    p_high = float(np.percentile(sampled, high_percentile))
    span = max(1e-6, p_high - p_low)

    norm_depths = [
        np.clip((d - p_low) / span, 0.0, 1.0).astype(np.float32, copy=False) for d in raw_depths
    ]

    if temporal_stabilize and len(norm_depths) > 1:
        stab = TemporalStabilizer(
            TemporalStabilizerConfig(
                consistency_thresh_px=1.8,
                static_prev_weight=0.72,
                fast_prev_weight=0.18,
                motion_scale_px=6.0,
            )
        )
        norm_depths = [stab.update(fr, d) for fr, d in zip(frames_rgb, norm_depths)]

    meta = DepthCalibrationMeta(
        p_low_raw=p_low,
        p_high_raw=p_high,
        low_percentile=low_percentile,
        high_percentile=high_percentile,
    )
    return norm_depths, meta


def slice_depth_band(
    depth: np.ndarray,
    z_near: float | None = None,
    z_far: float | None = None,
    *,
    z_min: float | None = None,
    z_max: float | None = None,
    falloff: float = 0.08,
) -> np.ndarray:
    """Extract a soft feathered Z-depth band matte in [0, 1].

    Supports either (z_near, z_far) or (z_min, z_max). Internally orders bounds
    so [low, high] is always valid regardless of argument order.
    """
    a = z_min if z_min is not None else (z_far if z_far is not None else 0.0)
    b = z_max if z_max is not None else (z_near if z_near is not None else 1.0)
    lo, hi = (float(min(a, b)), float(max(a, b)))

    d = np.clip(np.asarray(depth, dtype=np.float32), 0.0, 1.0)
    f = max(1e-5, float(falloff))

    def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    if lo <= 0.0:
        low_ramp = np.ones_like(d, dtype=np.float32)
    else:
        low_ramp = smoothstep(lo - f, lo + f, d)

    if hi >= 1.0:
        high_ramp = np.ones_like(d, dtype=np.float32)
    else:
        high_ramp = 1.0 - smoothstep(hi - f, hi + f, d)

    return np.clip(low_ramp * high_ramp, 0.0, 1.0).astype(np.float32, copy=False)


def depth_to_normals(
    depth: np.ndarray,
    *,
    strength: float = 4.0,
    smooth_sigma: float = 1.5,
) -> np.ndarray:
    """Estimate smooth unit surface normal map (nx, ny, nz) from depth gradients."""
    d = np.asarray(depth, dtype=np.float32)
    if smooth_sigma > 0.0:
        d = cv2.GaussianBlur(d, (0, 0), sigmaX=float(smooth_sigma), borderType=cv2.BORDER_REFLECT)

    dz_dx = cv2.Scharr(d, cv2.CV_32F, 1, 0, scale=1.0 / 32.0) * float(strength)
    dz_dy = cv2.Scharr(d, cv2.CV_32F, 0, 1, scale=1.0 / 32.0) * float(strength)

    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(d, dtype=np.float32)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    return np.stack([nx / norm, ny / norm, nz / norm], axis=-1).astype(np.float32, copy=False)


def save_depth_png16_sequence(depths: list[np.ndarray], out_dir: str | Path) -> list[Path]:
    """Write optional 16-bit lossless grayscale PNG depth sequence (65535=near, 0=far)."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, d in enumerate(depths):
        arr16 = np.rint(np.clip(d, 0.0, 1.0) * 65535.0).astype(np.uint16)
        p = dest / f"depth_{idx:06d}.png"
        cv2.imwrite(str(p), arr16)
        paths.append(p)
    return paths
