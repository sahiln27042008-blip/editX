"""Module 3 (Tier 3): Bidirectional Optical-Flow Anti-Flicker Engine.

Supports pluggable optical-flow backends:
  - raft_torch    : PyTorch/torchvision RAFT-Small (GPU/CPU when torch+torchvision present)
  - raft_onnx     : ONNX Runtime RAFT-Small inference
  - dis_cpu       : OpenCV Dense Inverse Search (DIS) — sharper & faster than Farneback on CPU
  - farneback_cpu : Classic Farneback polynomial expansion fallback

Computes forward (t-1 -> t) and backward (t -> t-1) flow with occlusion
consistency gating (||flow_bwd + flow_fwd(x + flow_bwd)|| < thresh) and
motion-adaptive EMA to kill matte buzzing without ghost trails.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import cv2
import numpy as np

from compositing_engine.model_registry import resolve_cached_model

FlowBackendName = Literal["dis_cpu", "farneback_cpu", "raft_onnx", "raft_torch"]


@dataclass(frozen=True)
class TemporalStabilizerConfig:
    """Tuning parameters for bidirectional optical-flow matte stabilization."""

    flow_backend: FlowBackendName = "dis_cpu"
    consistency_thresh_px: float = 1.5
    static_prev_weight: float = 0.78
    fast_prev_weight: float = 0.12
    motion_scale_px: float = 6.0
    pyr_scale: float = 0.5
    levels: int = 3
    winsize: int = 15
    iterations: int = 3
    poly_n: int = 5
    poly_sigma: float = 1.2


@runtime_checkable
class OpticalFlowBackend(Protocol):
    """Protocol for dense optical-flow estimators."""

    name: str

    def compute(self, img1_gray: np.ndarray, img2_gray: np.ndarray) -> np.ndarray:
        """Return (H, W, 2) float32 displacement flow from img1 -> img2."""
        ...


class DISCpuFlowBackend:
    """OpenCV Dense Inverse Search (DIS) optical flow — fast & edge-preserving on CPU."""

    name: str = "dis_cpu"

    def __init__(self) -> None:
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def compute(self, img1_gray: np.ndarray, img2_gray: np.ndarray) -> np.ndarray:
        flow = self._dis.calc(img1_gray, img2_gray, None)
        return flow.astype(np.float32, copy=False)


class FarnebackCpuFlowBackend:
    """Classic Farneback dense optical flow fallback."""

    name: str = "farneback_cpu"

    def __init__(self, cfg: TemporalStabilizerConfig | None = None) -> None:
        self.cfg = cfg or TemporalStabilizerConfig()

    def compute(self, img1_gray: np.ndarray, img2_gray: np.ndarray) -> np.ndarray:
        return cv2.calcOpticalFlowFarneback(
            img1_gray,
            img2_gray,
            None,
            self.cfg.pyr_scale,
            self.cfg.levels,
            self.cfg.winsize,
            self.cfg.iterations,
            self.cfg.poly_n,
            self.cfg.poly_sigma,
            0,
        ).astype(np.float32, copy=False)


class RaftOnnxFlowBackend:
    """ONNX Runtime RAFT-Small dense optical flow with DIS CPU fallback."""

    name: str = "raft_onnx"

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._session = None
        self._fallback = DISCpuFlowBackend()
        resolved = resolve_cached_model("raft_small_onnx", explicit_path=model_path)
        if resolved is not None:
            try:
                import onnxruntime as ort  # type: ignore[import-untyped]

                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if "CUDAExecutionProvider" in ort.get_available_providers()
                    else ["CPUExecutionProvider"]
                )
                self._session = ort.InferenceSession(str(resolved), providers=providers)
            except Exception:
                self._session = None

    def compute(self, img1_gray: np.ndarray, img2_gray: np.ndarray) -> np.ndarray:
        if self._session is not None:
            h, w = img1_gray.shape[:2]
            # Pad to multiples of 8 as required by RAFT
            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            rgb1 = np.repeat(np.pad(img1_gray, ((0, pad_h), (0, pad_w)), mode="edge")[..., None], 3, axis=-1)
            rgb2 = np.repeat(np.pad(img2_gray, ((0, pad_h), (0, pad_w)), mode="edge")[..., None], 3, axis=-1)
            t1 = np.transpose(rgb1.astype(np.float32), (2, 0, 1))[None, ...]
            t2 = np.transpose(rgb2.astype(np.float32), (2, 0, 1))[None, ...]
            ins = self._session.get_inputs()
            out = self._session.run(None, {ins[0].name: t1, ins[1].name: t2})[-1]
            flow = np.transpose(np.squeeze(out, axis=0), (1, 2, 0))[:h, :w, :]
            return flow.astype(np.float32, copy=False)
        return self._fallback.compute(img1_gray, img2_gray)


class RaftTorchFlowBackend:
    """PyTorch torchvision RAFT-Small optical flow (CUDA/CPU) with DIS CPU fallback."""

    name: str = "raft_torch"

    def __init__(self) -> None:
        self._model = None
        self._device = "cpu"
        self._fallback = DISCpuFlowBackend()
        try:
            import torch  # type: ignore[import-not-found]
            from torchvision.models.optical_flow import (  # type: ignore[import-not-found]
                Raft_Small_Weights,
                raft_small,
            )

            if torch.cuda.is_available():  # pragma: no cover - GPU runtime
                self._device = "cuda"
                self._model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(self._device).eval()
        except Exception:
            self._model = None

    def compute(self, img1_gray: np.ndarray, img2_gray: np.ndarray) -> np.ndarray:
        if self._model is not None:  # pragma: no cover - GPU runtime
            import torch  # type: ignore[import-not-found]

            h, w = img1_gray.shape[:2]
            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            g1 = np.pad(img1_gray, ((0, pad_h), (0, pad_w)), mode="edge")
            g2 = np.pad(img2_gray, ((0, pad_h), (0, pad_w)), mode="edge")
            t1 = torch.from_numpy(g1).to(self._device, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)
            t2 = torch.from_numpy(g2).to(self._device, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)
            t1 = t1 / 127.5 - 1.0
            t2 = t2 / 127.5 - 1.0
            with torch.no_grad():
                flow = self._model(t1, t2)[-1][0].permute(1, 2, 0).cpu().numpy()[:h, :w, :]
            return flow.astype(np.float32, copy=False)
        return self._fallback.compute(img1_gray, img2_gray)


def create_flow_backend(
    name: FlowBackendName = "dis_cpu",
    cfg: TemporalStabilizerConfig | None = None,
) -> OpticalFlowBackend:
    """Factory returning a dense optical flow backend."""
    if name == "dis_cpu":
        return DISCpuFlowBackend()
    if name == "farneback_cpu":
        return FarnebackCpuFlowBackend(cfg)
    if name == "raft_onnx":
        return RaftOnnxFlowBackend()
    if name == "raft_torch":
        return RaftTorchFlowBackend()
    raise ValueError(f"Unknown optical flow backend: {name!r}")


def compute_bidirectional_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    cfg: TemporalStabilizerConfig,
    flow_engine: OpticalFlowBackend | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute forward & backward dense optical flow and occlusion consistency mask.

    Returns:
        flow_fwd: (H, W, 2) displacement from prev -> curr
        flow_bwd: (H, W, 2) displacement from curr -> prev
        valid_mask: (H, W) float32 in [0, 1] where 1 = consistent non-occluded flow
    """
    eng = flow_engine or create_flow_backend(cfg.flow_backend, cfg)
    flow_fwd = eng.compute(prev_gray, curr_gray)
    flow_bwd = eng.compute(curr_gray, prev_gray)

    h, w = curr_gray.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )

    map_x = grid_x + flow_bwd[..., 0]
    map_y = grid_y + flow_bwd[..., 1]

    in_bounds = (map_x >= 0.0) & (map_x <= w - 1.0) & (map_y >= 0.0) & (map_y <= h - 1.0)
    fwd_at_prev_x = cv2.remap(
        flow_fwd[..., 0], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    fwd_at_prev_y = cv2.remap(
        flow_fwd[..., 1], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )

    err = np.hypot(flow_bwd[..., 0] + fwd_at_prev_x, flow_bwd[..., 1] + fwd_at_prev_y)
    thresh = max(1e-3, float(cfg.consistency_thresh_px))
    valid = np.where(in_bounds, np.clip(1.0 - (err / thresh) ** 2, 0.0, 1.0), 0.0)
    return flow_fwd, flow_bwd, valid.astype(np.float32, copy=False)


def warp_prev_to_curr(prev_map: np.ndarray, flow_bwd: np.ndarray) -> np.ndarray:
    """Warp a scalar map (alpha or depth) from frame t-1 into frame t using backward flow."""
    h, w = prev_map.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    map_x = grid_x + flow_bwd[..., 0]
    map_y = grid_y + flow_bwd[..., 1]
    return cv2.remap(
        np.asarray(prev_map, dtype=np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


class TemporalStabilizer:
    """Stateful bidirectional optical-flow stabilizer for alpha mattes or depth maps."""

    def __init__(self, config: TemporalStabilizerConfig | None = None) -> None:
        self.config = config or TemporalStabilizerConfig()
        self._flow_engine = create_flow_backend(self.config.flow_backend, self.config)
        self._prev_gray: np.ndarray | None = None
        self._prev_stabilized: np.ndarray | None = None
        self.last_flow_bwd: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_stabilized = None
        self.last_flow_bwd = None

    def update(self, frame_rgb: np.ndarray, raw_map: np.ndarray) -> np.ndarray:
        """Stabilize the current frame's alpha matte (or scalar map) against frame t-1."""
        curr_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        curr_raw = np.clip(np.asarray(raw_map, dtype=np.float32), 0.0, 1.0)

        if self._prev_gray is None or self._prev_stabilized is None:
            self._prev_gray = curr_gray
            self._prev_stabilized = curr_raw.copy()
            self.last_flow_bwd = np.zeros((*curr_gray.shape, 2), dtype=np.float32)
            return curr_raw.copy()

        _, flow_bwd, valid_mask = compute_bidirectional_flow(
            self._prev_gray, curr_gray, self.config, flow_engine=self._flow_engine
        )
        self.last_flow_bwd = flow_bwd
        warped_prev = warp_prev_to_curr(self._prev_stabilized, flow_bwd)

        motion_mag = np.hypot(flow_bwd[..., 0], flow_bwd[..., 1])
        motion_factor = np.exp(-motion_mag / max(1e-3, self.config.motion_scale_px))
        prev_weight = (
            self.config.fast_prev_weight
            + (self.config.static_prev_weight - self.config.fast_prev_weight) * motion_factor
        )
        eff_prev_weight = np.clip(prev_weight * valid_mask, 0.0, 0.95)

        stabilized = eff_prev_weight * warped_prev + (1.0 - eff_prev_weight) * curr_raw
        stabilized = np.clip(stabilized, 0.0, 1.0).astype(np.float32, copy=False)

        self._prev_gray = curr_gray
        self._prev_stabilized = stabilized.copy()
        return stabilized


def stabilize_sequence(
    frames_rgb: list[np.ndarray],
    raw_maps: list[np.ndarray],
    config: TemporalStabilizerConfig | None = None,
) -> list[np.ndarray]:
    """Stabilize an entire sequence of mattes/maps deterministically."""
    if len(frames_rgb) != len(raw_maps):
        raise ValueError("frames_rgb and raw_maps must have identical lengths")
    stab = TemporalStabilizer(config=config)
    return [stab.update(fr, m) for fr, m in zip(frames_rgb, raw_maps)]
