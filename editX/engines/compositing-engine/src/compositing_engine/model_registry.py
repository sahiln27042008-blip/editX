"""Tier 3 Neural Model Registry & Cache Resolver for editX compositing-engine.

Defines canonical Tier 3 documentary/cinema model specifications (MatAnyone, RVM,
BiRefNet, SAM2, ViTMatte, Depth Anything V2, Video Depth Anything, RAFT-Small)
and resolves local cached weights without forcing network downloads in offline CI.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a Tier 3 neural matting, depth, or optical-flow model."""

    key: str
    task: str  # "matting" | "depth" | "optical_flow" | "inpainting"
    runtime: str  # "onnx" | "torch"
    repo_id: str
    filename: str
    input_size: int
    tier: str = "tier3"
    sha256: str | None = None


TIER3_MODEL_REGISTRY: dict[str, ModelSpec] = {
    "rvm_mobilenetv3": ModelSpec(
        key="rvm_mobilenetv3",
        task="matting",
        runtime="torch",
        repo_id="PeterL1n/RobustVideoMatting",
        filename="rvm_mobilenetv3_fp32.torchscript",
        input_size=512,
    ),
    "matanyone": ModelSpec(
        key="matanyone",
        task="matting",
        runtime="torch",
        repo_id="PeiqingYang/MatAnyone",
        filename="matanyone.pth",
        input_size=768,
    ),
    "birefnet": ModelSpec(
        key="birefnet",
        task="matting",
        runtime="torch",
        repo_id="ZhengPeng7/BiRefNet",
        filename="model.safetensors",
        input_size=1024,
    ),
    "sam2_hiera_small": ModelSpec(
        key="sam2_hiera_small",
        task="matting",
        runtime="torch",
        repo_id="facebook/sam2-hiera-small",
        filename="sam2_hiera_small.pt",
        input_size=1024,
    ),
    "vitmatte_small": ModelSpec(
        key="vitmatte_small",
        task="matting",
        runtime="torch",
        repo_id="hustvl/vitmatte-small-composition-1k",
        filename="model.safetensors",
        input_size=512,
    ),
    "modnet_onnx": ModelSpec(
        key="modnet_onnx",
        task="matting",
        runtime="onnx",
        repo_id="editx-models/modnet-photographic",
        filename="modnet_photographic_portrait_matting.onnx",
        input_size=512,
    ),
    "depth_anything_v2_small_onnx": ModelSpec(
        key="depth_anything_v2_small_onnx",
        task="depth",
        runtime="onnx",
        repo_id="onnx-community/depth-anything-v2-small",
        filename="model.onnx",
        input_size=518,
    ),
    "video_depth_anything": ModelSpec(
        key="video_depth_anything",
        task="depth",
        runtime="torch",
        repo_id="depth-anything/Video-Depth-Anything-Small",
        filename="video_depth_anything_vits.pth",
        input_size=518,
    ),
    "raft_small_onnx": ModelSpec(
        key="raft_small_onnx",
        task="optical_flow",
        runtime="onnx",
        repo_id="editx-models/raft-small",
        filename="raft_small.onnx",
        input_size=512,
    ),
}


def get_model_cache_dir() -> Path:
    """Return local cache directory for neural model weights."""
    env = os.environ.get("EDITX_MODEL_CACHE")
    base = Path(env) if env else Path.home() / ".cache" / "editx_comp_models"
    return base


def resolve_cached_model(key: str, explicit_path: str | Path | None = None) -> Path | None:
    """Resolve a model file path if present locally (never downloads implicitly)."""
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.exists() else None
    spec = TIER3_MODEL_REGISTRY.get(key)
    if spec is None:
        return None
    candidate = get_model_cache_dir() / spec.key / spec.filename
    return candidate if candidate.exists() else None


def verify_file_sha256(path: str | Path, expected_sha256: str) -> bool:
    """Verify integrity of a downloaded model checkpoint."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.lower()
