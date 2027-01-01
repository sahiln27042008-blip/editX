"""Hybrid Render Orchestrator: FFmpeg + Remotion transparent overlay pipeline."""

from .schema import (
    AspectBarsConfig,
    AudioBuses,
    AudioConfig,
    BaseTrack,
    CameraKeyframe,
    PipTrack,
    PostFxConfig,
    ProjectConfig,
    Rect,
    RemotionOverlay,
    TimelineManifest,
    TransitionSpec,
    load_manifest,
)

__all__ = [
    "AspectBarsConfig",
    "AudioBuses",
    "AudioConfig",
    "BaseTrack",
    "CameraKeyframe",
    "PipTrack",
    "PostFxConfig",
    "ProjectConfig",
    "Rect",
    "RemotionOverlay",
    "TimelineManifest",
    "TransitionSpec",
    "load_manifest",
]

__version__ = "0.1.0"
