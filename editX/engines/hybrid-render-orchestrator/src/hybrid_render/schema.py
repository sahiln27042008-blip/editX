"""Pydantic v2 schema and validation contracts for timeline.json manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BlendMode = Literal["normal", "screen", "multiply", "overlay"]
AlphaFormat = Literal["prores4444", "vp9_alpha"]
VideoCodec = Literal["libx264", "h264_nvenc"]


class CameraKeyframe(BaseModel):
    """Single timestamp- or frame-indexed camera state shared with Python/OpenCV and Remotion."""

    model_config = ConfigDict(extra="allow")

    t_sec: float | None = Field(default=None, ge=0.0)
    frame: int | None = Field(default=None, ge=0)
    x: float = 0.0
    y: float = 0.0
    zoom: float = Field(default=1.0, gt=0.0)
    rotation: float = 0.0
    homography: list[list[float]] | list[float] | None = None

    @model_validator(mode="after")
    def _validate_index(self) -> CameraKeyframe:
        if self.t_sec is None and self.frame is None:
            raise ValueError("CameraKeyframe must specify at least one of 't_sec' or 'frame'.")
        return self


class AspectBarsConfig(BaseModel):
    """Optional letterbox/pillarbox aspect bars applied before final encoding."""

    model_config = ConfigDict(extra="forbid")

    ratio: float | None = Field(
        default=None,
        gt=0.0,
        description="Target display aspect ratio (e.g., 2.39 for CinemaScope letterbox bars).",
    )
    top: int = Field(default=0, ge=0)
    bottom: int = Field(default=0, ge=0)
    left: int = Field(default=0, ge=0)
    right: int = Field(default=0, ge=0)
    color: str = Field(default="black")

    @model_validator(mode="after")
    def _validate_spec(self) -> AspectBarsConfig:
        has_edges = any(v > 0 for v in (self.top, self.bottom, self.left, self.right))
        if self.ratio is None and not has_edges:
            raise ValueError(
                "aspect_bars must specify either a positive 'ratio' or non-zero edge sizes."
            )
        return self


class ProjectConfig(BaseModel):
    """Global output geometry, frame rate, encoding, and target path."""

    model_config = ConfigDict(extra="forbid")

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0.0)
    aspect_bars: AspectBarsConfig | float | None = None
    output_path: str = Field(min_length=1)
    codec: VideoCodec = "libx264"
    crf: int = Field(default=18, ge=0, le=51)
    preset: str = Field(default="medium")
    audio_bitrate: str = Field(default="192k")
    audio_sample_rate: int = Field(default=48000, gt=0)

    @field_validator("width", "height")
    @classmethod
    def _must_be_even(cls, value: int) -> int:
        if value % 2 != 0:
            raise ValueError(f"Dimension must be even for yuv420p encoding, got {value}.")
        return value

    @field_validator("aspect_bars")
    @classmethod
    def _normalize_aspect_bars(
        cls, value: AspectBarsConfig | float | None
    ) -> AspectBarsConfig | None:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return AspectBarsConfig(ratio=float(value))
        return value


class TransitionSpec(BaseModel):
    """Declarative transition metadata emitted by the upstream layout module."""

    model_config = ConfigDict(extra="allow")

    type: str = Field(default="fade", min_length=1)
    duration_sec: float = Field(default=0.0, ge=0.0)


class BaseTrack(BaseModel):
    """Primary video clip on the timeline (raw, OpenCV camera-moved, or pre-rendered 3D clip)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    src: str = Field(min_length=1)
    in_sec: float = Field(default=0.0, ge=0.0)
    out_sec: float = Field(gt=0.0)
    timeline_start_sec: float = Field(default=0.0, ge=0.0)
    transition_in: TransitionSpec | None = None
    camera_keyframes: str | dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_trim(self) -> BaseTrack:
        if self.out_sec <= self.in_sec:
            raise ValueError(
                f"BaseTrack '{self.id}': out_sec ({self.out_sec}) must be greater than in_sec ({self.in_sec})."
            )
        return self

    @property
    def duration_sec(self) -> float:
        return self.out_sec - self.in_sec

    @property
    def timeline_end_sec(self) -> float:
        return self.timeline_start_sec + self.duration_sec


class Rect(BaseModel):
    """Pixel-space placement rectangle on the output canvas."""

    model_config = ConfigDict(extra="forbid")

    x: int
    y: int
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class PipTrack(BaseModel):
    """Picture-in-picture video overlay composited directly inside FFmpeg."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    src: str = Field(min_length=1)
    rect: Rect
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    in_sec: float = Field(default=0.0, ge=0.0)
    z_index: int = 10
    blend_mode: BlendMode = "normal"

    @model_validator(mode="after")
    def _validate_range(self) -> PipTrack:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"PipTrack '{self.id}': end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})."
            )
        return self

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


class RemotionOverlay(BaseModel):
    """Transparent alpha overlay clip rendered exclusively via Remotion for its active window."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    entry_point: str = Field(min_length=1)
    composition_id: str = Field(min_length=1)
    props: dict[str, Any] = Field(default_factory=dict)
    start_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    z_index: int = 20
    alpha_format: AlphaFormat = "prores4444"
    rect: Rect | None = None

    @property
    def end_sec(self) -> float:
        return self.start_sec + self.duration_sec


class AudioBuses(BaseModel):
    """Fallback peak-aligned stem buses when master_audio is not pre-rendered."""

    model_config = ConfigDict(extra="forbid")

    voice: str | None = None
    sfx: str | None = None
    ambience: str | None = None

    @model_validator(mode="after")
    def _validate_non_empty(self) -> AudioBuses:
        if not any((self.voice, self.sfx, self.ambience)):
            raise ValueError("AudioBuses must specify at least one of 'voice', 'sfx', or 'ambience'.")
        return self

    def active_paths(self) -> list[tuple[str, str]]:
        result: list[tuple[str, str]] = []
        for name in ("voice", "sfx", "ambience"):
            val = getattr(self, name)
            if val:
                result.append((name, val))
        return result


class AudioConfig(BaseModel):
    """Audio muxing/mixing specification; never processed inside Chromium."""

    model_config = ConfigDict(extra="forbid")

    master_audio: str | None = None
    buses: AudioBuses | None = None
    audio_offset_sec: float = 0.0
    normalize: bool | None = Field(
        default=None,
        description=(
            "Override loudnorm behavior. None = skip loudnorm for pre-mastered master_audio "
            "and apply loudnorm=I=-14:TP=-1.0:LRA=11 when mixing buses."
        ),
    )

    @model_validator(mode="after")
    def _validate_exclusive_sources(self) -> AudioConfig:
        if self.master_audio is not None and self.buses is not None:
            raise ValueError("Specify either 'master_audio' or 'buses', not both.")
        return self

    @property
    def should_normalize(self) -> bool:
        if self.normalize is not None:
            return self.normalize
        # Pre-mixed master_audio is already normalized (~ -14 LUFS, -1.0 dBTP).
        return self.buses is not None


class PostFxConfig(BaseModel):
    """Reserved no-op hook before final FFmpeg encoding for future LUT/grain/grading chains."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    ffmpeg_vf: str | None = None

    @model_validator(mode="after")
    def _validate_hook(self) -> PostFxConfig:
        if self.enabled and (not self.ffmpeg_vf or not self.ffmpeg_vf.strip()):
            raise ValueError("post_fx.enabled is true, but post_fx.ffmpeg_vf is empty.")
        return self


class TimelineManifest(BaseModel):
    """Root timeline.json contract driving the hybrid FFmpeg + Remotion orchestrator."""

    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig
    base_tracks: list[BaseTrack] = Field(min_length=1)
    pip_tracks: list[PipTrack] = Field(default_factory=list)
    remotion_overlays: list[RemotionOverlay] = Field(default_factory=list)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    post_fx: PostFxConfig = Field(default_factory=PostFxConfig)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> TimelineManifest:
        seen: set[str] = set()
        for group in (self.base_tracks, self.pip_tracks, self.remotion_overlays):
            for item in group:
                if item.id in seen:
                    raise ValueError(f"Duplicate track/overlay id '{item.id}' in timeline manifest.")
                seen.add(item.id)
        return self

    @property
    def total_duration_sec(self) -> float:
        return max(track.timeline_end_sec for track in self.base_tracks)


def resolve_camera_keyframes_verbatim(
    keyframes: str | dict[str, Any] | None,
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Return camera_keyframes verbatim as a JSON dict, loading from disk if a path is given."""
    if keyframes is None:
        return None
    if isinstance(keyframes, dict):
        return keyframes
    path = Path(keyframes)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"camera_keyframes file '{path}' must contain a JSON object.")
    return data


def load_manifest(path: str | Path) -> TimelineManifest:
    """Load and validate a timeline.json file from disk."""
    manifest_path = Path(path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return TimelineManifest.model_validate(raw)
