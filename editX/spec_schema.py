"""Declarative Pydantic v2 specification schema for editx_runner (`spec.json`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ShotSpec(BaseModel):
    """Single editorial shot in the master timeline."""

    source: str | None = None
    source_type: Literal["video", "props_3d"] = "video"
    scene_spec: dict[str, Any] | None = None
    scene_spec_path: str | None = None
    in_sec: float = Field(0.0, ge=0.0)
    out_sec: float | None = Field(default=None, gt=0.0)
    speed: float = Field(1.0, gt=0.1, le=8.0)
    camera_rig: str = "static"
    cut_shake: float = Field(0.0, ge=0.0, le=1.0)
    rack_focus_out: float = Field(0.0, ge=0.0, le=1.0)
    allow_edge_fill: bool = False
    subject_bbox: tuple[int, int, int, int] | None = None

    @model_validator(mode="after")
    def _validate_range(self) -> "ShotSpec":
        if self.out_sec is not None and self.out_sec <= self.in_sec:
            raise ValueError(f"Shot out_sec ({self.out_sec}) must be > in_sec ({self.in_sec})")
        if self.source_type == "props_3d":
            if self.source is None and self.scene_spec is None and self.scene_spec_path is None:
                raise ValueError("props_3d shots require source, scene_spec, or scene_spec_path")
        elif self.source is None:
            raise ValueError("video shots require source")
        return self


class CompositeSpec(BaseModel):
    """Hero-shot compositing directive (e.g., text-behind-subject)."""

    shot_index: int = Field(..., ge=0)
    mode: Literal["text_behind_subject", "foreground_cutout"] = "text_behind_subject"
    title: str = ""
    eyebrow: str = ""
    rim_color_rgb: tuple[int, int, int] = (245, 197, 66)
    rim_angle_deg: float = 45.0
    light_wrap_strength: float = Field(0.32, ge=0.0, le=1.0)
    text_color_rgb: tuple[int, int, int] = (248, 250, 252)
    start_offset_sec: float = Field(0.0, ge=0.0)
    end_offset_sec: float | None = Field(default=None, gt=0.0)


class HudSpec(BaseModel):
    """Timed HUD callout box with adaptive WCAG contrast scrim."""

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    label: str
    value: str
    preferred_region: Literal["top_left", "top_right", "bottom_left", "bottom_right", "center_top"] = "bottom_left"
    fade_sec: float = Field(0.15, ge=0.05, le=0.5)

    @model_validator(mode="after")
    def _validate_window(self) -> "HudSpec":
        if self.end_sec <= self.start_sec:
            raise ValueError(f"HUD end_sec ({self.end_sec}) must be > start_sec ({self.start_sec})")
        return self


class LookdevSpec(BaseModel):
    """Creative color grading & film optics specification."""

    preset: str = "fern_obsidian"
    halation: float = Field(0.18, ge=0.0, le=1.0)
    promist: float = Field(0.12, ge=0.0, le=1.0)
    vignette: float = Field(0.22, ge=0.0, le=1.0)
    grain_opacity: float = Field(0.08, ge=0.0, le=0.5)
    bit_depth: Literal[8, 10] = 8
    proxy_scale: float = Field(0.5, ge=0.25, le=1.0)
    lut_strength: float = Field(1.0, ge=0.0, le=1.0)
    fade_out_tail_sec: float = Field(0.35, ge=0.0, le=3.0)


class FoleyAutomationPoint(BaseModel):
    time_ms: float = Field(..., ge=0.0)
    gain_db: float = 0.0
    pitch_semitones: float = 0.0


class FoleyBedSpec(BaseModel):
    """Continuous domain-specific Foley/mechanical bed."""

    id: str
    kind: Literal[
        "engine_v12_w16_rumble",
        "highway_passby_doppler",
        "mechanical_ticks",
        "crowd_murmur",
        "wav_loop",
    ] = "engine_v12_w16_rumble"
    wav_path: str | None = None
    gain_db: float = -12.0
    start_ms: float = Field(0.0, ge=0.0)
    end_ms: float | None = Field(default=None, gt=0.0)
    automation: list[FoleyAutomationPoint] = Field(default_factory=list)


class AudioSpec(BaseModel):
    """Audio mastering & Foley bed configuration."""

    vo_path: str | None = None
    vo_target_fit: Literal["pad", "fit_tempo"] = "pad"
    ambience_bed: str | None = None
    foley_beds: list[FoleyBedSpec] = Field(default_factory=list)
    sfx_events: list[dict[str, Any]] = Field(default_factory=list)
    target_lufs: float = Field(-14.0, ge=-24.0, le=-6.0)
    true_peak_db: float = Field(-1.0, ge=-6.0, le=-0.1)


class EditXSpec(BaseModel):
    """Top-level declarative specification for a complete editX render job."""

    target_resolution: tuple[int, int] = (1080, 1920)
    fps: float = Field(30.0, gt=0.0, le=120.0)
    duration_sec: float = Field(..., gt=0.0)
    shots: list[ShotSpec] = Field(..., min_length=1)
    composites: list[CompositeSpec] = Field(default_factory=list)
    huds: list[HudSpec] = Field(default_factory=list)
    lookdev: LookdevSpec = Field(default_factory=LookdevSpec)
    audio: AudioSpec = Field(default_factory=AudioSpec)
    max_workers: int = Field(4, ge=1, le=16)
    qa_dir: str | None = None

    @model_validator(mode="after")
    def _validate_shot_refs(self) -> "EditXSpec":
        for comp in self.composites:
            if comp.shot_index >= len(self.shots):
                raise ValueError(
                    f"Composite references shot_index={comp.shot_index}, "
                    f"but only {len(self.shots)} shots are defined."
                )
        w, h = self.target_resolution
        if w < 64 or h < 64:
            raise ValueError(f"target_resolution too small: {self.target_resolution}")
        return self

    @classmethod
    def from_json_file(cls, path: str | Path) -> "EditXSpec":
        p = Path(path)
        return cls.model_validate_json(p.read_text(encoding="utf-8-sig"))
