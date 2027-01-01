from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


ROOMS = (
    "ROOM_void_spotlight",
    "ROOM_interrogation_desk",
    "ROOM_server_corridor",
    "ROOM_evidence_board",
)
SHADERS = (
    "MAT_Fern_Silhouette_RedRim",
    "MAT_Fern_Clay_Spotlight",
    "MAT_Fern_Wire_Data",
)
ACTIONS = (
    "idle_breathing",
    "desk_typing",
    "standing_look_up",
    "slow_walk_forward",
    "interrogation_seated",
    "pointing_board",
    "head_turn_camera",
    "arms_crossed",
    "reading_document",
    "pacing_slow",
)
CAMERA_PRESETS = (
    "slow_push_in",
    "slow_pull_out",
    "orbital_arc_left",
    "low_angle_hero",
    "over_shoulder_desk",
)


class SubjectSpec(BaseModel):
    enabled: bool = True
    anchor: str = "ANCHOR_CENTER"
    material: Literal[
        "MAT_Fern_Silhouette_RedRim",
        "MAT_Fern_Clay_Spotlight",
        "MAT_Fern_Wire_Data",
    ] = "MAT_Fern_Silhouette_RedRim"
    action: Literal[
        "idle_breathing",
        "desk_typing",
        "standing_look_up",
        "slow_walk_forward",
        "interrogation_seated",
        "pointing_board",
        "head_turn_camera",
        "arms_crossed",
        "reading_document",
        "pacing_slow",
    ] = "idle_breathing"
    yaw_deg: float = 0.0


class GlbPropSpec(BaseModel):
    id: str = Field(..., min_length=1)
    glb_path: str
    anchor: str = "ANCHOR_CENTER"
    target_height_m: float = Field(..., gt=0.0)
    yaw_deg: float = 0.0


class CameraSpec(BaseModel):
    preset: Literal[
        "slow_push_in",
        "slow_pull_out",
        "orbital_arc_left",
        "low_angle_hero",
        "over_shoulder_desk",
    ] = "slow_push_in"
    fov_mm: float = Field(35.0, gt=0.0)
    dof_fstop: float = Field(2.8, gt=0.0)
    target: Literal["subject", "primary_prop", "anchor"] = "subject"


class AtmosphereSpec(BaseModel):
    key_light_multiplier: float = Field(1.0, ge=0.0)
    mist_density: float = Field(0.35, ge=0.0, le=1.0)


class OutputsSpec(BaseModel):
    export_depth_map: bool = True
    export_alpha_matte: bool = False


class SceneSpec(BaseModel):
    shot_id: str = Field(..., min_length=1)
    room: Literal[
        "ROOM_void_spotlight",
        "ROOM_interrogation_desk",
        "ROOM_server_corridor",
        "ROOM_evidence_board",
    ]
    duration_sec: float = Field(..., gt=0.0)
    fps: int = Field(..., ge=1, le=120)
    resolution: tuple[int, int] = (1280, 720)
    subject: SubjectSpec = Field(default_factory=SubjectSpec)
    glb_props: list[GlbPropSpec] = Field(default_factory=list)
    camera: CameraSpec = Field(default_factory=CameraSpec)
    atmosphere: AtmosphereSpec = Field(default_factory=AtmosphereSpec)
    outputs: OutputsSpec = Field(default_factory=OutputsSpec)

    @model_validator(mode="after")
    def _validate_resolution(self) -> "SceneSpec":
        w, h = self.resolution
        if w < 64 or h < 64:
            raise ValueError("resolution dimensions must be at least 64px")
        return self

    @classmethod
    def from_json_file(cls, path: str | Path) -> "SceneSpec":
        p = Path(path)
        return cls.model_validate_json(p.read_text(encoding="utf-8-sig"))
