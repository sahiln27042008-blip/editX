"""Typed Pydantic v2 schemas for editX vision-director (Tier 3 Pro Editorial)."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


# =====================================================================
# Common Geometry & Events
# =====================================================================


class BBox(BaseModel):
    """Axis-aligned pixel bounding box with Tier-3 tracking & active-speaker telemetry."""

    x: float
    y: float
    width: float
    height: float
    label: str = "subject"
    confidence: float = 1.0
    track_id: int | None = None
    vx: float = 0.0
    vy: float = 0.0
    speaking_score: float = 0.0
    facing_dir: Literal["left", "right", "center"] = "center"

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def cx(self) -> float:
        return self.x + self.width * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.height * 0.5

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


class VisualBeatEvent(BaseModel):
    """Event emitted to cinema-bridge / sfx-engine on cuts, speaker switches, or motion peaks."""

    id: str
    type: str  # e.g. "visual.reframe_cut", "visual.speaker_cut", "visual.scene_cut", "visual.motion_peak"
    time_ms: int
    intensity: int = Field(ge=1, le=5)
    direction: Literal["left", "right", "up", "down", "center", "cut"] = "cut"


# =====================================================================
# Module 1: Shot Indexer
# =====================================================================


CameraMotionType = Literal[
    "static",
    "pan_left",
    "pan_right",
    "zoom",
    "aerial_flyover",
    "handheld_action",
]

ShotSizeType = Literal["extreme_wide", "wide", "medium", "closeup", "extreme_closeup"]


class KeyframeRef(BaseModel):
    role: Literal["start", "mid", "end", "peak_motion"]
    frame_idx: int
    time_sec: float


class ShotRecord(BaseModel):
    shot_id: str
    src: str
    content_hash: str
    in_sec: float
    out_sec: float
    duration: float
    width: int
    height: int
    fps: float
    aspect_ratio: float
    camera_motion: CameraMotionType
    shot_size: ShotSizeType = "medium"
    lighting_mood: Literal["dark_moody", "balanced", "bright_daylight"] = "balanced"
    dominant_motion_dir: Literal["left", "right", "up", "down", "static"] = "static"
    motion_energy: float = Field(ge=0.0, le=1.0)
    mean_luma: float
    contrast_std: float
    dominant_palette: list[str]
    subject_counts: dict[str, int]
    max_horizontal_spread_frac: float = 0.0
    keyframes: list[KeyframeRef]
    shot_type: str
    scene_setting: str
    action_tags: list[str]
    semantic_caption: str
    embedding_backend: str = "dense_concept_128"
    embedding: list[float] = Field(default_factory=list)


class ClipIndex(BaseModel):
    version: str = "2.0-tier3"
    clips_dir: str
    file_hashes: dict[str, str] = Field(default_factory=dict)
    shots: list[ShotRecord] = Field(default_factory=list)


# =====================================================================
# Module 2: Clip Matcher
# =====================================================================


class WordAlignment(BaseModel):
    start: float
    end: float
    word: str


class ScriptBeat(BaseModel):
    id: str
    start_sec: float
    end_sec: float
    text: str
    required_shot_type: str | None = None
    required_shot_size: ShotSizeType | None = None
    mood: str | None = None
    keywords: list[str] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    semantic_similarity: float
    dense_vector_cosine: float = 0.0
    shot_energy_compatibility: float
    duration_fit: float
    diversity_score: float
    reframe_safety: float
    total_score: float


class RejectedCandidate(BaseModel):
    shot_id: str
    src: str
    total_score: float
    semantic_similarity: float
    reason: str


class MatchedTrack(BaseModel):
    id: str
    beat_id: str
    status: Literal["MATCHED", "NEEDS_CLIP"]
    src: str | None = None
    shot_id: str | None = None
    in_sec: float = 0.0
    out_sec: float = 0.0
    timeline_start_sec: float
    timeline_end_sec: float
    match_score: float
    shot_type: str | None = None
    shot_size: ShotSizeType | None = None
    score_breakdown: ScoreBreakdown | None = None
    rejected_candidates: list[RejectedCandidate] = Field(default_factory=list)
    reason: str = ""


class MatchedTimeline(BaseModel):
    target_aspect: str = "9:16"
    min_match_score: float = 0.45
    base_tracks: list[MatchedTrack] = Field(default_factory=list)
    pip_tracks: list[dict[str, Any]] = Field(default_factory=list)
    needs_clip_count: int = 0


# =====================================================================
# Module 3: Perception
# =====================================================================


class FramePerception(BaseModel):
    frame_idx: int
    time_sec: float
    width: int
    height: int
    subjects: list[BBox] = Field(default_factory=list)
    faces: list[BBox] = Field(default_factory=list)
    burned_text: list[BBox] = Field(default_factory=list)
    active_speaker_track_id: int | None = None
    motion_energy: float = 0.0
    mean_luma: float = 0.0


# =====================================================================
# Module 4: Reframer
# =====================================================================


class UnifiedCameraKeyframe(BaseModel):
    """Dual-compatible keyframe for camera/ and hybrid-render-orchestrator."""

    timeMs: int
    t_sec: float
    frame: int
    txFrac: float
    tyFrac: float
    scale: float
    rollDeg: float = 0.0
    x: float
    y: float
    zoom: float
    rotation: float = 0.0


class CropBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class SplitScreenDirective(BaseModel):
    start_sec: float
    end_sec: float
    layout_mode: Literal["split_50_50", "zoom_out_pillarbox"] = "split_50_50"
    top_crop: CropBox
    bottom_crop: CropBox


class FFmpegCropSpec(BaseModel):
    crop_w: int
    crop_h: int
    crop_x_expr: str
    crop_y_expr: str
    filter_complex: str


class ReframePlan(BaseModel):
    video_src: str
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    target_aspect: str
    fps: float
    strategy: Literal["single_track", "active_speaker_cut", "virtual_cut", "split_screen", "zoom_out_pillarbox"]
    layout_mode: Literal["full_bleed", "split_50_50", "zoom_out_pillarbox"] = "full_bleed"
    look_room_applied: bool = True
    smoothing_method: str = "deadzone_kalman_savgol"
    keyframes: list[UnifiedCameraKeyframe] = Field(default_factory=list)
    ffmpeg_crop: FFmpegCropSpec
    split_screen_directives: list[SplitScreenDirective] = Field(default_factory=list)
    visual_events: list[VisualBeatEvent] = Field(default_factory=list)
    max_edge_clip_ratio: float = 0.0
    mean_edge_clip_ratio: float = 0.0


# =====================================================================
# Module 5: Layout Solver
# =====================================================================


class OverlayRequest(BaseModel):
    id: str
    text: str
    start_sec: float
    end_sec: float
    kind: Literal["caption", "title", "hud", "callout", "pip"] = "hud"
    font_path: str | None = None
    min_font_px: int = 18
    max_font_px: int = 44
    max_width_frac: float = 0.72
    padding_px: int = 16
    zIndex: int = 10
    preferred_anchor: Literal[
        "auto", "top_left", "top_center", "top_right", "bottom_left", "bottom_center", "bottom_right"
    ] = "auto"
    anchor_to_track_id: int | None = None
    allow_behind_subject: bool = False
    explicit_width: int | None = None
    explicit_height: int | None = None


class LeaderLine(BaseModel):
    from_x: int
    from_y: int
    to_x: int
    to_y: int
    target_track_id: int


class SlotRect(BaseModel):
    """Collision-free placement rect emitted to scene-engine & text-engine."""

    id: str
    x: int
    y: int
    width: int
    height: int
    zIndex: int = 10
    safe_margin_px: int = 16
    anchor: str = "top_left"
    recommended_scrim_opacity: float = Field(ge=0.0, le=0.85)
    bg_luma: float = Field(ge=0.0, le=1.0)
    contrast_ratio: float
    text_color: Literal["chalk_white", "obsidian"] = "chalk_white"
    font_size_px: int = 24
    wrapped_lines: list[str] = Field(default_factory=list)
    start_sec: float
    end_sec: float
    face_occlusion_ratio: float = 0.0
    saliency_score: float = 0.0
    depth_layer: Literal["foreground", "behind_subject"] = "foreground"
    leader_line: LeaderLine | None = None
    text_overflow_guaranteed_zero: bool = True


class PlacementPlan(BaseModel):
    video_src: str
    canvas_width: int
    canvas_height: int
    target_aspect: str
    layout_mode_overrides: list[dict[str, Any]] = Field(default_factory=list)
    placements: list[SlotRect] = Field(default_factory=list)


# =====================================================================
# Module 6: Visual QA Critic
# =====================================================================


class QACheckResult(BaseModel):
    check_name: Literal[
        "subject_edge_clip",
        "face_overlay_occlusion",
        "text_container_overflow",
        "contrast_and_legibility",
        "dead_frame_check",
        "ocr_text_readback",
        "av_sync_drift",
    ]
    status: Literal["PASS", "WARN", "FAIL"]
    score: float
    timestamp_sec: float
    placement_id: str | None = None
    details: str
    suggested_patch: dict[str, Any] | None = None


class QAReport(BaseModel):
    video_src: str
    status: Literal["PASS", "WARN", "FAIL", "AUTO_FIXED", "NEEDS_HUMAN_REVIEW"]
    audited_frames: int
    passed_checks: int
    failed_checks: int
    warn_checks: int
    checks: list[QACheckResult] = Field(default_factory=list)
    contact_sheet_path: str | None = None
    override_patches: list[dict[str, Any]] = Field(default_factory=list)
    fixed_plan_path: str | None = None


# =====================================================================
# Module 8 (Tier 4): Film / Documentary Editorial Director
# =====================================================================


class AudioBeatGrid(BaseModel):
    """Music downbeat, transient & room-tone metadata from cinematic-audio-engine."""

    beats_ms: list[int] = Field(default_factory=list)
    downbeats_ms: list[int] = Field(default_factory=list)
    transients_ms: list[int] = Field(default_factory=list)
    room_tone_crossfade_sec: float = 0.30


class EditorialCutDecision(BaseModel):
    id: str
    beat_id: str
    status: Literal["MATCHED", "NEEDS_CLIP"]
    src: str | None = None
    shot_id: str | None = None
    in_sec: float = 0.0
    out_sec: float = 0.0
    timeline_start_sec: float
    timeline_end_sec: float
    shot_type: str | None = None
    shot_size: ShotSizeType | None = None
    dominant_motion_dir: Literal["left", "right", "up", "down", "static"] = "static"
    dominant_color: str = "#222222"
    cut_style: Literal["hard_cut", "j_cut", "l_cut"] = "hard_cut"
    audio_in_offset_sec: float = 0.0
    audio_out_offset_sec: float = 0.0
    room_tone_crossfade_sec: float = 0.0
    snapped_to_downbeat_ms: int | None = None
    emotional_hold: bool = False
    editorial_score: float = 0.0
    semantic_score: float = 0.0
    axis_violation: bool = False
    color_delta_e: float = 0.0
    director_note: str = ""


class EditorialContinuityMetrics(BaseModel):
    narrative_flow_score: float
    continuity_score: float
    color_harmony_score: float
    pacing_rhythm_score: float
    mean_color_delta_e: float
    axis_violations: int
    jl_cut_ratio: float
    emotional_holds_applied: int


class DirectorCutPlan(BaseModel):
    version: str = "4.0-documentary"
    target_aspect: str = "9:16"
    director_grade: Literal["A+", "A", "B", "C"] = "A"
    metrics: EditorialContinuityMetrics
    decisions: list[EditorialCutDecision] = Field(default_factory=list)
    visual_events: list[VisualBeatEvent] = Field(default_factory=list)
    director_notes: list[str] = Field(default_factory=list)
    needs_clip_count: int = 0
