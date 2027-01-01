"""editX vision-director: spatial perception, semantic clip matching, auto-reframing, and visual QA."""

from .schemas import (
    ClipIndex,
    DirectorCutPlan,
    MatchedTimeline,
    PlacementPlan,
    QAReport,
    ReframePlan,
    SlotRect,
    UnifiedCameraKeyframe,
    VisualBeatEvent,
)

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "ClipIndex",
    "DirectorCutPlan",
    "MatchedTimeline",
    "PlacementPlan",
    "QAReport",
    "ReframePlan",
    "SlotRect",
    "UnifiedCameraKeyframe",
    "VisualBeatEvent",
]
