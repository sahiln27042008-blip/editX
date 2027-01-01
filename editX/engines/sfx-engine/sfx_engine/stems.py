"""Tier 5 Split Film Stems (FX / Foley / BG) classification and delivery QC targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DeliveryProfile = Literal["youtube_stereo", "broadcast_film"]

FOLEY_CATEGORIES = frozenset({
    "ui_tick",
    "ui_click",
    "ui_blip",
    "marker_swipe",
    "redaction_stamp",
    "heartbeat",
})


@dataclass(frozen=True)
class DeliverySpec:
    name: str
    target_lufs: float
    peak_ceiling_db: float
    min_sub_correlation: float
    min_crest_db: float


DELIVERY_SPECS: dict[str, DeliverySpec] = {
    "youtube_stereo": DeliverySpec(
        name="youtube_stereo",
        target_lufs=-14.0,
        peak_ceiling_db=-1.0,
        min_sub_correlation=0.75,
        min_crest_db=10.0,
    ),
    "broadcast_film": DeliverySpec(
        name="broadcast_film",
        target_lufs=-27.0,
        peak_ceiling_db=-2.0,
        min_sub_correlation=0.85,
        min_crest_db=12.0,
    ),
}


def classify_stem(category: str) -> str:
    """Classify an SFX category into 'foley' or 'fx' (hard effects)."""
    return "foley" if category.lower().strip() in FOLEY_CATEGORIES else "fx"
