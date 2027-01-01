"""Procedural utility SFX generators (zero missing-file fallbacks)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .riser import generate_riser
from .sub_impact import (
    generate_high_tail,
    generate_impact,
    generate_mid_punch,
    generate_redaction_stamp,
    generate_sub_drop,
)
from .ui_micro import (
    generate_glitch,
    generate_heartbeat,
    generate_ui_blip,
    generate_ui_click,
    generate_ui_tick,
)
from .whoosh import generate_marker_swipe, generate_whoosh


@dataclass(frozen=True)
class GeneratedClip:
    audio: np.ndarray
    peak_offset_ms: float
    tail_ms: float
    freq_band: str


def synthesize_procedural(
    recipe: str,
    intensity: int,
    duration_ms: float | None,
    sample_rate: int,
    rng: np.random.Generator,
) -> GeneratedClip:
    """Dispatch a category/recipe name to its procedural numpy/scipy synth."""
    if recipe == "sub_drop":
        return generate_sub_drop(intensity, duration_ms or 720.0, sample_rate, rng)
    if recipe == "mid_punch":
        return generate_mid_punch(intensity, duration_ms or 260.0, sample_rate, rng)
    if recipe == "high_tail":
        return generate_high_tail(intensity, duration_ms or 520.0, sample_rate, rng)
    if recipe == "impact":
        return generate_impact(intensity, duration_ms or 600.0, sample_rate, rng)
    if recipe == "redaction_stamp":
        return generate_redaction_stamp(intensity, duration_ms or 300.0, sample_rate, rng)
    if recipe == "whoosh":
        return generate_whoosh(intensity, duration_ms or 420.0, sample_rate, rng)
    if recipe == "marker_swipe":
        return generate_marker_swipe(intensity, duration_ms or 340.0, sample_rate, rng)
    if recipe == "riser":
        return generate_riser(intensity, duration_ms or 850.0, sample_rate, rng)
    if recipe == "ui_tick":
        return generate_ui_tick(intensity, duration_ms or 45.0, sample_rate, rng)
    if recipe == "ui_click":
        return generate_ui_click(intensity, duration_ms or 85.0, sample_rate, rng)
    if recipe == "ui_blip":
        return generate_ui_blip(intensity, duration_ms or 110.0, sample_rate, rng)
    if recipe == "glitch":
        return generate_glitch(intensity, duration_ms or 260.0, sample_rate, rng)
    if recipe == "heartbeat":
        return generate_heartbeat(intensity, duration_ms or 480.0, sample_rate, rng)
    return generate_ui_click(intensity, duration_ms or 90.0, sample_rate, rng)
