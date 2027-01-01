"""
cinematic_audio — Deterministic, timeline-driven multitrack documentary audio engine.
"""

__version__ = "1.0.0"

from .engine import render_project, RenderResult
from .schema import load_timeline, validate_timeline, TimelineValidationError
from .dsp import analyze_audio_file, AudioAnalysis

__all__ = [
    "render_project",
    "RenderResult",
    "load_timeline",
    "validate_timeline",
    "TimelineValidationError",
    "analyze_audio_file",
    "AudioAnalysis",
    "__version__",
]
