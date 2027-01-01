"""Backend-independent Voice Director metadata interface.

Describes the *intended* documentary performance as an optional JSON sidecar:
- emotional_state
- intensity (0.0 - 1.0)
- delivery_style
- phrase_emphasis[]
- deliberate_pauses[]
- reveal_positions[]
- narrative_tension_trajectory[]

Strictly passive and TTS-backend-independent:
- Does NOT train a model.
- Does NOT automatically modify narration audio or timestamps.
- Keeps directorial intent cleanly separated from measured speech boundaries,
  aligned word boundaries, and editorial sentence boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


VOICE_DIRECTOR_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["emotional_state", "intensity", "delivery_style"],
    "additionalProperties": True,
    "properties": {
        "schema_version": {"type": "string"},
        "emotional_state": {"type": "string", "minLength": 1},
        "intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "delivery_style": {"type": "string", "minLength": 1},
        "phrase_emphasis": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["phrase", "emphasis_level"],
                "properties": {
                    "phrase": {"type": "string", "minLength": 1},
                    "start_sec": {"type": ["number", "null"], "minimum": 0.0},
                    "end_sec": {"type": ["number", "null"], "minimum": 0.0},
                    "emphasis_level": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "note": {"type": "string"},
                },
            },
        },
        "deliberate_pauses": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["at_sec", "duration_sec"],
                "properties": {
                    "at_sec": {"type": "number", "minimum": 0.0},
                    "duration_sec": {"type": "number", "exclusiveMinimum": 0.0},
                    "position": {"type": "string", "enum": ["before", "after"]},
                    "reason": {"type": "string"},
                },
            },
        },
        "reveal_positions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["at_sec", "label"],
                "properties": {
                    "at_sec": {"type": "number", "minimum": 0.0},
                    "label": {"type": "string", "minLength": 1},
                    "music_dropout": {"type": "boolean"},
                    "tension_note": {"type": "string"},
                },
            },
        },
        "narrative_tension_trajectory": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["time_sec", "tension"],
                "properties": {
                    "time_sec": {"type": "number", "minimum": 0.0},
                    "tension": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "label": {"type": "string"},
                },
            },
        },
    },
}


def validate_voice_director(data: Dict[str, Any], duration_sec: Optional[float] = None) -> List[str]:
    """Validate Voice Director metadata and return a list of warning strings."""
    if not isinstance(data, dict):
        raise ValueError("Voice Director metadata must be a JSON object.")

    try:
        import jsonschema  # type: ignore
        jsonschema.validate(instance=data, schema=VOICE_DIRECTOR_SCHEMA)
    except ImportError:
        # Minimal built-in validation fallback
        for req in ("emotional_state", "intensity", "delivery_style"):
            if req not in data:
                raise ValueError(f"Missing required Voice Director field: '{req}'")
        intensity = data["intensity"]
        if not isinstance(intensity, (int, float)) or not (0.0 <= float(intensity) <= 1.0):
            raise ValueError("Voice Director 'intensity' must be between 0.0 and 1.0.")

    warnings: List[str] = []
    # Check phrase emphasis interval ordering
    for idx, item in enumerate(data.get("phrase_emphasis", [])):
        s, e = item.get("start_sec"), item.get("end_sec")
        if s is not None and e is not None and float(e) <= float(s):
            raise ValueError(f"phrase_emphasis[{idx}] has end_sec <= start_sec ({e} <= {s}).")
        if duration_sec is not None and e is not None and float(e) > duration_sec + 0.05:
            warnings.append(f"phrase_emphasis[{idx}] end_sec ({e}s) exceeds narration duration ({duration_sec}s).")

    # Check deliberate pause bounds
    for idx, pause in enumerate(data.get("deliberate_pauses", [])):
        at = float(pause["at_sec"])
        if duration_sec is not None and at > duration_sec + 0.05:
            warnings.append(f"deliberate_pauses[{idx}] at_sec ({at}s) exceeds narration duration ({duration_sec}s).")

    # Check reveal positions bounds
    for idx, rev in enumerate(data.get("reveal_positions", [])):
        at = float(rev["at_sec"])
        if duration_sec is not None and at > duration_sec + 0.05:
            warnings.append(f"reveal_positions[{idx}] at_sec ({at}s) exceeds narration duration ({duration_sec}s).")

    # Check tension trajectory ordering
    prev_t: Optional[float] = None
    for idx, pt in enumerate(data.get("narrative_tension_trajectory", [])):
        t = float(pt["time_sec"])
        if prev_t is not None and t < prev_t:
            raise ValueError(f"narrative_tension_trajectory[{idx}] time_sec ({t}) is out of order (< {prev_t}).")
        prev_t = t

    return warnings


def load_voice_director(
    path: str | Path,
    duration_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Load and validate an optional Voice Director JSON metadata file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Voice Director file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    warnings = validate_voice_director(raw, duration_sec=duration_sec)
    return {
        "source_path": str(p.resolve()),
        "metadata": raw,
        "warnings": warnings,
        "applied_to_audio": False,
        "note": "Director metadata is passive guidance; it does not alter narration audio or TTS generation.",
    }
