"""
Timeline schema definition, JSON/YAML loading, and upfront validation
before any expensive DSP or rendering runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import yaml
from jsonschema import Draft202012Validator


class TimelineValidationError(ValueError):
    """Raised when a project timeline fails schema or asset validation."""


TIMELINE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["project", "dialogue", "scenes"],
    "properties": {
        "project": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "sample_rate": {"type": "integer", "enum": [24000, 44100, 48000, 96000]},
                "channels": {"type": "integer", "enum": [1, 2]},
                "duration": {"type": "number", "exclusiveMinimum": 0},
                "seed": {"type": "integer"},
                "export_stems": {"type": "boolean"},
                "export_mp3": {"type": "boolean"},
                "mp3_bitrate": {"type": "string"},
            },
        },
        "dialogue": {
            "type": "object",
            "required": ["asset"],
            "properties": {
                "asset": {"type": "string", "minLength": 1},
                "gain_db": {"type": "number"},
                "highpass_hz": {"type": ["number", "null"], "minimum": 20, "maximum": 300},
                "compression": {
                    "type": "object",
                    "properties": {
                        "enabled": {"type": "boolean"},
                        "threshold_db": {"type": "number"},
                        "ratio": {"type": "number", "minimum": 1.0, "maximum": 10.0},
                        "attack_ms": {"type": "number", "exclusiveMinimum": 0},
                        "release_ms": {"type": "number", "exclusiveMinimum": 0},
                        "makeup_db": {"type": "number"},
                    },
                },
                "deesser": {
                    "type": "object",
                    "properties": {
                        "enabled": {"type": "boolean"},
                        "freq_low_hz": {"type": "number"},
                        "freq_high_hz": {"type": "number"},
                        "threshold_db": {"type": "number"},
                        "max_reduction_db": {"type": "number", "minimum": 0, "maximum": 12},
                    },
                },
                "pauses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["source_time", "duration"],
                        "properties": {
                            "source_time": {"type": "number", "minimum": 0},
                            "duration": {"type": "number", "exclusiveMinimum": 0, "maximum": 10.0},
                            "position": {"type": "string", "enum": ["before", "after"]},
                            "label": {"type": "string"},
                        },
                    },
                },
                "sentences": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["id", "start", "end"],
                        "properties": {
                            "id": {"type": "string"},
                            "start": {"type": "number", "minimum": 0},
                            "end": {"type": "number", "exclusiveMinimum": 0},
                            "gain_db": {"type": "number"},
                            "music_overrides": {"type": "object"},
                        },
                    },
                },
            },
        },
        "scenes": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "start", "end"],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "start": {"type": "number", "minimum": 0},
                    "end": {"type": "number", "exclusiveMinimum": 0},
                    "ambience": {
                        "type": ["object", "null"],
                        "properties": {
                            "asset": {"type": "string"},
                            "procedural": {"type": "string"},
                            "gain_db": {"type": "number"},
                            "transition": {"type": "string", "enum": ["hard_cut", "fade", "crossfade"]},
                            "fade_ms": {"type": "number", "minimum": 0},
                            "stereo_width": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                            "hum_hz": {"type": ["number", "null"]},
                            "seed": {"type": "integer"},
                        },
                    },
                    "music": {
                        "type": ["object", "null"],
                        "properties": {
                            "drone": {"type": ["number", "null"]},
                            "pulse": {"type": ["number", "null"]},
                            "sub_bass": {"type": ["number", "null"]},
                            "motif": {"type": ["number", "null"]},
                            "air_texture": {"type": ["number", "null"]},
                        },
                    },
                },
            },
        },
        "music_stems": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "asset": {"type": "string"},
                    "procedural": {"type": "string"},
                    "stereo_width": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                    "fade_in_ms": {"type": "number", "minimum": 0},
                    "fade_out_ms": {"type": "number", "minimum": 0},
                    "transition": {"type": "string", "enum": ["fade", "hard_cut", "crossfade"]},
                    "seed": {"type": "integer"},
                },
            },
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["type", "time"],
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "foley",
                            "music_dropout",
                            "sub_bass",
                            "stem_automation",
                        ],
                    },
                    "time": {"type": "number", "minimum": 0},
                    "duration": {"type": "number", "exclusiveMinimum": 0},
                    "asset": {"type": "string"},
                    "procedural": {"type": "string"},
                    "gain_db": {"type": "number"},
                    "lowpass_hz": {"type": ["number", "null"], "minimum": 200, "maximum": 22000},
                    "highpass_hz": {"type": ["number", "null"], "minimum": 20, "maximum": 4000},
                    "pan": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                    "attack_ms": {"type": "number", "minimum": 0},
                    "release_ms": {"type": "number", "minimum": 0},
                    "transient_boost": {"type": "number", "minimum": -1.0, "maximum": 2.0},
                    "scene_id": {"type": "string"},
                    "frequency": {"type": "number", "minimum": 30, "maximum": 90},
                    "upper_harmonics": {"type": "boolean"},
                    "keep_ambience": {"type": "boolean"},
                    "fade_ms": {"type": "number", "minimum": 0},
                    "stem": {"type": "string"},
                    "target_gain_db": {"type": ["number", "null"]},
                    "seed": {"type": "integer"},
                },
            },
        },
        "dynamic_eq": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean"},
                "freq_low_hz": {"type": "number", "minimum": 300, "maximum": 6000},
                "freq_high_hz": {"type": "number", "minimum": 1000, "maximum": 12000},
                "max_attenuation_db": {"type": "number", "minimum": 0.0, "maximum": 12.0},
                "attack_ms": {"type": "number", "exclusiveMinimum": 0},
                "release_ms": {"type": "number", "exclusiveMinimum": 0},
                "threshold_db": {"type": "number"},
                "apply_to_ambience": {"type": "boolean"},
            },
        },
        "mid_side": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean"},
                "dialogue_width": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "sub_bass_width": {"type": "number", "minimum": 0.0, "maximum": 0.2},
                "ambience_width": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "music_width": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                "master_width": {"type": "number", "minimum": 0.0, "maximum": 1.6},
            },
        },
        "mastering": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean"},
                "target_lufs": {"type": "number", "minimum": -30.0, "maximum": -6.0},
                "max_true_peak_dbtp": {"type": "number", "minimum": -6.0, "maximum": 0.0},
                "preserve_dynamics": {"type": "boolean"},
            },
        },
    },
}


def resolve_asset_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def load_timeline(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise TimelineValidationError(f"Timeline file not found: {p}")
    text = p.read_text(encoding="utf-8")
    try:
        if p.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
    except Exception as exc:
        raise TimelineValidationError(f"Failed to parse timeline '{p}': {exc}") from exc
    if not isinstance(data, dict):
        raise TimelineValidationError("Timeline root must be a JSON/YAML object.")
    return data


def validate_timeline(
    data: Dict[str, Any],
    base_dir: str | Path | None = None,
    check_assets: bool = True,
) -> List[str]:
    """
    Validate timeline schema, semantic temporal constraints, and referenced files.
    Returns list of non-fatal warnings; raises TimelineValidationError on any error.
    """
    validator = Draft202012Validator(TIMELINE_SCHEMA)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        msgs = [f"{'.'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors]
        raise TimelineValidationError("Schema validation failed:\n  - " + "\n  - ".join(msgs))

    warnings: List[str] = []
    root = Path(base_dir).resolve() if base_dir else Path.cwd()

    # Validate scene chronology and boundaries
    scenes = data["scenes"]
    scene_ids = set()
    prev_end = -1.0
    for sc in scenes:
        sid = sc["id"]
        if sid in scene_ids:
            raise TimelineValidationError(f"Duplicate scene id: '{sid}'")
        scene_ids.add(sid)
        if sc["end"] <= sc["start"]:
            raise TimelineValidationError(f"Scene '{sid}' end ({sc['end']}) must exceed start ({sc['start']}).")
        if sc["start"] < prev_end - 1e-6:
            warnings.append(f"Scene '{sid}' overlaps previous scene (starts at {sc['start']} < {prev_end}).")
        prev_end = max(prev_end, sc["end"])

    # Validate sentence intervals
    for sent in data["dialogue"].get("sentences", []):
        if sent["end"] <= sent["start"]:
            raise TimelineValidationError(
                f"Sentence '{sent['id']}' end ({sent['end']}) must exceed start ({sent['start']})."
            )

    # Validate Dynamic EQ band ordering
    deq = data.get("dynamic_eq", {})
    if deq.get("enabled", True):
        lo = deq.get("freq_low_hz", 1500.0)
        hi = deq.get("freq_high_hz", 4500.0)
        if lo >= hi:
            raise TimelineValidationError(f"dynamic_eq freq_low_hz ({lo}) must be < freq_high_hz ({hi}).")

    # Validate referenced assets exist and are non-empty
    if check_assets:
        dlg_path = resolve_asset_path(root, data["dialogue"]["asset"])
        if not dlg_path.exists() or dlg_path.stat().st_size == 0:
            raise TimelineValidationError(f"Dialogue asset missing or empty: {dlg_path}")

        for sc in scenes:
            amb = sc.get("ambience")
            if amb and amb.get("asset") and not amb.get("procedural"):
                ap = resolve_asset_path(root, amb["asset"])
                if not ap.exists() or ap.stat().st_size == 0:
                    raise TimelineValidationError(f"Scene '{sc['id']}' ambience asset missing or empty: {ap}")

        for stem_name, stem_cfg in data.get("music_stems", {}).items():
            if stem_cfg.get("asset") and not stem_cfg.get("procedural"):
                sp = resolve_asset_path(root, stem_cfg["asset"])
                if not sp.exists() or sp.stat().st_size == 0:
                    raise TimelineValidationError(f"Music stem '{stem_name}' asset missing or empty: {sp}")

        for idx, ev in enumerate(data.get("events", [])):
            if ev["type"] == "foley" and ev.get("asset") and not ev.get("procedural"):
                fp = resolve_asset_path(root, ev["asset"])
                if not fp.exists() or fp.stat().st_size == 0:
                    raise TimelineValidationError(f"Foley event #{idx} asset missing or empty: {fp}")
            if ev.get("scene_id") and ev["scene_id"] not in scene_ids:
                raise TimelineValidationError(
                    f"Event #{idx} references unknown scene_id '{ev['scene_id']}'."
                )

    return warnings
