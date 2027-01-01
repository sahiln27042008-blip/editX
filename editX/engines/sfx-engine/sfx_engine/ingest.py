"""Tier 5 Multi-Engine Event Merger: combine scene-engine/, camera/, and text-engine/ JSON into sfx_timeline.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_event_list(path: str | Path, origin: str) -> tuple[list[dict[str, Any]], float]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("events", [])
        dur = float(raw.get("duration_ms", 0.0) or 0.0)
    elif isinstance(raw, list):
        items = raw
        dur = 0.0
    else:
        return [], 0.0

    normalized: list[dict[str, Any]] = []
    for idx, ev in enumerate(items):
        t_ms = float(ev.get("time_ms", ev.get("at_ms", 0.0)))
        ev_type = str(ev.get("type", "")).strip()
        if not ev_type:
            continue
        tags = list(ev.get("tags", []))
        if origin not in tags:
            tags.append(origin)
        entry: dict[str, Any] = {
            "id": str(ev.get("id") or f"{origin}_{idx:04d}"),
            "type": ev_type,
            "time_ms": round(t_ms, 2),
            "intensity": max(1, min(5, int(ev.get("intensity", 3)))),
            "direction": str(ev.get("direction", "center")).lower(),
            "distance": str(ev.get("distance", "mid")).lower(),
            "tags": tags,
        }
        for opt in ("duration_ms", "pre_roll_ms", "gain_db", "query", "motif", "spatial_start", "spatial_end"):
            if opt in ev and ev[opt] is not None:
                entry[opt] = ev[opt]
        normalized.append(entry)
    return normalized, dur


def merge_engine_events(
    out_timeline_path: str | Path | None = None,
    project_id: str = "merged_project",
    duration_ms: float | None = None,
    scene_events_path: str | Path | None = None,
    camera_events_path: str | Path | None = None,
    text_events_path: str | Path | None = None,
    ambience_bed: str = "dark_room",
    acoustic_profile: str = "concrete_hall",
    seed: int = 42,
    sample_rate: int = 48000,
) -> dict[str, Any]:
    """Merge independent upstream engine JSON exports into one canonical sfx_timeline.json."""
    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    max_dur = float(duration_ms or 0.0)

    sources = [
        (scene_events_path, "scene_engine"),
        (camera_events_path, "camera"),
        (text_events_path, "text_engine"),
    ]
    for path, origin in sources:
        if not path:
            continue
        items, dur = _load_event_list(path, origin)
        max_dur = max(max_dur, dur)
        for ev in items:
            # Ensure globally unique ID across upstream engines
            base_id = ev["id"]
            uid = base_id
            suffix = 1
            while uid in seen_ids:
                suffix += 1
                uid = f"{origin}_{base_id}_{suffix}"
            ev["id"] = uid
            seen_ids.add(uid)
            merged.append(ev)

    merged.sort(key=lambda e: (e["time_ms"], -e["intensity"], e["id"]))
    if max_dur <= 0.0:
        last_t = max((e["time_ms"] for e in merged), default=1000.0)
        max_dur = round(last_t + 1500.0, 2)

    timeline: dict[str, Any] = {
        "project_id": project_id,
        "seed": seed,
        "duration_ms": round(max_dur, 2),
        "sample_rate": sample_rate,
        "ambience": [
            {
                "start_ms": 0.0,
                "end_ms": round(max_dur, 2),
                "bed": ambience_bed,
                "gain_db": -24.0,
                "crossfade_ms": 1500.0,
                "acoustic_profile": acoustic_profile,
            }
        ],
        "events": merged,
    }

    if out_timeline_path is not None:
        out_p = Path(out_timeline_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2)

    return timeline
