"""Cross-engine JSON handoff adapter bridging:
  text-engine/ + scene-engine/ + camera/ -> sfx_engine/ + cinematic_audio_engine/ -> hybrid_render_orchestrator/

Fixes all 4 verified schema mismatches without modifying any upstream engine:
  1. text-engine/ -> sfx_engine/: timeMs->time_ms, 0..1->1..5 intensity, target split (sfx vs camera), type mapping.
  2. scene-engine/ -> sfx_engine/: cues[]->events[], frame->time_ms via fps, CueKind+tag->dotted sfx_engine registry types.
  3. camera/ -> hybrid_render_orchestrator/: dual-compatible keyframe export (UnifiedCameraKeyframe + x/y/zoom/rotation).
  4. sfx_engine/ + cinematic_audio_engine/ -> hybrid_render_orchestrator/: clean audio.buses or master_audio wiring (no double ambience/loudnorm).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


TEXT_SFX_TYPE_MAP: dict[str, str] = {
    "pop": "text.reveal",
    "reveal": "text.reveal",
    "whoosh": "transition.whip",
    "slide": "transition.whip",
    "tick": "text.tick",
    "glitch": "transition.glitch",
    "impact": "camera.impact",
}

SCENE_CUE_TYPE_MAP: dict[str, tuple[str, int]] = {
    "scene_enter": ("transition.whip", 2),
    "transition_start": ("reveal.tension", 2),
    "transition_peak": ("transition.whip", 4),
    "primitive_in": ("ui.blip", 2),
    "primitive_land": ("camera.impact", 3),
    "primitive_out": ("text.tick", 1),
}

TAG_OVERRIDE_MAP: list[tuple[str, str, int]] = [
    ("highlighter", "graphic.highlighter", 3),
    ("redaction", "graphic.redaction", 4),
    ("stamp", "graphic.redaction", 4),
    ("glitch", "transition.glitch", 4),
    ("whip", "transition.whip", 4),
    ("heartbeat", "reveal.heartbeat", 3),
    ("tension", "reveal.tension", 3),
    ("zoom", "camera.zoom_hit", 4),
]


def _scale_intensity_01_to_15(val: Any, default: int = 3) -> int:
    if val is None:
        return default
    f = float(val)
    if 0.0 <= f <= 1.0:
        return max(1, min(5, int(round(1.0 + f * 4.0))))
    return max(1, min(5, int(round(f))))


def adapt_text_events(raw: Any, duration_ms: float | None = None) -> dict[str, Any]:
    """Adapt text-engine/events.ts EngineEvent[] into sfx_engine and camera event streams."""
    items = raw.get("events", []) if isinstance(raw, dict) else list(raw or [])
    sfx_events: list[dict[str, Any]] = []
    camera_events: list[dict[str, Any]] = []
    max_t = float(duration_ms or 0.0)

    for idx, ev in enumerate(items):
        t_ms = float(ev.get("timeMs", ev.get("time_ms", ev.get("at_ms", 0.0))))
        max_t = max(max_t, t_ms)
        target = str(ev.get("target", "sfx")).lower()
        raw_type = str(ev.get("type", "")).strip().lower()
        if not raw_type:
            continue

        node_id = str(ev.get("nodeId") or ev.get("id") or f"text_{idx:04d}")
        if target == "camera":
            camera_events.append({
                "id": f"cam_{node_id}_{idx:04d}",
                "timeMs": round(t_ms, 2),
                "type": raw_type,
                "intensity": float(ev.get("intensity", 0.35)),
                "nodeId": node_id,
            })
            continue

        mapped_type = TEXT_SFX_TYPE_MAP.get(raw_type, raw_type if "." in raw_type else "text.reveal")
        sfx_events.append({
            "id": f"txt_{node_id}_{idx:04d}",
            "type": mapped_type,
            "time_ms": round(t_ms, 2),
            "intensity": _scale_intensity_01_to_15(ev.get("intensity"), default=3),
            "direction": str(ev.get("direction", "center")).lower(),
            "distance": str(ev.get("distance", "near")).lower(),
            "tags": ["text_engine", raw_type],
        })

    return {
        "sfx_payload": {"duration_ms": round(max_t + 1000.0, 2) if max_t > 0 else 0.0, "events": sfx_events},
        "camera_events": camera_events,
    }


def adapt_scene_manifest(manifest: dict[str, Any], fps: float = 30.0) -> dict[str, Any]:
    """Adapt scene-engine TimelineManifest ({cues, totalDurationInFrames}) into sfx_engine events."""
    cues = manifest.get("cues", manifest.get("events", []))
    total_frames = manifest.get("totalDurationInFrames", 0)
    duration_ms = round((float(total_frames) / fps) * 1000.0, 2) if total_frames else 0.0

    events: list[dict[str, Any]] = []
    for idx, cue in enumerate(cues):
        kind = str(cue.get("kind", "")).strip().lower()
        # audio_pre_roll and audio_tail are J/L-cut timing metadata, not discrete SFX hits
        if kind in ("audio_pre_roll", "audio_tail") or not kind:
            continue

        if "frame" in cue:
            t_ms = (float(cue["frame"]) / fps) * 1000.0
        else:
            t_ms = float(cue.get("time_ms", cue.get("timeMs", 0.0)))

        duration_ms = max(duration_ms, t_ms + 1000.0)
        tag_blob = f"{cue.get('tag', '')} {cue.get('sourceId', '')}".lower()

        sfx_type, intensity = SCENE_CUE_TYPE_MAP.get(kind, ("ui.blip", 2))
        for needle, override_type, override_int in TAG_OVERRIDE_MAP:
            if needle in tag_blob:
                sfx_type, intensity = override_type, override_int
                break

        events.append({
            "id": f"scn_{cue.get('sceneId', 's')}_{idx:04d}",
            "type": sfx_type,
            "time_ms": round(t_ms, 2),
            "intensity": intensity,
            "direction": str(cue.get("direction", "center")).lower(),
            "distance": "mid",
            "tags": ["scene_engine", kind, str(cue.get("sourceId", ""))],
        })

    return {"duration_ms": round(duration_ms, 2), "events": events}


def adapt_camera_events(raw: Any, duration_ms: float | None = None) -> dict[str, Any]:
    """Adapt camera/ UnifiedCameraEvent[] into sfx_engine events."""
    items = raw.get("events", []) if isinstance(raw, dict) else list(raw or [])
    events: list[dict[str, Any]] = []
    max_t = float(duration_ms or 0.0)

    for idx, ev in enumerate(items):
        t_ms = float(ev.get("timeMs", ev.get("time_ms", 0.0)))
        max_t = max(max_t, t_ms)
        raw_type = str(ev.get("type", ev.get("profile", "impact"))).lower()
        if "zoom" in raw_type or "snap" in raw_type:
            sfx_type = "camera.zoom_hit"
        elif "whip" in raw_type or "pan" in raw_type:
            sfx_type = "transition.whip"
        else:
            sfx_type = "camera.impact"
        events.append({
            "id": str(ev.get("id") or f"cam_{idx:04d}"),
            "type": sfx_type,
            "time_ms": round(t_ms, 2),
            "intensity": _scale_intensity_01_to_15(ev.get("intensity"), default=4),
            "direction": str(ev.get("direction", "center")).lower(),
            "distance": "near",
            "tags": ["camera", raw_type],
        })

    return {"duration_ms": round(max_t + 1000.0, 2) if max_t > 0 else 0.0, "events": events}


def adapt_camera_keyframes_for_orchestrator(
    keyframes: list[dict[str, Any]],
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Export dual-compatible camera_keyframes preserving UnifiedCameraKeyframe + x/y/zoom/rotation."""
    out_kfs: list[dict[str, Any]] = []
    for kf in keyframes:
        t_ms = float(kf.get("timeMs", kf.get("t_sec", 0.0) * 1000.0))
        t_sec = round(t_ms / 1000.0, 4)
        tx_frac = float(kf.get("txFrac", 0.0))
        ty_frac = float(kf.get("tyFrac", 0.0))
        scale = float(kf.get("scale", kf.get("zoom", 1.0)))
        roll_deg = float(kf.get("rollDeg", kf.get("rotation", 0.0)))

        merged = dict(kf)
        merged.update({
            "timeMs": round(t_ms, 2),
            "t_sec": t_sec,
            "frame": int(round(t_sec * fps)),
            "txFrac": tx_frac,
            "tyFrac": ty_frac,
            "scale": scale,
            "rollDeg": roll_deg,
            "x": round(tx_frac * width, 2),
            "y": round(ty_frac * height, 2),
            "zoom": scale,
            "rotation": roll_deg,
        })
        out_kfs.append(merged)

    return {"fps": fps, "width": width, "height": height, "keyframes": out_kfs}


def build_orchestrator_timeline(
    *,
    output_path: str,
    width: int,
    height: int,
    fps: int,
    base_tracks: list[dict[str, Any]],
    pip_tracks: list[dict[str, Any]] | None = None,
    remotion_overlays: list[dict[str, Any]] | None = None,
    master_audio: str | None = None,
    buses: dict[str, str] | None = None,
    audio_offset_sec: float = 0.0,
    codec: str = "libx264",
    aspect_bars: dict[str, Any] | None = None,
    post_fx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a strict hybrid_render_orchestrator timeline.json dictionary.

    Accepts an optional ``post_fx`` dict (either the direct dict or the
    ``{"post_fx": {...}}`` wrapper returned by ``lookdev_engine.emit_postfx_hook``)
    and merges it into ``timeline["post_fx"]`` with validation.
    """
    if master_audio and buses:
        raise ValueError("Provide either master_audio OR buses (mutually exclusive in hybrid_render_orchestrator).")

    project: dict[str, Any] = {
        "width": width,
        "height": height,
        "fps": fps,
        "output_path": output_path,
        "codec": codec,
    }
    if aspect_bars is not None:
        project["aspect_bars"] = aspect_bars

    resolved_post_fx: dict[str, Any] = {"enabled": False, "ffmpeg_vf": None}
    if post_fx is not None:
        pfx = post_fx.get("post_fx", post_fx) if isinstance(post_fx, dict) else None
        if not isinstance(pfx, dict):
            raise ValueError(f"Expected post_fx dict, got {type(post_fx).__name__}")
        enabled = bool(pfx.get("enabled", False))
        ffmpeg_vf = pfx.get("ffmpeg_vf")
        lut_path = pfx.get("lut_path")
        if enabled:
            if lut_path and not Path(lut_path).is_file():
                raise FileNotFoundError(f"Lookdev LUT file not found: {lut_path}")
            if not ffmpeg_vf:
                raise ValueError("post_fx.enabled is True but ffmpeg_vf is missing.")
        resolved_post_fx = {
            "enabled": enabled,
            "ffmpeg_vf": ffmpeg_vf,
            **{k: v for k, v in pfx.items() if k not in ("enabled", "ffmpeg_vf")},
        }

    timeline: dict[str, Any] = {
        "project": project,
        "base_tracks": base_tracks,
        "pip_tracks": pip_tracks or [],
        "remotion_overlays": remotion_overlays or [],
        "post_fx": resolved_post_fx,
    }
    if master_audio:
        timeline["audio"] = {
            "master_audio": master_audio,
            "audio_offset_sec": audio_offset_sec,
            "normalize": False,
        }
    elif buses:
        timeline["audio"] = {
            "buses": buses,
            "audio_offset_sec": audio_offset_sec,
            "normalize": True,
        }
    return timeline


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pipeline_bridge", description="Cross-engine JSON handoff adapter.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_txt = sub.add_parser("adapt-text", help="Convert text-engine EngineEvent[] -> sfx_engine JSON.")
    p_txt.add_argument("--in", dest="inp", required=True)
    p_txt.add_argument("--out-sfx", required=True)
    p_txt.add_argument("--out-cam", default=None)

    p_scn = sub.add_parser("adapt-scene", help="Convert scene-engine TimelineManifest -> sfx_engine JSON.")
    p_scn.add_argument("--in", dest="inp", required=True)
    p_scn.add_argument("--fps", type=float, default=30.0)
    p_scn.add_argument("--out", required=True)

    p_cam = sub.add_parser("adapt-camera-events", help="Convert camera UnifiedCameraEvent[] -> sfx_engine JSON.")
    p_cam.add_argument("--in", dest="inp", required=True)
    p_cam.add_argument("--out", required=True)

    args = p.parse_args(argv)
    if args.cmd == "adapt-text":
        raw = json.loads(Path(args.inp).read_text(encoding="utf-8"))
        res = adapt_text_events(raw)
        Path(args.out_sfx).write_text(json.dumps(res["sfx_payload"], indent=2), encoding="utf-8")
        if args.out_cam:
            Path(args.out_cam).write_text(json.dumps(res["camera_events"], indent=2), encoding="utf-8")
    elif args.cmd == "adapt-scene":
        raw = json.loads(Path(args.inp).read_text(encoding="utf-8"))
        res = adapt_scene_manifest(raw, fps=args.fps)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.cmd == "adapt-camera-events":
        raw = json.loads(Path(args.inp).read_text(encoding="utf-8"))
        res = adapt_camera_events(raw)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
