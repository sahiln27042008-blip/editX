---
name: cinema-bridge
description: Cross-engine JSON handoff adapter (`cinema_bridge/pipeline_bridge.py`) connecting `text-engine/`, `scene-engine/`, `camera/`, `sfx_engine/`, `cinematic_audio_engine/`, and `hybrid_render_orchestrator/`. Use whenever piping events, camera keyframes, or audio buses between engines.
---

# Cinema Bridge (`cinema_bridge/`) — Agent Operating Manual

Use this adapter whenever passing JSON between engines so schema mismatches never silently drop cues or zero-out timestamps.

## What It Fixes Automatically
1. **`text-engine/` → `sfx_engine/` (`adapt_text_events`):** Converts `timeMs` → `time_ms`, scales float `0..1` intensity → integer `1..5`, splits `target: "camera"` events out of the SFX stream, and maps `pop/whoosh/tick` → `text.reveal/transition.whip/text.tick`.
2. **`scene-engine/` → `sfx_engine/` (`adapt_scene_manifest`):** Converts `cues[]` → `events[]`, converts `frame` → `time_ms` using `fps`, skips non-hit J/L-cut markers (`audio_pre_roll`, `audio_tail`), and maps `CueKind` + `tag`/`sourceId` (`highlighter`, `redaction`, `glitch`, `whip`) → `sfx_engine` registry types.
3. **`camera/` → `hybrid_render_orchestrator/` (`adapt_camera_keyframes_for_orchestrator`):** Emits dual-compatible keyframes containing both `UnifiedCameraKeyframe` (`timeMs, txFrac, tyFrac, scale, rollDeg`) and orchestrator fields (`frame, t_sec, x, y, zoom, rotation`).
4. **`sfx_engine/` + `cinematic_audio_engine/` → `hybrid_render_orchestrator/` (`build_orchestrator_timeline`):** Enforces mutually exclusive `master_audio` (`normalize: false`) vs `buses: {voice, sfx, ambience}` (`normalize: true`).

## CLI Usage
```bash
python3 cinema_bridge/pipeline_bridge.py adapt-text --in text_events.json --out-sfx sfx_from_text.json --out-cam cam_from_text.json
python3 cinema_bridge/pipeline_bridge.py adapt-scene --in scene_manifest.json --fps 30 --out sfx_from_scene.json
python3 cinema_bridge/pipeline_bridge.py adapt-camera-events --in camera_events.json --out sfx_from_cam.json
```
