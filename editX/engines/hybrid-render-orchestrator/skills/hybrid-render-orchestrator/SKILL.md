---
name: hybrid-render-orchestrator
description: Operate, integrate, or extend the Hybrid Render Orchestrator (FFmpeg + Remotion transparent overlay pipeline) from timeline.json without reading the full codebase.
---

# Hybrid Render Orchestrator — Engine Skill

Use this engine to assemble a final Rec.709 H.264 MP4 (`yuv420p`, `+faststart`, AAC audio) from a single declarative `timeline.json`.

## Scope Boundaries (Strict)

- **Use this engine for**: timeline validation, FFmpeg base-clip trimming/scaling/padding, PiP compositing (`normal|screen|multiply|overlay`), strict `z_index` layering, Remotion alpha overlay rendering + SHA-256 caching, audio muxing/bus mixing + J/L-cut offsets, optional aspect bars, and final MP4 encoding.
- **Do NOT implement here**: color grading, LUTs, typography/React components, OpenCV camera physics, transition design, audio DSP/ducking, or 3D `.glb` rendering. Pass those outputs into `timeline.json` (or plug a filter string into `post_fx.ffmpeg_vf`).

## `timeline.json` Contract

Top-level keys (strict — unknown keys are rejected):

| Key | Required | Contract |
| --- | --- | --- |
| `project` | Yes | `{width (even), height (even), fps, output_path, codec: "libx264"\|"h264_nvenc", aspect_bars?, crf?, preset?, audio_bitrate?, audio_sample_rate?}` |
| `base_tracks[]` | Yes (>=1) | `{id, src, in_sec=0, out_sec, timeline_start_sec=0, transition_in?: {type, duration_sec}, camera_keyframes?: path\|object}` |
| `pip_tracks[]` | No | `{id, src, rect: {x, y, w, h}, start_sec, end_sec, in_sec=0, z_index=10, blend_mode: "normal"\|"screen"\|"multiply"\|"overlay"}` |
| `remotion_overlays[]` | No | `{id, entry_point, composition_id, props: {...}, start_sec, duration_sec, z_index=20, alpha_format: "prores4444"\|"vp9_alpha", rect?}` |
| `audio` | No | `{master_audio?: path, buses?: {voice?, sfx?, ambience?}, audio_offset_sec=0.0, normalize?: bool\|null}` — `master_audio` and `buses` are mutually exclusive |
| `post_fx` | No | `{enabled: false, ffmpeg_vf: null}` — reserved no-op hook placed right before final `format=yuv420p` |

### Upstream Adapter Rules

1. **Audio**: Never route audio through Remotion (`--muted` is always set). `master_audio` skips `loudnorm` by default (already mastered at ~-14 LUFS / -1.0 dBTP). `buses` runs FFmpeg `amix` + `loudnorm=I=-14:TP=-1.0:LRA=11`. Positive `audio_offset_sec` uses `adelay`; negative uses `atrim`.
2. **Camera keyframes**: Pass `camera_keyframes` (file path or inline JSON dict with `x, y, zoom, rotation, homography`) verbatim on `base_tracks[]` and inside `remotion_overlays[].props`. File paths inside `props.camera_keyframes` are auto-resolved to JSON objects before hashing and before writing Remotion's `props.json`.
3. **3D hero props (`.glb`)**: Pre-render externally (Blender or `@remotion/three`) and reference either as a `base_tracks[]` clip or a transparent `remotion_overlays[]` clip.

## CLI Playbook

Entrypoint: `hybrid-render` (or `python -m hybrid_render`).

```bash
hybrid-render validate <timeline.json> [--skip-file-check]
hybrid-render plan <timeline.json> [--cache-dir .render_cache] [--json]
hybrid-render render <timeline.json> [--cache-dir .render_cache] [--concurrency N] \
    [--dry-run] [--mock-remotion] [--batch-remotion] [--timeout 300] [--retries 2]
hybrid-render clean-cache [--cache-dir .render_cache]
```

- Always run `validate` or `plan --json` before `render` in automated pipelines.
- Use `--mock-remotion` in CI or headless environments without Chromium/Node.
- Use `--batch-remotion` when rendering 10+ cache-missed overlays (runs `src/hybrid_render/scripts/batch_render.mjs`: calls `bundle()` once per `entry_point`, then loops `renderMedia()`).

## Critical Invariants (Already Enforced Internally)

1. **Props via file**: Never inline JSON on the CLI — written to a temp `.json` file and passed via `--props=<path>`.
2. **Alpha transparency**: `prores4444` uses `--codec=prores --prores-profile=4444 --pixel-format=yuva444p10le --image-format=png` (`.mov`); `vp9_alpha` uses `--codec=vp9 --pixel-format=yuva420p --image-format=png` (`.webm`) AND prepends `-c:v libvpx-vp9` before `-i` in FFmpeg so alpha decodes properly.
3. **Frame-locked timing**: `durationInFrames = max(1, round(duration_sec * fps))` and `fps` are injected into `props.json`; FFmpeg snaps track/overlay boundaries via `round(t * fps) / fps`.
4. **Deterministic cache**: `.render_cache/<sha256>.{mov,webm}` keyed on `(entry_point, composition_id, canonical_props, duration_sec, fps, width, height, alpha_format)`. Atomic rename (`os.replace`) prevents partial cache corruption.
5. **Codec fallback**: `h264_nvenc` is probed with a 1-frame null encode and falls back cleanly to `libx264` if no NVENC GPU is available.

## Python API Quick Reference

```python
from pathlib import Path
from hybrid_render.schema import load_manifest
from hybrid_render.cache import OverlayCache
from hybrid_render.remotion_runner import RemotionRunnerConfig, render_all_overlays
from hybrid_render.ffmpeg_builder import build_ffmpeg_plan, execute_ffmpeg_plan

manifest = load_manifest("timeline.json")
cache = OverlayCache(".render_cache")
overlays = render_all_overlays(
    manifest.remotion_overlays,
    manifest.project,
    cache,
    RemotionRunnerConfig(batch_remotion=True, concurrency=4),
    base_dir=Path(".").resolve(),
)
plan = build_ffmpeg_plan(
    manifest,
    {oid: res.output_path for oid, res in overlays.items()},
    base_dir=Path(".").resolve(),
)
out_mp4 = execute_ffmpeg_plan(plan)
```

## Verification

```bash
pytest -v
# Fallback without pytest:
PYTHONPATH=src python3 -m unittest discover -s tests -v
node --check src/hybrid_render/scripts/batch_render.mjs
```
