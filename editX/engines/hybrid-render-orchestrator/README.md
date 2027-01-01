# Hybrid Render Orchestrator

A standalone Python 3.11+ CLI package that renders a finished Rec.709 H.264 MP4 from a single declarative `timeline.json` manifest by splitting workloads cleanly across **FFmpeg** (heavy video/audio assembly, scaling, PiP compositing, blend modes, J/L-cut audio muxing/mixing) and **Remotion** (short, transparent alpha overlay clips only).

## Architecture & Upstream Contracts

- **Audio Module (Python DSP / FFmpeg)**: Never processed inside Chromium. Accepts either a pre-mastered `master_audio` (`.wav`/`.mp3`, ~-14 LUFS / <= -1.0 dBTP; skips double-normalization by default) or peak-aligned fallback `buses` (`voice`, `sfx`, `ambience`) mixed with FFmpeg `amix` and normalized via `loudnorm=I=-14:TP=-1.0:LRA=11`. Supports positive/negative `audio_offset_sec` for J/L-cuts.
- **Camera Module (Python/OpenCV + Remotion Bridge)**: Accepts pre-rendered camera-moved base clips and forwards `camera_keyframes` (inline JSON object or JSON file path) verbatim into synced Remotion overlay `props` so React/SVG/WebGL graphics stay locked to the footage (`matrix3d()` homography).
- **Text & Motion Graphics (Remotion)**: Invokes `npx remotion render` (or `--batch-remotion` via the bundled `batch_render.mjs` helper that calls `bundle()` once per entry point and loops `renderMedia()` over all cache-missed overlays) strictly for each overlay's active window (`start_sec`, `duration_sec`). Always passes `--props=<tmp_file.json>` (never inline JSON), injects locked `durationInFrames = round(duration_sec * fps)` and `fps`, and exports transparent `ProRes 4444 .mov` (`yuva444p10le`, `--image-format=png`) or `VP9 alpha .webm` (`yuva420p`, `--image-format=png`) with `--muted`.
- **Scene Layout / PiP / Transitions**: Handled directly in FFmpeg `filter_complex` with pixel-space `rect`, frame-snapped timing (`round(t * fps) / fps`), strict `z_index` sorting across `pip_tracks[]` and `remotion_overlays[]`, and `normal | screen | multiply | overlay` blend modes.
- **3D Hero Props (`.glb` via `@remotion/three` or Blender)**: Consumed identically to a `base_tracks[]` clip or a transparent `remotion_overlays[]` clip with zero 3D rendering inside the orchestrator.
- **Reserved `post_fx` Hook**: Optional no-op placeholder (`enabled: false`, `ffmpeg_vf: null`) positioned right before final FFmpeg encoding so future LUT/grain/color-grading filter chains can plug in without refactoring.

## Installation

```bash
pip install -e ".[dev]"
```

Requires **Python 3.11+**, **FFmpeg / FFprobe** on `PATH`, and **Node.js / `npx`** when rendering real Remotion compositions (not required for `--mock-remotion` or `--dry-run`). For `--batch-remotion`, your Remotion project should have `@remotion/bundler` and `@remotion/renderer` installed.

## CLI Usage

```bash
# 1. Validate timeline.json schema and referenced files
hybrid-render validate examples/timeline.json
hybrid-render validate examples/timeline.json --skip-file-check

# 2. Inspect FFmpeg vs. Remotion split and overlay cache HIT/MISS status
hybrid-render plan examples/timeline.json

# 3. Print exact FFmpeg command and filter_complex without executing
hybrid-render render examples/timeline.json --dry-run

# 4. Render end-to-end (per-overlay `npx remotion render`)
hybrid-render render examples/timeline.json --concurrency 4

# 5. Render end-to-end using single-bundle Node batch helper (best for 10+ overlays)
hybrid-render render examples/timeline.json --batch-remotion --concurrency 4

# 6. Render end-to-end without Chromium using FFmpeg transparent alpha test overlays
hybrid-render render examples/timeline.json --mock-remotion

# 7. Clear .render_cache/
hybrid-render clean-cache
```

You can also invoke the CLI via `python -m hybrid_render <subcommand>`.

## Package Layout

```text
src/hybrid_render/
  __init__.py               # Public Pydantic schema exports
  __main__.py               # `python -m hybrid_render` entrypoint
  schema.py                 # Pydantic v2 models and manifest loader
  cache.py                  # Deterministic SHA-256 content-hash cache (.render_cache/)
  remotion_runner.py        # `npx remotion render` + single-bundle batch runner + --mock-remotion
  ffmpeg_builder.py         # Frame-locked FFmpeg filter_complex builder, codec fallback, executor
  cli.py                    # Subcommands: validate, plan, render, clean-cache
  scripts/
    batch_render.mjs        # Single-bundle Node helper (bundle() once + renderMedia() loop)
tests/
  test_schema.py
  test_cache.py
  test_ffmpeg_builder.py
  test_remotion_and_e2e.py
examples/
  timeline.json
```

## Example `timeline.json`

```json
{
  "project": {
    "width": 1920,
    "height": 1080,
    "fps": 30,
    "aspect_bars": {
      "ratio": 2.39,
      "color": "black"
    },
    "output_path": "out/final_cut.mp4",
    "codec": "h264_nvenc"
  },
  "base_tracks": [
    {
      "id": "scene_01_cam_tracked",
      "src": "media/scene_01_opencv_tracked.mp4",
      "in_sec": 1.0,
      "out_sec": 9.0,
      "timeline_start_sec": 0.0,
      "camera_keyframes": {
        "fps": 30,
        "keyframes": [
          {
            "frame": 0,
            "t_sec": 0.0,
            "x": 0.0,
            "y": 0.0,
            "zoom": 1.0,
            "rotation": 0.0,
            "homography": [
              [1.0, 0.0, 0.0],
              [0.0, 1.0, 0.0],
              [0.0, 0.0, 1.0]
            ]
          },
          {
            "frame": 60,
            "t_sec": 2.0,
            "x": 18.5,
            "y": -6.0,
            "zoom": 1.08,
            "rotation": -0.4
          }
        ]
      }
    },
    {
      "id": "scene_02_3d_hero_prop",
      "src": "media/blender_glb_hero_clip.mp4",
      "in_sec": 0.0,
      "out_sec": 6.0,
      "timeline_start_sec": 8.0,
      "transition_in": {
        "type": "fade",
        "duration_sec": 0.5
      }
    }
  ],
  "pip_tracks": [
    {
      "id": "pip_broll_callout",
      "src": "media/broll_detail.mp4",
      "rect": {
        "x": 1360,
        "y": 120,
        "w": 480,
        "h": 270
      },
      "start_sec": 2.0,
      "end_sec": 7.5,
      "z_index": 15,
      "blend_mode": "screen"
    }
  ],
  "remotion_overlays": [
    {
      "id": "overlay_tracked_callout",
      "entry_point": "remotion/src/index.ts",
      "composition_id": "CameraLockedCallout",
      "props": {
        "headline": "Titanium Housing",
        "sublabel": "Grade-5 CNC Milled",
        "camera_keyframes": {
          "fps": 30,
          "keyframes": [
            {
              "frame": 0,
              "t_sec": 0.0,
              "x": 0.0,
              "y": 0.0,
              "zoom": 1.0,
              "rotation": 0.0,
              "homography": [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
              ]
            },
            {
              "frame": 60,
              "t_sec": 2.0,
              "x": 18.5,
              "y": -6.0,
              "zoom": 1.08,
              "rotation": -0.4
            }
          ]
        }
      },
      "start_sec": 1.0,
      "duration_sec": 4.0,
      "z_index": 20,
      "alpha_format": "prores4444"
    },
    {
      "id": "overlay_lower_third",
      "entry_point": "remotion/src/index.ts",
      "composition_id": "LowerThird",
      "props": {
        "title": "Hybrid Pipeline",
        "accent": "#00D4FF"
      },
      "start_sec": 8.5,
      "duration_sec": 3.5,
      "z_index": 30,
      "alpha_format": "vp9_alpha"
    }
  ],
  "audio": {
    "master_audio": "media/master_mix_minus14lufs.wav",
    "audio_offset_sec": -0.25
  },
  "post_fx": {
    "enabled": false,
    "ffmpeg_vf": null
  }
}
```

## Running Tests

```bash
pytest -v
# or without pytest installed:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
