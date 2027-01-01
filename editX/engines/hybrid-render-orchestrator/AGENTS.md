# AGENTS.md — Hybrid Render Orchestrator

This repository contains the **Hybrid Render Orchestrator** engine (`hybrid_render`), a Python 3.11+ CLI that renders a finished Rec.709 H.264 MP4 from a single `timeline.json` manifest by splitting heavy video/audio work into **FFmpeg** and invoking **Remotion** only for short, transparent alpha overlays.

For the full machine-oriented operational playbook (schemas, CLI flags, Python API signatures, and invariants), read:
- **`skills/hybrid-render-orchestrator/SKILL.md`**

## Fast Orientation (No Need to Read Full Source)

- **Owns**: `timeline.json` validation (`schema.py`), SHA-256 overlay caching (`cache.py`), Remotion subprocess & single-bundle Node batch execution (`remotion_runner.py`, `scripts/batch_render.mjs`), FFmpeg `filter_complex` assembly & Rec.709 MP4 export (`ffmpeg_builder.py`), and CLI (`cli.py`).
- **Does NOT own**: Color grading, LUTs, typography/CSS rendering, camera physics, transition design, audio cleanup/ducking, or 3D mesh rendering. Keep those in their upstream engines and pass outputs in via `timeline.json` or the reserved `post_fx` hook.

## Core Commands

```bash
# Validate schema + referenced files
hybrid-render validate timeline.json

# Inspect FFmpeg vs Remotion split and .render_cache/ HIT/MISS status
hybrid-render plan timeline.json --json

# Inspect exact FFmpeg command & filter_complex without running FFmpeg
hybrid-render render timeline.json --dry-run

# Render without Chromium (CI / smoke test)
hybrid-render render timeline.json --mock-remotion

# Render with Remotion (single-bundle Node batch mode for 10+ overlays)
hybrid-render render timeline.json --batch-remotion --concurrency 4

# Run test suite
pytest -v
```
