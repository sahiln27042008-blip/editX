# `engines/lookdev-engine/`

DaVinci Resolve-style cinema color science, wide-gamut scene-referred DI pipeline, `.cube` 3D LUT compiler, optical film physics, GLSL 330 GPU backend, and Rec.709 broadcast QA for the `editX` monorepo.

## Quickstart
```bash
cd engines/lookdev-engine
PYTHONPATH=. python3 tests/test_lookdev.py
PYTHONPATH=. python3 -m lookdev_engine grade --video input.mp4 --preset kodak_2383_doc --out graded.mp4
PYTHONPATH=. python3 -m lookdev_engine audit --video graded.mp4 --before input.mp4 --out-dir out_qa/
```

## Documentation for Humans & AI Agents
- **`SKILL.md`** — Zero-read operating manual (start here).
- **`references/api_reference.md`** — Exact Python function signatures, parameters, and copy-paste recipes for every module.
- **`references/orchestrator_integration.md`** — `hybrid-render-orchestrator` `timeline.json` hooks, `above_lut: true` bypass, FFmpeg grain-plate blending, and 10-bit/ProRes export.

## Dependencies
- Core: Python 3.11+, `numpy`, `opencv-python-headless`, `scipy`, `pillow`, `ffmpeg`
- Optional: `moderngl` (GPU GLSL 330 acceleration), `pytest` (test runner; also works via `python3 -m unittest`)
