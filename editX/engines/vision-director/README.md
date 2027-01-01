# `editX` — `engines/vision-director`

Central spatial-perception, semantic clip-matching, smart auto-reframing, and post-render visual-QA engine for the `editX` modular cinema monorepo.

## Modules
1. `shot_indexer.py` — Hard-cut shot segmentation, dense optical-flow camera motion classification, pluggable semantic caption/embedding backend, and SHA-256 incremental `clip_index.json`.
2. `clip_matcher.py` — 5-factor audio-visual semantic alignment with a hard `NEEDS_CLIP` mismatch rejection gate (`matched_timeline.json`).
3. `perception.py` — Pluggable detector (`ONNXYOLODetector` + zero-download `OpenCVFallbackDetector`), IOU + constant-velocity Kalman tracker, burned-in text detection, and temporal occupancy heatmaps.
4. `reframer.py` — Deadzone-damped virtual camera (`16:9 -> 9:16` / custom aspect) with edge-clip containment and automatic `split_screen` / `virtual_cut` / `zoom_out_pillarbox` multi-subject switcher.
5. `layout_solver.py` — Platform safe-zone masks (`9:16` & `16:9`), exact Pillow text measurement pre-check, 2D integral image O(1) negative-space solver, and WCAG 2.1 contrast/scrim optimization.
6. `qa_critic.py` — 5 deterministic post-render pixel/CV audits, annotated 3x3 contact sheet (`qa_contact_sheet.jpg`), structured override patches, and `--auto-fix` re-solver.
7. `cli.py` — `python3 -m vision_director {index,match,reframe,place,qa,run-all}`.

## Quickstart
```bash
cd engines/vision-director
pip install -e ".[dev]"
pytest -v
```
