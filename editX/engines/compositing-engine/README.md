# `engines/compositing-engine`

Film-level (Tier 1–4) VFX compositing, matting, depth, 3D camera, deep compositing, and PBR relighting engine for the `editX` modular cinema monorepo.

## AI Operating Manuals (Zero Code-Read)
- **`SKILL.md`** — Master AI operating manual (boundaries, color rules, full 20-module API map, CLI commands, and QA thresholds).
- **`skills/matting-and-keying.md`** — Matting backends, trimap/guided refinement, DIS/RAFT stabilization, decontamination, and chroma/IBK/additive keying.
- **`skills/depth-and-3d-camera.md`** — Shot-normalized depth (`255=near`), Z-slicing, 6-DoF visual odometry, non-planar 3D ray-marched shadows, and analytical deep compositing.
- **`skills/cinema-relighting-and-aces.md`** — Camera-Log -> ACEScg, intrinsic delighting, 360° HDRI, SH+GGX+SSS PBR relighting, separated vector motion blur, lens optics, and ACES Filmic ODT.
- **`skills/editx-wiring-aov-and-qa.md`** — SHA-256 caching, `orchestrator_layers.json`, multi-channel AOVs + Cryptomatte, ProPainter temporal inpainting, VP9/ProRes 4444/16-bit export, and QA.

## Running Tests & Demos
```bash
# Run all 33 unit + end-to-end CLI/FFmpeg tests (CPU-only, offline-safe)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run visual VFX showcase demos
PYTHONPATH=src python3 demo/tier3_showcase.py
PYTHONPATH=src python3 demo/tier4_cinema_showcase.py
PYTHONPATH=src python3 demo/film_level_all6_showcase.py
```
