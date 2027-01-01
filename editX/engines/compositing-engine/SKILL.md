---
name: compositing-engine
description: Zero-read master AI operating manual for editX engines/compositing-engine (Tier 1-4 Film-Level VFX: ACEScg, matting, keying, optical-flow stabilization, decontamination, depth, 3D camera/shadows, deep compositing, delighting, 360 HDRI PBR relighting, Cryptomatte AOVs, and QA).
---

# `engines/compositing-engine` — Master AI Operating Manual (Zero Code-Read)

Use this manual to run the entire `editX` VFX compositing subsystem without reading any Python source files. For deep copy-pasteable recipes, load the focused skill docs in `skills/`:
- `skills/matting-and-keying.md` — Matting, trimap/guided refine, DIS/RAFT stabilization, decontamination, chroma/IBK/additive/luma/diff keying.
- `skills/depth-and-3d-camera.md` — Shot-normalized depth (`255=near, 0=far`), Z-slicing, 6-DoF camera solve, 3D ray-marched shadows, and analytical deep compositing.
- `skills/cinema-relighting-and-aces.md` — Camera-Log -> ACEScg, intrinsic delighting, 360° HDRI, SH+GGX+SSS PBR relighting, light wrap, separated vector motion blur, lens optics, and ACES Filmic ODT.
- `skills/editx-wiring-aov-and-qa.md` — SHA-256 caching, `orchestrator_layers.json`, multi-channel AOV + Cryptomatte, ProPainter temporal inpainting, VP9/ProRes4444/16-bit export, and QA self-healing.

---

## 1. Strict Pipeline Boundaries
- **OWNS:** Linear/ACEScg premultiplied compositing math, foreground & promptable matting, bidirectional DIS/RAFT optical-flow stabilization, broadcast core+edge/IBK/additive/luma/diff keying + luma-preserving despill, linear push-pull edge color decontamination, shot-normalized RGB-guided depth + Z-slicing + normals, 6-DoF visual odometry + non-planar 3D ray-marched shadows, analytical deep volumetric compositing, intrinsic delighting, 360° HDRI + SH/GGX/SSS PBR relighting, light wrap / rim light / contact & planar shadows, separated FG/BG vector motion blur + lens optics, temporal clean plates/ProPainter inpainting, Cryptomatte AOVs, SHA-256 caching, and automated QA.
- **DOES NOT OWN:** Camera dolly/parallax/rack-focus rendering (`engines/camera/`), typography/kinetic text (`engines/text-engine/`), layout/pacing (`engines/scene-engine/`), global LUTs/grading (`engines/lookdev-engine/`), 16:9->9:16 reframing/tracking (`engines/vision-director/`), or final MP4 encode (`engines/hybrid-render-orchestrator/`).

---

## 2. Non-Negotiable Rules
1. **Linear-Light / ACEScg Only:** Convert all sRGB/Rec.709 inputs with `to_linear()` (or Camera-Log with `camera_log_to_acescg()`) BEFORE blending, blurring, wrapping, delighting, or decontaminating. Encode back with `to_srgb()`, `to_rec709()`, or `aces_filmic_tonemap()` only at final display output.
2. **Premultiplied Alpha Always:** Call `premultiply(rgb_lin, alpha)` before `over`, `screen`, `multiply`, `softlight`, or `deep_flatten`. Never blend straight sRGB pixels (causes dark rings).
3. **Always Decontaminate Cutouts:** Run `decontaminate_foreground(rgb_lin, alpha)` before placing any cutout over dark obsidian plates or bright kinetic titles.
4. **Delight Before Relighting:** Run `delight_subject(rgb_lin, alpha)` before `relight_pbr_25d()` so baked-in studio shadows do not fight the new scene's 360° HDRI.
5. **Depth Convention (`engines/camera/`):** `depth_map.mp4` MUST be shot-normalized (`p2..p98`, never per-frame min/max) with **`255 = nearest foreground`, `0 = farthest background`**.

---

## 3. Complete Public API Map (Import from `compositing_engine`)
| Capability | Module | Primary Symbols |
| :--- | :--- | :--- |
| Linear / Premult / Porter-Duff | `color_math.py` | `to_linear`, `to_rec709`, `to_srgb`, `linear_to_uint8`, `premultiply`, `unpremultiply`, `over`, `under`, `op_in`, `op_out`, `screen`, `add`, `multiply`, `softlight`, `composite` |
| Matting & Guided Trimap | `matting.py` | `create_matting_backend`, `build_trimap`, `guided_filter`, `refine_matte`, `MatteRefineConfig` |
| Bidirectional Flow Stabilizer | `temporal_stabilizer.py` | `TemporalStabilizer`, `TemporalStabilizerConfig`, `create_flow_backend`, `stabilize_sequence` |
| Keying & Despill | `keying.py` | `chroma_key`, `ChromaKeyConfig`, `despill`, `luma_key`, `difference_key`, `additive_key`, `ibk_clean_screen`, `ibk_key` |
| Edge Color Decontamination | `decontamination.py` | `decontaminate_foreground` |
| Shot Depth, Z-Slice & Normals | `depth_engine.py` | `create_depth_backend`, `guided_depth_upsample`, `estimate_shot_depth`, `slice_depth_band`, `depth_to_normals`, `save_depth_png16_sequence` |
| 2.5D Wrap, Rim & Contact Shadow | `relighting_25d.py` | `apply_light_wrap`, `generate_rim_light`, `generate_contact_shadow` |
| Clean Plate & 2D Inpaint | `clean_plate.py` | `build_clean_plate`, `inpaint_mask` |
| Optical Match & Auto-Light | `optical_match.py` | `estimate_scene_lighting`, `match_edge_defocus`, `match_motion_blur`, `match_plate_grain` |
| ACEScg, Filmic & Lens Optics | `aces_and_optics.py` | `linear_srgb_to_acescg`, `acescg_to_linear_srgb`, `aces_filmic_tonemap`, `apply_lens_distortion`, `save_float32_plate`, `load_float32_plate` |
| Analytical Deep Compositing | `deep_comp.py` | `DeepSampleLayer`, `deep_flatten`, `deep_holdout` |
| SH+GGX+SSS PBR & Planar Shadow | `pbr_relight.py` | `estimate_sh_lighting`, `relight_pbr_25d`, `project_planar_shadow` |
| Live GPU Runners & ProPainter | `neural_runtime.py` | `detect_runtime_capabilities`, `ensure_model_weights`, `MatAnyoneRunner`, `VideoDepthAnythingRunner`, `ProPainterRunner` |
| 6-DoF Camera & 3D Mesh Shadow | `camera_3d.py` | `solve_camera_trajectory`, `project_world_anchor`, `project_mesh_shadow` |
| Intrinsic Delighting | `intrinsic_delight.py` | `decompose_intrinsic`, `delight_subject` |
| 360° Full-Sphere HDRI | `hdri_env.py` | `estimate_360_hdri`, `hdri_to_sh_lighting` |
| OCIO Camera-Log & Cryptomatte | `ocio_and_exr.py` | `camera_log_to_linear`, `camera_log_to_acescg`, `build_cryptomatte_layer`, `extract_cryptomatte_mask`, `write_multichannel_aov` |
| Separated Vector Blur & Flare | `optical_motion_blur.py` | `vector_motion_blur_separated`, `apply_calibrated_lens_flare` |
| Cache, Recipes & QA | `cache_and_recipes.py`, `qa_audit.py` | `ContentHashCache`, `build_orchestrator_layers`, `run_qa_audit`, `render_qa_sheet` |

---

## 4. Backend Selection (CPU CI vs. CUDA GPU)
| Task | CPU / GitHub Actions (`ubuntu-latest`) | CUDA GPU Node (Kaggle / Colab / Render) |
| :--- | :--- | :--- |
| Matting | `onnx_cpu` (auto-falls back to `trimap_grabcut_fallback`) | `rvm_gpu`, `birefnet_sam2_gpu`, or `MatAnyoneRunner` |
| Optical Flow | `dis_cpu` (default, fast & sharp) or `farneback_cpu` | `raft_torch` or `raft_onnx` |
| Depth | `depth_anything_v2_onnx` (auto-falls back to `focus_edge_fallback`) | `depth_anything_v2_torch` or `VideoDepthAnythingRunner` |
| Video Inpainting | `ProPainterRunner(flow_backend="dis_cpu")` | `ProPainterRunner(flow_backend="raft_torch")` |

---

## 5. CLI Quick Reference (`PYTHONPATH=src python3 -m compositing_engine ...`)
```bash
# Cutout (with optional vision-director bbox JSON, DIS stabilization, decontamination)
python3 -m compositing_engine cutout --video clip.mp4 --backend onnx_cpu [--bbox-json tracks.json] --stabilize --decontaminate --out-dir comp_out/

# Broadcast Core+Edge Chroma Key + Luma-Preserving Despill
python3 -m compositing_engine chroma-key --video green.mp4 --color green --despill average --out fg_alpha.webm

# Shot-Normalized RGB-Guided Depth Map (255=near, 0=far) + optional 16-bit PNGs
python3 -m compositing_engine depth --video clip.mp4 --backend depth_anything_v2_onnx --guided-upsample [--png16-dir depth16/] --out depth_map.mp4

# Z-Depth Plane Band Matte
python3 -m compositing_engine z-slice --depth depth_map.mp4 --z-min 0.45 --z-max 1.0 --falloff 0.08 --out slice_matte.mp4

# 2.5D Relighting (light wrap + depth-normal rim light + contact shadow)
python3 -m compositing_engine relight --fg fg_alpha.webm --bg behind_layer.mp4 [--depth depth_map.mp4] --wrap-px 8 --rim-angle 45 --rim-color "#F5C542" --out-dir relight_out/

# Temporal Median Clean Plate
python3 -m compositing_engine clean-plate --video clip.mp4 --out clean_plate.png

# Emit orchestrator_layers.json for engines/hybrid-render-orchestrator/
python3 -m compositing_engine recipe-text-behind --base clip.mp4 --fg fg_alpha.webm --text title_alpha.webm [--fog fog.webm] [--shadow contact_shadow_alpha.webm] [--rim rim_alpha.webm] [--depth depth_map.mp4] --out orchestrator_layers.json

# Automated Matte & Depth QA + 4-Panel Diagnostic Sheet
python3 -m compositing_engine qa --rgb clip.mp4 --matte fg_alpha.webm [--depth depth_map.mp4] [--comp final.mp4] --out-dir qa_out/
```

---

## 6. Downstream `editX` Contracts & QA Thresholds
- **`orchestrator_layers.json` Z-Order:** `z=0` base plate (`normal`) -> `z=15` depth-sliced fog (`screen`) -> `z=20` `text-engine` title (`normal`) -> `z=25` contact/planar shadow (`multiply`) -> `z=30` decontaminated `foreground_alpha.webm` (`normal`) -> `z=35` light-wrap / `rim_light_alpha.webm` (`screen`).
- **Alpha Delivery Codecs:** VP9 `yuva420p` (`.webm`, web/orchestrator default), ProRes 4444 `yuva444p10le`/`yuva444p12le` (`.mov`, grading/cinema handoff), or 16-bit PNG / float32 AOV bundles.
- **QA Self-Healing Thresholds (`comp_qa_report.json`):**
  - `temporal_area_flicker_pct`: PASS `<= 8%`, WARN `8–15%`, FAIL `> 15%` -> enable `--stabilize` (`dis_cpu`/`raft_torch`).
  - `edge_halo_score`: PASS `<= 0.18`, WARN `0.18–0.32`, FAIL `> 0.32` -> enable `--decontaminate` and `erode_px=0.5..1.5`.
  - `hole_and_island_count`: PASS `<= 2`, WARN `3–6`, FAIL `> 6` -> keep `fill_holes=True` and raise `min_area_frac`.
  - `depth_pump_score`: PASS `<= 0.06`, WARN `0.06–0.12`, FAIL `> 0.12` -> ensure shot-level `p2..p98` calibration + temporal EMA.
