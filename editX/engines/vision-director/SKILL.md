---
name: vision-director
description: Complete zero-read AI operating manual for editX engines/vision-director (v0.5.0) — spatial perception, semantic clip matching, 16:9->9:16 active-speaker auto-reframing, collision-free overlay placement, Tier-4 documentary editorial direction, optical stabilization, and post-render OCR/pixel visual QA.
---

# `engines/vision-director` (`v0.5.0`) — Zero-Read AI Operating Manual

> **For any AI agent working in `editX`:** You do **NOT** need to read any Python source file inside `vision_director/` to use, chain, or integrate this engine. Every CLI command, Python import, JSON contract, environment variable, exit code, and guardrail is documented below and in `references/SCHEMAS.md` and `references/WORKFLOWS.md`.

---

## 1. Mission & Strict Separation of Concerns

`vision-director` is the **eyes, spatial solver, editorial director, and visual QA gate** of `editX`. It permanently eliminates four failure modes that text-only LLMs cannot solve:
1. **Spatial Blindness & Overlay Collisions** → solved by `layout_solver.py` (temporal negative space + 2D integral image + exact Pillow font pre-measurement + WCAG 2.1 scrims).
2. **Semantic Clip-to-Script Mismatches** → solved by `shot_indexer.py` + `clip_matcher.py` (hard-cut shot segmentation + dense embeddings + hard `NEEDS_CLIP` rejection gate).
3. **Broken 16:9 → 9:16 Vertical Reframing** → solved by `perception.py` + `reframer.py` + `stabilizer.py` (ByteTrack + active-speaker lip/audio switching + 3D gaze look-room + Savitzky-Golay smoothing + 0% edge-clip clamp + auto `split_50_50` / `virtual_cut`).
4. **Unverified Blind Renders & Robotic Pacing** → solved by `editorial_director.py` + `qa_critic.py` (J/L-cuts, 180° axis continuity, LAB color harmony, music downbeat snapping, emotional holds, 7-check pixel/OCR/AV-sync QA + 3×3 contact sheet + `--auto-fix`).

### What `vision-director` DOES vs DOES NOT Do
- **DO call `vision-director` for:** clip indexing, shot segmentation, semantic clip matching, documentary cut planning (J/L-cuts, downbeat snapping, emotional holds), optical stabilization, 16:9→9:16 reframing, collision-free HUD/text coordinate solving, and post-render visual QA.
- **DO NOT use `vision-director` for:** final typography rendering (`text-engine`), video transitions (`scene-engine`), stylized camera shake/FX (`camera`), SFX synthesis (`sfx-engine`), speech/music generation (`cinematic-audio-engine`), or final mastering encodes (`hybrid-render-orchestrator`).

---

## 2. Installation & Runtime Modes

```bash
cd engines/vision-director
pip install -e ".[dev]"                  # CPU-only core (OpenCV, NumPy, Pillow, SciPy, Pydantic)
pip install -e ".[vision,semantic,ocr]"  # Optional GPU/neural extras (YOLOv11, ONNX, SigLIP, EasyOCR)
```

| Mode | Required Setup | Active Backends |
|---|---|---|
| **CPU-Only / CI Default** | Core deps only (zero API keys, zero downloads) | OpenCV Haar/Skin + ByteTrack + LAB Silhouette + Farneback Flow + 128d Dense Concept Embeddings + CPU Glyph OCR + Deterministic Film Critic |
| **Neural GPU / Local Film** | `pip install -e ".[vision,semantic,ocr]"` + `python3 -m vision_director download-models --preset film` | YOLOv11n + SCRFD + SAM 2.1 + Light-ASD + L2CS 3D Gaze + Depth Anything V2 + SigLIP + EasyOCR |
| **Multimodal VLM Film** | Set `GEMINI_API_KEY=<key>` | Gemini 2.5 Flash shot subtext/emotion captioner + Gemini 2.5 Pro Director Critic (auto-falls back to CPU if unset) |

Environment variables:
- `GEMINI_API_KEY` — enables live `GeminiVLMSemanticProvider` and `GeminiVLMDirectorCritic`.
- `VISION_DIRECTOR_MODELS_DIR` — overrides local ONNX/PyTorch model cache (default: `~/.cache/editx-vision-director/models`).

---

## 3. Complete CLI Reference (All 10 Subcommands)

Invoke via `python3 -m vision_director <subcommand> ...` (or `vision-director <subcommand> ...` after `pip install -e .`).

### 1. `index` — Segment raw video folders into atomic shots
```bash
python3 -m vision_director index --clips-dir raw_clips/ --out clip_index.json
```
- Splits multi-cut videos into atomic shots `[in_sec, out_sec]`, classifies camera motion (`static`, `pan_left`, `pan_right`, `zoom`, `aerial_flyover`, `handheld_action`), `shot_size`, `lighting_mood`, palette, and dense embeddings.
- **Incremental SHA-256 cache:** Re-running skips unchanged files automatically.

### 2. `match` — Semantically match script beats / words to indexed shots
```bash
python3 -m vision_director match \
  --index clip_index.json \
  --script beats.json \
  [--words words.json] \
  --aspect 9:16 \
  --min-score 0.45 \
  [--no-split-screen] \
  --out matched_timeline.json
```
- Emits `status: "MATCHED"` or `status: "NEEDS_CLIP"` (with top-3 `rejected_candidates[]` and reasons).

### 3. `direct` — Tier-4 Documentary Editorial Director
```bash
python3 -m vision_director direct \
  --index clip_index.json \
  --script beats.json \
  [--words words.json] \
  --aspect 9:16 \
  --min-score 0.42 \
  --out director_cut_plan.json
```
- Optimizes semantic fit + shot-size progression + 180° screen-direction continuity + CIE LAB color harmony + J-Cut/L-Cut audio offsets + emotional speaker holds + `director_grade` (`A+` / `A` / `B` / `C`).

### 4. Atomic Action Vault (Anti-Hallucination Sports & Documentary Search)
Zero-vector-DB SQLite + `FTS5` + 384-dim `bge-small-en-v1.5` CPU ONNX vault solving mixed-state shots and slang commentary:
```bash
# Ingest raw clips -> 2.0s 2x2 filmstrips -> state-change split (0.20s safety trim) -> clip_vault.db
python3 -m vision_director vault-ingest --clips-dir raw_clips/ --vault clip_vault.db --domain football [--workers 4] [--force]

# Batch query rewrite -> SQL pre-filter + hybrid cosine(0.65)/BM25(0.25)/dur(0.10) -> Top-5 VLM rerank -> hard NEEDS_CLIP
python3 -m vision_director vault-match --vault clip_vault.db --script beats.json --domain football --out matched_timeline.json [--min-score 0.52] [--no-rerank]

# Merge parallel MeshCompute v2 shard_index.json outputs (from plugins/clip_vault_shard.py) into one idempotent vault
python3 -m vision_director vault-merge --shards-dir shards/ --vault clip_vault.db
```
- **Schema (`clip_vault.db`):** `clips(clip_id, file_path, file_sha256, in_sec, out_sec, duration_sec, action_verb, scene_caption, subject, camera, energy, contaminants_json, strip_path, embedding BLOB, domain)` + `clips_fts` (`FTS5`).
- **Hard `NEEDS_CLIP` rule:** If `top_score < min_score` (default `0.52`) or the VLM filmstrip judge returns `NONE`, `vault-match` emits `status: "NEEDS_CLIP"` with `missing_shot_query` and `rejected_candidates[]` — never substitutes a mismatched clip.

### 4. `stabilize` — Pre-reframe optical-flow affine stabilization
```bash
python3 -m vision_director stabilize --video shaky_broll.mp4 --out stabilized.mp4
```
- Run **before** `reframe` on shaky handheld B-roll so 9:16 zoom doesn't amplify jitter.

### 5. `reframe` — Smart 16:9 → 9:16 (or custom aspect) Auto-Reframer
```bash
python3 -m vision_director reframe \
  --video clip.mp4 \
  --target-aspect 9:16 \
  --multi-subject-mode auto \
  [--words words.json] \
  --out-plan reframe_plan.json \
  [--render-out reframed.mp4]
```
- `--multi-subject-mode`: `auto` (picks `active_speaker_cut` if active speech detected, else `split_screen` for wide 2-subject shots) | `active_speaker_cut` | `split_screen` | `virtual_cut` | `zoom_out_pillarbox`.
- Outputs dual-compatible `UnifiedCameraKeyframe[]` + deterministic `ffmpeg_crop` filter expressions + `visual_events[]`.

### 6. `place` — Collision-free negative-space overlay & HUD placer
```bash
python3 -m vision_director place \
  --video clip.mp4 \
  --requests overlay_requests.json \
  --aspect 16:9 \
  [--letterbox-239] \
  --out placement_plan.json
```
- Guarantees `0%` face occlusion, `0%` overlap between concurrent overlays, zero text overflow (pre-measured via Pillow), WCAG 2.1 contrast `>= 4.5:1` scrims, and optional `leader_line` + `depth_layer` hints.

### 7. `qa` — Post-render Visual QA Critic & Auto-Repair
```bash
python3 -m vision_director qa \
  --video final_render.mp4 \
  [--plan placement_plan.json] \
  --out-dir qa_out/ \
  [--auto-fix]
```
- Runs 7 checks (`subject_edge_clip`, `face_overlay_occlusion`, `text_container_overflow`, `contrast_and_legibility`, `dead_frame_check`, `ocr_text_readback`, `av_sync_drift`).
- Outputs `qa_out/qa_report.json` + `qa_out/qa_contact_sheet.jpg` (+ `fixed_placement_plan.json` if `--auto-fix` repaired failures).
- **CI Exit Codes:** Returns `0` for `PASS` / `WARN` / `AUTO_FIXED`; returns `2` for `FAIL` / `NEEDS_HUMAN_REVIEW`.

### 8. `run-all` — End-to-End `editX` Bundle Chain
```bash
python3 -m vision_director run-all \
  --clips-dir raw_clips/ \
  --script beats.json \
  [--words words.json] \
  [--requests overlay_requests.json] \
  --aspect 9:16 \
  --out-dir bundle_out/
```
- Chains `index -> match -> reframe -> place` and writes `bundle_out/editx_vision_bundle.json`.

### 9. `download-models` — Neural Weight Manager
```bash
python3 -m vision_director download-models --preset film [--cache-dir <dir>] [--dry-run]
```
- Presets: `core` (`yolo11n`, `scrfd_2.5g`), `editorial` (+ `light_asd`, `l2cs_gaze`), `film` (all 6 including `sam2_tiny`, `depth_anything_v2`).

### 10. `benchmark` — Torture-Test Verification Suite
```bash
python3 -m vision_director benchmark [--clips-dir real_clips/] --out-dir bench_out/
```
- Evaluates jitter reduction, edge clip, face occlusion, WCAG contrast, 3D gaze, downbeat snapping, and director grade (`bench_out/benchmark_report.json`).

---

## 4. Python Library Quick Imports

When orchestrating in Python (e.g., from `cinema-bridge` or `hybrid-render-orchestrator`):

```python
from vision_director.shot_indexer import build_or_update_clip_index, SigLIPSemanticProvider
from vision_director.clip_matcher import match_clips_to_script, beats_from_words
from vision_director.editorial_director import direct_documentary_timeline
from vision_director.stabilizer import compute_and_stabilize_video, detect_peak_action_time_sec
from vision_director.reframer import compute_reframe_plan, render_reframed_video
from vision_director.layout_solver import solve_overlay_placements
from vision_director.qa_critic import run_visual_qa
from vision_director.vlm_providers import GeminiVLMSemanticProvider, GeminiVLMDirectorCritic, trim_awkward_boundary_frames
from vision_director.neural_backends import download_models, HeadPose3DEstimator, SAM2SilhouetteSegmenter
from vision_director.schemas import AudioBeatGrid, OverlayRequest, ScriptBeat, WordAlignment
```

---

## 5. `editX` Integration Map (At a Glance)

| Connected `editX` Engine | Direction | Exact File / Field Contract |
|---|---|---|
| `cinematic-audio-engine` | **Upstream →** | `words.json` (`[{start, end, word}]`), `AudioBeatGrid` (`beats_ms`, `downbeats_ms`, `transients_ms`, `room_tone_crossfade_sec`) |
| `scene-engine` & `text-engine` | **→ Downstream** | `placement_plan.json` (`placements[]` `SlotRect`, `wrapped_lines`, `font_size_px`, `recommended_scrim_opacity`, `text_color`, `leader_line`, `depth_layer`, `layout_mode_overrides[]`) |
| `camera` & `hybrid-render-orchestrator` | **→ Downstream** | `reframe_plan.json` (`keyframes[]` `UnifiedCameraKeyframe`, `ffmpeg_crop`, `split_screen_directives[]`), `matched_timeline.json` (`base_tracks[]`, `pip_tracks[]`), `director_cut_plan.json` (`decisions[]` J/L-cut audio offsets) |
| `cinema-bridge` & `sfx-engine` | **→ Downstream** | `visual_events[]` (`{id, type, time_ms, intensity (1..5), direction}`) |
| Telegram Mini App / Discord / GitHub Actions | **→ Downstream** | `qa_out/qa_report.json` + `qa_out/qa_contact_sheet.jpg` + `override_patches[]` |

Full field-by-field JSON examples are in `references/SCHEMAS.md`. Step-by-step orchestration recipes are in `references/WORKFLOWS.md`.

---

## 6. Hard Operational Guardrails (NEVER Violate)

1. **NEVER ignore `status: "NEEDS_CLIP"`:** If `match` or `direct` emits `NEEDS_CLIP`, do NOT force a rejected candidate onto the timeline. Surface `rejected_candidates[]` to the user or trigger upstream stock/AI footage generation.
2. **NEVER guess HUD/text `(x, y)` coordinates in an LLM prompt:** Always pass `overlay_requests.json` through `vision-director place` and consume its exact `SlotRect` + `wrapped_lines` + `font_size_px` + `recommended_scrim_opacity`.
3. **NEVER ship an MP4 without running `vision-director qa`:** Always gate final delivery on exit code `0` (`PASS` / `WARN` / `AUTO_FIXED`). If `NEEDS_HUMAN_REVIEW` (exit code `2`), send `qa_contact_sheet.jpg` + `qa_report.json` to the human review UI.
4. **Stabilize before reframing shaky B-roll:** If `clip_index.json` reports `camera_motion == "handheld_action"` with high jitter, run `stabilize` before `reframe` so vertical cropping doesn't magnify shake.
5. **Preserve determinism:** Never mutate timestamps with floating-point drift; rely on integer `timeMs`/`frame` fields emitted by `UnifiedCameraKeyframe`.
