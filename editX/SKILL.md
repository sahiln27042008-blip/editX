---
name: editX
description: Master AI operating manual for the editX modular cinema video engine monorepo (11 built engines; 11/11 production pipeline frozen). Read this file first to route tasks to the exact sub-engine SKILL.md without scanning full source code.
---

# `editX` — Master AI Operating Manual (`SKILL.md`)

**Core Rule:** Always run [`editx_runner.py`](editx_runner.py) with a validated `spec.json` (`python -m editx_runner run spec.json --out final.mp4`) or verified CLI subcommands; **never** hand-code custom cross-engine Python glue. Read **only** this router and the individual `SKILL.md` of the engine(s) your task touches, and route every cross-engine JSON handoff through `engines/cinema-bridge/pipeline_bridge.py`.

---

## 1. Built Engines & Direct Skill Links (11/11 Active Modules)

| Engine | Operating Manual (`SKILL.md`) | Strict Ownership |
| :--- | :--- | :--- |
| **`vision-director`** *(v0.5.0)* | [`engines/vision-director/SKILL.md`](engines/vision-director/SKILL.md) *(schemas: [`SCHEMAS.md`](engines/vision-director/references/SCHEMAS.md))* | **Spatial & Editorial Brain:** shot segmentation, semantic clip-to-script matching (`NEEDS_CLIP` gate), ByteTrack + active-speaker 16:9→9:16 reframing, negative-space collision-free overlay placement, J/L-cut pacing, and 7-check post-render visual QA + 3×3 contact sheet |
| **`compositing-engine`** *(Tier 1–4 VFX)* | [`engines/compositing-engine/SKILL.md`](engines/compositing-engine/SKILL.md) *(deep docs in `skills/`)* | **VFX Matting, Depth & Relighting:** linear/ACEScg premultiplied compositing, foreground & promptable matting, DIS/RAFT stabilization, core+edge keying + despill, edge decontamination, shot-normalized depth + Z-slicing, 6-DoF shadows, deep compositing, 360° HDRI PBR relighting, light wrap, Cryptomatte AOVs, QA self-healing |
| **`lookdev-engine`** *(v2.0.0)* | [`engines/lookdev-engine/SKILL.md`](engines/lookdev-engine/SKILL.md) | **Film Color & Optics:** DWG/ACEScg + ACES 1.3 RGC, 6 Camera Log IDTs, AgX tone mapping, Kodak 5219→2383 emulsion, CIE LAB/MKL shot matching, optical-flow skin protection, `.cube` 3D LUTs, FFT halation, 3-layer RGB grain plates, GLSL 330 shader, `post_fx` hooks, Rec.709 QA |
| **`text-engine`** | [`engines/text-engine/SKILL.md`](engines/text-engine/SKILL.md) *(and [`camera/SKILL.md`](engines/text-engine/camera/SKILL.md))* | Kinetic typography, optical measurement, fonts, text shaders, matte occlusion, QA linter, raw `EngineEvent[]` |
| **`scene-engine`** | [`engines/scene-engine/SKILL.md`](engines/scene-engine/SKILL.md) | Layout templates & Factory DSL, safe-zone slots, 20+ motion-graphic primitives, 5-tier transitions, pacing, scrims, `TimelineManifest` (`cues[]`) |
| **`camera`** | [`engines/camera/SKILL.md`](engines/camera/SKILL.md) | 16 2D/2.5D/3D camera moves, Farneback optical-flow speed ramps, film FX, LK & RANSAC trackers, `unified_contract.ts` |
| **`sfx-engine`** *(v5.1.0)* | [`engines/sfx-engine/SKILL.md`](engines/sfx-engine/SKILL.md) | Peak-aligned SFX, 3D binaural/Doppler spatialization, 5.1 & split stems, convolution reverb, 32-band spectral voice carving, OpenCV video spotting, BS.1770-4 QC auto-heal, stdio MCP server |
| **`cinematic-audio-engine`** | [`engines/cinematic-audio-engine/SKILL.md`](engines/cinematic-audio-engine/SKILL.md) | Dialogue cleanup (HPF/RMS/de-esser), `faster-whisper` forced word alignment, AudioHarness Layer 1 QA intake, multistem music + reveal `music_dropout`, dynamic vocal-band EQ, Mid/Side staging, `-14.0 LUFS` / `-1.0 dBTP` mastering |
| **`cinema-bridge`** | [`engines/cinema-bridge/SKILL.md`](engines/cinema-bridge/SKILL.md) | Cross-engine JSON adapters fixing `timeMs↔time_ms`, `0..1↔1..5` intensity, `cues[]↔events[]`, `frame↔time_ms`, dual-compatible camera keyframes, and `timeline.json` assembly |
| **`hybrid-render-orchestrator`** | [`engines/hybrid-render-orchestrator/skills/hybrid-render-orchestrator/SKILL.md`](engines/hybrid-render-orchestrator/skills/hybrid-render-orchestrator/SKILL.md) | Final FFmpeg spine (cuts, scaling, PiPs, blend modes, `post_fx` LUT pass, audio muxing/J-L cuts, Rec.709 H.264 encode) + SHA-256 cached Remotion transparent alpha overlays (`prores4444` / `vp9_alpha`) |
| **`props-3d-engine`** *(v1.0.0)* | [`engines/props-3d-engine/SKILL.md`](engines/props-3d-engine/SKILL.md) | Deterministic Blender 3D stages, rigged Fern actions, `.glb` prop normalization/ray-cast snapping, dual Eevee/Cycles backends, clean beauty MP4, and shot-normalized depth MP4 |

---

## 2. Canonical 7-Step Production Workflow

1. **Step 0 — Audio Alignment & Visual Direction (`cinematic-audio-engine` + `vision-director`):**
   - Align narration (`words.json`), index raw clips, semantically match B-roll (rejecting mismatches via `NEEDS_CLIP`), compute 16:9→9:16 tracked reframes, and solve collision-free overlay `SlotRect`s.
2. **Step 1 — Matting, Depth & Relighting (`compositing-engine`):**
   - On hero shots needing text-behind-subject occlusion, real 2.5D depth, or rim lighting: generate stabilized, decontaminated `foreground_alpha.webm`, `depth_map.mp4` (`255=near, 0=far`), and `orchestrator_layers.json`.
3. **Step 2 — Per-Clip Shot Match & Camera Physics (`lookdev-engine` + `camera`):**
   - Normalize/shot-match mismatched clips in `lookdev-engine`.
   - Apply `camera/` moves/speed-ramps (feeding real `depth_map.mp4` into `parallax_dolly` / `rack_focus` / `volumetric_scattering`) and export dual-compatible keyframes via `cinema-bridge`.
4. **Step 3 — Scene & Kinetic Overlays (`scene-engine` + `text-engine`):**
   - Feed `vision-director`'s verified `SlotRect`s & scrim opacities into `scene-engine` and `text-engine` (`compileTimelineEvents` + `buildTimelineManifest`).
5. **Step 4 — Bridge Events → SFX & Audio Mix (`cinema-bridge` + `sfx-engine` + `cinematic-audio-engine`):**
   - Adapt upstream events through `cinema-bridge` → `sfx-engine merge` → `sfx-engine render --voice vo.wav --carve-mode spectral`.
   - Render dialogue + multistem music in `cinematic-audio-engine` (muting internal room tone when `sfx-engine` owns `ambience_bus.wav`).
6. **Step 5 — Hybrid Assembly + Creative Look-Dev (`lookdev-engine` + `hybrid-render-orchestrator`):**
   - Emit `post_fx` `.cube` LUT + optical grade hook from `lookdev-engine`.
   - Assemble `timeline.json` (stacking `z=0` base → `z=20` text → `z=30` foreground cutout → `z=35` light-wrap/rim) and run `hybrid-render validate` → `plan --json` → `render`.
7. **Step 6 — Automated Visual, Matte & Color QA Gate (`vision-director` + `compositing-engine` + `lookdev-engine`):**
   - Run 7-check visual QA + 3×3 contact sheet (`vision-director qa`), matte/depth QA (`compositing-engine`), and Rec.709 color audit (`lookdev-engine`) before delivery.

---

## 3. Hard Architecture Boundaries (Never Violate)
- **Never guess coordinates or clips with an LLM:** Always run `vision-director` for clip matching, 16:9→9:16 reframing, and overlay placement.
- **Zero full-video Chromium rendering:** Remotion renders *only* transparent alpha overlay segments (`--muted`), cached by SHA-256 hash.
- **No silent schema mismatches:** Always pipe `text-engine` and `scene-engine` outputs through `cinema-bridge` before `sfx-engine merge`.
- **No double ambience / double normalization:** Mute `cinematic-audio-engine` room tone when `sfx-engine` owns `ambience_bus.wav`, and set `normalize: false` on already-mastered `-14 LUFS` audio.
- **No single-pass look-dev cheating:** Keep per-clip shot matching *before* compositing and creative `.cube` LUTs in `post_fx` (keeping `above_lut: true` crisp brand text color-accurate).

---

## 4. Pipeline Freeze

All 11 engines are integrated and frozen for production shipping. `props-3d-engine` is active and feeds clean beauty plus `depth_map.mp4` (`255=near, 0=far`) into compositing/lookdev/hybrid rendering.
