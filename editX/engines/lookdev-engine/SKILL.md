---
name: lookdev-engine
description: Complete zero-read manual for editX's film-level color science engine (engines/lookdev-engine/). Covers DaVinci Wide Gamut (DWG), ACES 1.3 RGC, 6 Camera Log IDTs, tabulated Kodak 5219->2383 emulsion, AgX tone mapping, scene-cut-aware CIE LAB/MKL shot matching, optical-flow skin protection, FFT anti-halation PSF, anamorphic streaks, 3-layer RGB dye-cloud grain plates, 10-bit/ProRes finishing, GLSL 330 GPU shader, Rec.709 QA, and hybrid-render-orchestrator post_fx integration.
---

# `engines/lookdev-engine/` — Zero-Read AI Operating Manual (`v2.0.0`)

Read **only this file** (and optionally `references/api_reference.md` or `references/orchestrator_integration.md`) to operate the entire engine. Do **not** read the `.py` source files unless modifying them.

## 1. Strict `editX` Boundaries
- **OWNS:** Input normalization & Camera IDTs, DWG/ACEScg wide-gamut transforms, ACES 1.3 Reference Gamut Compression (RGC), AgX tone mapping, tabulated Kodak 5219→2383 print emulsion + DIR coupler acutance, scene-cut-aware CIE LAB/MKL shot matching, hybrid Haar+optical-flow skin-tone protection, `.cube` 3D LUT compilation, physical FFT anti-halation PSF, Black Pro-Mist, anamorphic streaks, lens MTF corner roll-off, lateral chromatic aberration, barrel/pincushion distortion, 3-layer RGB dye-cloud film grain plates, optical vignette, gate weave, black-background atmospheric overlay compositing, GLSL 330 shader backend, `hybrid-render-orchestrator` `post_fx` hooks, 8-bit/10-bit/ProRes video I/O, and Rec.709 QA + before/after previews.
- **DOES NOT OWN:** Camera motion/speed ramps (`engines/camera/`), typography (`engines/text-engine/`), layouts/transitions (`engines/scene-engine/`), audio (`engines/cinematic-audio-engine/`, `engines/sfx-engine/`), reframing (`engines/vision-director/`), or final MP4 timeline assembly (`engines/hybrid-render-orchestrator/`).

## 2. Module Map (14 Python Modules + GLSL + Grain Plates)
| File | Role |
|---|---|
| `normalize.py` | `float32` Rec.709/sRGB linearization, highlight-safe auto-exposure, Shades-of-Gray WB (`p=6`), soft-shoulder roll-off (`knee=0.85`). |
| `color_space.py` | Camera IDTs (`rec709`, `srgb`, `slog3`, `clog`, `logc3`, `vlog`), **DWG** & **ACEScg** matrices (`< 3e-7` round-trip error), **ACES 1.3 RGC**. |
| `agx_tonemap.py` | AgX inset → log2 → 6th-order sigmoid → outset tone mapping (tames neon LEDs & harsh highlights). |
| `film_emulsion.py` | 16-stop tabulated Kodak Vision3 5219→2383 H&D curves, dye coupler crosstalk matrix, DIR micro-edge acutance, gate breathing, lateral CA. |
| `shot_matcher.py` | Pooled multi-frame CIE LAB / MKL covariance transfer + `detect_scene_segments` automatic hard-cut splitting (zero flicker). |
| `skin_guard.py` | YCrCb (`Cr 133..173, Cb 77..127`) + HSV I-line (`8°..32°`) matte + OpenCV Haar face prior + `TemporalSkinTracker` (Farneback optical flow + EMA). |
| `presets.py` | 5 calibrated Look Presets (see Section 3). |
| `color_science.py` | 3-way Lift/Gamma/Gain, filmic S-curve, subtractive film density, split-toning, Hue sculpting, and `17/33/65` `.cube` 3D LUT compiler/loader/applier. |
| `film_optics.py` | Fast dual-radius red-orange halation, Black Pro-Mist, midtone bell-curve organic grain synthesizer, cosine-4 vignette, `±0.25 px` gate weave. |
| `lens_psf.py` | 2D **FFT** anti-halation backing PSF, horizontal **anamorphic streak** flare, spatial **lens MTF** corner roll-off, radial **lens distortion**. |
| `film_grain_plate.py` | Independent 3-layer **RGB dye-cloud** grain plate generator (`R-G corr ≈ 0.15`) + external 4K scanned plate loader. |
| `gpu_shader.py` + `shaders/lookdev.frag` | Single-pass GLSL 330 shader (DWG, ACES RGC, halation, Pro-Mist, anamorphic, 2383 H&D, 3D LUT, vignette, RGB grain) with automatic CPU fallback. |
| `atmosphere.py` | Black-background optical loop compositor (`screen`/`softlight`) with beat-aware opacity envelopes & anti-cheese caps (`light_leak<=0.22`, `dust<=0.28`, `haze<=0.30`). |
| `orchestrator_hook.py` | Emits `post_fx.json`, `above_lut_filtergraph.txt`, and `tier4_grain_filtergraph.txt` (`blend=all_mode=softlight:shortest=1`). |
| `scopes_qa.py` | Crushed blacks %, blown whites %, gamut legality, skin hue drift °, cut ΔE, `color_qa_report.json` (`PASS/WARN/FAIL`), split-wipe `before_after_preview.jpg`. |
| `video_io.py` | Streaming OpenCV/FFmpeg I/O: 8-bit `yuv420p` OR **10-bit `rgb48le` → `yuv420p10le` (`h264`/`h265`) / `yuv422p10le` (`prores`)**. |

## 3. Built-in Look Presets
| Preset | Visual Character | Skin Protect | Halation | Grain | Vignette |
|---|---|---|---|---|---|
| `fern_obsidian` | Deep matte blacks, cool slate shadows, restrained warm highlights (documentary authority) | `0.68` | `0.18` | `0.18` | `0.28` |
| `kodak_2383_doc` | Classic print-film density, rich warm skin, subtle teal shadow roll-off | `0.70` | `0.25` | `0.18` | `0.22` |
| `amber_trailer` | High-contrast teal/amber split-tone, punchy midtones for trailers/reveals | `0.72` | `0.30` | `0.20` | `0.30` |
| `forensic_cold` | Desaturated steel-blue/charcoal look with crisp crimson preservation | `0.62` | `0.14` | `0.16` | `0.26` |
| `clean_rec709` | Neutral broadcast polish with soft highlight roll-off only | `0.85` | `0.00` | `0.05` | `0.10` |

## 4. Bundled Assets
- `luts/` — Pre-compiled 33³ `.cube` LUTs for all 5 presets.
- `assets/grain_16mm_loop.mp4` — 24-frame seamless 50%-gray clumped 16mm monochrome grain loop.
- `assets/grain_35mm_rgb_plate.mp4` — 24-frame seamless 50%-gray 3-layer independent RGB dye-cloud grain plate.

## 5. CLI Cheat Sheet
Run from `engines/lookdev-engine/` with `PYTHONPATH=.` (or after `pip install -e .`):
```bash
# Compile a DaVinci-compatible .cube 3D LUT (17, 33, or 65)
PYTHONPATH=. python3 -m lookdev_engine compile-lut --preset fern_obsidian --size 33 --out luts/fern_obsidian.cube

# Match a multi-shot clip to a hero reference frame (auto scene-cut splitting!)
PYTHONPATH=. python3 -m lookdev_engine match-clip --video raw.mp4 --ref hero.png --strength 0.65 --out matched.mp4

# Full film-level DI grade (default --tier 4: IDT -> DWG -> ACES RGC -> linear halation -> 2383 emulsion -> AgX -> skin guard -> CA -> grain)
PYTHONPATH=. python3 -m lookdev_engine grade --video matched.mp4 --preset kodak_2383_doc --idt rec709 --emulsion 0.45 --agx 0.52 --ca 0.0018 --out graded.mp4

# Fast Tier 3 grade (skips DWG/2383/CA, keeps AgX + pre-LUT linear halation)
PYTHONPATH=. python3 -m lookdev_engine grade --video raw.mp4 --preset amber_trailer --tier 3 --out graded_t3.mp4

# Emit .cube LUT + timeline.json post_fx hook + real softlight grain-plate filtergraph
PYTHONPATH=. python3 -m lookdev_engine emit-postfx --preset kodak_2383_doc --grain-loop assets/grain_35mm_rgb_plate.mp4 --out-dir out_postfx/

# Run Rec.709 broadcast QA + split-wipe before_after_preview.jpg
PYTHONPATH=. python3 -m lookdev_engine audit --video graded.mp4 --before raw.mp4 --out-dir out_qa/
```

## 6. Critical Gotchas for AI Agents
- **Always pass `:shortest=1` on FFmpeg `blend`** when using `-stream_loop -1` grain plates (`build_tier4_filtergraph` already does this). Without it, FFmpeg loops forever.
- **Avoid 8-bit banding on dark documentary grades:** use `stream_process_video(..., bit_depth=10, codec="h264")` or `codec="prores"` (pipes 16-bit `rgb48le` → `yuv420p10le` / `yuv422p10le`).
- **Pre-LUT vs Post-LUT optics:** Halation and Pro-Mist must run in **linear light before** tone mapping / LUT (`grade_frame_tier4` and `shaders/lookdev.frag` enforce this automatically).
- **Camera Log IDTs:** If grading Sony/Canon/ARRI/Panasonic log footage, pass `--idt slog3|clog|logc3|vlog` so normalization does not double-gamma it.
- **No GPU required:** `GLSLShaderBackend` auto-falls back to CPU when `moderngl` or an OpenGL context is missing (safe on GitHub Actions).
- **Tests:** Run `PYTHONPATH=. python3 tests/test_lookdev.py` (works with both `unittest` and `pytest`).
- **Deep dives:** See `references/api_reference.md` for exact Python signatures and `references/orchestrator_integration.md` for `hybrid-render-orchestrator` recipes.
