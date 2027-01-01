# editX Production Scars Log

Real defects discovered and tracked step-by-step across development and production runs.

| Stage | Issue | Fix / Status |
|---|---|---|
| bootstrap | `pydantic` & `pytest` missing; blocked `vision-director` & `hybrid-render-orchestrator` | Installed `pydantic` & `pytest` (**FIXED**) |
| lookdev | OpenCV `5.1.0` removed `cv2.CascadeClassifier`; crashed `skin_guard.py` (2/12 tests failed) | Added `hasattr` guard with chrominance+HSV fallback; **12/12 PASS** (**FIXED**) |
| vision-director | OpenCV `5.1.0` lacks `CascadeClassifier`; `face_overlay_occlusion` test misses Haar faces | Guarded `perception.py` so init won't crash; fallback face detector still needed (**OPEN**) |
| cinema-bridge | `build_orchestrator_timeline()` hardcoded `post_fx.enabled = False` and dropped Lookdev output | Wired validated `post_fx` dict with missing-LUT `FileNotFoundError` (**FIXED**) |
| compositing | `color_math.over(fg, bg)` crashed on 3-channel linear RGB backgrounds | Auto-promotes 3-channel RGB (`alpha=1.0`), still rejects invalid channel counts (**FIXED**) |
| lookdev | `apply_agx_tonemap` wrapper missing from `lookdev_engine` exports | Exported `apply_agx_tonemap` in `agx_tonemap.py` & `__init__.py` (**FIXED**) |
| perf/compositing | Full-res `1080×1920` `cv2.grabCut()` hung CPU runs (~4–8s/frame) | Capped GrabCut to `320px` proxy + border-connected top-corner suppression (**FIXED**) |
| perf/lookdev | NumPy trilinear `apply_cube_lut()` took `3.5s/frame` @ `1080×1920` & `load_cube_lut()` returns `(lut, size)` tuple | Moved `.cube` `lut3d=interp=tetrahedral` + `vignette` into FFmpeg C/SIMD filtergraph (**FIXED**) |
| spec/windows | PowerShell UTF-8 BOM broke `EditXSpec.model_validate_json` | Switched `spec_schema.py` to `encoding="utf-8-sig"` (**FIXED**) |
| capabilities | `node -version` returned non-zero (Node requires `-v`) | Switched probe flag to `-v`; all 12 installed tools report `AVAILABLE` (**FIXED**) |
| hybrid-render | 2 Windows `\` vs POSIX `/` path assertions failed in unit tests | Normalized separators in tests; **25/25 PASS** (**FIXED**) |
| smoke-test | Synthetic `testsrc2` triggered `temporal_area_flicker_pct: 8.95%` (> `8.0%`) | Real QA gate caught flicker honestly; evaluate on real Bugatti footage (**MONITOR**) |
| remotion | No `package.json` / lockfile / real Chromium Remotion app yet (Phase 5) | Built `editX/remotion/` with pinned `package.json`, `package-lock.json`, `HeroTitleOverlay` & `HudCalloutOverlay` (**FIXED**) |
| step1-ingest | Source bugatti_chiron_editx_15s.mp4 has missing color_primaries/color_transfer/color_space tags | Enforce explicit bt709 on output encode |
| step1-footage | Source MP4 already contains burned-in titles/HUDs (including bright-sky washout on BUGATTI MOLSHEIM) | Confirm if raw ungraded clips exist or proceed with audio/SFX/grading pass on this master |
| step2-sfx | sfx_engine.generators.sub_impact exports generate_sub_drop/generate_impact (not generate_sub_impact); requires positional (intensity, duration_ms, sr, rng) | Exact signatures documented in `CLI_QUICKREF.md` (**FIXED**) |
| step2-vo | No local neural TTS installed; ElevenLabs VO exported at 15.73s 44.1kHz mono for 15.0s spot | Decoded to 48kHz stereo and applied mild atempo=1.088 fit |
| step3-vision | Without YOLO/neural weights on CPU, vision-director fallback misclassifies Bugatti Chiron as portrait_interview (15 people, 4 faces, 0 vehicles) while shot boundaries/palette/luma are accurate | Install ultralytics/ONNX YOLO model weights or add explicit confidence/unknown state when neural detector is unavailable |
| step4-comp | CPU bbox-guided GrabCut leaves small interior pinhole at Bugatti grille emblem (and faint headlight cutouts) on bright-contrast frames | Added `scipy.ndimage.binary_fill_holes` post-pass in `matting.py` (**FIXED**) |
| step5-camera | camera/engine.py has no pyproject.toml/package __init__.py (must import directly) and apply_2d_camera requires positional (out_w, out_h) | Added `engines/camera/__init__.py` & `pyproject.toml` + documented signature in `CLI_QUICKREF.md` (**FIXED**) |
| step6-lookdev | audit_video signature requires (graded_video_path, out_dir, *, before_video_path=..., num_samples=12) — easy to mis-guess as sample_count | Exact signature documented in `CLI_QUICKREF.md` (**FIXED**) |
| vault-gemini | models/gemini-2.5-flash returned HTTP 404 (no longer available to new users); silent fallback masked error as offline tags | Switched default to gemini-3.5-flash-lite (configurable via GEMINI_MODEL env var) across atomic_splitter, query_rewriter, visual_reranker |
