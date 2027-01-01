# `lookdev-engine` Python API Reference (Zero-Read)

All core functions work on **RGB** NumPy arrays (`uint8` `0..255` or `float32` `0..1`, shape `(H, W, 3)`). OpenCV BGR conversion is handled internally in `video_io.py`.

## 1. Normalization & Color Management
```python
from lookdev_engine import (
    normalize_frame,
    decode_idt_to_linear,      # idt: 'rec709' | 'srgb' | 'slog3' | 'clog' | 'logc3' | 'vlog'
    rec709_to_dwg, dwg_to_rec709,
    rec709_to_acescg, acescg_to_rec709,
    aces_gamut_compress,
    agx_tonemap,
)

lin = normalize_frame(frame_rgb, auto_exp=True, white_balance=True, highlight_knee=0.85, return_linear=True)
lin = decode_idt_to_linear(slog3_frame, idt="slog3")
dwg = aces_gamut_compress(rec709_to_dwg(lin))
lin_clean = dwg_to_rec709(dwg)
display = agx_tonemap(lin_clean, exposure_ev=0.0, look_power=1.05, saturation=1.08, strength=0.55)
```

## 2. Tabulated Film Emulsion & Lens Physics
```python
from lookdev_engine.film_emulsion import apply_film_emulsion_2383, apply_lateral_chromatic_aberration
from lookdev_engine.lens_psf import (
    apply_fft_halation,
    apply_anamorphic_streak,
    apply_lens_mtf_rolloff,
    apply_lens_distortion,
)

lin = apply_fft_halation(lin, strength=0.24, threshold=0.62, psf_size=33)
lin = apply_anamorphic_streak(lin, strength=0.14, threshold=0.80, streak_width_px=65)
rgb = apply_film_emulsion_2383(lin, profile="kodak_2383", strength=0.45, dir_acutance=0.14, frame_idx=0)
rgb = apply_lateral_chromatic_aberration(rgb, strength=0.0018)
rgb = apply_lens_mtf_rolloff(rgb, edge_softness=0.28)
rgb = apply_lens_distortion(rgb, k1=-0.018)
```

## 3. Presets & `.cube` 3D LUT Compiler
```python
from lookdev_engine import list_presets, get_preset, apply_color_transform, compile_cube_lut, load_cube_lut, apply_cube_lut

names = list_presets()  # ['amber_trailer', 'clean_rec709', 'fern_obsidian', 'forensic_cold', 'kodak_2383_doc']
graded = apply_color_transform(rgb, get_preset("kodak_2383_doc"))
compile_cube_lut("fern_obsidian", "luts/fern_obsidian.cube", size=33)
lut, size = load_cube_lut("luts/fern_obsidian.cube")
graded_fast = apply_cube_lut(rgb, lut)
```

## 4. Scene-Cut-Aware Shot Matching
```python
from lookdev_engine import detect_scene_segments, match_frame_to_ref, match_clip

segments = detect_scene_segments("multi_shot.mp4", cut_threshold=0.35)
matched_frame = match_frame_to_ref(src_rgb, hero_ref_rgb, strength=0.65)
info = match_clip("raw.mp4", "hero.png", "matched.mp4", strength=0.65, num_samples=16, scene_cut_aware=True)
```

## 5. Skin Protection (Static + Optical-Flow Tracker)
```python
from lookdev_engine.skin_guard import build_skin_matte, protect_skin_tones, TemporalSkinTracker

# Single frame
matte = build_skin_matte(norm_rgb, use_face_prior=True)
safe_rgb, matte = protect_skin_tones(norm_rgb, graded_rgb, skin_protection=0.70, matte=matte)

# Video sequence (optical-flow lock prevents jitter)
tracker = TemporalSkinTracker(ema_alpha=0.65, use_face_prior=True)
for frame_norm, frame_graded in zip(norms, gradeds):
    m = tracker.update(frame_norm)
    out, _ = protect_skin_tones(frame_norm, frame_graded, skin_protection=0.70, matte=m)
```

## 6. RGB Dye-Cloud Grain Plate & Atmospheric Overlays
```python
from lookdev_engine.film_grain_plate import apply_rgb_dye_cloud_grain, export_rgb_grain_plate_mp4
from lookdev_engine import composite_atmosphere_frame, composite_atmosphere_clip

export_rgb_grain_plate_mp4("assets/grain_35mm_rgb_plate.mp4", width=640, height=360, frames=24)
grained = apply_rgb_dye_cloud_grain(rgb, strength=0.18, frame_idx=0, plate_frame=None)
comp = composite_atmosphere_frame(rgb, dust_rgb, mode="screen", category="dust", opacity=0.14)
```

## 7. 10-bit / ProRes Finishing Video I/O
```python
from lookdev_engine.video_io import stream_process_video
from lookdev_engine import get_preset
from lookdev_engine.__main__ import grade_frame_tier4

preset = get_preset("kodak_2383_doc")
info = stream_process_video(
    "raw.mp4",
    "master_10bit.mp4",
    lambda f, idx, fps: grade_frame_tier4(f, preset, idt="rec709", frame_idx=idx),
    bit_depth=10,   # pipes rgb48le -> yuv420p10le (or yuv422p10le with codec='prores')
    codec="h264",   # 'h264' | 'h265' | 'prores'
    crf=18,
)
```

## 8. Broadcast QA & GPU Backend
```python
from lookdev_engine import audit_video, GLSLShaderBackend

qa = audit_video("graded.mp4", "out_qa/", before_video_path="raw.mp4", num_samples=12, preview_mode="split")
# qa["status"] in {"PASS", "WARN", "FAIL"}
# writes out_qa/color_qa_report.json and out_qa/before_after_preview.jpg

gpu = GLSLShaderBackend(lut_rgb=lut, force_cpu=False)  # auto-falls back to CPU if no OpenGL
out = gpu.process_frame(rgb, frame_idx=0, halation=0.22, promist=0.12, grain=0.16, vignette=0.24)
gpu.close()
```
