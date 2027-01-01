---
name: compositing-editx-wiring-aov-and-qa
description: Copy-pasteable recipes for SHA-256 caching, orchestrator_layers.json, multi-channel AOVs + Cryptomatte, ProPainter temporal inpainting, VP9/ProRes4444/16-bit export, and automated QA.
---

# Skill: `editX` Wiring, Caching, Cryptomatte AOVs, ProPainter & QA

## 1. Deterministic SHA-256 Content Cache (`.comp_cache/`)
Never recompute expensive matting/depth passes on timeline tweaks:
```python
from compositing_engine import ContentHashCache

cache = ContentHashCache(".comp_cache")
key = cache.compute_key(input_file="clip.mp4", frame_range=(0, 120), backend="onnx_cpu", params={"stabilize": True})
restored = cache.restore_to(key, "comp_out/")
if restored is None:
    # ... run pipeline ...
    cache.put(key, artifacts={"fg": "comp_out/foreground_alpha.webm", "matte": "comp_out/matte_mask.mp4"})
```

## 2. Emit `orchestrator_layers.json` for `engines/hybrid-render-orchestrator/`
```python
from compositing_engine import build_orchestrator_layers

recipe = build_orchestrator_layers(
    base_video="clip.mp4",                      # z=0  normal
    fog_alpha="depth_fog_alpha.webm",           # z=15 screen
    text_alpha="title_alpha.webm",              # z=20 normal
    contact_shadow_alpha="shadow_alpha.webm",   # z=25 multiply
    foreground_alpha="foreground_alpha.webm",   # z=30 normal
    rim_light_alpha="rim_light_alpha.webm",     # z=35 screen
    depth_map="depth_map.mp4",                  # camera_handoff (255_near_0_far)
    fps=24.0,
    resolution=(1920, 1080),
    out_json="orchestrator_layers.json",
)
```

## 3. Multi-Channel Float32 AOVs & Cryptomatte for `engines/lookdev-engine/`
Lets downstream colorists isolate and grade individual objects without re-keying:
```python
from compositing_engine import build_cryptomatte_layer, extract_cryptomatte_mask, write_multichannel_aov

crypto_aov, manifest = build_cryptomatte_layer({"speaker": fg_alpha, "title": title_alpha})
write_multichannel_aov(
    "aov_out/",
    beauty_rgba=hdr_rgba_ap1,
    depth_z=scene_depth,
    velocity_xy=flow_uv,
    normals_xyz=normals,
    cryptomatte_aov=crypto_aov,
    cryptomatte_manifest=manifest,
    color_space="ACEScg",
)

# Later in lookdev-engine: exact anti-aliased object mask recovery
speaker_mask = extract_cryptomatte_mask(crypto_aov, "speaker")
```

## 4. Temporal Object/Logo Removal (`ProPainterRunner`)
```python
from compositing_engine import ProPainterRunner

inpainter = ProPainterRunner(flow_backend="dis_cpu", neighbor_radius=3)
clean_frames = inpainter.inpaint_sequence(frames_rgb, object_masks)
```

## 5. Video & Archival Alpha Encoding (`types.py`)
```python
from compositing_engine.types import write_rgb_video, write_rgba_png16_sequence, write_rgba_video

write_rgba_video(rgba_u8_frames, "foreground_alpha.webm", fps=24.0, codec="vp9")        # VP9 yuva420p
write_rgba_video(rgba_u8_frames, "master_alpha.mov", fps=24.0, codec="prores4444")      # ProRes 4444 10/12-bit
write_rgba_png16_sequence(rgba_float32_frames, "archival_png16/")                       # 16-bit lossless PNGs
write_rgb_video(depth_u8_frames, "depth_map.mp4", fps=24.0, grayscale=True)             # 8-bit grayscale MP4
```

## 6. Automated Matte & Depth QA Audit + 4-Panel Review Sheet
```python
from compositing_engine import run_qa_audit

report = run_qa_audit(frames_rgb, mattes, depths=depths, composites_rgb=final_frames, out_dir="qa_out/")
# Writes qa_out/comp_qa_report.json (status: PASS|WARN|FAIL + fix_hints) and qa_out/comp_qa_sheet.jpg
if report["status"] == "FAIL":
    print("Fix hints:", report["fix_hints"])
```
