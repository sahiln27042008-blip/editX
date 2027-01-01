---
name: compositing-matting-and-keying
description: Copy-pasteable recipes for foreground/promptable matting, trimap guided refinement, DIS/RAFT stabilization, edge color decontamination, and broadcast/IBK/additive keying.
---

# Skill: Matting, Stabilization, Decontamination & Keying

## 1. Promptable Subject Isolation (`vision-director` BBox / Track ID)
Use when isolating a single target (e.g., speaker or car) from a crowded frame:
```python
from compositing_engine import (
    MatteRefineConfig,
    TemporalStabilizerConfig,
    create_matting_backend,
    decontaminate_foreground,
    refine_matte,
    stabilize_sequence,
    to_linear,
)
from compositing_engine.types import TargetPrompt, load_bbox_prompts

prompts = load_bbox_prompts("tracks.json")  # dict[frame_idx, TargetPrompt]
backend = create_matting_backend("onnx_cpu")  # or "rvm_gpu", "birefnet_sam2_gpu", "trimap_grabcut_fallback"
backend.reset_state()

cfg = MatteRefineConfig(band_px=10, guided_radius=8, erode_px=0.5, feather_px=0.5, fill_holes=True, min_area_frac=0.002)
raw_mattes = [refine_matte(fr, backend.predict_alpha(fr, prompt=prompts.get(i)), cfg) for i, fr in enumerate(frames_rgb)]

# Kill edge chatter without ghosting moving limbs (uses DIS on CPU, RAFT on GPU)
mattes = stabilize_sequence(frames_rgb, raw_mattes, TemporalStabilizerConfig(flow_backend="dis_cpu"))

# Strip bright/dark background halos in linear light
decontam_linear = [decontaminate_foreground(to_linear(fr), a) for fr, a in zip(frames_rgb, mattes)]
```

## 2. Broadcast Chroma Keying vs. Uneven-Screen IBK vs. Additive Hair/Glass Keying
- **Even studio screen:** Use `chroma_key()` (Core+Edge dual matte + Rec.709 luma-preserving despill).
- **Uneven / vignetted / wrinkled green screen:** Use `ibk_key()` (synthesizes a per-pixel local clean screen via push-pull propagation).
- **Fine hair wisps, smoke, glass reflections over green screen:** Use `additive_key()` directly onto the new background in linear light.
- **Black-background fire/particles:** Use `luma_key(frame_rgb, clip_black=0.05, clip_white=0.85)`.
- **Static clean-plate subtraction:** Use `difference_key(frame_rgb, clean_plate_rgb)`.

```python
from compositing_engine import ChromaKeyConfig, additive_key, chroma_key, ibk_key

# Standard broadcast dual-matte key + despill ("average" | "max_other" | "blue_red_limit")
desp_lin, alpha, core_matte, edge_matte = chroma_key(
    frame_rgb, ChromaKeyConfig(screen_color="green", despill_method="average", luma_preserve=1.0)
)

# Uneven studio screen (Nuke-style IBK)
desp_ibk, alpha_ibk, local_clean_screen = ibk_key(frame_rgb, screen_color="green")

# Preserve translucent hair/smoke/glass directly onto new_bg_rgb
comp_lin = additive_key(frame_rgb, clean_screen_rgb, new_bg_rgb, screen_color="green")
```

## 3. Multi-Frame Recurrent Matting (`MatAnyoneRunner`)
When you have a clean first-frame mask (e.g., from SAM2) and want temporally locked propagation:
```python
from compositing_engine import MatAnyoneRunner

runner = MatAnyoneRunner(allow_download=False)  # set True on online GPU nodes
mattes = runner.run_sequence(frames_rgb, first_frame_mask=mask0)
```
