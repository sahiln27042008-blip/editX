---
name: compositing-cinema-relighting-and-aces
description: Copy-pasteable recipes for Camera-Log to ACEScg ingest, intrinsic delighting, 360 HDRI estimation, SH+GGX+SSS PBR relighting, separated vector motion blur, lens optics, and ACES Filmic ODT.
---

# Skill: ACEScg, Delighting, 360° HDRI PBR Relighting & Cinema Optics

## 1. Cinema Camera-Log -> ACEScg Scene-Referred Ingest
Supported `log_space` values: `"arri_logc3"`, `"arri_logc4"`, `"sony_slog3"`, `"apple_log"`, `"red_log3g10"`. Automatically delegates to `PyOpenColorIO` when `ocio_config` is supplied and installed.
```python
from compositing_engine import (
    aces_filmic_tonemap,
    camera_log_to_acescg,
    linear_srgb_to_acescg,
    linear_to_uint8,
    to_linear,
)

# From Cinema Log footage:
bg_ap1 = camera_log_to_acescg(log_frame, log_space="arri_logc3")

# Or from standard sRGB/Rec.709 footage:
bg_ap1 = linear_srgb_to_acescg(to_linear(srgb_frame))
```

## 2. Full Film-Level Relighting Pipeline (Delight -> 360° HDRI -> SH+GGX+SSS -> Light Wrap)
```python
from compositing_engine import (
    apply_light_wrap,
    decontaminate_foreground,
    delight_subject,
    estimate_360_hdri,
    hdri_to_sh_lighting,
    match_plate_grain,
    project_planar_shadow,
    relight_pbr_25d,
)

# 1. Decontaminate edges & strip baked-in studio shadows
fg_clean = decontaminate_foreground(fg_ap1, alpha)
fg_delighted, decomp = delight_subject(fg_clean, alpha, delight_strength=0.85)

# 2. Synthesize 360-degree full-sphere HDRI (rear plate + behind-camera bounce fill)
hdri_360 = estimate_360_hdri(bg_ap1, env_width=256, env_height=128)
sh_light = hdri_to_sh_lighting(hdri_360)

# 3. Physically based diffuse SH IBL + GGX specular + directional backlit SSS
fg_pbr, spec_sss_pass = relight_pbr_25d(
    fg_delighted, alpha, scene_depth, sh_light,
    roughness=0.38, sh_mix=0.60, specular_strength=0.75, sss_strength=0.25,
)

# 4. Linear light wrap + plate-matched sensor grain
fg_wrapped, wrap_pass = apply_light_wrap(fg_pbr, alpha, bg_ap1, wrap_px=10, strength=0.45)
fg_final = match_plate_grain(fg_wrapped, alpha, bg_ap1, strength=0.9, seed=frame_idx)

# 5. Perspective 3D planar shadow (for flat ground planes)
shadow_pm = project_planar_shadow(alpha, light_dir_3d=sh_light.key_dir, camera_pitch_deg=15.0)
```

## 3. Separated FG/BG Vector Motion Blur, Calibrated Lens Flare & ACES Filmic ODT
```python
from compositing_engine import (
    aces_filmic_tonemap,
    apply_calibrated_lens_flare,
    apply_lens_distortion,
    linear_to_uint8,
    vector_motion_blur_separated,
)

# Separates FG and BG velocity fields so moving subjects blur without dragging static BG
hdr_comp, _ = vector_motion_blur_separated(
    fg_final, alpha, bg_ap1, flow_fg_uv, flow_bg_uv, shutter_angle_deg=180.0, samples=9
)

# Optical lens ghosts + anamorphic streaks + lens barrel distortion + subtle lateral CA
hdr_flared = apply_calibrated_lens_flare(hdr_comp, threshold=0.85, anamorphic_strength=0.35, ghost_strength=0.20)
hdr_lensed = apply_lens_distortion(hdr_flared, k1=-0.04, k2=0.008, chromatic_aberration_px=1.1)

# Display-referred ACES Filmic RRT+ODT -> sRGB uint8
display_u8 = linear_to_uint8(aces_filmic_tonemap(hdr_lensed, exposure_ev=0.25, input_is_acescg=True))
```
