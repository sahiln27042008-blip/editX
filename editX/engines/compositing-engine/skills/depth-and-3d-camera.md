---
name: compositing-depth-and-3d-camera
description: Copy-pasteable recipes for shot-normalized depth (255=near), Z-slicing, 6-DoF visual odometry, non-planar 3D ray-marched shadows, and analytical deep volumetric compositing.
---

# Skill: Depth, 3D Camera Solve, Ray-Marched Shadows & Deep Compositing

## 1. Shot-Normalized Depth for `engines/camera/`
Always calibrate across the entire shot (`p2..p98`)—never per-frame min/max—so `parallax_dolly`, `rack_focus`, and `apply_volumetric_scattering` never pump.
- **Convention:** `1.0` (`255` in 8-bit / `65535` in 16-bit) = **nearest foreground**; `0.0` = **farthest background**.

```python
from compositing_engine import (
    create_depth_backend,
    depth_to_normals,
    estimate_shot_depth,
    save_depth_png16_sequence,
    slice_depth_band,
)

backend = create_depth_backend("depth_anything_v2_onnx")  # or "depth_anything_v2_torch", "focus_edge_fallback"
depths, cal = estimate_shot_depth(frames_rgb, backend=backend, guided_upsample=True, temporal_stabilize=True)

# Optional 16-bit lossless sequence for high-precision camera/depth consumers
save_depth_png16_sequence(depths, "depth_png16/")

# Extract a soft Z-band matte for inserting midground fog or titles
mid_fog_matte = slice_depth_band(depths[0], z_min=0.20, z_max=0.60, falloff=0.10)

# Estimate unit surface normals (nx, ny, nz) for 2.5D/PBR relighting
normals = depth_to_normals(depths[0], strength=5.0, smooth_sigma=1.5)
```

## 2. 6-DoF Camera Pose Solve & World-Locked 3D Anchors
```python
from compositing_engine import project_world_anchor, solve_camera_trajectory

poses = solve_camera_trajectory(frames_rgb, fov_x_deg=54.0)
u, v, cam_z = project_world_anchor((0.5, -0.2, 4.0), poses[10])  # pixel position of 3D title anchor on frame 10
```

## 3. Non-Planar 3D Ray-Marched Shadows (Bends Over Curbs/Stairs/Walls)
Use `project_mesh_shadow()` instead of flat 2D contact shadows whenever the scene has stepped or sloped depth geometry:
```python
from compositing_engine import multiply, premultiply, project_mesh_shadow

# light_dir_3d in image coords: +X right, -Y up, +Z toward viewer
shadow_pm = project_mesh_shadow(
    fg_alpha, scene_depth, light_dir_3d=(0.72, -0.35, 0.22), max_steps=40, step_px=2.5, shadow_opacity=0.75
)
bg_shadowed = multiply(shadow_pm, premultiply(bg_linear, np.ones_like(fg_alpha)))
```

## 4. Analytical Deep Volumetric Compositing (`DeepSampleLayer` + `deep_flatten`)
Use when volumetric fog/mist or 3D titles overlap a subject's depth—splits slabs analytically via Beer-Lambert transmittance with zero Z-fighting:
```python
from compositing_engine import DeepSampleLayer, deep_flatten, deep_holdout, premultiply

# Deep z convention: 0.0=near camera, 1.0=far (from_editx_depth converts 255=near automatically!)
layers = [
    DeepSampleLayer("bg", bg_pm, np.full((h, w), 0.98, np.float32), np.full((h, w), 0.98, np.float32)),
    DeepSampleLayer("vol_fog", fog_pm, np.full((h, w), 0.08, np.float32), np.full((h, w), 0.78, np.float32)),
    DeepSampleLayer("title_3d", title_pm, np.full((h, w), 0.48, np.float32), np.full((h, w), 0.48, np.float32)),
    DeepSampleLayer.from_editx_depth("subject", fg_pm, subj_depth_editx, thickness=0.0),
]
flat_premult_rgba = deep_flatten(layers)
```
