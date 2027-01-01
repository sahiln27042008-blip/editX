---
name: props-3d-engine
description: Zero-read Blender 3D stage compiler for editX.
---

# `props-3d-engine`

Owns deterministic 3D stage compilation, `.glb` hero props, mannequin actions, dual-backend Blender rendering, and depth/alpha handoff.

## CLI

```bash
python3 -m props_3d_engine build-kit --out assets/fern_master_kit.blend
python3 -m props_3d_engine render --spec scene_spec.json --backend auto --out-dir out/
python3 -m props_3d_engine render --spec scene_spec.json --backend eevee_gpu --out-dir out/ --preview-lut look.cube
python3 -m props_3d_engine render --spec scene_spec.json --backend cycles_baked_cpu --half-fps --out-dir out/
```

## scene_spec.json

```json
{
  "shot_id": "shot_001",
  "room": "ROOM_interrogation_desk",
  "duration_sec": 4.0,
  "fps": 24,
  "resolution": [1280, 720],
  "subject": {"enabled": true, "anchor": "ANCHOR_DESK", "material": "MAT_Fern_Silhouette_RedRim", "action": "desk_typing", "yaw_deg": 15},
  "glb_props": [{"id": "hero_vault", "glb_path": "model.glb", "anchor": "ANCHOR_CENTER", "target_height_m": 2.0, "yaw_deg": -20}],
  "camera": {"preset": "slow_push_in", "fov_mm": 35, "dof_fstop": 2.8, "target": "subject"},
  "atmosphere": {"key_light_multiplier": 1.0, "mist_density": 0.35},
  "outputs": {"export_depth_map": true, "export_alpha_matte": false}
}
```

## Rooms
- `ROOM_void_spotlight`
- `ROOM_interrogation_desk`
- `ROOM_server_corridor`
- `ROOM_evidence_board`

## Shaders
- `MAT_Fern_Silhouette_RedRim`
- `MAT_Fern_Clay_Spotlight`
- `MAT_Fern_Wire_Data`

## NLA Actions
`idle_breathing`, `desk_typing`, `standing_look_up`, `slow_walk_forward`, `interrogation_seated`, `pointing_board`, `head_turn_camera`, `arms_crossed`, `reading_document`, `pacing_slow`.

## Contracts
- Beauty output is clean AgX-neutral Rec.709; preview LUT is standalone testing only.
- `depth_map.mp4` is shot-normalized with `255 = nearest`, `0 = farthest`.
- `sanity_report.json` records framing, wall clearance, exposure percentiles, and PASS/FAIL.
- `.glb` props are uniformly height-normalized, centered on their anchor, yawed, and ray-cast snapped with a `+0.001m` clearance.
- Backends: `eevee_gpu` uses OpenGL via Blender CLI; `cycles_baked_cpu` uses CPU Cycles, 6 samples, adaptive sampling, denoising, and no diffuse/volume bounces.
