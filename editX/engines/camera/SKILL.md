## name: camera-engine
description: Operating manual for the Fern-style documentary camera engine (`camera/`). Use when applying 2D/2.5D/3D camera moves, speed ramps, film FX (halation, anamorphic flare/bokeh, chromatic aberration, lens distortion, letterbox, volumetric scattering), LK/RANSAC trackers, or syncing camera keyframes between Python/OpenCV and Remotion (`unified_contract.ts`).

# Camera Engine (`camera/`) — Agent Operating Manual

Read this file first. **Do not read the full source files** unless modifying engine internals.

## Scope & Boundaries

* **Owns:** 2D/2.5D/3D camera moves, edge-overshoot clamping, physical shake profiles, optical-flow speed ramps, lens FX (halation, anamorphic flare/oval bokeh, CA, distortion, volumetric scattering, letterbox), LK feature tracking, RANSAC 4-corner planar corner-pinning, and the unified Python ↔ Remotion camera keyframe contract.

* **Does NOT own:** Typography/shaders (`text-engine/`), layouts/PiPs/transitions (`scene-engine/`), audio DSP/SFX (`cinematic_audio_engine/`), or color grading/LUTs.

## File Map

* `engine.py` — 16 core moves, easing curves, edge clamp, 2.5D parallax/rack focus, 3D tabletop plane, atmosphere particles, vignette.

* `film_fx.py` — Optical-flow speed ramp (`interpolate_flow`, `build_speed_ramp_curve`), halation, anamorphic flare, chromatic aberration, lens distortion, `FeatureCalloutTracker` (LK), dynamic letterbox, `sample_shake_profile`.

* `partials_fx.py` — Full anamorphic (`apply_anamorphic_full`), `PlanarCornerPinTracker` (4-corner RANSAC homography), `apply_volumetric_scattering` (depth-gated fog + god-rays).

* `remotion_camera.ts` — TypeScript mirror of core moves, easing curves, `sampleCameraMove(...)`, and `cameraStateToCSS(...)`.

* `unified_contract.ts` — Canonical keyframe JSON contract bridging Python, `text-engine/camera/`, `camera/remotion_camera.ts`, and audio sync (`fromTextEngineKeyframe`, `unifiedStateToCSS`).

* `render_showcase.py` / `render_film_fx_showcase.py` / `render_partials_showcase.py` — CLI demo renderers.

## 16 Built-in Move IDs (`engine.py`)

| Category | `move_id` | Effect | 
| ----- | ----- | ----- | 
| 2D | `push_in`, `pull_out`, `pan_tilt`, `diagonal_drift`, `dutch_roll`, `handheld_shake` | Smooth tension, reveal, drift, unease, breathing | 
| 2D + Blur | `whip_pan`, `snap_zoom` | Transition & reveal punch with directional/zoom blur | 
| Dynamics | `impact_recoil` | Damped impulse shake | 
| 2.5D Depth | `parallax_dolly`, `parallax_arc`, `rack_focus` | Requires grayscale `depth` map (`H x W`, float/uint8) | 
| 3D Plane | `tabletop_flyover`, `dive_through`, `corner_pivot` | Perspective homography plane moves | 
| Signature | `silence_lock` | Slow creep with mid-segment hold + atmosphere | 

## Shake Profiles (`ShakeProfileId`)

`micro_impact`, `tripod_bump`, `car_hood_mount`, `handheld_doc`, `shockwave_impact`

## Key Easing Modes (`UnifiedEasing`)

`linear`, `ease_in_out_cubic`, `ease_out_expo`, `ease_in_expo`, `silence_lock` (optional `silenceHold: [start, end]`), `bezier_doc`

## Unified Keyframe JSON Schema (`unified_contract.ts`)

Shared verbatim across Python/OpenCV base-clip moves and Remotion alpha overlays:

```
{
  "timeMs": 1200,
  "txFrac": 0.0,
  "tyFrac": 0.0,
  "scale": 1.12,
  "rollDeg": 0.0,
  "tiltXDeg": 0.0,
  "yawDeg": 0.0,
  "perspectivePx": 1100,
  "originXFrac": 0.5,
  "originYFrac": 0.5,
  "easing": "silence_lock",
  "silenceHold": [0.35, 0.68]
}

```

Translation is **normalized viewport fraction** (`-0.5..+0.5`), never raw pixels, so moves are resolution-independent.

## Python Quick Usage

```
from camera.engine import render_move_frame, make_synthetic_depth_map, build_atmosphere_particles
from camera.film_fx import apply_film_halation, apply_chromatic_aberration, apply_dynamic_letterbox, sample_shake_profile
from camera.partials_fx import apply_anamorphic_full, PlanarCornerPinTracker, apply_volumetric_scattering

depth = make_synthetic_depth_map(w, h)  # or load real grayscale depth map
particles = build_atmosphere_particles(count=42, seed=77)

# Render one frame for any move_id (src_img is BGR uint8)
out = render_move_frame("silence_lock", src_img, depth, particles, out_w=1920, out_h=1080, t_norm=0.5, t_abs_sec=1.5)

# Optional optical / film FX (all BGR uint8 -> BGR uint8)
out = apply_film_halation(out, threshold=190, strength=0.55)
out = apply_anamorphic_full(out, flare_strength=0.65, edge_softness=0.75, oval_bokeh_strength=0.55)
out = apply_volumetric_scattering(out, depth, t_sec=1.5, fog_density=0.42, shaft_strength=0.48)
out = apply_chromatic_aberration(out, shift_px=4.0)
out = apply_dynamic_letterbox(out, ratio=2.39)

# 4-corner planar tracking
tracker = PlanarCornerPinTracker(init_frame=first_bgr, roi_frac=(0.28, 0.28, 0.72, 0.72))
# per frame: tracker.update(frame_bgr) -> (corners, inliers)

```

## TypeScript / Remotion Quick Usage

```
import { sampleCameraMove, cameraStateToCSS } from "./camera/remotion_camera";
import { fromTextEngineKeyframe, unifiedStateToCSS, type UnifiedCameraKeyframe } from "./camera/unified_contract";

// Preset move
const state = sampleCameraMove("push_in", frame / fps, width, height, durationSec);
const style = cameraStateToCSS(state);

// Unified keyframe contract (zero duplication with text-engine/camera/)
const kf: UnifiedCameraKeyframe = fromTextEngineKeyframe(legacyKeyframe);
const css = unifiedStateToCSS(state);

```

## CLI Commands

```
# 16 core moves showcase on image
python3 camera/render_showcase.py --image input.png --out camera/outputs/showcase.mp4

# 16 core moves showcase on video (optional grayscale depth map)
python3 camera/render_showcase.py --video clip.mp4 --depth depth.png --out camera/outputs/clip_showcase.mp4

```

## Integration Rules & Gotchas

1. **Color order:** All Python/OpenCV functions expect and return **BGR `uint8`** frames (`cv2` default). Convert RGB↔BGR at boundaries.

2. **Edge clamping:** Always keep `edge_clamp=True` (default) on 2D/rotation moves so black borders never leak during rolls or shakes (`min_safe_scale_for_rotation` enforces safe zoom).

3. **Hybrid pipeline sync:** Run `engine.py` / `film_fx.py` / `partials_fx.py` on raw base clips in Python/OpenCV; pass the **exact same `UnifiedCameraKeyframe[]` JSON** to Remotion overlays so text/HUDs stay locked to moving footage.

4. **AV1 input caveat:** Older OpenCV builds can fail to decode AV1 MP4s — transcode AV1 sources to H.264 with `ffmpeg` before passing them to Python scripts.

5. **No re-encoding chains:** Apply film-wide grain/LUTs *after* compositing inside the final FFmpeg pass, not inside every individual camera clip.