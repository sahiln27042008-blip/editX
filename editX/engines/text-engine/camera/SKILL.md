---
name: camera-engine
description: Deterministic 2.5D camera rig, keyframe evaluator, impact micro-shake listener, planar 3x3 homography projector, and word/block lock-on framing helper for Remotion, Canvas2D, and DOM/CSS cinema pipelines.
---

# camera/ — AI Operating Manual (`SKILL.md`)

Use this manual to operate `camera/` accurately without reading every source file. All functions are pure and frame-deterministic (zero `requestAnimationFrame`, `performance.now`, or `Math.random`).

## 1. Strict Ownership & Boundaries
- **Owns:** 2.5D camera state interpolation (`x`, `y`, `z`, `zoom`, `rotZDeg`, `focalLengthPx`, `focusZ`, `dofAperture`, `shakeX`, `shakeY`), decaying impact micro-shakes driven by `EngineEvent`s, exact 3×3 planar homography matrices (`matrix3d(...)`), point projection, and `WorldRect` lock-on keyframe generation.
- **Does NOT own:**
  - Typography, font loading, glyph metrics, text shaders, or blend modes (`text-engine/`).
  - Scene layout templates, safe-zone slot rects, motion-graphic primitives, transitions, pacing, or scrims (`scene-engine/`).
  - Audio/SFX synthesis, loudness mastering, or VO ducking (`cinematic_audio_engine/`).
  - Color grading, LUTs, or film emulation (post-merge pass).

## 2. Zero-Read Quickstart
```ts
import {
  DEFAULT_CAMERA,
  evaluateCameraAtTime,
  createLockOnKeyframe,
  computePlanarHomography,
  homographyToCssMatrix3d,
  projectPoint,
  type CameraKeyframe,
  type PlanarQuad,
} from './camera';

// 1. Frame a highlighted word/block from text-engine optical metrics
const lockKey = createLockOnKeyframe(1200, targetWordRect, 1920, 1080, 0.55, 2.4);

// 2. Evaluate deterministic camera state at Remotion frame timestamp
const keyframes: CameraKeyframe[] = [
  { timeMs: 0, x: 0, y: 0, zoom: 1.0, rotZDeg: 0, focusZ: 0 },
  lockKey,
];
const cam = evaluateCameraAtTime(currentTimeMs, keyframes, textEngineEvents, DEFAULT_CAMERA);

// 3. Project flat text/card onto a tilted 4-corner surface (dossier, map, screen)
const quad: PlanarQuad = {
  topLeft: { x: 240, y: 180 },
  topRight: { x: 1120, y: 120 },
  bottomRight: { x: 1180, y: 860 },
  bottomLeft: { x: 210, y: 900 },
};
const H = computePlanarHomography(800, 600, quad);
const cssTransform = H ? homographyToCssMatrix3d(H) : undefined;
const projectedCorner = H ? projectPoint(H, { x: 400, y: 300 }) : undefined;
```

## 3. Public API & DSL Schema Reference
All symbols are re-exported from `index.ts`:

### Types (`types.ts`)
- `Point2D`: `{ x: number; y: number }`
- `HomographyMatrix3x3`: 9-element row-major tuple `[h0..h8]`
- `CameraState`: `{ x, y, z, zoom, rotZDeg, focalLengthPx, focusZ, dofAperture, shakeX, shakeY }` (all `number`)
- `CameraKeyframe`: `{ timeMs: number; x?: number; y?: number; z?: number; zoom?: number; rotZDeg?: number; focusZ?: number }`
- `PlanarQuad`: `{ topLeft, topRight, bottomRight, bottomLeft }` (each `Point2D`)

### Constants & Functions
- `DEFAULT_CAMERA: CameraState` (`x: 0, y: 0, z: 0, zoom: 1, rotZDeg: 0, focalLengthPx: 1100, focusZ: 0, dofAperture: 0.25, shakeX: 0, shakeY: 0`)
- `evaluateCameraAtTime(timeMs: number, keyframes: CameraKeyframe[], events?: EngineEvent[], base?: CameraState): CameraState`
  - Sorts keyframes by `timeMs`, clamps outside first/last keyframe, interpolates between neighbors with cubic bezier `(0.25, 0.1, 0.25, 1)`.
  - Layers decaying micro-shakes (`dt` in `[0, 280]` ms, exponential decay `exp(-dt / 75)`, max amplitude `14px` X / `10px` Y) for matching events where `ev.target === 'camera' && ev.type === 'micro-shake'`.
- `createLockOnKeyframe(timeMs: number, target: WorldRect, viewportWidth: number, viewportHeight: number, fillRatio?: number, maxZoom?: number): CameraKeyframe`
  - Defaults: `fillRatio = 0.55`, `maxZoom = 2.4`. Clamps `zoom` to `[1.0, maxZoom]`.
- `computePlanarHomography(srcWidth: number, srcHeight: number, dst: PlanarQuad): HomographyMatrix3x3 | null`
  - Maps `(0,0),(w,0),(w,h),(0,h)` to `dst` via 8×8 Gaussian elimination with partial pivoting. Returns `null` if quad is degenerate/collinear.
- `homographyToCssMatrix3d(H: HomographyMatrix3x3): string`
  - Embeds row-major 3×3 matrix into column-major 4×4 CSS `matrix3d(...)` rounded to 6 decimals.
- `projectPoint(H: HomographyMatrix3x3, p: Point2D): Point2D`
  - Projects a single 2D source coordinate through `H` with safe division guard (`|w| < 1e-8`).

## 4. Extensibility / Registry Hooks
- **Custom base lens presets:** Pass a custom `CameraState` object as the 4th argument `base` to `evaluateCameraAtTime(...)` (e.g., adjusting `focalLengthPx` between `900`–`1400` for 35mm–50mm feel or `dofAperture` in `[0, 1]`).
- **Event-driven camera cues:** Any engine emitting `{ target: 'camera', type: 'micro-shake', timeMs, intensity }` automatically triggers deterministic decaying shake inside `evaluateCameraAtTime(...)`.

## 5. Cross-Engine Handoff Contracts
- **From `text-engine/`:**
  - `WorldRect` (`{ x, y, width, height, ... }`) feeds directly into `createLockOnKeyframe(...)`.
  - `EngineEvent[]` feeds into `evaluateCameraAtTime(...)` for `micro-shake` synchronization.
- **To `compositor/` & Remotion renderer:**
  - Apply `state.x + state.shakeX`, `state.y + state.shakeY`, `state.zoom`, and `state.rotZDeg` on the scene container or pass `CameraState` into parallax plane projectors.
  - Pair `homographyToCssMatrix3d(H)` with CSS `transform-origin: 0 0`.
- **With `cinematic_audio_engine/`:**
  - No audio calls live here. Trigger camera shake and audio hits from the same `timeMs` event timestamp at assembly time.

## 6. Design & Quality Guardrails
- Keep `zoom` restrained (`1.0`–`2.4` via `createLockOnKeyframe`) so raster footage and vector text avoid harsh over-zoom artifacts.
- Keep `rotZDeg` subtle on documentary frames (typically `0°`–`2.5°`) to avoid amateur Dutch-tilt wobble.
- Drive `timeMs` directly from Remotion's frame clock: `(frame / fps) * 1000`.
- Always check for `null` from `computePlanarHomography(...)` before injecting `matrix3d(...)`.

## 7. Pre-Flight Validation & Footguns
- **Footgun 1 — Missing `transform-origin: 0 0`:** `computePlanarHomography` maps from `(0, 0)` top-left. Without `transform-origin: 0 0`, CSS `matrix3d(...)` shifts the plane off-target.
- **Footgun 2 — Degenerate `PlanarQuad`:** Collinear or zero-area corners return `null`. Validate corner ordering clockwise: `topLeft → topRight → bottomRight → bottomLeft`.
- **Footgun 3 — Keyframe field gaps:** Between two keyframes `a` and `b`, omitted optional fields fall back to `base.<field>` (not the previous keyframe's value). Populate explicit fields on keyframes whenever holding an offset.
- **Footgun 4 — `target.width` / `target.height` clamp:** `createLockOnKeyframe` floors dimensions at `20px` to prevent divide-by-zero blowups.
