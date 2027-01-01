/**
 * Unified Camera Keyframe Contract — Single Source of Truth
 *
 * Bridges:
 *  - text-engine/camera/  (world keyframes, EngineEvent micro-shakes, lockOn, 3x3 homography)
 *  - camera/remotion_camera.ts (named preset moves, edge clamping, silence-lock, physical shake profiles)
 *  - cinematic_audio_engine (word timestamps, reveal dropouts, sub-bass impact events)
 *
 * Zero duplication: 4-corner planar homography stays in text-engine/camera/homography.ts.
 * All camera states use ONE canonical coordinate system & JSON schema.
 */

export type UnifiedEasing =
  | "linear"
  | "ease_in_out_cubic"
  | "ease_out_expo"
  | "ease_in_expo"
  | "silence_lock"
  | "bezier_doc";

export type ShakeProfileId =
  | "micro_impact"
  | "tripod_bump"
  | "car_hood_mount"
  | "handheld_doc"
  | "shockwave_impact";

export type PresetMoveId =
  | "push_in"
  | "pull_out"
  | "pan_tilt"
  | "diagonal_drift"
  | "dutch_roll"
  | "handheld_shake"
  | "whip_pan"
  | "snap_zoom"
  | "impact_recoil"
  | "tabletop_flyover"
  | "dive_through"
  | "corner_pivot"
  | "silence_lock";

/** Single canonical keyframe JSON structure shared by Python, Remotion, and audio sync. */
export interface UnifiedCameraKeyframe {
  timeMs: number;
  // Normalized translation (-0.5..+0.5 of viewport) — preferred over raw px for resolution independence
  txFrac?: number;
  tyFrac?: number;
  // World-space depth & lens (compatible with text-engine/camera)
  z?: number;
  scale?: number; // 1.0 = neutral (maps to text-engine zoom)
  rollDeg?: number; // maps to text-engine rotZDeg
  tiltXDeg?: number; // 3D tabletop X-tilt
  yawDeg?: number; // 3D tabletop Y-yaw
  perspectivePx?: number; // e.g. 1100 (maps to text-engine focalLengthPx)
  originXFrac?: number; // default 0.5
  originYFrac?: number; // default 0.5
  // Depth-of-field / optical feel
  focusZ?: number;
  dofAperture?: number; // 0 = sharp, 1 = shallow DoF
  blurPx?: number; // velocity/zoom blur
  // Segment easing TO this keyframe from the previous keyframe
  easing?: UnifiedEasing;
  // Optional hold window (fraction of segment) when easing === "silence_lock"
  silenceHold?: [number, number];
}

/** Audio- or editor-driven transient event layered deterministically onto keyframes. */
export interface UnifiedCameraEvent {
  timeMs: number;
  durationMs: number;
  type: "shake" | "silence_lock" | "letterbox";
  profile?: ShakeProfileId;
  intensity?: number; // 0..1
  targetAspect?: number; // e.g. 2.39 or 1.778 for type === "letterbox"
}

export interface UnifiedCameraState {
  txFrac: number;
  tyFrac: number;
  z: number;
  scale: number;
  rollDeg: number;
  tiltXDeg: number;
  yawDeg: number;
  perspectivePx: number;
  originXFrac: number;
  originYFrac: number;
  focusZ: number;
  dofAperture: number;
  blurPx: number;
  shakeTxFrac: number;
  shakeTyFrac: number;
  shakeRollDeg: number;
  aspectRatio: number;
}

export const DEFAULT_UNIFIED_CAMERA: UnifiedCameraState = {
  txFrac: 0,
  tyFrac: 0,
  z: 0,
  scale: 1.0,
  rollDeg: 0,
  tiltXDeg: 0,
  yawDeg: 0,
  perspectivePx: 1100,
  originXFrac: 0.5,
  originYFrac: 0.5,
  focusZ: 0,
  dofAperture: 0.25,
  blurPx: 0,
  shakeTxFrac: 0,
  shakeTyFrac: 0,
  shakeRollDeg: 0,
  aspectRatio: 16 / 9,
};

/** Optional planar corner-pin attachment (evaluated via text-engine/camera/homography.ts). */
export interface PlanarPinBinding {
  assetId: string;
  startMs: number;
  endMs: number;
  sourceWidth: number;
  sourceHeight: number;
  // Per-frame or keyframed 4-corner quads from camera/partials_fx.py PlanarCornerPinTracker
  quads: Array<{
    timeMs: number;
    topLeft: { x: number; y: number };
    topRight: { x: number; y: number };
    bottomRight: { x: number; y: number };
    bottomLeft: { x: number; y: number };
  }>;
}

/** Complete JSON contract saved alongside a scene/project timeline. */
export interface UnifiedCameraTrack {
  schemaVersion: "1.0";
  viewportWidth: number;
  viewportHeight: number;
  edgeClamp: boolean;
  keyframes: UnifiedCameraKeyframe[];
  events: UnifiedCameraEvent[];
  planarPins?: PlanarPinBinding[];
}

// ---------------------------------------------------------------------------
// Converters (Zero-Friction Adapter for Existing text-engine/camera/ Types)
// ---------------------------------------------------------------------------

/** Converts a world-px text-engine CameraKeyframe (incl. createLockOnKeyframe output) into UnifiedCameraKeyframe. */
export function fromTextEngineKeyframe(
  kf: { timeMs: number; x?: number; y?: number; z?: number; zoom?: number; rotZDeg?: number; focusZ?: number },
  viewportWidth: number,
  viewportHeight: number,
  easing: UnifiedEasing = "bezier_doc"
): UnifiedCameraKeyframe {
  return {
    timeMs: kf.timeMs,
    txFrac: kf.x !== undefined ? -kf.x / Math.max(viewportWidth, 1) : undefined,
    tyFrac: kf.y !== undefined ? -kf.y / Math.max(viewportHeight, 1) : undefined,
    z: kf.z,
    scale: kf.zoom,
    rollDeg: kf.rotZDeg,
    focusZ: kf.focusZ,
    easing,
  };
}

/** Converts a resolved UnifiedCameraState into safe CSS transform + filter properties (edge-clamped). */
export function unifiedStateToCSS(
  state: UnifiedCameraState,
  viewportWidth: number,
  viewportHeight: number,
  edgeClamp = true
): { transformOrigin: string; transform: string; filter?: string; willChange: string } {
  const tx = state.txFrac + state.shakeTxFrac;
  const ty = state.tyFrac + state.shakeTyFrac;
  const roll = state.rollDeg + state.shakeRollDeg;

  let scale = state.scale;
  if (edgeClamp) {
    const rad = Math.abs((roll * Math.PI) / 180);
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const rotSafe = Math.max(
      (viewportWidth * c + viewportHeight * s) / Math.max(viewportWidth, 1),
      (viewportHeight * c + viewportWidth * s) / Math.max(viewportHeight, 1)
    );
    const minSafe = Math.max(rotSafe, 1 + 2 * Math.abs(tx), 1 + 2 * Math.abs(ty)) * 1.01;
    scale = Math.max(scale, minSafe);
  }

  const parts: string[] = [];
  if (state.tiltXDeg || state.yawDeg || state.z) {
    parts.push(`perspective(${state.perspectivePx}px)`);
  }
  if (state.tiltXDeg) parts.push(`rotateX(${state.tiltXDeg.toFixed(3)}deg)`);
  if (state.yawDeg) parts.push(`rotateY(${state.yawDeg.toFixed(3)}deg)`);
  if (state.z) parts.push(`translateZ(${state.z.toFixed(2)}px)`);
  parts.push(`translate3d(${(tx * 100).toFixed(3)}%, ${(ty * 100).toFixed(3)}%, 0)`);
  parts.push(`rotate(${roll.toFixed(3)}deg)`);
  parts.push(`scale(${scale.toFixed(4)})`);

  return {
    transformOrigin: `${(state.originXFrac * 100).toFixed(1)}% ${(state.originYFrac * 100).toFixed(1)}%`,
    transform: parts.join(" "),
    filter: state.blurPx > 0.2 ? `blur(${state.blurPx.toFixed(2)}px)` : undefined,
    willChange: "transform",
  };
}
