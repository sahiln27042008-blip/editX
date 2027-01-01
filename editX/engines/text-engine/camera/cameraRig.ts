/**
 * Layer 3 Camera — Deterministic 2.5D Camera Rig & Keyframe Evaluator
 */

import { clamp, evaluateEasing, lerp } from '../math';
import type { EngineEvent } from '../types';
import type { CameraKeyframe, CameraState } from './types';

export const DEFAULT_CAMERA: CameraState = {
  x: 0,
  y: 0,
  z: 0,
  zoom: 1,
  rotZDeg: 0,
  focalLengthPx: 1100,
  focusZ: 0,
  dofAperture: 0.25,
  shakeX: 0,
  shakeY: 0,
};

/** Evaluates camera state cleanly at any timestamp + adds decaying impact shakes from EngineEvents */
export function evaluateCameraAtTime(
  timeMs: number,
  keyframes: CameraKeyframe[],
  events: EngineEvent[] = [],
  base: CameraState = DEFAULT_CAMERA
): CameraState {
  const state: CameraState = { ...base };

  if (keyframes.length > 0) {
    const sorted = [...keyframes].sort((a, b) => a.timeMs - b.timeMs);
    if (timeMs <= sorted[0].timeMs) {
      Object.assign(state, sorted[0]);
    } else if (timeMs >= sorted[sorted.length - 1].timeMs) {
      Object.assign(state, sorted[sorted.length - 1]);
    } else {
      for (let i = 0; i < sorted.length - 1; i++) {
        const a = sorted[i];
        const b = sorted[i + 1];
        if (timeMs >= a.timeMs && timeMs <= b.timeMs) {
          const rawT = (timeMs - a.timeMs) / Math.max(1, b.timeMs - a.timeMs);
          const t = evaluateEasing(rawT, { type: 'bezier', p1x: 0.25, p1y: 0.1, p2x: 0.25, p2y: 1 });
          state.x = lerp(a.x ?? base.x, b.x ?? base.x, t);
          state.y = lerp(a.y ?? base.y, b.y ?? base.y, t);
          state.z = lerp(a.z ?? base.z, b.z ?? base.z, t);
          state.zoom = lerp(a.zoom ?? base.zoom, b.zoom ?? base.zoom, t);
          state.rotZDeg = lerp(a.rotZDeg ?? base.rotZDeg, b.rotZDeg ?? base.rotZDeg, t);
          state.focusZ = lerp(a.focusZ ?? base.focusZ, b.focusZ ?? base.focusZ, t);
          break;
        }
      }
    }
  }

  // Layer deterministic micro-shakes driven by text-engine impact events
  let sx = 0;
  let sy = 0;
  for (const ev of events) {
    if (ev.target !== 'camera' || ev.type !== 'micro-shake') continue;
    const dt = timeMs - ev.timeMs;
    if (dt >= 0 && dt <= 280) {
      const env = Math.exp(-dt / 75) * clamp(ev.intensity, 0, 1);
      sx += Math.sin(dt * 0.18) * 14 * env;
      sy += Math.cos(dt * 0.23) * 10 * env;
    }
  }
  state.shakeX = sx;
  state.shakeY = sy;

  return state;
}
