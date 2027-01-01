/**
 * Fern-Style Documentary Camera Rig for Remotion (TypeScript).
 * Mirrors the exact move IDs, easing curves, and edge-clamp math in camera/engine.py.
 */

export type CameraMoveId =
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

export interface CameraTransformState {
  scale: number;
  txFrac: number;
  tyFrac: number;
  rollDeg: number;
  tiltXDeg?: number;
  yawDeg?: number;
  perspectivePx?: number;
  originXFrac?: number;
  originYFrac?: number;
  blurPx?: number;
}

const clamp01 = (t: number) => Math.max(0, Math.min(1, t));

export const easeInOutCubic = (t: number): number => {
  const u = clamp01(t);
  return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
};

export const easeOutExpo = (t: number): number => {
  const u = clamp01(t);
  return u === 1 ? 1 : 1 - Math.pow(2, -10 * u);
};

export const easeSilenceLock = (t: number, holdStart = 0.35, holdEnd = 0.68): number => {
  const u = clamp01(t);
  if (u < holdStart) return 0.42 * easeInOutCubic(u / Math.max(holdStart, 1e-6));
  if (u <= holdEnd) return 0.42 + 0.03 * ((u - holdStart) / Math.max(holdEnd - holdStart, 1e-6));
  return 0.45 + 0.55 * easeInOutCubic((u - holdEnd) / Math.max(1 - holdEnd, 1e-6));
};

export const dampedImpulse = (t: number, freqHz = 11, decay = 6): number => {
  const u = clamp01(t);
  return Math.exp(-decay * u) * Math.sin(2 * Math.PI * freqHz * u);
};

export const organicNoise = (t: number, phase = 0): number =>
  0.55 * Math.sin(t * 1.7 + phase) +
  0.30 * Math.sin(t * 3.1 + phase * 1.7 + 1.1) +
  0.15 * Math.sin(t * 5.9 + phase * 2.3 + 2.4);

export const minSafeScaleForRotation = (w: number, h: number, angleDeg: number): number => {
  const rad = Math.abs((angleDeg * Math.PI) / 180);
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return Math.max((w * c + h * s) / Math.max(w, 1), (h * c + w * s) / Math.max(h, 1));
};

export function sampleCameraMove(
  move: CameraMoveId,
  tNorm: number,
  tAbsSec: number,
  width = 1920,
  height = 1080
): CameraTransformState {
  const e = easeInOutCubic(tNorm);
  let state: CameraTransformState = { scale: 1.02, txFrac: 0, tyFrac: 0, rollDeg: 0 };

  switch (move) {
    case "push_in":
      state.scale = 1.02 + 0.2 * e;
      break;
    case "pull_out":
      state.scale = 1.24 - 0.22 * e;
      break;
    case "pan_tilt":
      state = { scale: 1.18, txFrac: -0.07 + 0.14 * e, tyFrac: 0.04 - 0.08 * e, rollDeg: 0 };
      break;
    case "diagonal_drift":
      state = { scale: 1.12 + 0.1 * e, txFrac: -0.05 + 0.1 * e, tyFrac: 0.04 - 0.08 * e, rollDeg: 0 };
      break;
    case "dutch_roll":
      state = { scale: 1.12, txFrac: 0, tyFrac: 0, rollDeg: -3.8 + 7.6 * e };
      break;
    case "handheld_shake":
      state = {
        scale: 1.08,
        txFrac: 0.012 * organicNoise(tAbsSec * 1.35, 0.3),
        tyFrac: 0.01 * organicNoise(tAbsSec * 1.15, 2.1),
        rollDeg: 0.45 * organicNoise(tAbsSec * 0.9, 4.2),
      };
      break;
    case "whip_pan": {
      const vel = 4 * tNorm * (1 - tNorm);
      state = { scale: 1.3, txFrac: -0.14 + 0.28 * e, tyFrac: 0, rollDeg: 0, blurPx: vel * 8 };
      break;
    }
    case "snap_zoom":
      if (tNorm < 0.25) {
        const u = easeOutExpo(tNorm / 0.25);
        state = { scale: 1.02 + 0.28 * u, txFrac: 0, tyFrac: 0, rollDeg: 0, blurPx: (1 - u) * 5 };
      } else {
        const u = easeInOutCubic((tNorm - 0.25) / 0.75);
        state = { scale: 1.3 + 0.04 * u, txFrac: 0, tyFrac: 0, rollDeg: 0 };
      }
      break;
    case "impact_recoil":
      if (tNorm >= 0.2) {
        const u = (tNorm - 0.2) / 0.8;
        const imp = dampedImpulse(u);
        state = {
          scale: 1.08 + 0.06 * Math.exp(-5 * u),
          txFrac: 0.022 * imp,
          tyFrac: 0.014 * dampedImpulse(u, 9, 6.5),
          rollDeg: 1.4 * imp,
        };
      } else {
        state = { scale: 1.08, txFrac: 0, tyFrac: 0, rollDeg: 0 };
      }
      break;
    case "tabletop_flyover":
      state = {
        scale: 1.28,
        txFrac: 0,
        tyFrac: 0.08 - 0.16 * e,
        rollDeg: 0,
        tiltXDeg: 22 + 14 * e,
        yawDeg: -6 + 12 * e,
        perspectivePx: 1100,
      };
      break;
    case "dive_through": {
      const de = Math.pow(2, 10 * clamp01(tNorm) - 10);
      state = { scale: 1.04 + 0.85 * de, txFrac: 0, tyFrac: 0, rollDeg: 0, blurPx: de * 6 };
      break;
    }
    case "corner_pivot":
      state = {
        scale: 1.16 + 0.06 * e,
        txFrac: 0,
        tyFrac: 0,
        rollDeg: -3.2 + 6.4 * e,
        originXFrac: 0.28,
        originYFrac: 0.36,
      };
      break;
    case "silence_lock":
      state = { scale: 1.04 + 0.18 * easeSilenceLock(tNorm), txFrac: 0, tyFrac: 0, rollDeg: 0 };
      break;
  }

  // Edge-overshoot clamp protection
  const rotSafe = minSafeScaleForRotation(width, height, state.rollDeg);
  const txSafe = 1 + 2 * Math.abs(state.txFrac);
  const tySafe = 1 + 2 * Math.abs(state.tyFrac);
  state.scale = Math.max(state.scale, Math.max(rotSafe, txSafe, tySafe) * 1.01);
  return state;
}

export function cameraStateToCSS(state: CameraTransformState): React.CSSProperties {
  const parts: string[] = [];
  if (state.perspectivePx) parts.push(`perspective(${state.perspectivePx}px)`);
  if (state.tiltXDeg) parts.push(`rotateX(${state.tiltXDeg.toFixed(3)}deg)`);
  if (state.yawDeg) parts.push(`rotateY(${state.yawDeg.toFixed(3)}deg)`);
  parts.push(`translate3d(${(state.txFrac * 100).toFixed(3)}%, ${(state.tyFrac * 100).toFixed(3)}%, 0)`);
  parts.push(`rotate(${state.rollDeg.toFixed(3)}deg)`);
  parts.push(`scale(${state.scale.toFixed(4)})`);

  return {
    transformOrigin: `${((state.originXFrac ?? 0.5) * 100).toFixed(1)}% ${((state.originYFrac ?? 0.5) * 100).toFixed(1)}%`,
    transform: parts.join(" "),
    filter: state.blurPx && state.blurPx > 0.2 ? `blur(${state.blurPx.toFixed(2)}px)` : undefined,
    willChange: "transform",
  };
}
