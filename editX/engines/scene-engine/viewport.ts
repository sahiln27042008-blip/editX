import type {
  AspectMode,
  EnvelopeTiming,
  Point,
  Rect,
  ViewportSpec,
  ZLayerName,
} from './types';

/**
 * Global stacking order shared across every template and primitive.
 * No component may invent arbitrary z-index values outside this table.
 */
export const Z_INDEX: Readonly<Record<ZLayerName, number>> = {
  background: 0,
  media: 100,
  cameraGroup: 200,
  motionGraphics: 300,
  text: 400,
  atmosphere: 500,
  transitions: 600,
};

export const VIEWPORT_16_9: ViewportSpec = {
  mode: '16:9',
  width: 1920,
  height: 1080,
  fps: 30,
  safeZones: {
    actionSafe: { x: 64, y: 36, width: 1792, height: 1008 },
    titleSafe: { x: 112, y: 64, width: 1696, height: 952 },
    subtitleKeepout: { x: 240, y: 900, width: 1440, height: 140 },
  },
};

export const VIEWPORT_9_16: ViewportSpec = {
  mode: '9:16',
  width: 1080,
  height: 1920,
  fps: 30,
  safeZones: {
    actionSafe: { x: 48, y: 96, width: 984, height: 1728 },
    titleSafe: { x: 72, y: 180, width: 936, height: 1480 },
    subtitleKeepout: { x: 84, y: 1420, width: 912, height: 260 },
  },
};

export function getViewport(mode: AspectMode, fps = 30): ViewportSpec {
  const base = mode === '16:9' ? VIEWPORT_16_9 : VIEWPORT_9_16;
  return { ...base, fps };
}

/* -------------------------------------------------------------------------- */
/*                                 Math Utils                                 */
/* -------------------------------------------------------------------------- */

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function easeOutCubic(t: number): number {
  const x = clamp01(t);
  return 1 - Math.pow(1 - x, 3);
}

export function easeInOutCubic(t: number): number {
  const x = clamp01(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

export function easeOutExpo(t: number): number {
  const x = clamp01(t);
  return x === 1 ? 1 : 1 - Math.pow(2, -10 * x);
}

export function resolveEasing(
  t: number,
  easing: 'linear' | 'easeOutCubic' | 'easeOutExpo' | 'easeInOutCubic' = 'easeOutCubic',
): number {
  switch (easing) {
    case 'linear':
      return clamp01(t);
    case 'easeOutExpo':
      return easeOutExpo(t);
    case 'easeInOutCubic':
      return easeInOutCubic(t);
    case 'easeOutCubic':
    default:
      return easeOutCubic(t);
  }
}

/* -------------------------------------------------------------------------- */
/*                         Envelope Progress Resolver                         */
/* -------------------------------------------------------------------------- */

/**
 * Computes deterministic 0..1 progress from current scene frame and an EnvelopeTiming.
 * Guarantees primitives never glitch on short 1.8s-3.0s documentary cuts.
 */
export function resolveEnvelopeProgress(
  frame: number,
  sceneDurationInFrames: number,
  timing?: EnvelopeTiming,
  progressOverride?: number,
): number {
  if (typeof progressOverride === 'number') {
    return clamp01(progressOverride);
  }
  if (!timing) {
    return 1;
  }

  const start = timing.startFrame ?? 0;
  const inFrames = Math.max(1, timing.inFrames);
  const outFrames = Math.max(0, timing.outFrames ?? 0);

  if (frame < start) {
    return 0;
  }

  const local = frame - start;
  if (local <= inFrames) {
    return clamp01(local / inFrames);
  }

  if (outFrames <= 0) {
    return 1;
  }

  const holdEnd =
    typeof timing.holdFrames === 'number'
      ? start + inFrames + Math.max(0, timing.holdFrames)
      : sceneDurationInFrames - outFrames;

  if (frame <= holdEnd) {
    return 1;
  }

  const outElapsed = frame - holdEnd;
  return clamp01(1 - outElapsed / outFrames);
}

/* -------------------------------------------------------------------------- */
/*                        Normalized Coordinate Helpers                       */
/* -------------------------------------------------------------------------- */

export function resolvePoint(
  point: Point,
  viewport: ViewportSpec,
  normalized?: boolean,
): Point {
  if (!normalized) return point;
  return {
    x: point.x * viewport.width,
    y: point.y * viewport.height,
  };
}

export function resolveRect(
  rect: Rect,
  viewport: ViewportSpec,
  normalized?: boolean,
): Rect {
  if (!normalized) return rect;
  return {
    x: rect.x * viewport.width,
    y: rect.y * viewport.height,
    width: rect.width * viewport.width,
    height: rect.height * viewport.height,
  };
}

/**
 * Returns true if two rectangles overlap by more than tolerancePx.
 */
export function rectsOverlap(a: Rect, b: Rect, tolerancePx = 0): boolean {
  return !(
    a.x + a.width <= b.x + tolerancePx ||
    b.x + b.width <= a.x + tolerancePx ||
    a.y + a.height <= b.y + tolerancePx ||
    b.y + b.height <= a.y + tolerancePx
  );
}

/**
 * Computes CSS object-position string from normalized focal point.
 */
export function focalPointToObjectPosition(focalPoint?: Point): string {
  const fx = clamp01(focalPoint?.x ?? 0.5);
  const fy = clamp01(focalPoint?.y ?? 0.5);
  return `${(fx * 100).toFixed(1)}% ${(fy * 100).toFixed(1)}%`;
}
