/**
 * Core Text Engine — Sensible Defaults & Transform Factory
 */

import type {
  BoxLayoutProps,
  SurfacePaintProps,
  TimingProps,
  TransformState,
  TypographyProps,
} from './types';

export const DEFAULT_TYPOGRAPHY: TypographyProps = {
  fontFamily: 'Inter, system-ui, sans-serif',
  fontWeight: 800,
  fontStyle: 'normal',
  fontSize: 64,
  lineHeight: 1.12,
  letterSpacing: -0.5,
  wordSpacing: 0,
  textTransform: 'none',
  tabularNums: true,
};

export const DEFAULT_LAYOUT: BoxLayoutProps = {
  maxWidth: 920,
  align: 'center',
  anchor: { x: 0.5, y: 0.5 },
  padding: { top: 0, right: 0, bottom: 0, left: 0 },
  wrapStrategy: 'balance',
  overflowPolicy: 'shrink-to-fit',
  minFontSize: 28,
  maxFontSize: 96,
  maxLines: 3,
};

export const DEFAULT_SURFACE: SurfacePaintProps = {
  fill: '#FFFFFF',
  stroke: { width: 4, color: '#000000', paintOrder: 'stroke fill' },
  shadows: [],
  background: {
    scope: 'none',
    color: 'rgba(0,0,0,0.65)',
    borderRadius: 12,
    paddingX: 16,
    paddingY: 8,
  },
};

export const DEFAULT_TIMING: TimingProps = {
  startMs: 0,
  endMs: 2500,
  staggerMs: 45,
  staggerOrder: 'forward',
  maxEntranceShare: 0.35,
  entrance: {
    kind: 'scale-pop',
    durationMs: 240,
    easing: { type: 'spring', mass: 0.9, stiffness: 280, damping: 18 },
    fromScale: 0.65,
  },
  active: { kind: 'none' },
  exit: {
    kind: 'fade',
    durationMs: 140,
    easing: { type: 'bezier', p1x: 0.4, p1y: 0, p2x: 1, p2y: 1 },
  },
};

export function createBaseTransform(
  overrides?: Partial<Omit<TransformState, 'clipProgress' | 'clipDirection'>>
): TransformState {
  return {
    x: overrides?.x ?? 0,
    y: overrides?.y ?? 0,
    z: overrides?.z ?? 0,
    scaleX: overrides?.scaleX ?? 1,
    scaleY: overrides?.scaleY ?? 1,
    rotX: overrides?.rotX ?? 0,
    rotY: overrides?.rotY ?? 0,
    rotZ: overrides?.rotZ ?? 0,
    skewX: overrides?.skewX ?? 0,
    skewY: overrides?.skewY ?? 0,
    opacity: overrides?.opacity ?? 1,
    blurPx: overrides?.blurPx ?? 0,
    clipProgress: 1,
    clipDirection: 'none',
  };
}
