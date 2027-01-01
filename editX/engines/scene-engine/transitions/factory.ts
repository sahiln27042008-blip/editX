import type {
  CustomPipelineTransition,
  FilterAtom,
  MaskAtom,
  OverlayAtom,
  TransformAtom,
  TransitionCurveId,
  VelocityVector,
} from '../types';
import { clamp01 } from '../viewport';
import {
  applyCurve,
  compileFilterAtom,
  compileMaskAtom,
  compileOverlayAtom,
  compileTransformAtom,
} from './atoms';
import type { TransitionStyleOutput } from './math';

export interface PermutationCombo {
  label: string;
  durationInFrames: number;
  curve?: TransitionCurveId;
  quantizeSteps?: number;
  mask?: MaskAtom;
  transform?: TransformAtom;
  filter?: FilterAtom;
  overlays?: OverlayAtom[];
  velocityCarry?: VelocityVector;
}

/**
 * Factory helper: turns any combination of orthogonal atoms into a valid
 * `CustomPipelineTransition` JSON config — enabling infinite permutations
 * without adding new hardcoded branches to math.ts or TransitionHost.tsx.
 */
export function createPermutationSpec(combo: PermutationCombo): CustomPipelineTransition {
  return {
    type: 'custom_pipeline',
    durationInFrames: combo.durationInFrames,
    label: combo.label,
    curve: combo.curve,
    quantizeSteps: combo.quantizeSteps,
    mask: combo.mask,
    transform: combo.transform,
    filter: combo.filter,
    overlays: combo.overlays,
    velocityCarry: combo.velocityCarry,
  };
}

/**
 * Evaluates a declarative `CustomPipelineTransition` into deterministic CSS/SVG
 * styles + optional `velocityCarry` vector for camera/ engine handoff.
 */
export function composeTransition(
  spec: Omit<CustomPipelineTransition, 'type'> & { type?: string },
  progress: number,
  role: 'in' | 'out',
): TransitionStyleOutput {
  const raw = clamp01(progress);
  const p = applyCurve(raw, spec.curve ?? 'easeInOutCubic', spec.quantizeSteps ?? 6);
  const decay = 1 - raw;

  const maskStyle = compileMaskAtom(spec.mask, p, role);
  const tfStyle = compileTransformAtom(spec.transform, p, raw, role);
  const flt = compileFilterAtom(spec.filter, p, raw, role);

  const firstOv = spec.overlays?.[0] ? compileOverlayAtom(spec.overlays[0], p, raw) : undefined;
  const secondOv = spec.overlays?.[1] ? compileOverlayAtom(spec.overlays[1], p, raw) : undefined;

  const velocityCarry = spec.velocityCarry
    ? {
        vx: spec.velocityCarry.vx * decay,
        vy: spec.velocityCarry.vy * decay,
        scaleVel: spec.velocityCarry.scaleVel * decay,
      }
    : undefined;

  return {
    containerStyle: {
      ...maskStyle,
      ...tfStyle,
      ...flt.style,
    },
    edgeStyle: secondOv,
    overlayStyle: firstOv,
    svgBlur: flt.svgBlur,
    svgDisplacement: flt.svgDisplacement,
    velocityCarry,
  };
}

/**
 * Ready-made permutation matrix examples showing how infinite transitions
 * emerge by mixing orthogonal Mask + Transform + Filter + Overlay atoms.
 */
export const PERMUTATION_MATRIX: Record<string, CustomPipelineTransition> = {
  diamond_whip_flare: createPermutationSpec({
    label: 'diamond_whip_flare',
    durationInFrames: 16,
    curve: 'easeOutExpo',
    mask: { kind: 'polygon', sides: 4, twistDeg: 45 },
    transform: { scaleFrom: 1.28, scaleTo: 1.0 },
    filter: { blurMaxPx: 22, blurAxis: 'x' },
    overlays: [{ kind: 'flare_sweep', color: '#FFD835', secondaryColor: '#FF5E00' }],
    velocityCarry: { vx: 0.25, vy: 0, scaleVel: 0.18 },
  }),
  cyber_torn_glitch: createPermutationSpec({
    label: 'cyber_torn_glitch',
    durationInFrames: 14,
    curve: 'quantize_step',
    quantizeSteps: 7,
    mask: { kind: 'torn_edge', seed: 91, teeth: 14 },
    transform: { translateXRatio: 0.08 },
    overlays: [
      { kind: 'chromatic_band', seed: 91 },
      { kind: 'scanline_pulse', color: 'rgba(0,229,255,0.28)' },
    ],
  }),
  smoke_blade_curl: createPermutationSpec({
    label: 'smoke_blade_curl',
    durationInFrames: 20,
    curve: 'easeInOutCubic',
    mask: { kind: 'diagonal_blade', slantRatio: 0.3, direction: 'left-to-right' },
    filter: { displacementMaxPx: 28, desaturate: 0.65 },
    overlays: [{ kind: 'curl_underside', color: '#E2E8F0', angleDeg: 120 }],
  }),
};
