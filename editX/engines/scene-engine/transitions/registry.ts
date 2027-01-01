import type { Tier5NamedTransition, TransitionSpec } from '../types';
import { composeTransition, createPermutationSpec } from './factory';
import type { TransitionStyleOutput } from './math';

export type TransitionCompiler = (
  spec: TransitionSpec,
  progress: number,
  role: 'in' | 'out',
) => TransitionStyleOutput;

const REGISTRY = new Map<string, TransitionCompiler>();

/** Register a custom transition compiler at runtime without modifying TransitionHost.tsx. */
export function registerTransition(type: string, compiler: TransitionCompiler): void {
  REGISTRY.set(type, compiler);
}

export function resolveTransitionCompiler(type: string): TransitionCompiler | undefined {
  return REGISTRY.get(type);
}

export function listRegisteredTransitions(): string[] {
  return Array.from(REGISTRY.keys());
}

/**
 * Compiles the 10 Tier 5 Ultra-Advanced cinema transitions purely via the
 * composable Transition Factory DSL (`composeTransition` + orthogonal atoms).
 */
function buildTier5Spec(spec: Tier5NamedTransition) {
  const c = spec.center ?? { x: 0.5, y: 0.5 };
  const p1 = spec.primaryColor;
  const p2 = spec.secondaryColor;
  const seed = spec.seed ?? 42;

  switch (spec.type) {
    case 'hyperspace_tunnel_warp':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeOutExpo',
        mask: { kind: 'polygon', sides: 12, center: c, twistDeg: 35, morphRounded: true },
        transform: { scaleFrom: 2.35, scaleTo: 1.0, origin: c },
        filter: { blurMaxPx: 30, blurAxis: 'both', opacityFrom: 0.2, opacityTo: 1 },
        overlays: [
          { kind: 'rim_glow', color: p1 ?? '#00E5FF', center: c, widthPct: 5, peakOpacity: 0.9 },
          { kind: 'flare_sweep', color: p2 ?? '#FFFFFF', secondaryColor: p1 ?? '#00E5FF', peakOpacity: 0.65 },
        ],
        velocityCarry: spec.velocityCarry ?? { vx: 0, vy: 0, scaleVel: 0.48 },
      });

    case 'quantum_shard_vortex':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeInOutCubic',
        mask: { kind: 'polygon', sides: 6, center: c, rotationDeg: 30, twistDeg: 110 },
        transform: { scaleFrom: 0.58, scaleTo: 1.0, rotateDeg: 28, origin: c },
        filter: { displacementMaxPx: 20, displacementSeed: seed, opacityFrom: 0.15, opacityTo: 1 },
        overlays: [
          { kind: 'chromatic_band', seed, primaryColor: p1 ?? 'rgba(0,229,255,0.36)', secondaryColor: p2 ?? 'rgba(255,46,166,0.32)' },
          { kind: 'grid_wireframe', cols: 10, rows: 6, color: 'rgba(0,229,255,0.22)' },
        ],
        velocityCarry: spec.velocityCarry ?? { vx: 0.14, vy: -0.08, scaleVel: 0.24 },
      });

    case 'anamorphic_flare_burn':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeInOutCubic',
        mask: { kind: 'linear_gradient', angleDeg: 95, softness: 0.34 },
        transform: { scaleFrom: 1.14, scaleTo: 1.0, translateXRatio: 0.06 },
        filter: { blurMaxPx: 24, blurAxis: 'x', opacityFrom: 0.15, opacityTo: 1 },
        overlays: [
          { kind: 'flare_sweep', color: p1 ?? '#FFAE2B', secondaryColor: p2 ?? '#FF2E2E', peakOpacity: 0.96 },
          { kind: 'solid_flash', color: '#FFF3D6', peakOpacity: 0.42 },
        ],
        velocityCarry: spec.velocityCarry ?? { vx: 0.28, vy: 0, scaleVel: 0.12 },
      });

    case 'chrono_scan_tear':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'quantize_step',
        quantizeSteps: 8,
        mask: { kind: 'repeating_stripe', bars: 12, orientation: 'horizontal' },
        transform: { translateXRatio: 0.09, skewXDeg: 6 },
        overlays: [
          { kind: 'scanline_pulse', color: p1 ?? 'rgba(0,229,255,0.38)', stepCount: 24 },
          { kind: 'chromatic_band', seed: seed + 11 },
        ],
      });

    case 'origami_fold_flip':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeInOutCubic',
        mask: { kind: 'diagonal_blade', slantRatio: 0.36, direction: 'left-to-right' },
        transform: { skewXDeg: -10, scaleFrom: 0.92, scaleTo: 1.0 },
        overlays: [
          { kind: 'curl_underside', color: p1 ?? '#D9E2EC', angleDeg: 132 },
          { kind: 'rim_glow', color: '#FFFFFF', center: c, widthPct: 2.5, peakOpacity: 0.4 },
        ],
      });

    case 'cyber_grid_disintegrate':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeOutCubic',
        mask: { kind: 'radial_gradient', center: c, softness: 0.28 },
        transform: { scaleFrom: 1.08, scaleTo: 1.0, origin: c },
        filter: { displacementMaxPx: 32, displacementFreq: 0.045, displacementSeed: seed },
        overlays: [
          { kind: 'grid_wireframe', cols: 16, rows: 9, color: p1 ?? 'rgba(255,216,53,0.42)', peakOpacity: 0.95 },
          { kind: 'scanline_pulse', color: p2 ?? 'rgba(0,229,255,0.2)', stepCount: 20 },
        ],
      });

    case 'mirror_axis_fracture':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeInOutCubic',
        mask: { kind: 'diagonal_blade', slantRatio: 0.42, direction: 'right-to-left' },
        transform: { translateXRatio: 0.14, rotateDeg: -4, scaleFrom: 1.18, scaleTo: 1.0 },
        filter: { blurMaxPx: 18, blurAxis: 'x' },
        overlays: [
          { kind: 'chromatic_band', seed: seed + 23, primaryColor: p1 ?? 'rgba(0,229,255,0.4)', secondaryColor: p2 ?? 'rgba(255,216,53,0.28)' },
          { kind: 'solid_flash', color: '#FFFFFF', peakOpacity: 0.35 },
        ],
        velocityCarry: spec.velocityCarry ?? { vx: -0.22, vy: 0.1, scaleVel: 0.18 },
      });

    case 'smoke_vortex_dissolve':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeInOutCubic',
        mask: { kind: 'radial_gradient', center: c, softness: 0.42 },
        transform: { rotateDeg: 18, scaleFrom: 1.22, scaleTo: 1.0, origin: c },
        filter: { displacementMaxPx: 42, displacementFreq: 0.022, displacementSeed: seed, desaturate: 0.72, opacityFrom: 0, opacityTo: 1 },
        overlays: [{ kind: 'rim_glow', color: p1 ?? '#CBD5E1', center: c, widthPct: 12, peakOpacity: 0.48 }],
      });

    case 'strobe_iris_slam':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeOutExpo',
        mask: { kind: 'polygon', sides: 8, center: c, twistDeg: 65 },
        transform: { scaleFrom: 1.4, scaleTo: 1.0, origin: c },
        overlays: [
          { kind: 'solid_flash', color: p1 ?? '#FFFFFF', peakOpacity: 0.88 },
          { kind: 'rim_glow', color: p2 ?? '#FFD835', center: c, widthPct: 3.5, peakOpacity: 0.8 },
        ],
        velocityCarry: spec.velocityCarry ?? { vx: 0, vy: 0, scaleVel: 0.36 },
      });

    case 'gravity_lens_collapse':
      return createPermutationSpec({
        label: spec.type,
        durationInFrames: spec.durationInFrames,
        curve: 'easeInOutCubic',
        mask: { kind: 'circle', center: c, maxRadiusPct: 145 },
        transform: { scaleFrom: 0.42, scaleTo: 1.0, origin: c },
        filter: { displacementMaxPx: 54, displacementFreq: 0.028, displacementSeed: seed + 5, desaturate: 0.5 },
        overlays: [
          { kind: 'rim_glow', color: p1 ?? '#7DD3FC', center: c, widthPct: 6, peakOpacity: 0.92 },
          { kind: 'solid_flash', color: '#05070A', peakOpacity: 0.45, blendMode: 'normal' },
        ],
        velocityCarry: spec.velocityCarry ?? { vx: 0, vy: 0, scaleVel: -0.38 },
      });
  }
}

const TIER5_IDS: Tier5NamedTransition['type'][] = [
  'hyperspace_tunnel_warp',
  'quantum_shard_vortex',
  'anamorphic_flare_burn',
  'chrono_scan_tear',
  'origami_fold_flip',
  'cyber_grid_disintegrate',
  'mirror_axis_fracture',
  'smoke_vortex_dissolve',
  'strobe_iris_slam',
  'gravity_lens_collapse',
];

for (const id of TIER5_IDS) {
  registerTransition(id, (spec, progress, role) =>
    composeTransition(buildTier5Spec(spec as Tier5NamedTransition), progress, role),
  );
}

registerTransition('custom_pipeline', (spec, progress, role) =>
  composeTransition(spec as Extract<TransitionSpec, { type: 'custom_pipeline' }>, progress, role),
);
