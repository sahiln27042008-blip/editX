/**
 * Layer 2 Modifier — Brushed Metallic Specular Sheen Sweep
 *
 * Sweeps a soft diagonal specular highlight band across chrome, gold, or ivory titles.
 */

import { clamp, evaluateEasing } from '../math';
import type { ModifierContext, TextModifier, UnitRenderState } from '../types';

export interface MetallicSheenOptions {
  /** Period in ms before sheen sweeps again (0 = single sweep) */
  periodMs?: number;
  sweepDurationMs?: number;
  delayMs?: number;
  angleDeg?: number;
  bandWidth?: number; // 0..1 fraction of text width
  highlightColor?: string;
  intensity?: number; // 0..1
}

export function withMetallicSheen(options: MetallicSheenOptions = {}): TextModifier {
  const periodMs = options.periodMs ?? 2400;
  const sweepDurationMs = options.sweepDurationMs ?? 850;
  const delayMs = options.delayMs ?? 250;
  const angleDeg = options.angleDeg ?? 28;
  const bandWidth = clamp(options.bandWidth ?? 0.24, 0.05, 0.6);
  const highlightColor = options.highlightColor ?? '#FFFFFF';
  const intensity = clamp(options.intensity ?? 0.85, 0, 1);

  return (state: UnitRenderState, ctx: ModifierContext): UnitRenderState => {
    const elapsed = ctx.timeMs - (state.startMs + delayMs);
    if (elapsed < 0) return state;

    const cycleMs = periodMs > 0 ? elapsed % periodMs : elapsed;
    const rawP = clamp(cycleMs / sweepDurationMs, 0, 1);
    const eased = evaluateEasing(rawP, { type: 'bezier', p1x: 0.4, p1y: 0, p2x: 0.2, p2y: 1 });
    const position = -0.35 + eased * 1.7;

    return {
      ...state,
      effects: {
        ...state.effects,
        sheen: {
          position,
          angleDeg,
          bandWidth,
          highlightColor,
          intensity: rawP > 0 && rawP < 1 ? intensity : 0,
        },
      },
    };
  };
}
