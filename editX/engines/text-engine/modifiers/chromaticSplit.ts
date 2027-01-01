/**
 * Layer 2 Modifier — RGB Chromatic Aberration Split
 *
 * Splits red/cyan optical fringes on entrance impacts, exits, or constant subtle lens dispersion.
 */

import { clamp } from '../math';
import type { ModifierContext, TextModifier, UnitRenderState } from '../types';

export interface ChromaticSplitOptions {
  /** Max pixel separation between R and B/C channels */
  maxOffsetPx?: number;
  /** 'impact' flares during entrance/exit; 'constant' keeps subtle lens fringe */
  mode?: 'impact' | 'constant';
  redColor?: string;
  cyanColor?: string;
}

export function withChromaticSplit(options: ChromaticSplitOptions = {}): TextModifier {
  const maxOffset = options.maxOffsetPx ?? 8;
  const mode = options.mode ?? 'impact';
  const redColor = options.redColor ?? '#FF1E42';
  const cyanColor = options.cyanColor ?? '#00E5FF';

  return (state: UnitRenderState, ctx: ModifierContext): UnitRenderState => {
    let intensity = 0;

    if (mode === 'constant') {
      intensity = 0.45;
    } else {
      // Decaying burst on entrance + subtle flare on exit
      const inBurst = state.progressIn > 0 && state.progressIn < 0.75 ? Math.pow(1 - state.progressIn / 0.75, 2) : 0;
      const outBurst = state.progressOut > 0.25 ? Math.pow((state.progressOut - 0.25) / 0.75, 2) : 0;
      intensity = clamp(Math.max(inBurst, outBurst), 0, 1);
    }

    if (intensity <= 0.02) return state;

    const jitterSign = (Math.floor(ctx.frame) % 2 === 0) ? 1 : -1;
    const offsetX = maxOffset * intensity * (mode === 'impact' ? jitterSign : 1);

    return {
      ...state,
      effects: {
        ...state.effects,
        chromaticSplit: {
          offsetX,
          offsetY: maxOffset * 0.12 * intensity,
          redColor,
          cyanColor,
          intensity,
        },
      },
    };
  };
}
