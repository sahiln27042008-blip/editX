/**
 * Layer 2 Modifier — Deterministic Seeded VHS Slice Glitch
 *
 * Uses the frame-seeded Mulberry32 PRNG so glitch slices and micro-jitters
 * are 100% reproducible on every render pass.
 */

import { createSeededRandom } from '../math';
import type { ModifierContext, TextModifier, UnitRenderState } from '../types';
import type { GlitchSlice } from './types';

export interface GlitchOptions {
  /** Probability (0..1) that a given frame triggers a glitch burst */
  probability?: number;
  /** Number of horizontal slices displaced per glitch frame */
  sliceCount?: number;
  /** Max horizontal slice offset in px */
  maxShiftPx?: number;
  seed?: number;
  /** Only glitch during entrance/exit windows if true */
  edgesOnly?: boolean;
}

export function withGlitch(options: GlitchOptions = {}): TextModifier {
  const probability = options.probability ?? 0.28;
  const sliceCount = options.sliceCount ?? 4;
  const maxShiftPx = options.maxShiftPx ?? 24;
  const baseSeed = options.seed ?? 1337;
  const edgesOnly = options.edgesOnly ?? true;

  return (state: UnitRenderState, ctx: ModifierContext): UnitRenderState => {
    if (edgesOnly && state.progressIn >= 0.85 && state.progressOut <= 0.15) {
      return state;
    }

    const rand = createSeededRandom(baseSeed ^ (ctx.frame * 7919) ^ (state.index * 104729));
    if (rand() > probability) return state;

    const slices: GlitchSlice[] = [];
    for (let i = 0; i < sliceCount; i++) {
      const yStart = rand() * 0.85;
      const height = 0.04 + rand() * 0.16;
      const shiftX = (rand() * 2 - 1) * maxShiftPx;
      slices.push({ yStart, yEnd: Math.min(1, yStart + height), shiftX });
    }

    return {
      ...state,
      effects: {
        ...state.effects,
        glitch: {
          active: true,
          jitterX: (rand() * 2 - 1) * (maxShiftPx * 0.2),
          jitterY: (rand() * 2 - 1) * 3,
          slices,
        },
      },
    };
  };
}
