/**
 * Layer 2 Modifier — Variable-Font Axis Morph (wght / wdth / slnt / opsz)
 *
 * Smoothly interpolates font weight and optional width/slant axes on entrance,
 * active pulse, or audio-energy envelope input.
 */

import { clamp, lerp } from '../math';
import type { ModifierContext, TextModifier, UnitRenderState } from '../types';

export interface VariableWeightOptions {
  fromWeight?: number;
  toWeight?: number;
  fromWidth?: number;
  toWidth?: number;
  pulseDelta?: number; // subtle rhythmic breathing delta on wght
  frequencyHz?: number;
}

export function withVariableWeightMorph(options: VariableWeightOptions = {}): TextModifier {
  const fromW = options.fromWeight ?? 200;
  const toW = options.toWeight ?? 800;
  const pulseDelta = options.pulseDelta ?? 0;
  const freq = options.frequencyHz ?? 1.2;

  return (state: UnitRenderState, ctx: ModifierContext): UnitRenderState => {
    const p = clamp(state.progressIn, 0, 1);
    const breath = pulseDelta > 0 ? Math.sin((ctx.timeMs / 1000) * Math.PI * 2 * freq) * pulseDelta : 0;
    const wght = Math.round(clamp(lerp(fromW, toW, p) + breath, 100, 900));

    const wdth =
      options.fromWidth !== undefined && options.toWidth !== undefined
        ? Math.round(clamp(lerp(options.fromWidth, options.toWidth, p), 50, 200))
        : undefined;

    return {
      ...state,
      typography: {
        ...state.typography,
        fontWeight: wght,
      },
      effects: {
        ...state.effects,
        variableAxes: {
          ...state.effects?.variableAxes,
          wght,
          ...(wdth !== undefined ? { wdth } : {}),
        },
      },
    };
  };
}
