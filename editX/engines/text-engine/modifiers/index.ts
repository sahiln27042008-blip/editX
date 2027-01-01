/**
 * Core Text Engine — Layer 2 Modifiers Barrel & Stack Composer
 */

import type { ModifierContext, TextModifier, UnitRenderState } from '../types';

export * from './types';
export * from './motionBlur';
export * from './highlighterWipe';
export * from './metallicSheen';
export * from './chromaticSplit';
export * from './glitch';
export * from './variableWeight';

/** Composes multiple modifiers into one deterministic pipeline function */
export function composeModifiers(...mods: TextModifier[]): TextModifier {
  return (state: UnitRenderState, ctx: ModifierContext): UnitRenderState => {
    let cur = state;
    for (const mod of mods) {
      cur = mod(cur, ctx);
    }
    return cur;
  };
}
