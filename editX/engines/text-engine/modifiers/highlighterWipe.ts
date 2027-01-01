/**
 * Layer 2 Modifier — Hand-Drawn SVG Highlighter Wipe
 *
 * Emits a normalized rough marker SVG path and deterministic wipe progress [0..1]
 * locked to the word/unit's exact optical WorldRect.
 */

import { clamp, evaluateEasing } from '../math';
import type { EasingConfig, ModifierContext, TextModifier, UnitRenderState } from '../types';

export interface HighlighterWipeOptions {
  /** Only highlight units matching this tag (omit to highlight all visible units) */
  matchTag?: string;
  color?: string;
  opacity?: number;
  delayMs?: number;
  durationMs?: number;
  skewDeg?: number;
  paddingX?: number;
  paddingY?: number;
  easing?: EasingConfig;
}

/** Organic slightly-imperfect marker rectangle path (normalized 0..1 viewBox) */
const ROUGH_HIGHLIGHT_PATH =
  'M 0.01 0.14 Q 0.48 0.05 0.99 0.11 L 0.98 0.89 Q 0.52 0.96 0.02 0.91 Z';

export function withHighlighterWipe(options: HighlighterWipeOptions = {}): TextModifier {
  const color = options.color ?? '#F5C518';
  const opacity = options.opacity ?? 0.88;
  const delayMs = options.delayMs ?? 120;
  const durationMs = options.durationMs ?? 360;
  const easing: EasingConfig = options.easing ?? {
    type: 'bezier',
    p1x: 0.16,
    p1y: 1,
    p2x: 0.3,
    p2y: 1,
  };

  return (state: UnitRenderState, ctx: ModifierContext): UnitRenderState => {
    if (options.matchTag && state.tag !== options.matchTag) return state;

    const elapsed = ctx.timeMs - (state.startMs + delayMs);
    const rawP = durationMs <= 0 ? (elapsed >= 0 ? 1 : 0) : clamp(elapsed / durationMs, 0, 1);
    const progress = evaluateEasing(rawP, easing);

    return {
      ...state,
      effects: {
        ...state.effects,
        highlighter: {
          progress,
          color,
          opacity,
          skewDeg: options.skewDeg ?? -6,
          paddingX: options.paddingX ?? 12,
          paddingY: options.paddingY ?? 6,
          svgPathD: ROUGH_HIGHLIGHT_PATH,
        },
      },
    };
  };
}
