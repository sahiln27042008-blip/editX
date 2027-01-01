/**
 * Layer 2B Shaders — Full Cinema / Photoshop Blend Modes Engine
 *
 * Supports CSS mix-blend-mode, SVG <feBlend>, AND exact per-pixel RGB [0..1] math
 * including modes CSS lacks natively (like `subtract` and linear `add`).
 */

import { clamp } from '../math';

export type CinemaBlendMode =
  | 'normal'
  | 'multiply'
  | 'screen'
  | 'overlay'
  | 'darken'
  | 'lighten'
  | 'color-dodge'
  | 'color-burn'
  | 'hard-light'
  | 'soft-light'
  | 'difference'
  | 'exclusion'
  | 'subtract'
  | 'add'
  | 'plus-lighter';

/** Blend a single channel (base b, source/top s, both normalized 0..1) */
export function blendChannel(b: number, s: number, mode: CinemaBlendMode): number {
  const bc = clamp(b, 0, 1);
  const sc = clamp(s, 0, 1);

  switch (mode) {
    case 'normal':
      return sc;
    case 'multiply':
      return bc * sc;
    case 'screen':
      return 1 - (1 - bc) * (1 - sc);
    case 'overlay':
      return bc < 0.5 ? 2 * bc * sc : 1 - 2 * (1 - bc) * (1 - sc);
    case 'darken':
      return Math.min(bc, sc);
    case 'lighten':
      return Math.max(bc, sc);
    case 'color-dodge':
      if (sc >= 1) return 1;
      return Math.min(1, bc / (1 - sc));
    case 'color-burn':
      if (sc <= 0) return 0;
      return Math.max(0, 1 - (1 - bc) / sc);
    case 'hard-light':
      return sc < 0.5 ? 2 * bc * sc : 1 - 2 * (1 - bc) * (1 - sc);
    case 'soft-light':
      return sc < 0.5
        ? bc - (1 - 2 * sc) * bc * (1 - bc)
        : bc + (2 * sc - 1) * (Math.sqrt(bc) - bc);
    case 'difference':
      return Math.abs(bc - sc);
    case 'exclusion':
      return bc + sc - 2 * bc * sc;
    case 'subtract':
      return Math.max(0, bc - sc);
    case 'add':
    case 'plus-lighter':
      return Math.min(1, bc + sc);
  }
}

/** Blend an RGB triplet [0..1] with optional top layer opacity [0..1] */
export function blendRgb(
  base: [number, number, number],
  top: [number, number, number],
  mode: CinemaBlendMode,
  opacity = 1
): [number, number, number] {
  const a = clamp(opacity, 0, 1);
  const br = blendChannel(base[0], top[0], mode);
  const bg = blendChannel(base[1], top[1], mode);
  const bb = blendChannel(base[2], top[2], mode);
  return [
    base[0] * (1 - a) + br * a,
    base[1] * (1 - a) + bg * a,
    base[2] * (1 - a) + bb * a,
  ];
}

/**
 * Returns the closest CSS `mix-blend-mode` string.
 * Note: `subtract` has no native CSS keyword—use `difference` or pixel/SVG `feComposite`.
 */
export function toCssBlendMode(mode: CinemaBlendMode): string {
  switch (mode) {
    case 'add':
      return 'plus-lighter';
    case 'subtract':
      return 'difference'; // fallback hint; true subtract uses SVG/Canvas pixel kernel
    default:
      return mode;
  }
}
