/**
 * Core Text Engine — Calligraphic & Editorial Presets
 *
 * Adds first-class calligraphic font pairing & luxury/documentary presets
 * built purely on top of the non-negotiable core properties and animations.
 */

import { DEFAULT_LAYOUT, DEFAULT_SURFACE, DEFAULT_TIMING, DEFAULT_TYPOGRAPHY } from './defaults';
import type { TextEngineNode, TypographyProps } from './types';

/** Recommended free OFL calligraphic font pairings (Google Fonts / local TTF) */
export const CALLIGRAPHIC_FONTS = {
  pinyonScript: "'Pinyon Script', 'Cormorant Garamond', Georgia, serif",
  italianno: "'Italianno', 'Cormorant Garamond', Georgia, serif",
  cormorantItalic: "'Cormorant Garamond', 'EB Garamond', Georgia, serif",
  cinzelDisplay: "'Cinzel', 'Cormorant Garamond', Georgia, serif",
} as const;

export interface CalligraphicOptions {
  fontKey?: keyof typeof CALLIGRAPHIC_FONTS;
  fontSize?: number;
  letterSpacing?: number;
  lineHeight?: number;
  fill?: string;
  glowColor?: string;
}

/**
 * Applies aristocratic calligraphic styling to any TypographyProps or TextEngineNode.
 * Keeps stroke contrast clean by disabling heavy block uppercase transforms.
 */
export function applyCalligraphicTypography(
  base: TypographyProps,
  options: CalligraphicOptions = {}
): TypographyProps {
  const fontKey = options.fontKey ?? 'pinyonScript';
  return {
    ...base,
    fontFamily: CALLIGRAPHIC_FONTS[fontKey],
    fontWeight: fontKey === 'cinzelDisplay' ? 700 : 400,
    fontStyle: fontKey === 'cormorantItalic' ? 'italic' : 'normal',
    fontSize: options.fontSize ?? Math.max(base.fontSize, 88),
    lineHeight: options.lineHeight ?? 1.05,
    letterSpacing: options.letterSpacing ?? (fontKey === 'cinzelDisplay' ? 6 : 0.5),
    textTransform: fontKey === 'cinzelDisplay' ? 'uppercase' : 'none',
    tabularNums: false,
  };
}

/**
 * Factory for a ready-to-render calligraphic title node (hero reveal, chapter card, signature).
 */
export function createCalligraphicTitleNode(
  id: string,
  text: string,
  startMs: number,
  endMs: number,
  options: CalligraphicOptions = {}
): TextEngineNode {
  return {
    id,
    text,
    granularity: 'block',
    zIndex: 20,
    blendMode: 'normal',
    typography: applyCalligraphicTypography(DEFAULT_TYPOGRAPHY, options),
    layout: {
      ...DEFAULT_LAYOUT,
      maxWidth: 1500,
      overflowPolicy: 'shrink-to-fit',
      minFontSize: 48,
      maxFontSize: options.fontSize ?? 132,
      maxLines: 2,
    },
    surface: {
      ...DEFAULT_SURFACE,
      fill: options.fill ?? '#F8F4EC',
      stroke: undefined,
      shadows: [
        { offsetX: 0, offsetY: 6, blur: 28, color: 'rgba(0,0,0,0.75)' },
        {
          offsetX: 0,
          offsetY: 0,
          blur: 24,
          color: options.glowColor ?? 'rgba(245,197,24,0.32)',
        },
      ],
      background: {
        scope: 'none',
        color: 'transparent',
        borderRadius: 0,
        paddingX: 0,
        paddingY: 0,
      },
    },
    baseTransform: {},
    timing: {
      ...DEFAULT_TIMING,
      startMs,
      endMs,
      staggerMs: 0,
      entrance: {
        kind: 'blur-focus',
        durationMs: 650,
        easing: { type: 'bezier', p1x: 0.22, p1y: 1, p2x: 0.36, p2y: 1 },
        blurPx: 14,
      },
      active: {
        kind: 'drift',
        amplitude: 0.7,
        frequencyHz: 0.45,
      },
      exit: {
        kind: 'fade',
        durationMs: 420,
        easing: { type: 'bezier', p1x: 0.4, p1y: 0, p2x: 1, p2y: 1 },
      },
    },
  };
}
