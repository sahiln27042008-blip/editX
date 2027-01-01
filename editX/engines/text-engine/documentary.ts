/**
 * Layer 4 Documentary Component Primitives
 *
 * Netflix / Vox-style reusable factories built purely on the core TextEngineNode contract:
 *  - Lower Third (name + role + staggered accent rule)
 *  - Archival Date / Location Stamp (monospace typewriter)
 *  - Dossier Quote Highlight (editorial serif + inline {accent} spans)
 *  - Rolling Numeric Counter (tabular-nums value evaluator)
 */

import { DEFAULT_LAYOUT, DEFAULT_SURFACE, DEFAULT_TIMING, DEFAULT_TYPOGRAPHY } from './defaults';
import { clamp, evaluateEasing, lerp } from './math';
import type { TextEngineNode } from './types';

export interface LowerThirdSpec {
  id: string;
  name: string;
  role: string;
  startMs: number;
  endMs: number;
  accentColor?: string;
}

export function createLowerThirdNodes(spec: LowerThirdSpec): {
  nameNode: TextEngineNode;
  roleNode: TextEngineNode;
  dividerTiming: { startMs: number; durationMs: number; color: string };
} {
  const accent = spec.accentColor ?? '#F5C518';
  return {
    nameNode: {
      id: `${spec.id}_name`,
      text: spec.name,
      granularity: 'word',
      zIndex: 30,
      blendMode: 'normal',
      typography: {
        ...DEFAULT_TYPOGRAPHY,
        fontFamily: "'Cinzel', 'Cormorant Garamond', Georgia, serif",
        fontWeight: 700,
        fontSize: 46,
        letterSpacing: 3,
      },
      layout: { ...DEFAULT_LAYOUT, align: 'left', anchor: { x: 0, y: 0.5 }, maxWidth: 820 },
      surface: { ...DEFAULT_SURFACE, fill: '#FAF6EE', stroke: undefined },
      baseTransform: {},
      timing: {
        ...DEFAULT_TIMING,
        startMs: spec.startMs + 80,
        endMs: spec.endMs,
        staggerMs: 65,
        entrance: {
          kind: 'mask-reveal',
          durationMs: 360,
          easing: { type: 'bezier', p1x: 0.16, p1y: 1, p2x: 0.3, p2y: 1 },
          clipDirection: 'up',
        },
        exit: { kind: 'fade', durationMs: 260, easing: { type: 'bezier', p1x: 0.4, p1y: 0, p2x: 1, p2y: 1 } },
      },
    },
    roleNode: {
      id: `${spec.id}_role`,
      text: spec.role,
      granularity: 'block',
      zIndex: 30,
      blendMode: 'normal',
      typography: {
        ...DEFAULT_TYPOGRAPHY,
        fontFamily: "'Inter Display', 'Inter', sans-serif",
        fontWeight: 500,
        fontSize: 22,
        letterSpacing: 4,
        textTransform: 'uppercase',
      },
      layout: { ...DEFAULT_LAYOUT, align: 'left', anchor: { x: 0, y: 0.5 }, maxWidth: 820 },
      surface: { ...DEFAULT_SURFACE, fill: accent, stroke: undefined },
      baseTransform: {},
      timing: {
        ...DEFAULT_TIMING,
        startMs: spec.startMs + 220,
        endMs: spec.endMs,
        entrance: { kind: 'fade', durationMs: 320, easing: { type: 'bezier', p1x: 0.22, p1y: 1, p2x: 0.36, p2y: 1 } },
        exit: { kind: 'fade', durationMs: 240, easing: { type: 'bezier', p1x: 0.4, p1y: 0, p2x: 1, p2y: 1 } },
      },
    },
    dividerTiming: { startMs: spec.startMs, durationMs: 380, color: accent },
  };
}

export function createArchivalStampNode(
  id: string,
  label: string,
  startMs: number,
  endMs: number
): TextEngineNode {
  return {
    id,
    text: label,
    granularity: 'grapheme',
    zIndex: 25,
    blendMode: 'normal',
    typography: {
      ...DEFAULT_TYPOGRAPHY,
      fontFamily: "'Liberation Mono', 'DejaVu Sans Mono', monospace",
      fontWeight: 700,
      fontSize: 24,
      letterSpacing: 3,
      textTransform: 'uppercase',
      tabularNums: true,
    },
    layout: { ...DEFAULT_LAYOUT, align: 'left', anchor: { x: 0, y: 0 }, maxWidth: 640 },
    surface: {
      ...DEFAULT_SURFACE,
      fill: '#F5C518',
      stroke: undefined,
      background: { scope: 'block', color: 'rgba(10,12,16,0.78)', borderRadius: 6, paddingX: 16, paddingY: 8 },
    },
    baseTransform: {},
    timing: {
      ...DEFAULT_TIMING,
      startMs,
      endMs,
      staggerMs: 28,
      entrance: { kind: 'hard-cut', durationMs: 0, easing: { type: 'steps', count: 1 } },
      exit: { kind: 'fade', durationMs: 220, easing: { type: 'linear' } },
    },
  };
}

export function createDossierQuoteNode(
  id: string,
  quoteText: string,
  startMs: number,
  endMs: number
): TextEngineNode {
  return {
    id,
    text: quoteText,
    granularity: 'word',
    zIndex: 25,
    blendMode: 'normal',
    typography: {
      ...DEFAULT_TYPOGRAPHY,
      fontFamily: "'Cormorant Garamond', 'EB Garamond', Georgia, serif",
      fontWeight: 600,
      fontStyle: 'italic',
      fontSize: 52,
      lineHeight: 1.28,
      letterSpacing: 0.2,
    },
    layout: { ...DEFAULT_LAYOUT, align: 'center', wrapStrategy: 'balance', maxWidth: 1120, maxLines: 3 },
    surface: { ...DEFAULT_SURFACE, fill: '#F7F3EA', stroke: undefined },
    spanStyles: {
      accent: { fill: '#F5C518', fontWeight: 700 },
      highlight: { fill: '#F5C518', fontWeight: 700 },
    },
    baseTransform: {},
    timing: {
      ...DEFAULT_TIMING,
      startMs,
      endMs,
      staggerMs: 38,
      entrance: { kind: 'blur-focus', durationMs: 340, easing: { type: 'bezier', p1x: 0.22, p1y: 1, p2x: 0.36, p2y: 1 }, blurPx: 8 },
      exit: { kind: 'fade', durationMs: 260, easing: { type: 'bezier', p1x: 0.4, p1y: 0, p2x: 1, p2y: 1 } },
    },
  };
}

/** Deterministic tabular-nums rolling counter evaluator */
export function evaluateRollingCounter(
  timeMs: number,
  startMs: number,
  durationMs: number,
  fromValue: number,
  toValue: number,
  suffix = '',
  decimals = 0
): string {
  const rawP = clamp((timeMs - startMs) / Math.max(1, durationMs), 0, 1);
  const eased = evaluateEasing(rawP, { type: 'bezier', p1x: 0.16, p1y: 1, p2x: 0.3, p2y: 1 });
  const val = lerp(fromValue, toValue, eased);
  const formatted = val.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return `${formatted}${suffix}`;
}
