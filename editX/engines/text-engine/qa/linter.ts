/**
 * Layer 6b QA — Automated Visual QA Linter
 *
 * Pre-render checks catching:
 *  1. Text-to-text bounding-box collisions
 *  2. Broadcast Title-Safe zone clipping (16:9 cinema & 9:16 social)
 *  3. Netflix Timed Text reading-speed (CPS) violations
 *  4. WCAG luminance contrast failures + auto-scrim suggestions
 */

import { checkReadingSpeed } from '../rules/readingSpeed';
import { getSafeAreaBounds, type SafeAreaProfile } from '../rules/safeAreas';
import type { CompiledTextNode, TextEngineNode, WorldRect } from '../types';

export type QaSeverity = 'error' | 'warning';

export interface QaIssue {
  code: 'COLLISION' | 'SAFE_ZONE_CLIP' | 'CPS_VIOLATION' | 'LOW_CONTRAST';
  severity: QaSeverity;
  nodeId: string;
  message: string;
  meta?: Record<string, unknown>;
}

export interface AutoScrimSuggestion {
  nodeId: string;
  rect: WorldRect;
  color: string; // e.g. 'rgba(0,0,0,0.58)'
  blurPx: number;
  contrastBefore: number;
}

export interface QaLintReport {
  passed: boolean;
  errors: QaIssue[];
  warnings: QaIssue[];
  autoScrims: AutoScrimSuggestion[];
}

export interface QaLintOptions {
  viewportWidth?: number;
  viewportHeight?: number;
  safeAreaProfile?: SafeAreaProfile;
  maxCps?: number;
  /** Minimum acceptable WCAG contrast ratio (default 4.5 for body, 3.0 for large display) */
  minContrastRatio?: number;
  /** Optional sampled average background hex color per nodeId (e.g. '#EDEDEA' over light-box) */
  backgroundHexByNode?: Record<string, string>;
}

// ---------------------------------------------------------------------------
// 1. WCAG RELATIVE LUMINANCE & CONTRAST
// ---------------------------------------------------------------------------

function parseHexRgb(hex: string): [number, number, number] | null {
  const clean = hex.trim().replace(/^#/, '');
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16),
      parseInt(clean[1] + clean[1], 16),
      parseInt(clean[2] + clean[2], 16),
    ];
  }
  if (clean.length >= 6) {
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16),
    ];
  }
  return null;
}

function channelLuminance(c: number): number {
  const s = c / 255;
  return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

export function getRelativeLuminance(hex: string): number {
  const rgb = parseHexRgb(hex);
  if (!rgb) return 0.5;
  return (
    0.2126 * channelLuminance(rgb[0]) +
    0.7152 * channelLuminance(rgb[1]) +
    0.0722 * channelLuminance(rgb[2])
  );
}

export function computeContrastRatio(fgHex: string, bgHex: string): number {
  const l1 = getRelativeLuminance(fgHex);
  const l2 = getRelativeLuminance(bgHex);
  const bright = Math.max(l1, l2);
  const dark = Math.min(l1, l2);
  return (bright + 0.05) / (dark + 0.05);
}

// ---------------------------------------------------------------------------
// 2. GEOMETRY CHECKS (Collisions & Safe-Zone Clipping)
// ---------------------------------------------------------------------------

export function rectsOverlap(a: WorldRect, b: WorldRect, marginPx = 0): boolean {
  return !(
    a.x + a.width + marginPx <= b.x ||
    b.x + b.width + marginPx <= a.x ||
    a.y + a.height + marginPx <= b.y ||
    b.y + b.height + marginPx <= a.y
  );
}

function isInsideRect(
  inner: WorldRect,
  outer: { x: number; y: number; width: number; height: number }
): boolean {
  return (
    inner.x >= outer.x - 1 &&
    inner.y >= outer.y - 1 &&
    inner.x + inner.width <= outer.x + outer.width + 1 &&
    inner.y + inner.height <= outer.y + outer.height + 1
  );
}

// ---------------------------------------------------------------------------
// 3. MAIN QA LINTER
// ---------------------------------------------------------------------------

export function lintCompiledNodes(
  sourceNodes: TextEngineNode[],
  compiledNodes: CompiledTextNode[],
  options: QaLintOptions = {}
): QaLintReport {
  const vw = options.viewportWidth ?? 1920;
  const vh = options.viewportHeight ?? 1080;
  const profile = options.safeAreaProfile ?? 'cinema-16x9';
  const maxCps = options.maxCps ?? 17;
  const minContrast = options.minContrastRatio ?? 3.5;

  const safeBounds = getSafeAreaBounds(vw, vh, profile);
  const sourceMap = new Map(sourceNodes.map((n) => [n.id, n]));

  const errors: QaIssue[] = [];
  const warnings: QaIssue[] = [];
  const autoScrims: AutoScrimSuggestion[] = [];

  for (const cn of compiledNodes) {
    const src = sourceMap.get(cn.nodeId);
    if (!src) continue;

    // 1. Safe-zone clipping check
    if (!isInsideRect(cn.blockBounds, safeBounds.titleSafe)) {
      warnings.push({
        code: 'SAFE_ZONE_CLIP',
        severity: 'warning',
        nodeId: cn.nodeId,
        message: `Node "${cn.nodeId}" extends outside ${profile} Title-Safe zone.`,
        meta: { blockBounds: cn.blockBounds, titleSafe: safeBounds.titleSafe },
      });
    }

    // 2. Netflix Timed Text reading-speed (CPS) check
    const cps = checkReadingSpeed(src.text, src.timing.startMs, src.timing.endMs, maxCps);
    if (!cps.compliant) {
      warnings.push({
        code: 'CPS_VIOLATION',
        severity: 'warning',
        nodeId: cn.nodeId,
        message: `Reading speed ${cps.cps.toFixed(1)} CPS exceeds ${maxCps} CPS limit (recommended endMs: ${cps.recommendedEndMs}).`,
        meta: { cps: cps.cps, recommendedEndMs: cps.recommendedEndMs },
      });
    }

    // 3. Luminance contrast check + auto-scrim suggestion
    const bgHex = options.backgroundHexByNode?.[cn.nodeId];
    if (bgHex && typeof src.surface.fill === 'string') {
      const ratio = computeContrastRatio(src.surface.fill, bgHex);
      if (ratio < minContrast) {
        const fgLum = getRelativeLuminance(src.surface.fill);
        const scrimColor = fgLum > 0.5 ? 'rgba(0, 0, 0, 0.58)' : 'rgba(255, 255, 255, 0.72)';
        errors.push({
          code: 'LOW_CONTRAST',
          severity: 'error',
          nodeId: cn.nodeId,
          message: `Contrast ratio ${ratio.toFixed(2)}:1 is below ${minContrast}:1 (${src.surface.fill} on ${bgHex}).`,
          meta: { ratio, fg: src.surface.fill, bg: bgHex },
        });
        autoScrims.push({
          nodeId: cn.nodeId,
          rect: cn.blockBounds,
          color: scrimColor,
          blurPx: 20,
          contrastBefore: ratio,
        });
      }
    }
  }

  // 4. Pairwise collision check for simultaneously active nodes
  for (let i = 0; i < compiledNodes.length; i++) {
    for (let j = i + 1; j < compiledNodes.length; j++) {
      const a = compiledNodes[i];
      const b = compiledNodes[j];
      const sa = sourceMap.get(a.nodeId);
      const sb = sourceMap.get(b.nodeId);
      if (!sa || !sb) continue;

      const timeOverlap =
        sa.timing.startMs < sb.timing.endMs && sb.timing.startMs < sa.timing.endMs;
      if (timeOverlap && rectsOverlap(a.blockBounds, b.blockBounds)) {
        errors.push({
          code: 'COLLISION',
          severity: 'error',
          nodeId: `${a.nodeId} ↔ ${b.nodeId}`,
          message: `Simultaneous bounding-box collision detected between "${a.nodeId}" and "${b.nodeId}".`,
          meta: { a: a.blockBounds, b: b.blockBounds },
        });
      }
    }
  }

  return {
    passed: errors.length === 0,
    errors,
    warnings,
    autoScrims,
  };
}
