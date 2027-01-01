/**
 * Core Text Engine — Stagger Ordering & Optical Auto-Tuning Layout Solvers
 */

import { createSeededRandom, clamp } from './math';
import { getDefaultMeasurer, wrapLinesByStrategy } from './measurement';
import type {
  BoxLayoutProps,
  StaggerOrder,
  TextMeasurer,
  TimingProps,
  TypographyProps,
} from './types';

export function buildStaggerOrder(count: number, order: StaggerOrder, seed = 42): number[] {
  const indices = Array.from({ length: count }, (_, i) => i);
  if (count <= 1) return indices;

  switch (order) {
    case 'forward':
      return indices;
    case 'reverse':
      return indices.reverse();
    case 'center-out': {
      const mid = (count - 1) / 2;
      return indices.sort((a, b) => Math.abs(a - mid) - Math.abs(b - mid));
    }
    case 'random-seeded': {
      const rand = createSeededRandom(seed);
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(rand() * (i + 1));
        [indices[i], indices[j]] = [indices[j], indices[i]];
      }
      return indices;
    }
  }
}

/**
 * Optical binary-search font-size fitter backed by real TextMeasurer +
 * balanced DP line breaking (replaces the old 0.62 * fontSize heuristic).
 */
export function autoFitFontSize(
  text: string,
  typography: TypographyProps,
  layout: BoxLayoutProps,
  measurer: TextMeasurer = getDefaultMeasurer()
): number {
  if (layout.overflowPolicy !== 'shrink-to-fit') return typography.fontSize;

  const minSize = layout.minFontSize ?? Math.max(12, Math.floor(typography.fontSize * 0.4));
  const maxSize = layout.maxFontSize ?? typography.fontSize;
  const maxLines = layout.maxLines ?? 3;
  const innerWidth = Math.max(40, layout.maxWidth - layout.padding.left - layout.padding.right);

  let lo = minSize;
  let hi = maxSize;
  let best = minSize;

  for (let iter = 0; iter < 12; iter++) {
    const mid = Math.round((lo + hi) * 0.5);
    const probeType: TypographyProps = { ...typography, fontSize: mid };
    const lines = wrapLinesByStrategy(text, innerWidth, probeType, layout.wrapStrategy, measurer);
    const widestLine = lines.reduce(
      (maxW, words) => Math.max(maxW, measurer.measure(words.join(' '), probeType).width),
      0
    );
    const estHeight = lines.length * mid * typography.lineHeight;
    const fitsWidth = widestLine <= innerWidth + 0.5;
    const fitsHeight = layout.maxHeight ? estHeight <= layout.maxHeight : true;

    if (lines.length <= maxLines && fitsWidth && fitsHeight) {
      best = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }

  return best;
}

/**
 * Caps staggerMs so the entire entrance wave finishes within `maxEntranceShare`
 * of the node's total visible duration.
 */
export function computeEffectiveStaggerMs(unitCount: number, timing: TimingProps): number {
  if (unitCount <= 1 || timing.staggerMs <= 0) return 0;
  const totalDuration = Math.max(1, timing.endMs - timing.startMs);
  const share = clamp(timing.maxEntranceShare ?? 0.35, 0.05, 0.85);
  const maxStaggerSpan = Math.max(0, totalDuration * share - timing.entrance.durationMs * 0.5);
  return Math.min(timing.staggerMs, maxStaggerSpan / (unitCount - 1));
}
