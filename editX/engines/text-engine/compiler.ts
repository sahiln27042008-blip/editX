/**
 * Core Text Engine — Pure Frame Compiler (with Real Optical World-Space Anchors)
 */

import { applyActive, applyEntrance, applyExit } from './animations';
import { createBaseTransform } from './defaults';
import { compileTimelineEvents } from './events';
import { autoFitFontSize, buildStaggerOrder, computeEffectiveStaggerMs } from './layout';
import { clamp } from './math';
import { getDefaultMeasurer, layoutBlockWithAnchors } from './measurement';
import { applyTextTransform, splitTextToUnits } from './splitter';
import type {
  CompiledTextNode,
  ModifierContext,
  SurfacePaintProps,
  TextEngineNode,
  TextMeasurer,
  TypographyProps,
  UnitRenderState,
} from './types';

export function evaluateTextNodeAtFrame(
  node: TextEngineNode,
  frame: number,
  fps: number,
  measurer: TextMeasurer = getDefaultMeasurer()
): CompiledTextNode {
  const timeMs = (frame / fps) * 1000;
  const rawUnits = splitTextToUnits(node.text, node.granularity);
  const resolvedFontSize = autoFitFontSize(node.text, node.typography, node.layout, measurer);
  const resolvedTypography: TypographyProps = {
    ...node.typography,
    fontSize: resolvedFontSize,
  };

  // Real optical layout & world-space bounding boxes (for Camera lock-on & highlighters)
  const blockLayout = layoutBlockWithAnchors(
    rawUnits,
    resolvedTypography,
    node.layout,
    node.text,
    measurer
  );

  const effectiveStaggerMs = computeEffectiveStaggerMs(rawUnits.length, node.timing);
  const staggerOrderMap = buildStaggerOrder(
    rawUnits.length,
    node.timing.staggerOrder,
    node.timing.staggerSeed
  );

  const unitRank = new Map<number, number>();
  staggerOrderMap.forEach((origIdx, rank) => unitRank.set(origIdx, rank));

  const units: UnitRenderState[] = rawUnits.map((raw, index) => {
    const rank = unitRank.get(index) ?? index;
    const unitStartMs = node.timing.startMs + rank * effectiveStaggerMs;
    const unitEndMs = node.timing.endMs;

    const inDur = Math.max(0, node.timing.entrance.durationMs);
    const outDur = Math.max(0, node.timing.exit.durationMs);

    const progressIn =
      inDur === 0 ? (timeMs >= unitStartMs ? 1 : 0) : clamp((timeMs - unitStartMs) / inDur, 0, 1);
    const outStartMs = unitEndMs - outDur;
    const progressOut =
      outDur === 0 ? (timeMs >= unitEndMs ? 1 : 0) : clamp((timeMs - outStartMs) / outDur, 0, 1);

    const visible = timeMs >= unitStartMs && timeMs <= unitEndMs;

    const typography: TypographyProps = { ...resolvedTypography };
    const surface: SurfacePaintProps = {
      ...node.surface,
      shadows: [...node.surface.shadows],
      background: { ...node.surface.background },
    };

    const spanOverride = raw.tag && node.spanStyles ? node.spanStyles[raw.tag] : undefined;
    if (spanOverride?.fill) surface.fill = spanOverride.fill;
    if (spanOverride?.fontWeight) typography.fontWeight = spanOverride.fontWeight;

    const transform = createBaseTransform(node.baseTransform);
    if (spanOverride?.scale) {
      transform.scaleX *= spanOverride.scale;
      transform.scaleY *= spanOverride.scale;
    }

    let isHighlighted = false;
    if (node.wordTimestamps && node.wordTimestamps[raw.wordIndex]) {
      const wt = node.wordTimestamps[raw.wordIndex];
      isHighlighted = timeMs >= wt.startMs && timeMs <= wt.endMs;
    }

    if (!visible) {
      transform.opacity = 0;
    } else {
      applyEntrance(transform, progressIn, node.timing.entrance);
      applyActive(transform, surface, timeMs, node.timing.active, isHighlighted);
      applyExit(transform, progressOut, node.timing.exit);
    }

    const worldBounds = blockLayout.unitBounds.get(index) ?? blockLayout.blockBounds;

    let state: UnitRenderState = {
      id: `${node.id}_u${index}`,
      text: applyTextTransform(raw.text, typography.textTransform),
      index,
      totalUnits: rawUnits.length,
      lineIndex: raw.lineIndex,
      wordIndex: raw.wordIndex,
      tag: raw.tag,
      isHighlighted,
      startMs: unitStartMs,
      endMs: unitEndMs,
      visible,
      progressIn,
      progressOut,
      transform,
      surface,
      typography,
      anchor: node.layout.anchor,
      worldBounds,
      zIndex: node.zIndex,
      blendMode: node.blendMode,
    };

    if (node.modifiers && node.modifiers.length > 0) {
      const ctx: ModifierContext = { timeMs, frame, fps, node };
      for (const mod of node.modifiers) {
        state = mod(state, ctx);
      }
    }

    return state;
  });

  const events = compileTimelineEvents(node, fps, rawUnits.length, effectiveStaggerMs);

  return {
    nodeId: node.id,
    granularity: node.granularity,
    resolvedFontSize,
    effectiveStaggerMs,
    blockBounds: blockLayout.blockBounds,
    lines: blockLayout.lines,
    units,
    events,
  };
}
