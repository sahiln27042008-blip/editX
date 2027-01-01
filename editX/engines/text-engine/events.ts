/**
 * Core Text Engine — Cross-Engine Event Compiler (Camera & SFX Hooks)
 */

import { computeEffectiveStaggerMs } from './layout';
import { splitTextToUnits } from './splitter';
import type { EngineEvent, TextEngineNode } from './types';

/**
 * Generates deterministic Camera and SFX cue events for the node's lifetime.
 * Plug this array directly into your SFX mixer or Camera shake/zoom controller.
 */
export function compileTimelineEvents(
  node: TextEngineNode,
  fps: number,
  unitCount?: number,
  effectiveStaggerMs?: number
): EngineEvent[] {
  const count = unitCount ?? splitTextToUnits(node.text, node.granularity).length;
  const stagger = effectiveStaggerMs ?? computeEffectiveStaggerMs(count, node.timing);
  const events: EngineEvent[] = [];

  const msToFrame = (ms: number) => Math.round((ms / 1000) * fps);

  if (node.timing.entrance.kind === 'scale-pop') {
    events.push({
      timeMs: node.timing.startMs,
      frame: msToFrame(node.timing.startMs),
      target: 'sfx',
      type: 'pop',
      intensity: 0.75,
      nodeId: node.id,
    });
    events.push({
      timeMs: node.timing.startMs,
      frame: msToFrame(node.timing.startMs),
      target: 'camera',
      type: 'micro-shake',
      intensity: 0.35,
      nodeId: node.id,
    });
  } else if (node.timing.entrance.kind === 'slide') {
    events.push({
      timeMs: node.timing.startMs,
      frame: msToFrame(node.timing.startMs),
      target: 'sfx',
      type: 'whoosh',
      intensity: 0.6,
      nodeId: node.id,
    });
  }

  if (node.granularity === 'grapheme' && stagger >= 20) {
    for (let i = 0; i < count; i++) {
      const t = node.timing.startMs + i * stagger;
      events.push({
        timeMs: t,
        frame: msToFrame(t),
        target: 'sfx',
        type: 'tick',
        intensity: 0.3,
        nodeId: node.id,
        unitIndex: i,
      });
    }
  }

  return events.sort((a, b) => a.timeMs - b.timeMs);
}
