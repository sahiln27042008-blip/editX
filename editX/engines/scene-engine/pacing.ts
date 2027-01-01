import type { EnvelopeTiming, PacingPresetId, PrimitiveSpec, SceneSpec } from './types';

export interface PacingPresetSpec {
  id: PacingPresetId;
  /** Fraction of scene duration reserved before the first primitive starts */
  leadInRatio: number;
  /** Target fraction of remaining budget used for enter animation */
  inRatio: number;
  minInFrames: number;
  maxInFrames: number;
  /** Minimum readable hold at progress = 1 */
  minHoldFrames: number;
  /** Target fraction of scene duration used for exit animation */
  outRatio: number;
  minOutFrames: number;
  maxOutFrames: number;
  /** Default frame gap between staggered primitives */
  defaultStaggerFrames: number;
}

export const PACING_PRESETS: Readonly<Record<PacingPresetId, PacingPresetSpec>> = {
  rapid_cut: {
    id: 'rapid_cut',
    leadInRatio: 0.04,
    inRatio: 0.22,
    minInFrames: 6,
    maxInFrames: 16,
    minHoldFrames: 12,
    outRatio: 0.10,
    minOutFrames: 0,
    maxOutFrames: 8,
    defaultStaggerFrames: 5,
  },
  evidence_hold: {
    id: 'evidence_hold',
    leadInRatio: 0.06,
    inRatio: 0.18,
    minInFrames: 10,
    maxInFrames: 24,
    minHoldFrames: 28,
    outRatio: 0.10,
    minOutFrames: 6,
    maxOutFrames: 14,
    defaultStaggerFrames: 9,
  },
  slow_reveal: {
    id: 'slow_reveal',
    leadInRatio: 0.08,
    inRatio: 0.34,
    minInFrames: 16,
    maxInFrames: 42,
    minHoldFrames: 20,
    outRatio: 0.14,
    minOutFrames: 8,
    maxOutFrames: 18,
    defaultStaggerFrames: 14,
  },
  trailer_drop: {
    id: 'trailer_drop',
    leadInRatio: 0.02,
    inRatio: 0.14,
    minInFrames: 5,
    maxInFrames: 14,
    minHoldFrames: 16,
    outRatio: 0.08,
    minOutFrames: 0,
    maxOutFrames: 6,
    defaultStaggerFrames: 4,
  },
};

export interface NormalizedTimingResult {
  timing: EnvelopeTiming;
  clamped: boolean;
  warnings: string[];
}

export interface PacingReport {
  sceneId: string;
  preset: PacingPresetId;
  durationInFrames: number;
  primitiveCount: number;
  clampedCount: number;
  warnings: string[];
}

export interface ApplyPacingResult {
  scene: SceneSpec;
  report: PacingReport;
}

function clampInt(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, Math.round(val)));
}

/**
 * Normalizes a single EnvelopeTiming against a scene duration and pacing preset.
 * Guarantees:
 *   1. startFrame >= 0
 *   2. inFrames >= 1
 *   3. startFrame + inFrames + holdFrames + outFrames <= sceneDurationInFrames
 *   4. On short cuts (e.g. 54f / 1.8s @ 30fps), compresses enter/out/hold proportionally
 *      so every primitive still completes its enter and lands in a readable hold.
 */
export function normalizeEnvelopeTiming(
  timing: EnvelopeTiming | undefined,
  sceneDurationInFrames: number,
  presetId: PacingPresetId = 'evidence_hold',
): NormalizedTimingResult {
  const dur = Math.max(1, Math.round(sceneDurationInFrames));
  const preset = PACING_PRESETS[presetId];
  const warnings: string[] = [];
  let clamped = false;

  const defaultIn = clampInt(dur * preset.inRatio, preset.minInFrames, preset.maxInFrames);
  const defaultOut = timing?.outFrames === 0
    ? 0
    : clampInt(dur * preset.outRatio, preset.minOutFrames, preset.maxOutFrames);

  let startFrame = Math.max(0, Math.round(timing?.startFrame ?? Math.round(dur * preset.leadInRatio)));
  let inFrames = Math.max(1, Math.round(timing?.inFrames ?? defaultIn));
  let outFrames = Math.max(0, Math.round(timing?.outFrames ?? defaultOut));

  if (timing?.startFrame !== undefined && timing.startFrame < 0) {
    warnings.push(`startFrame (${timing.startFrame}) < 0 clamped to 0`);
    clamped = true;
  }

  // Reserve minimum readable hold based on scene length
  const targetMinHold = Math.min(preset.minHoldFrames, Math.max(1, Math.floor(dur * 0.25)));

  // Step 1: If startFrame leaves no room for enter + min hold, pull startFrame earlier
  if (startFrame + inFrames + targetMinHold > dur) {
    const maxStart = Math.max(0, dur - targetMinHold - Math.min(inFrames, Math.max(1, Math.floor(dur * 0.35))));
    if (startFrame > maxStart) {
      warnings.push(`startFrame (${startFrame}) pulled back to ${maxStart} for ${dur}f cut`);
      startFrame = maxStart;
      clamped = true;
    }
  }

  const remaining = Math.max(1, dur - startFrame);

  // Step 2: Compress inFrames and outFrames proportionally if total exceeds remaining budget
  const desiredHold =
    timing?.holdFrames !== undefined
      ? Math.max(0, Math.round(timing.holdFrames))
      : Math.max(targetMinHold, remaining - inFrames - outFrames);

  let holdFrames = desiredHold;

  if (inFrames + holdFrames + outFrames > remaining) {
    clamped = true;
    // First sacrifice excess hold down to targetMinHold
    if (holdFrames > targetMinHold) {
      const trimHold = Math.min(holdFrames - targetMinHold, inFrames + holdFrames + outFrames - remaining);
      holdFrames -= trimHold;
    }
    // Next compress outFrames down to 0 if needed
    if (inFrames + holdFrames + outFrames > remaining && outFrames > 0) {
      const trimOut = Math.min(outFrames, inFrames + holdFrames + outFrames - remaining);
      outFrames -= trimOut;
      warnings.push(`outFrames trimmed to ${outFrames} to protect hold`);
    }
    // Finally compress inFrames proportionally while keeping >= 1
    if (inFrames + holdFrames + outFrames > remaining) {
      const budgetForInAndHold = Math.max(1, remaining - outFrames);
      if (budgetForInAndHold <= 2) {
        inFrames = 1;
        holdFrames = Math.max(0, budgetForInAndHold - 1);
      } else {
        const minHold = Math.min(targetMinHold, Math.max(1, Math.floor(budgetForInAndHold * 0.4)));
        inFrames = Math.max(1, budgetForInAndHold - minHold);
        holdFrames = budgetForInAndHold - inFrames;
      }
      warnings.push(`inFrames/holdFrames compressed to (${inFrames}f / ${holdFrames}f) for ${dur}f cut`);
    }
  }

  // Final hard invariant guard
  const total = startFrame + inFrames + holdFrames + outFrames;
  if (total > dur) {
    holdFrames = Math.max(0, holdFrames - (total - dur));
    clamped = true;
  }

  return {
    timing: {
      startFrame,
      inFrames,
      holdFrames,
      outFrames,
    },
    clamped,
    warnings,
  };
}

/**
 * Staggers a list of primitives cleanly across a scene duration so that
 * even the final primitive finishes entering with a readable hold.
 */
export function staggerPrimitives(
  primitives: PrimitiveSpec[],
  sceneDurationInFrames: number,
  presetId: PacingPresetId = 'evidence_hold',
  options?: { staggerFrames?: number; leadInFrames?: number },
): { primitives: PrimitiveSpec[]; clampedCount: number; warnings: string[] } {
  const dur = Math.max(1, Math.round(sceneDurationInFrames));
  const preset = PACING_PRESETS[presetId];
  const leadIn = Math.max(0, Math.round(options?.leadInFrames ?? Math.round(dur * preset.leadInRatio)));
  const count = primitives.length;

  if (count === 0) {
    return { primitives: [], clampedCount: 0, warnings: [] };
  }

  // Compute safe stagger so the last primitive still has enter + hold room
  const minLastBudget = Math.min(
    dur,
    Math.max(12, Math.round(preset.minInFrames + Math.min(preset.minHoldFrames, dur * 0.25))),
  );
  const maxTotalStagger = Math.max(0, dur - leadIn - minLastBudget);
  const requestedStagger = options?.staggerFrames ?? preset.defaultStaggerFrames;
  const effectiveStagger =
    count > 1 ? Math.min(requestedStagger, Math.floor(maxTotalStagger / (count - 1))) : 0;

  let clampedCount = 0;
  const warnings: string[] = [];

  const result = primitives.map((prim, idx) => {
    const baseTiming: EnvelopeTiming = prim.timing
      ? { ...prim.timing }
      : {
          startFrame: leadIn + idx * effectiveStagger,
          inFrames: clampInt(dur * preset.inRatio, preset.minInFrames, preset.maxInFrames),
          outFrames: clampInt(dur * preset.outRatio, preset.minOutFrames, preset.maxOutFrames),
        };

    // Only apply automatic stagger when caller did not explicitly set startFrame
    if (prim.timing?.startFrame === undefined) {
      baseTiming.startFrame = leadIn + idx * effectiveStagger;
    }

    const norm = normalizeEnvelopeTiming(baseTiming, dur, presetId);
    if (norm.clamped) {
      clampedCount += 1;
      for (const w of norm.warnings) {
        warnings.push(`[${prim.id}] ${w}`);
      }
    }

    return {
      ...prim,
      timing: norm.timing,
    };
  });

  return { primitives: result, clampedCount, warnings };
}

/**
 * Picks a sensible default pacing preset from scene duration when omitted.
 */
export function inferPacingPreset(durationInFrames: number, fps = 30): PacingPresetId {
  const seconds = durationInFrames / Math.max(1, fps);
  if (seconds <= 2.2) return 'rapid_cut';
  if (seconds <= 4.0) return 'trailer_drop';
  if (seconds <= 6.5) return 'evidence_hold';
  return 'slow_reveal';
}

/**
 * Applies the Tier 2 Milestone 1 Pacing Guard to an entire SceneSpec.
 * Pure & idempotent: calling it twice produces the exact same timings.
 */
export function applyPacingToScene(scene: SceneSpec, fps = 30): ApplyPacingResult {
  const preset = scene.pacingPreset ?? inferPacingPreset(scene.durationInFrames, fps);
  const primitives = scene.primitives ?? [];

  const staggered = staggerPrimitives(primitives, scene.durationInFrames, preset);

  return {
    scene: {
      ...scene,
      pacingPreset: preset,
      primitives: staggered.primitives,
    },
    report: {
      sceneId: scene.id,
      preset,
      durationInFrames: scene.durationInFrames,
      primitiveCount: primitives.length,
      clampedCount: staggered.clampedCount,
      warnings: staggered.warnings,
    },
  };
}
