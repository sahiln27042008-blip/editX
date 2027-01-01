/**
 * Layer 4 Rules — Shot-Change Cut Snapping
 *
 * Prevents captions/titles from flashing awkwardly for 2–4 frames across hard video cuts
 * (Netflix Timed Text minimum gap / snap-to-cut rule).
 */

export interface SnapResult {
  startMs: number;
  endMs: number;
  snappedStart: boolean;
  snappedEnd: boolean;
  nearestCutMs?: number;
}

/**
 * Snaps a caption's startMs / endMs cleanly onto nearby hard video cuts (in ms)
 * whenever they fall within `snapWindowFrames` (default 5 frames @ fps).
 */
export function snapToShotCuts(
  startMs: number,
  endMs: number,
  shotCutTimestampsMs: number[],
  fps = 25,
  snapWindowFrames = 5,
  minGapFrames = 2
): SnapResult {
  const msPerFrame = 1000 / Math.max(1, fps);
  const windowMs = snapWindowFrames * msPerFrame;
  const gapMs = minGapFrames * msPerFrame;

  let outStart = startMs;
  let outEnd = endMs;
  let snappedStart = false;
  let snappedEnd = false;
  let nearestCutMs: number | undefined;

  for (const cut of shotCutTimestampsMs) {
    if (Math.abs(outStart - cut) <= windowMs) {
      outStart = cut + gapMs;
      snappedStart = true;
      nearestCutMs = cut;
    }
    if (Math.abs(outEnd - cut) <= windowMs) {
      outEnd = Math.max(outStart + msPerFrame, cut - gapMs);
      snappedEnd = true;
      nearestCutMs = cut;
    }
  }

  return { startMs: outStart, endMs: outEnd, snappedStart, snappedEnd, nearestCutMs };
}
