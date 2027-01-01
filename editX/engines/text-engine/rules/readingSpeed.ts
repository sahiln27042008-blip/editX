/**
 * Layer 4 Rules — Netflix Timed Text Reading-Speed Guard (CPS)
 */

export interface CpsAuditResult {
  chars: number;
  durationSec: number;
  cps: number;
  maxCps: number;
  compliant: boolean;
  /** Suggested minimum endMs to satisfy maxCps */
  recommendedEndMs: number;
}

/** Counts visible characters excluding inline markup tags like ** or {accent}...{/accent} */
export function countReadableChars(text: string): number {
  return text
    .replace(/\*\*|\{[a-zA-Z0-9_-]+\}|\{\/[a-zA-Z0-9_-]+\}/g, '')
    .replace(/\s+/g, ' ')
    .trim().length;
}

/**
 * Checks whether a caption complies with Netflix Timed Text CPS benchmarks
 * (default 17 CPS for documentary/adult reading comfort, 20 CPS hard ceiling).
 */
export function checkReadingSpeed(
  text: string,
  startMs: number,
  endMs: number,
  maxCps = 17
): CpsAuditResult {
  const chars = countReadableChars(text);
  const durationMs = Math.max(1, endMs - startMs);
  const durationSec = durationMs / 1000;
  const cps = chars / durationSec;
  const recommendedDurationMs = Math.ceil((chars / Math.max(1, maxCps)) * 1000);

  return {
    chars,
    durationSec,
    cps,
    maxCps,
    compliant: cps <= maxCps,
    recommendedEndMs: startMs + recommendedDurationMs,
  };
}

/** Auto-extends endMs (clamped to optional maxEndMs / next shot cut) so caption stays readable */
export function autoExtendForCps(
  text: string,
  startMs: number,
  endMs: number,
  maxCps = 17,
  hardMaxEndMs?: number
): number {
  const audit = checkReadingSpeed(text, startMs, endMs, maxCps);
  if (audit.compliant) return endMs;
  const target = Math.max(endMs, audit.recommendedEndMs);
  return hardMaxEndMs !== undefined ? Math.min(target, hardMaxEndMs) : target;
}
