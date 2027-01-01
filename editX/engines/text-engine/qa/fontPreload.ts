/**
 * Layer 6a QA — Deterministic Font Preloading Gate
 *
 * Ensures every font family, weight, and style referenced by TextEngineNodes
 * finishes loading before Frame 0 so headless Remotion/browser renders never
 * flash a fallback system font.
 */

import type { TextEngineNode } from '../types';

export interface FontLoadRequest {
  family: string;
  weight: number;
  style: 'normal' | 'italic';
}

export interface FontPreloadReport {
  ready: boolean;
  loaded: string[];
  failed: string[];
}

/** Extracts unique primary font requests from a list of TextEngineNodes */
export function collectRequiredFonts(nodes: TextEngineNode[]): FontLoadRequest[] {
  const seen = new Set<string>();
  const requests: FontLoadRequest[] = [];

  for (const node of nodes) {
    const primaryFamily = node.typography.fontFamily
      .split(',')[0]
      .trim()
      .replace(/^['"]|['"]$/g, '');
    const key = `${primaryFamily}|${node.typography.fontWeight}|${node.typography.fontStyle}`;
    if (!seen.has(key)) {
      seen.add(key);
      requests.push({
        family: primaryFamily,
        weight: node.typography.fontWeight,
        style: node.typography.fontStyle,
      });
    }
  }

  return requests;
}

/**
 * Waits for all required fonts via `document.fonts.load(...)` with a timeout guard.
 * Safe no-op returning ready=true in headless non-DOM Node environments.
 */
export async function preloadEngineFonts(
  requests: FontLoadRequest[],
  timeoutMs = 8000
): Promise<FontPreloadReport> {
  if (typeof document === 'undefined' || !('fonts' in document)) {
    return { ready: true, loaded: [], failed: [] };
  }

  const loaded: string[] = [];
  const failed: string[] = [];

  const loadOne = async (req: FontLoadRequest): Promise<void> => {
    const descriptor = `${req.style} ${req.weight} 48px "${req.family}"`;
    try {
      const timeout = new Promise<never>((_, reject) =>
        setTimeout(() => reject(new Error('timeout')), timeoutMs)
      );
      await Promise.race([document.fonts.load(descriptor), timeout]);
      loaded.push(descriptor);
    } catch {
      failed.push(descriptor);
    }
  };

  await Promise.all(requests.map(loadOne));
  await document.fonts.ready;

  return {
    ready: failed.length === 0,
    loaded,
    failed,
  };
}
