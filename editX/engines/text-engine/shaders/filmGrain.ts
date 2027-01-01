/**
 * Shader — Deterministic 35mm / 16mm Film Grain
 */

import { clamp } from '../math';
import type { FilmGrainConfig } from './types';

export function createFilmGrain(
  frame: number,
  options: Partial<Omit<FilmGrainConfig, 'enabled' | 'seed'>> & { baseSeed?: number } = {}
): FilmGrainConfig {
  return {
    enabled: true,
    intensity: clamp(options.intensity ?? 0.08, 0, 0.5),
    sizePx: clamp(options.sizePx ?? 1.25, 0.5, 4.0),
    monochrome: options.monochrome ?? true,
    seed: (options.baseSeed ?? 2026) ^ (frame * 2654435761),
  };
}
