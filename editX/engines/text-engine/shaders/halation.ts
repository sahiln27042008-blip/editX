/**
 * Shader — Optical Halation & Emulsion Bloom
 *
 * Emulates the warm red-amber halo seen around bright whites/golds on 35mm cinema film.
 */

import { clamp } from '../math';
import type { HalationConfig } from './types';

export function createHalation(
  options: Partial<Omit<HalationConfig, 'enabled'>> = {}
): HalationConfig {
  return {
    enabled: true,
    innerRadiusPx: options.innerRadiusPx ?? 6,
    outerRadiusPx: options.outerRadiusPx ?? 26,
    tintColor: options.tintColor ?? '#FF4A1C',
    intensity: clamp(options.intensity ?? 0.55, 0, 1),
  };
}
