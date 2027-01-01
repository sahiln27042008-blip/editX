/**
 * Shader — Frosted Glass Lower-Third Backdrop Plate
 */

import type { FrostedGlassPlateConfig } from './types';

export function createFrostedGlassPlate(
  options: Partial<Omit<FrostedGlassPlateConfig, 'enabled'>> = {}
): FrostedGlassPlateConfig {
  return {
    enabled: true,
    backdropBlurPx: options.backdropBlurPx ?? 18,
    tintColor: options.tintColor ?? 'rgba(12, 13, 18, 0.58)',
    borderColor: options.borderColor ?? 'rgba(255, 255, 255, 0.22)',
    borderWidthPx: options.borderWidthPx ?? 1,
    borderRadiusPx: options.borderRadiusPx ?? 10,
    paddingX: options.paddingX ?? 28,
    paddingY: options.paddingY ?? 18,
    rimHighlight: options.rimHighlight ?? true,
  };
}

/** Converts FrostedGlassPlateConfig directly into React/CSS inline styles */
export function glassPlateToCss(config: FrostedGlassPlateConfig): Record<string, string> {
  return {
    backdropFilter: `blur(${config.backdropBlurPx}px) saturate(140%)`,
    WebkitBackdropFilter: `blur(${config.backdropBlurPx}px) saturate(140%)`,
    backgroundColor: config.tintColor,
    border: `${config.borderWidthPx}px solid ${config.borderColor}`,
    borderRadius: `${config.borderRadiusPx}px`,
    padding: `${config.paddingY}px ${config.paddingX}px`,
    boxShadow: config.rimHighlight
      ? 'inset 0 1px 0 rgba(255,255,255,0.28), 0 18px 42px rgba(0,0,0,0.45)'
      : '0 18px 42px rgba(0,0,0,0.45)',
  };
}
