/**
 * Core Text Engine — Base Entrance, Active/Hold, and Exit Animations
 */

import { clamp, evaluateEasing, lerp } from './math';
import type {
  ActivePhaseConfig,
  AnimationPhaseConfig,
  SurfacePaintProps,
  TransformState,
} from './types';

export function applyEntrance(
  t: TransformState,
  rawProgress: number,
  config: AnimationPhaseConfig
): void {
  if (config.kind === 'none') return;
  if (config.kind === 'hard-cut') {
    if (rawProgress <= 0) t.opacity = 0;
    return;
  }

  const p = evaluateEasing(rawProgress, config.easing);
  switch (config.kind) {
    case 'fade':
      t.opacity *= clamp(p, 0, 1);
      break;
    case 'slide':
      t.x += lerp(config.offsetX ?? 0, 0, p);
      t.y += lerp(config.offsetY ?? 36, 0, p);
      t.opacity *= clamp(rawProgress * 1.4, 0, 1);
      break;
    case 'scale-pop': {
      const s = lerp(config.fromScale ?? 0.5, 1, p);
      t.scaleX *= s;
      t.scaleY *= s;
      t.opacity *= clamp(rawProgress * 2.0, 0, 1);
      break;
    }
    case 'mask-reveal':
      t.clipProgress = clamp(p, 0, 1);
      t.clipDirection = config.clipDirection ?? 'up';
      break;
    case 'blur-focus':
      t.blurPx += lerp(config.blurPx ?? 14, 0, clamp(p, 0, 1));
      t.opacity *= clamp(p, 0, 1);
      break;
  }
}

export function applyExit(
  t: TransformState,
  rawProgress: number,
  config: AnimationPhaseConfig
): void {
  if (config.kind === 'none' || rawProgress <= 0) return;
  if (config.kind === 'hard-cut') {
    if (rawProgress >= 1) t.opacity = 0;
    return;
  }

  const p = evaluateEasing(rawProgress, config.easing);
  switch (config.kind) {
    case 'fade':
      t.opacity *= clamp(1 - p, 0, 1);
      break;
    case 'slide':
      t.x += lerp(0, config.offsetX ?? 0, p);
      t.y += lerp(0, config.offsetY ?? -28, p);
      t.opacity *= clamp(1 - p, 0, 1);
      break;
    case 'scale-pop': {
      const s = lerp(1, config.fromScale ?? 0.75, p);
      t.scaleX *= s;
      t.scaleY *= s;
      t.opacity *= clamp(1 - p, 0, 1);
      break;
    }
    case 'mask-reveal':
      t.clipProgress = Math.min(t.clipProgress, clamp(1 - p, 0, 1));
      t.clipDirection = config.clipDirection ?? 'down';
      break;
    case 'blur-focus':
      t.blurPx += lerp(0, config.blurPx ?? 12, clamp(p, 0, 1));
      t.opacity *= clamp(1 - p, 0, 1);
      break;
  }
}

export function applyActive(
  t: TransformState,
  surface: SurfacePaintProps,
  timeMs: number,
  config: ActivePhaseConfig,
  isHighlighted: boolean
): void {
  if (config.kind === 'none') return;
  const freq = config.frequencyHz ?? 1.5;
  const amp = config.amplitude ?? 1;
  const wave = Math.sin((timeMs / 1000) * Math.PI * 2 * freq);

  switch (config.kind) {
    case 'drift':
      t.y += wave * (amp * 6);
      break;
    case 'pulse': {
      const s = 1 + wave * (amp * 0.04);
      t.scaleX *= s;
      t.scaleY *= s;
      break;
    }
    case 'karaoke-highlight':
      if (isHighlighted && config.highlightColor) {
        surface.fill = config.highlightColor;
        t.scaleX *= 1.08;
        t.scaleY *= 1.08;
      }
      break;
    case 'breathing-glow': {
      const glowBlur = 10 + (wave * 0.5 + 0.5) * 18 * amp;
      surface.shadows = [
        ...surface.shadows,
        { offsetX: 0, offsetY: 0, blur: glowBlur, color: config.highlightColor ?? '#FFD835' },
      ];
      break;
    }
  }
}
