import React from 'react';
import type { HighlighterWipeSpec, ViewportSpec } from '../types';
import { clamp01, easeOutCubic, resolveRect } from '../viewport';

export interface HighlighterWipeProps {
  spec: HighlighterWipeSpec;
  viewport: ViewportSpec;
  progress: number; // 0..1
}

export const HighlighterWipe: React.FC<HighlighterWipeProps> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0) return null;

  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const direction = spec.direction ?? 'left-to-right';
  const color = spec.color ?? '#FFD835';
  const opacity = spec.opacity ?? 0.42;
  const blendMode = spec.blendMode ?? 'multiply';
  const skewDeg = spec.skewDeg ?? -6;

  let clipPath = `inset(0 ${(1 - p) * 100}% 0 0)`;
  if (direction === 'right-to-left') {
    clipPath = `inset(0 0 0 ${(1 - p) * 100}%)`;
  } else if (direction === 'top-to-bottom') {
    clipPath = `inset(0 0 ${(1 - p) * 100}% 0)`;
  }

  return (
    <div
      style={{
        position: 'absolute',
        left: rect.x,
        top: rect.y,
        width: rect.width,
        height: rect.height,
        backgroundColor: color,
        opacity,
        mixBlendMode: blendMode,
        borderRadius: spec.borderRadius ?? 3,
        transform: skewDeg !== 0 ? `skewX(${skewDeg}deg)` : undefined,
        clipPath,
        pointerEvents: 'none',
      }}
    />
  );
};
