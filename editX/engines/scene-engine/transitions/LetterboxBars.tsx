import React from 'react';
import { clamp01, easeInOutCubic, Z_INDEX } from '../viewport';

export interface LetterboxBarsProps {
  /** Normalized progress 0 (open 16:9) -> 1 (closed targetAspect e.g. 2.39:1) */
  progress: number;
  viewportWidth: number;
  viewportHeight: number;
  /** Target cinema aspect ratio (default 2.39 anamorphic scope) */
  targetAspect?: number;
  barColor?: string;
}

/**
 * Pure dynamic cinema matte bars (16:9 <-> 2.39:1).
 * Never alters camera or media transform—sits strictly in the transitions layer.
 */
export const LetterboxBars: React.FC<LetterboxBarsProps> = ({
  progress,
  viewportWidth,
  viewportHeight,
  targetAspect = 2.39,
  barColor = '#000000',
}) => {
  const p = easeInOutCubic(clamp01(progress));
  if (p <= 0.001) return null;

  const targetHeight = viewportWidth / Math.max(1.0, targetAspect);
  const fullBarHeight = Math.max(0, (viewportHeight - targetHeight) / 2);
  const h = fullBarHeight * p;
  if (h <= 0.5) return null;

  return (
    <>
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          top: 0,
          height: h,
          backgroundColor: barColor,
          zIndex: Z_INDEX.transitions,
          pointerEvents: 'none',
        }}
      />
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          bottom: 0,
          height: h,
          backgroundColor: barColor,
          zIndex: Z_INDEX.transitions,
          pointerEvents: 'none',
        }}
      />
    </>
  );
};
