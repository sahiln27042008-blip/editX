import React from 'react';
import type { RedactionBarSpec, ViewportSpec } from '../types';
import { clamp01, easeOutCubic, resolveRect } from '../viewport';

export interface RedactionBarProps {
  spec: RedactionBarSpec;
  viewport: ViewportSpec;
  progress: number; // 0..1
}

export const RedactionBar: React.FC<RedactionBarProps> = ({ spec, viewport, progress }) => {
  const rawP = clamp01(progress);
  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const barColor = spec.barColor ?? '#0A0A0C';
  const direction = spec.direction ?? 'left-to-right';

  let clipPath = 'inset(0 0 0 0)';
  let showStamp = false;

  if (spec.mode === 'cover') {
    const p = easeOutCubic(rawP);
    if (p <= 0) return null;
    clipPath =
      direction === 'left-to-right'
        ? `inset(0 ${(1 - p) * 100}% 0 0)`
        : `inset(0 0 0 ${(1 - p) * 100}%)`;
    showStamp = p > 0.72;
  } else if (spec.mode === 'reveal') {
    const p = easeOutCubic(rawP);
    if (p >= 1) return null;
    clipPath =
      direction === 'left-to-right'
        ? `inset(0 0 0 ${p * 100}%)`
        : `inset(0 ${p * 100}% 0 0)`;
    showStamp = p < 0.28;
  } else {
    const revealAt = clamp01(spec.revealAt ?? 0.55);
    if (rawP <= revealAt) {
      const p = easeOutCubic(rawP / Math.max(0.01, revealAt));
      clipPath =
        direction === 'left-to-right'
          ? `inset(0 ${(1 - p) * 100}% 0 0)`
          : `inset(0 0 0 ${(1 - p) * 100}%)`;
      showStamp = p > 0.7;
    } else {
      const p = easeOutCubic((rawP - revealAt) / Math.max(0.01, 1 - revealAt));
      if (p >= 1) return null;
      clipPath =
        direction === 'left-to-right'
          ? `inset(0 0 0 ${p * 100}%)`
          : `inset(0 ${p * 100}% 0 0)`;
      showStamp = p < 0.25;
    }
  }

  return (
    <div
      style={{
        position: 'absolute',
        left: rect.x,
        top: rect.y,
        width: rect.width,
        height: rect.height,
        backgroundColor: barColor,
        clipPath,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        pointerEvents: 'none',
        boxShadow: '0 2px 10px rgba(0,0,0,0.4)',
      }}
    >
      {spec.stampLabel && showStamp && (
        <span
          style={{
            color: spec.stampColor ?? '#FF3B30',
            fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
            fontSize: Math.max(12, Math.min(20, rect.height * 0.48)),
            fontWeight: 800,
            letterSpacing: '0.18em',
            textTransform: 'uppercase',
            border: `2px solid ${spec.stampColor ?? '#FF3B30'}`,
            padding: '2px 8px',
            transform: 'rotate(-2deg)',
          }}
        >
          {spec.stampLabel}
        </span>
      )}
    </div>
  );
};
