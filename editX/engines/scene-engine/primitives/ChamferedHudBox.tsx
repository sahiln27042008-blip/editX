import React from 'react';
import type { ChamferedHudBoxSpec, ViewportSpec } from '../types';
import { clamp01, easeOutCubic, resolveRect } from '../viewport';

export interface ChamferedHudBoxProps {
  spec: ChamferedHudBoxSpec;
  viewport: ViewportSpec;
  progress: number; // 0..1
  children?: React.ReactNode;
}

export const ChamferedHudBox: React.FC<ChamferedHudBoxProps> = ({
  spec,
  viewport,
  progress,
  children,
}) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0) return null;

  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const c = Math.max(0, Math.min(spec.chamferPx ?? 18, Math.min(rect.width, rect.height) * 0.25));
  const sw = spec.strokeWidth ?? 2;
  const stroke = spec.strokeColor ?? '#FFD835';
  const fill = spec.fillColor ?? 'rgba(10, 12, 16, 0.72)';
  const w = rect.width;
  const h = rect.height;

  const points = [
    `${c},${sw / 2}`,
    `${w - c},${sw / 2}`,
    `${w - sw / 2},${c}`,
    `${w - sw / 2},${h - c}`,
    `${w - c},${h - sw / 2}`,
    `${c},${h - sw / 2}`,
    `${sw / 2},${h - c}`,
    `${sw / 2},${c}`,
  ].join(' ');

  const perimeter =
    2 * (w - 2 * c) +
    2 * (h - 2 * c) +
    4 * Math.SQRT2 * c;

  const bracket = spec.cornerBracketLength ?? 18;

  return (
    <div
      style={{
        position: 'absolute',
        left: rect.x,
        top: rect.y,
        width: w,
        height: h,
        pointerEvents: 'none',
      }}
    >
      <svg
        width={w}
        height={h}
        viewBox={`0 0 ${w} ${h}`}
        style={{
          position: 'absolute',
          inset: 0,
          overflow: 'visible',
          filter: spec.glow ? `drop-shadow(0 0 10px ${stroke})` : undefined,
        }}
      >
        <polygon points={points} fill={fill} opacity={clamp01(p * 1.15)} />
        <polygon
          points={points}
          fill="none"
          stroke={stroke}
          strokeWidth={sw}
          strokeDasharray={perimeter}
          strokeDashoffset={perimeter * (1 - p)}
        />
        {bracket > 0 && p > 0.6 && (
          <g stroke={stroke} strokeWidth={sw + 1} fill="none" opacity={clamp01((p - 0.6) / 0.4)}>
            <polyline points={`${0},${bracket} ${0},${0} ${bracket},${0}`} />
            <polyline points={`${w - bracket},${0} ${w},${0} ${w},${bracket}`} />
            <polyline points={`${w},${h - bracket} ${w},${h} ${w - bracket},${h}`} />
            <polyline points={`${bracket},${h} ${0},${h} ${0},${h - bracket}`} />
          </g>
        )}
      </svg>

      {spec.label && p > 0.35 && (
        <div
          style={{
            position: 'absolute',
            left: c + 8,
            top: -12,
            padding: '2px 10px',
            backgroundColor: stroke,
            color: spec.labelColor ?? '#0A0C10',
            fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
            fontSize: 12,
            fontWeight: 800,
            letterSpacing: '0.14em',
            textTransform: 'uppercase',
            opacity: clamp01((p - 0.35) / 0.35),
          }}
        >
          {spec.label}
        </div>
      )}

      <div style={{ position: 'relative', width: '100%', height: '100%', opacity: p }}>
        {children}
      </div>
    </div>
  );
};
