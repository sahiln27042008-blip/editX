import React from 'react';
import type { ConnectorArrowSpec, ViewportSpec } from '../types';
import { clamp01, easeOutCubic, resolvePoint } from '../viewport';

export interface ConnectorArrowProps {
  spec: ConnectorArrowSpec;
  viewport: ViewportSpec;
  progress: number; // 0..1
}

export const ConnectorArrow: React.FC<ConnectorArrowProps> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0) return null;

  const from = resolvePoint(spec.from, viewport, spec.normalized);
  const to = resolvePoint(spec.to, viewport, spec.normalized);
  const color = spec.color ?? '#FF3B30';
  const strokeWidth = spec.strokeWidth ?? 3;
  const arrowSize = spec.arrowSize ?? 12;
  const routing = spec.routing ?? 'curved';

  let d = `M ${from.x} ${from.y} L ${to.x} ${to.y}`;
  let angleRad = Math.atan2(to.y - from.y, to.x - from.x);

  if (routing === 'orthogonal') {
    const midX = (from.x + to.x) / 2;
    d = `M ${from.x} ${from.y} L ${midX} ${from.y} L ${midX} ${to.y} L ${to.x} ${to.y}`;
    angleRad = to.x >= midX ? 0 : Math.PI;
  } else if (routing === 'curved') {
    const mx = (from.x + to.x) / 2;
    const my = (from.y + to.y) / 2;
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const len = Math.max(1, Math.hypot(dx, dy));
    const offset = spec.curveOffset ?? Math.min(90, len * 0.22);
    const cx = mx - (dy / len) * offset;
    const cy = my + (dx / len) * offset;
    d = `M ${from.x} ${from.y} Q ${cx} ${cy} ${to.x} ${to.y}`;
    angleRad = Math.atan2(to.y - cy, to.x - cx);
  }

  const approxLen = Math.max(1, Math.hypot(to.x - from.x, to.y - from.y) * 1.4);
  const headOpacity = clamp01((p - 0.72) / 0.28);
  const deg = (angleRad * 180) / Math.PI;

  const labelX = (from.x + to.x) / 2;
  const labelY = (from.y + to.y) / 2 - 14;

  return (
    <>
      <svg
        width={viewport.width}
        height={viewport.height}
        viewBox={`0 0 ${viewport.width} ${viewport.height}`}
        style={{ position: 'absolute', inset: 0, overflow: 'visible', pointerEvents: 'none' }}
      >
        <path
          d={d}
          fill="none"
          stroke={color}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray={spec.dashed ? '10 8' : approxLen}
          strokeDashoffset={spec.dashed ? 0 : approxLen * (1 - p)}
          opacity={spec.dashed ? p : 1}
        />
        {spec.showStartDot !== false && (
          <circle cx={from.x} cy={from.y} r={strokeWidth * 1.7} fill={color} opacity={p} />
        )}
        {headOpacity > 0 && (
          <polygon
            points={`0,0 ${-arrowSize},${-arrowSize * 0.55} ${-arrowSize},${arrowSize * 0.55}`}
            fill={color}
            opacity={headOpacity}
            transform={`translate(${to.x} ${to.y}) rotate(${deg})`}
          />
        )}
      </svg>

      {spec.label && p > 0.5 && (
        <div
          style={{
            position: 'absolute',
            left: labelX,
            top: labelY,
            transform: 'translate(-50%, -100%)',
            padding: '4px 10px',
            borderRadius: 4,
            backgroundColor: 'rgba(11,11,12,0.88)',
            border: `1px solid ${color}`,
            color: '#FFFFFF',
            fontFamily: 'Inter, system-ui, sans-serif',
            fontSize: 14,
            fontWeight: 600,
            opacity: clamp01((p - 0.5) / 0.4),
            pointerEvents: 'none',
            whiteSpace: 'nowrap',
          }}
        >
          {spec.label}
        </div>
      )}
    </>
  );
};
