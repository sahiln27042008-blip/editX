import React from 'react';
import type { CalloutLineSpec, ViewportSpec } from '../types';
import { clamp01, easeOutCubic, resolvePoint } from '../viewport';

export interface CalloutLineProps {
  spec: CalloutLineSpec;
  viewport: ViewportSpec;
  progress: number; // 0..1
}

export const CalloutLine: React.FC<CalloutLineProps> = ({ spec, viewport, progress }) => {
  const p = clamp01(progress);
  if (p <= 0) return null;

  const anchor = resolvePoint(spec.anchor, viewport, spec.normalized);
  const labelPt = resolvePoint(spec.labelPoint, viewport, spec.normalized);
  const color = spec.color ?? '#FFD835';
  const textColor = spec.textColor ?? '#F5F5F5';
  const bg = spec.backgroundColor ?? 'rgba(11, 11, 12, 0.88)';
  const dotRadius = spec.dotRadius ?? 6;
  const strokeWidth = spec.strokeWidth ?? 2.5;
  const elbow = spec.elbow ?? 'horizontal-first';

  // Phase 1: dot pop (0..0.2), Phase 2: line draw (0.1..0.7), Phase 3: label reveal (0.55..1.0)
  const dotP = easeOutCubic(clamp01(p / 0.2));
  const lineP = easeOutCubic(clamp01((p - 0.1) / 0.6));
  const labelP = easeOutCubic(clamp01((p - 0.55) / 0.45));

  const mid =
    elbow === 'horizontal-first'
      ? { x: labelPt.x, y: anchor.y }
      : elbow === 'vertical-first'
        ? { x: anchor.x, y: labelPt.y }
        : null;

  const seg1 = mid
    ? Math.hypot(mid.x - anchor.x, mid.y - anchor.y)
    : Math.hypot(labelPt.x - anchor.x, labelPt.y - anchor.y);
  const seg2 = mid ? Math.hypot(labelPt.x - mid.x, labelPt.y - mid.y) : 0;
  const totalLen = Math.max(1, seg1 + seg2);

  const d = mid
    ? `M ${anchor.x} ${anchor.y} L ${mid.x} ${mid.y} L ${labelPt.x} ${labelPt.y}`
    : `M ${anchor.x} ${anchor.y} L ${labelPt.x} ${labelPt.y}`;

  const isRightSide = labelPt.x >= anchor.x;
  const boxWidth = spec.measuredWidth;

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
          strokeDasharray={totalLen}
          strokeDashoffset={totalLen * (1 - lineP)}
        />
        <circle
          cx={anchor.x}
          cy={anchor.y}
          r={dotRadius * 2.1 * dotP}
          fill="none"
          stroke={color}
          strokeWidth={1.5}
          opacity={Math.max(0, 0.55 * (1 - dotP * 0.4))}
        />
        <circle cx={anchor.x} cy={anchor.y} r={dotRadius * dotP} fill={color} />
      </svg>

      {labelP > 0 && (
        <div
          style={{
            position: 'absolute',
            left: isRightSide ? labelPt.x + 10 : labelPt.x - 10,
            top: labelPt.y,
            transform: `${isRightSide ? 'translate(0, -50%)' : 'translate(-100%, -50%)'} translateY(${(1 - labelP) * 8}px)`,
            opacity: labelP,
            width: boxWidth ? `${Math.ceil(boxWidth)}px` : 'max-content',
            maxWidth: Math.min(viewport.width * 0.42, 460),
            padding: '10px 14px',
            backgroundColor: bg,
            borderLeft: isRightSide ? `3px solid ${color}` : undefined,
            borderRight: !isRightSide ? `3px solid ${color}` : undefined,
            borderRadius: 4,
            boxShadow: '0 8px 28px rgba(0,0,0,0.45)',
            color: textColor,
            fontFamily: 'Inter, system-ui, sans-serif',
            pointerEvents: 'none',
          }}
        >
          <div style={{ fontSize: 22, fontWeight: 700, lineHeight: 1.2, letterSpacing: '0.02em' }}>
            {spec.label}
          </div>
          {spec.sublabel && (
            <div style={{ fontSize: 15, fontWeight: 500, opacity: 0.78, marginTop: 4, lineHeight: 1.25 }}>
              {spec.sublabel}
            </div>
          )}
        </div>
      )}
    </>
  );
};
