import React from 'react';
import type { ProgressMeterSpec, ViewportSpec } from '../types';
import { clamp01, easeOutCubic, resolveRect } from '../viewport';

export interface ProgressMeterProps {
  spec: ProgressMeterSpec;
  viewport: ViewportSpec;
  progress: number; // 0..1
}

export const ProgressMeter: React.FC<ProgressMeterProps> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0) return null;

  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const maxVal = Math.max(0.0001, spec.maxValue ?? 100);
  const targetRatio = clamp01(spec.value / maxVal);
  const currentRatio = targetRatio * p;
  const thresholdRatio = typeof spec.threshold === 'number' ? clamp01(spec.threshold / maxVal) : null;
  const isOver = thresholdRatio !== null && currentRatio >= thresholdRatio;
  const fillColor = isOver
    ? (spec.dangerColor ?? '#FF3B30')
    : (spec.fillColor ?? '#FFD835');
  const trackColor = spec.trackColor ?? 'rgba(255,255,255,0.16)';
  const strokeWidth = spec.strokeWidth ?? 12;

  if (spec.variant === 'radial') {
    const size = Math.min(rect.width, rect.height);
    const radius = Math.max(4, size / 2 - strokeWidth);
    const circ = 2 * Math.PI * radius;
    const dashOffset = circ * (1 - currentRatio);

    return (
      <div
        style={{
          position: 'absolute',
          left: rect.x,
          top: rect.y,
          width: rect.width,
          height: rect.height,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          pointerEvents: 'none',
        }}
      >
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={trackColor}
            strokeWidth={strokeWidth}
          />
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={fillColor}
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeDasharray={circ}
            strokeDashoffset={dashOffset}
            transform={`rotate(-90 ${size / 2} ${size / 2})`}
          />
        </svg>
        <div
          style={{
            position: 'absolute',
            textAlign: 'center',
            color: '#FFFFFF',
            fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
          }}
        >
          <div style={{ fontSize: Math.max(18, Math.round(size * 0.2)), fontWeight: 800 }}>
            {spec.valueLabel ?? `${Math.round(currentRatio * maxVal)}%`}
          </div>
          {spec.label && (
            <div style={{ fontSize: 12, opacity: 0.72, letterSpacing: '0.1em', textTransform: 'uppercase' }}>
              {spec.label}
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div
      style={{
        position: 'absolute',
        left: rect.x,
        top: rect.y,
        width: rect.width,
        height: rect.height,
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        pointerEvents: 'none',
        fontFamily: 'Inter, system-ui, sans-serif',
      }}
    >
      {(spec.label || spec.valueLabel) && (
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            marginBottom: 8,
            color: '#F5F5F5',
            fontSize: 16,
            fontWeight: 600,
          }}
        >
          <span style={{ letterSpacing: '0.06em', textTransform: 'uppercase', opacity: 0.85 }}>
            {spec.label ?? ''}
          </span>
          <span style={{ fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', color: fillColor }}>
            {spec.valueLabel ?? `${Math.round(currentRatio * 100)}%`}
          </span>
        </div>
      )}
      <div
        style={{
          position: 'relative',
          width: '100%',
          height: strokeWidth,
          backgroundColor: trackColor,
          borderRadius: strokeWidth / 2,
          overflow: 'visible',
        }}
      >
        <div
          style={{
            width: `${currentRatio * 100}%`,
            height: '100%',
            backgroundColor: fillColor,
            borderRadius: strokeWidth / 2,
          }}
        />
        {thresholdRatio !== null && (
          <div
            style={{
              position: 'absolute',
              left: `${thresholdRatio * 100}%`,
              top: -5,
              width: 2.5,
              height: strokeWidth + 10,
              backgroundColor: '#FFFFFF',
              transform: 'translateX(-50%)',
            }}
          />
        )}
      </div>
    </div>
  );
};
