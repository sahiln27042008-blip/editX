import React from 'react';
import type { TimelineBarSpec, ViewportSpec } from '../types';
import { clamp01, easeOutCubic, resolveRect } from '../viewport';

export interface TimelineBarProps {
  spec: TimelineBarSpec;
  viewport: ViewportSpec;
  progress: number; // 0..1
}

export const TimelineBar: React.FC<TimelineBarProps> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0) return null;

  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const trackColor = spec.trackColor ?? 'rgba(255,255,255,0.22)';
  const fillColor = spec.fillColor ?? '#FFD835';
  const accentColor = spec.accentColor ?? '#FF3B30';
  const textColor = spec.textColor ?? '#F5F5F5';
  const tickCount = Math.max(2, spec.tickCount ?? 6);
  const activePos = clamp01(spec.activePosition ?? 1) * p;
  const isH = spec.orientation === 'horizontal';

  return (
    <div
      style={{
        position: 'absolute',
        left: rect.x,
        top: rect.y,
        width: rect.width,
        height: rect.height,
        pointerEvents: 'none',
        fontFamily: 'Inter, system-ui, sans-serif',
      }}
    >
      {/* Base Track */}
      <div
        style={{
          position: 'absolute',
          left: isH ? 0 : rect.width / 2 - 2,
          top: isH ? rect.height / 2 - 2 : 0,
          width: isH ? rect.width : 4,
          height: isH ? 4 : rect.height,
          backgroundColor: trackColor,
          borderRadius: 2,
        }}
      />

      {/* Active Fill */}
      <div
        style={{
          position: 'absolute',
          left: isH ? 0 : rect.width / 2 - 2,
          top: isH ? rect.height / 2 - 2 : 0,
          width: isH ? rect.width * activePos : 4,
          height: isH ? 4 : rect.height * activePos,
          backgroundColor: fillColor,
          borderRadius: 2,
        }}
      />

      {/* Ticks */}
      {Array.from({ length: tickCount }).map((_, idx) => {
        const frac = idx / (tickCount - 1);
        return (
          <div
            key={`tick-${idx}`}
            style={{
              position: 'absolute',
              left: isH ? frac * rect.width : rect.width / 2 - 8,
              top: isH ? rect.height / 2 - 8 : frac * rect.height,
              width: isH ? 1.5 : 16,
              height: isH ? 16 : 1.5,
              backgroundColor: 'rgba(255,255,255,0.28)',
            }}
          />
        );
      })}

      {/* Milestones */}
      {spec.milestones.map((m, idx) => {
        const mp = clamp01(m.position);
        const visible = activePos >= mp - 0.04;
        const nodePop = visible ? easeOutCubic(clamp01((activePos - (mp - 0.04)) / 0.16)) : 0;
        const color = m.highlight ? accentColor : fillColor;

        return (
          <div
            key={`ms-${idx}`}
            style={{
              position: 'absolute',
              left: isH ? mp * rect.width : rect.width / 2,
              top: isH ? rect.height / 2 : mp * rect.height,
              opacity: nodePop,
              transform: `translate(-50%, -50%) scale(${0.7 + 0.3 * nodePop})`,
            }}
          >
            <div
              style={{
                width: m.highlight ? 16 : 12,
                height: m.highlight ? 16 : 12,
                borderRadius: '50%',
                backgroundColor: color,
                border: '2px solid #0B0B0C',
                boxShadow: m.highlight ? `0 0 14px ${color}` : undefined,
              }}
            />
            <div
              style={{
                position: 'absolute',
                left: isH ? '50%' : 24,
                top: isH ? (idx % 2 === 0 ? -46 : 22) : '50%',
                transform: isH ? 'translateX(-50%)' : 'translateY(-50%)',
                whiteSpace: 'nowrap',
                color: textColor,
                textAlign: isH ? 'center' : 'left',
              }}
            >
              {m.date && (
                <div style={{ fontSize: 12, fontWeight: 700, color, letterSpacing: '0.08em' }}>
                  {m.date}
                </div>
              )}
              <div style={{ fontSize: 15, fontWeight: 600 }}>{m.label}</div>
            </div>
          </div>
        );
      })}
    </div>
  );
};
