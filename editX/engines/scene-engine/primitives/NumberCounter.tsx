import React from 'react';
import type { NumberCounterSpec, ViewportSpec } from '../types';
import { clamp01, resolveEasing, resolvePoint } from '../viewport';

export interface NumberCounterProps {
  spec: NumberCounterSpec;
  viewport: ViewportSpec;
  progress: number; // 0..1
}

function formatNumber(value: number, decimals: number, separator: string): string {
  const fixed = value.toFixed(decimals);
  const [intPart, decPart] = fixed.split('.');
  const formattedInt = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, separator);
  return decPart !== undefined ? `${formattedInt}.${decPart}` : formattedInt;
}

export const NumberCounter: React.FC<NumberCounterProps> = ({ spec, viewport, progress }) => {
  const rawP = clamp01(progress);
  if (rawP <= 0) return null;

  const eased = resolveEasing(rawP, spec.easing ?? 'easeOutExpo');
  const pos = resolvePoint(spec.position, viewport, spec.normalized);
  const current = spec.from + (spec.to - spec.from) * eased;
  const decimals = spec.decimals ?? 0;
  const sep = spec.separator ?? ',';
  const fontSize = spec.fontSize ?? 76;
  const align = spec.align ?? 'left';

  const tx = align === 'center' ? '-50%' : align === 'right' ? '-100%' : '0%';

  return (
    <div
      style={{
        position: 'absolute',
        left: pos.x,
        top: pos.y,
        transform: `translate(${tx}, -50%)`,
        textAlign: align,
        color: spec.color ?? '#FFFFFF',
        fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
        fontVariantNumeric: 'tabular-nums',
        pointerEvents: 'none',
      }}
    >
      <div
        style={{
          fontSize,
          fontWeight: 800,
          lineHeight: 1.0,
          letterSpacing: '-0.02em',
          textShadow: '0 6px 24px rgba(0,0,0,0.55)',
        }}
      >
        {spec.prefix ?? ''}
        {formatNumber(current, decimals, sep)}
        {spec.suffix ?? ''}
      </div>
      {spec.label && (
        <div
          style={{
            marginTop: 8,
            fontSize: Math.max(16, Math.round(fontSize * 0.24)),
            fontWeight: 600,
            letterSpacing: '0.12em',
            textTransform: 'uppercase',
            opacity: 0.78,
            fontFamily: 'Inter, system-ui, sans-serif',
          }}
        >
          {spec.label}
        </div>
      )}
    </div>
  );
};
