import React from 'react';
import type {
  ComparisonBarRaceSpec,
  DataSparklineSpec,
  EvidencePinStringSpec,
  MagnifierLoupeSpec,
  ScannerBeamSpec,
  TargetReticleSpec,
  ViewportSpec,
} from '../types';
import { clamp01, easeOutCubic, resolvePoint, resolveRect } from '../viewport';

export const TargetReticle: React.FC<{
  spec: TargetReticleSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0.001) return null;
  const c = resolvePoint(spec.center, viewport, spec.normalized);
  const r = (spec.radiusPx ?? 72) * (1.35 - 0.35 * p);
  const color = spec.color ?? '#00E5FF';
  const rot = (spec.rotateDeg ?? 45) * (1 - p);
  const tick = Math.round(r * 0.28);

  return (
    <svg
      width={viewport.width}
      height={viewport.height}
      style={{ position: 'absolute', inset: 0, pointerEvents: 'none', opacity: clamp01(p * 1.4) }}
    >
      <g transform={`translate(${c.x}, ${c.y}) rotate(${rot.toFixed(2)})`}>
        <circle r={r} fill="none" stroke={color} strokeWidth={2.5} strokeDasharray={`${(r * 1.2).toFixed(1)} ${(r * 0.35).toFixed(1)}`} />
        <circle r={r * 0.58} fill="none" stroke={color} strokeWidth={1.5} opacity={0.65} />
        <line x1={-r - tick} y1={0} x2={-r + tick * 0.6} y2={0} stroke={color} strokeWidth={2.5} />
        <line x1={r - tick * 0.6} y1={0} x2={r + tick} y2={0} stroke={color} strokeWidth={2.5} />
        <line x1={0} y1={-r - tick} x2={0} y2={-r + tick * 0.6} stroke={color} strokeWidth={2.5} />
        <line x1={0} y1={r - tick * 0.6} x2={0} y2={r + tick} stroke={color} strokeWidth={2.5} />
        <circle r={4} fill={color} />
      </g>
      {spec.label && (
        <text
          x={c.x + r + 14}
          y={c.y + 5}
          fill={color}
          fontSize={16}
          fontFamily="monospace"
          letterSpacing={1.4}
        >
          {spec.label}
        </text>
      )}
    </svg>
  );
};

export const MagnifierLoupe: React.FC<{
  spec: MagnifierLoupeSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0.001) return null;
  const c = resolvePoint(spec.center, viewport, spec.normalized);
  const r = (spec.radiusPx ?? 110) * p;
  const rim = spec.rimColor ?? '#FFD835';

  return (
    <svg
      width={viewport.width}
      height={viewport.height}
      style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
    >
      <circle cx={c.x} cy={c.y} r={r} fill="rgba(255,255,255,0.06)" stroke={rim} strokeWidth={5} />
      <circle cx={c.x} cy={c.y} r={Math.max(4, r - 8)} fill="none" stroke="rgba(255,255,255,0.45)" strokeWidth={1.5} />
      <line
        x1={c.x + r * 0.72}
        y1={c.y + r * 0.72}
        x2={c.x + r * 1.28}
        y2={c.y + r * 1.28}
        stroke={rim}
        strokeWidth={10}
        strokeLinecap="round"
      />
      {spec.label && (
        <text x={c.x - r * 0.6} y={c.y - r - 14} fill={rim} fontSize={15} fontFamily="monospace">
          {spec.label}
        </text>
      )}
    </svg>
  );
};

export const DataSparkline: React.FC<{
  spec: DataSparklineSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0.001 || spec.values.length < 2) return null;
  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const minV = Math.min(...spec.values);
  const maxV = Math.max(...spec.values);
  const span = Math.max(1e-5, maxV - minV);
  const color = spec.color ?? '#00E5FF';
  const fill = spec.fillColor ?? 'rgba(0,229,255,0.16)';

  const pts = spec.values.map((v, i) => ({
    x: rect.x + (i / (spec.values.length - 1)) * rect.width,
    y: rect.y + rect.height - ((v - minV) / span) * rect.height,
  }));

  const count = Math.max(2, Math.ceil(pts.length * p));
  const active = pts.slice(0, count);
  const lineD = active.map((pt, i) => `${i === 0 ? 'M' : 'L'}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ');
  const last = active[active.length - 1];
  const areaD = `${lineD} L${last.x.toFixed(1)},${(rect.y + rect.height).toFixed(1)} L${active[0].x.toFixed(1)},${(rect.y + rect.height).toFixed(1)} Z`;

  return (
    <svg width={viewport.width} height={viewport.height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
      <path d={areaD} fill={fill} />
      <path d={lineD} fill="none" stroke={color} strokeWidth={3.5} strokeLinejoin="round" />
      <circle cx={last.x} cy={last.y} r={6} fill={color} />
      <circle cx={last.x} cy={last.y} r={12} fill="none" stroke={color} strokeWidth={1.5} opacity={0.6} />
      {spec.label && (
        <text x={rect.x} y={rect.y - 10} fill="#E2E8F0" fontSize={15} fontFamily="monospace">
          {spec.label}
        </text>
      )}
    </svg>
  );
};

export const ComparisonBarRace: React.FC<{
  spec: ComparisonBarRaceSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0.001 || spec.items.length === 0) return null;
  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const maxVal = Math.max(1e-5, ...spec.items.map((i) => i.value));
  const rowH = Math.floor(rect.height / spec.items.length);
  const barH = Math.max(10, Math.floor(rowH * 0.56));
  const accent = spec.accentColor ?? '#FFD835';

  return (
    <svg width={viewport.width} height={viewport.height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
      {spec.items.map((item, idx) => {
        const y = rect.y + idx * rowH + Math.floor((rowH - barH) / 2);
        const w = Math.max(2, (item.value / maxVal) * (rect.width * 0.72) * p);
        const fill = item.color ?? (idx === 0 ? accent : '#38BDF8');
        const valText = `${Math.round(item.value * p)}${spec.unitSuffix ?? ''}`;
        return (
          <g key={`${item.label}_${idx}`}>
            <rect x={rect.x} y={y} width={rect.width * 0.72} height={barH} rx={4} fill="rgba(255,255,255,0.08)" />
            <rect x={rect.x} y={y} width={w} height={barH} rx={4} fill={fill} />
            <text x={rect.x + 10} y={y + barH * 0.72} fill="#0B0F17" fontSize={14} fontWeight={700} fontFamily="monospace">
              {item.label}
            </text>
            <text x={rect.x + w + 12} y={y + barH * 0.72} fill="#F8FAFC" fontSize={15} fontFamily="monospace">
              {valText}
            </text>
          </g>
        );
      })}
    </svg>
  );
};

export const EvidencePinString: React.FC<{
  spec: EvidencePinStringSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0.001 || spec.points.length < 2) return null;
  const pts = spec.points.map((pt) => resolvePoint(pt, viewport, spec.normalized));
  const sag = spec.sagPx ?? 28;
  const color = spec.color ?? '#FF2E2E';
  const pinColor = spec.pinColor ?? '#FFD835';

  let d = `M${pts[0].x},${pts[0].y}`;
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1];
    const b = pts[i];
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2 + sag;
    d += ` Q${mx.toFixed(1)},${my.toFixed(1)} ${b.x.toFixed(1)},${b.y.toFixed(1)}`;
  }

  return (
    <svg width={viewport.width} height={viewport.height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
      <path d={d} fill="none" stroke={color} strokeWidth={3.5} pathLength={1} strokeDasharray={1} strokeDashoffset={1 - p} />
      {pts.map((pt, idx) => (
        <g key={idx}>
          <circle cx={pt.x} cy={pt.y} r={9} fill={pinColor} stroke="#0B0F17" strokeWidth={2.5} />
          <circle cx={pt.x} cy={pt.y} r={3} fill="#0B0F17" />
        </g>
      ))}
    </svg>
  );
};

export const ScannerBeam: React.FC<{
  spec: ScannerBeamSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = clamp01(progress);
  if (p <= 0.001 || p >= 0.999) return null;
  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const color = spec.color ?? '#00E5FF';
  const isV = (spec.orientation ?? 'vertical') === 'vertical';
  const trail = clamp01(spec.trailRatio ?? 0.16);

  if (isV) {
    const x = rect.x + rect.width * p;
    const tw = rect.width * trail;
    return (
      <div style={{ position: 'absolute', left: rect.x, top: rect.y, width: rect.width, height: rect.height, overflow: 'hidden', pointerEvents: 'none' }}>
        <div
          style={{
            position: 'absolute',
            left: x - rect.x - tw,
            top: 0,
            width: tw,
            height: rect.height,
            background: `linear-gradient(to right, transparent, ${color})`,
            opacity: 0.35,
          }}
        />
        <div
          style={{
            position: 'absolute',
            left: x - rect.x - 1.5,
            top: 0,
            width: 3,
            height: rect.height,
            backgroundColor: color,
            boxShadow: `0 0 18px ${color}`,
          }}
        />
      </div>
    );
  }

  const y = rect.y + rect.height * p;
  const th = rect.height * trail;
  return (
    <div style={{ position: 'absolute', left: rect.x, top: rect.y, width: rect.width, height: rect.height, overflow: 'hidden', pointerEvents: 'none' }}>
      <div
        style={{
          position: 'absolute',
          left: 0,
          top: y - rect.y - th,
          width: rect.width,
          height: th,
          background: `linear-gradient(to bottom, transparent, ${color})`,
          opacity: 0.35,
        }}
      />
      <div
        style={{
          position: 'absolute',
          left: 0,
          top: y - rect.y - 1.5,
          width: rect.width,
          height: 3,
          backgroundColor: color,
          boxShadow: `0 0 18px ${color}`,
        }}
      />
    </div>
  );
};
