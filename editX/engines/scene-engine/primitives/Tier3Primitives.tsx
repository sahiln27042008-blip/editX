import React from 'react';
import type {
  CalloutSpotlightMaskSpec,
  GeoRoutePathSpec,
  NodeNetworkGraphSpec,
  SplitCompareGaugeSpec,
  StampImpactSealSpec,
  ViewportSpec,
  WaveformRibbonSpec,
} from '../types';
import { clamp01, easeInOutCubic, easeOutCubic, resolvePoint, resolveRect } from '../viewport';

export const GeoRoutePath: React.FC<{
  spec: GeoRoutePathSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeInOutCubic(clamp01(progress));
  if (p <= 0.001 || spec.waypoints.length < 2) return null;
  const pts = spec.waypoints.map((pt) => resolvePoint(pt, viewport, spec.normalized));
  const lift = spec.arcLiftPx ?? 85;
  const color = spec.color ?? '#FFD835';

  let d = `M${pts[0].x},${pts[0].y}`;
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1];
    const b = pts[i];
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2 - lift;
    d += ` Q${mx.toFixed(1)},${my.toFixed(1)} ${b.x.toFixed(1)},${b.y.toFixed(1)}`;
  }

  return (
    <svg width={viewport.width} height={viewport.height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
      <path
        d={d}
        fill="none"
        stroke={color}
        strokeWidth={4}
        pathLength={1}
        strokeDasharray={spec.dashed ? '0.03 0.015' : '1'}
        strokeDashoffset={1 - p}
      />
      {pts.map((pt, i) => (
        <g key={i}>
          <circle cx={pt.x} cy={pt.y} r={8} fill={color} />
          <circle cx={pt.x} cy={pt.y} r={16} fill="none" stroke={color} strokeWidth={2} opacity={0.55} />
          {spec.labels?.[i] && (
            <text x={pt.x + 14} y={pt.y - 12} fill="#F8FAFC" fontSize={15} fontFamily="monospace">
              {spec.labels[i]}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
};

export const NodeNetworkGraph: React.FC<{
  spec: NodeNetworkGraphSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0.001 || spec.nodes.length === 0) return null;
  const color = spec.color ?? '#00E5FF';
  const hi = spec.highlightColor ?? '#FFD835';
  const byId = new Map(spec.nodes.map((n) => [n.id, { ...n, px: resolvePoint(n.point, viewport, spec.normalized) }]));

  return (
    <svg width={viewport.width} height={viewport.height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
      {spec.edges.map((e, i) => {
        const a = byId.get(e.from);
        const b = byId.get(e.to);
        if (!a || !b) return null;
        const ep = clamp01(p * 1.4 - i * 0.08);
        return (
          <line
            key={`${e.from}_${e.to}_${i}`}
            x1={a.px.x}
            y1={a.px.y}
            x2={a.px.x + (b.px.x - a.px.x) * ep}
            y2={a.px.y + (b.px.y - a.px.y) * ep}
            stroke={color}
            strokeWidth={2.5}
            opacity={0.78}
          />
        );
      })}
      {spec.nodes.map((n, i) => {
        const item = byId.get(n.id)!;
        const np = clamp01(p * 1.6 - i * 0.1);
        const col = n.highlight ? hi : color;
        return (
          <g key={n.id} opacity={np}>
            <circle cx={item.px.x} cy={item.px.y} r={11 * np} fill="#0B0F17" stroke={col} strokeWidth={3} />
            <circle cx={item.px.x} cy={item.px.y} r={4 * np} fill={col} />
            {n.label && (
              <text x={item.px.x + 16} y={item.px.y + 5} fill="#F8FAFC" fontSize={14} fontFamily="monospace">
                {n.label}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
};

export const WaveformRibbon: React.FC<{
  spec: WaveformRibbonSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = clamp01(progress);
  if (p <= 0.001 || spec.samples.length === 0) return null;
  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const count = spec.samples.length;
  const step = rect.width / count;
  const bw = Math.max(2, step * 0.62);
  const color = spec.color ?? '#00E5FF';
  const accent = spec.accentColor ?? '#FFD835';

  return (
    <svg width={viewport.width} height={viewport.height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
      {spec.samples.map((s, i) => {
        const active = i / count <= p;
        const amp = clamp01(s) * rect.height * (active ? 1 : 0.25);
        const x = rect.x + i * step;
        const y = rect.y + (rect.height - amp) / 2;
        return (
          <rect
            key={i}
            x={x}
            y={y}
            width={bw}
            height={Math.max(3, amp)}
            rx={2}
            fill={active ? (s > 0.78 ? accent : color) : 'rgba(255,255,255,0.16)'}
          />
        );
      })}
    </svg>
  );
};

export const SplitCompareGauge: React.FC<{
  spec: SplitCompareGaugeSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeOutCubic(clamp01(progress));
  if (p <= 0.001) return null;
  const rect = resolveRect(spec.rect, viewport, spec.normalized);
  const total = Math.max(1e-5, spec.leftValue + spec.rightValue);
  const leftRatio = (spec.leftValue / total) * p;
  const leftW = rect.width * leftRatio;
  const rightW = rect.width * p - leftW;
  const lc = spec.leftColor ?? '#FFD835';
  const rc = spec.rightColor ?? '#FF2E2E';

  return (
    <svg width={viewport.width} height={viewport.height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
      <rect x={rect.x} y={rect.y} width={rect.width} height={rect.height} rx={8} fill="rgba(15,23,42,0.8)" />
      <rect x={rect.x} y={rect.y} width={Math.max(0, leftW)} height={rect.height} rx={6} fill={lc} />
      <rect x={rect.x + leftW} y={rect.y} width={Math.max(0, rightW)} height={rect.height} rx={6} fill={rc} />
      {spec.leftLabel && (
        <text x={rect.x + 12} y={rect.y + rect.height * 0.68} fill="#0B0F17" fontSize={16} fontWeight={700} fontFamily="monospace">
          {spec.leftLabel}
        </text>
      )}
      {spec.rightLabel && (
        <text x={rect.x + rect.width - 12} y={rect.y + rect.height * 0.68} textAnchor="end" fill="#FFFFFF" fontSize={16} fontWeight={700} fontFamily="monospace">
          {spec.rightLabel}
        </text>
      )}
    </svg>
  );
};

export const StampImpactSeal: React.FC<{
  spec: StampImpactSealSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = clamp01(progress);
  if (p <= 0.001) return null;
  const c = resolvePoint(spec.center, viewport, spec.normalized);
  // Heavy spring-like slam overshoot then settle
  const slam = p < 0.35 ? 2.1 - (p / 0.35) * 1.2 : 0.9 + 0.1 * easeOutCubic((p - 0.35) / 0.65);
  const scale = slam * (spec.scale ?? 1);
  const color = spec.color ?? '#FF2E2E';
  const rot = spec.rotationDeg ?? -14;

  return (
    <div
      style={{
        position: 'absolute',
        left: c.x,
        top: c.y,
        transform: `translate(-50%, -50%) rotate(${rot}deg) scale(${scale.toFixed(3)})`,
        border: `5px solid ${color}`,
        borderRadius: 8,
        padding: '10px 26px',
        color,
        fontSize: 34,
        fontWeight: 900,
        letterSpacing: 5,
        fontFamily: 'monospace',
        backgroundColor: 'rgba(10,12,16,0.35)',
        opacity: clamp01(p * 3),
        pointerEvents: 'none',
      }}
    >
      {spec.text}
    </div>
  );
};

export const CalloutSpotlightMask: React.FC<{
  spec: CalloutSpotlightMaskSpec;
  viewport: ViewportSpec;
  progress: number;
}> = ({ spec, viewport, progress }) => {
  const p = easeInOutCubic(clamp01(progress));
  if (p <= 0.001) return null;
  const target = resolveRect(spec.target, viewport, spec.normalized);
  const dim = clamp01((spec.dimOpacity ?? 0.72) * p);
  const rim = spec.rimColor ?? '#FFD835';
  const maskId = `spotlight_mask_${spec.id}`;
  const cx = target.x + target.width / 2;
  const cy = target.y + target.height / 2;
  const rx = Math.max(target.width, target.height) / 2;

  return (
    <svg width={viewport.width} height={viewport.height} style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
      <defs>
        <mask id={maskId}>
          <rect x={0} y={0} width={viewport.width} height={viewport.height} fill="white" />
          {spec.shape === 'circle' ? (
            <circle cx={cx} cy={cy} r={rx} fill="black" />
          ) : (
            <rect x={target.x} y={target.y} width={target.width} height={target.height} rx={12} fill="black" />
          )}
        </mask>
      </defs>
      <rect x={0} y={0} width={viewport.width} height={viewport.height} fill={`rgba(5,7,11,${dim.toFixed(3)})`} mask={`url(#${maskId})`} />
      {spec.shape === 'circle' ? (
        <circle cx={cx} cy={cy} r={rx} fill="none" stroke={rim} strokeWidth={3} opacity={p} />
      ) : (
        <rect x={target.x} y={target.y} width={target.width} height={target.height} rx={12} fill="none" stroke={rim} strokeWidth={3} opacity={p} />
      )}
    </svg>
  );
};
