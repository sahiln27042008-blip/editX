import type { CSSProperties } from 'react';
import type {
  FilterAtom,
  MaskAtom,
  OverlayAtom,
  TransformAtom,
  TransitionCurveId,
} from '../types';
import { clamp01, easeInOutCubic, easeOutCubic, easeOutExpo } from '../viewport';

/** Deterministic pseudo-random helper (no Math.random()). */
export function hash01(seed: number, idx: number): number {
  let x = ((seed | 0) * 374761393 + (idx | 0) * 668265263) | 0;
  x = Math.imul(x ^ (x >>> 13), 1274126177);
  return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
}

export function applyCurve(
  raw: number,
  curve: TransitionCurveId = 'easeInOutCubic',
  quantizeSteps = 6,
): number {
  const t = clamp01(raw);
  switch (curve) {
    case 'linear':
      return t;
    case 'easeOutCubic':
      return easeOutCubic(t);
    case 'easeOutExpo':
      return easeOutExpo(t);
    case 'pulse_sin':
      return Math.sin(t * Math.PI);
    case 'quantize_step':
      return Math.floor(t * Math.max(2, quantizeSteps)) / Math.max(2, quantizeSteps);
    case 'easeInOutCubic':
    default:
      return easeInOutCubic(t);
  }
}

export function compileMaskAtom(
  mask: MaskAtom | undefined,
  p: number,
  role: 'in' | 'out',
): CSSProperties {
  if (!mask || mask.kind === 'none') return {};

  switch (mask.kind) {
    case 'inset': {
      const pct = role === 'in' ? (1 - p) * 100 : p * 100;
      switch (mask.direction) {
        case 'left':
          return { clipPath: role === 'in' ? `inset(0 ${pct.toFixed(2)}% 0 0)` : `inset(0 0 0 ${pct.toFixed(2)}%)` };
        case 'right':
          return { clipPath: role === 'in' ? `inset(0 0 0 ${pct.toFixed(2)}%)` : `inset(0 ${pct.toFixed(2)}% 0 0)` };
        case 'up':
          return { clipPath: role === 'in' ? `inset(${pct.toFixed(2)}% 0 0 0)` : `inset(0 0 ${pct.toFixed(2)}% 0)` };
        case 'down':
          return { clipPath: role === 'in' ? `inset(0 0 ${pct.toFixed(2)}% 0)` : `inset(${pct.toFixed(2)}% 0 0 0)` };
      }
    }
    case 'circle': {
      const cx = clamp01(mask.center?.x ?? 0.5) * 100;
      const cy = clamp01(mask.center?.y ?? 0.5) * 100;
      const maxR = mask.maxRadiusPct ?? 145;
      const mode = mask.mode ?? (role === 'in' ? 'open' : 'close');
      const r = mode === 'open' ? p * maxR : (1 - p) * maxR;
      return { clipPath: `circle(${r.toFixed(2)}% at ${cx.toFixed(1)}% ${cy.toFixed(1)}%)` };
    }
    case 'polygon': {
      const sides = Math.max(3, Math.min(16, mask.sides));
      const cx = clamp01(mask.center?.x ?? 0.5) * 100;
      const cy = clamp01(mask.center?.y ?? 0.5) * 100;
      const radius = role === 'in' ? p * 148 : (1 - p) * 148;
      const rot =
        ((mask.rotationDeg ?? 0) + (mask.twistDeg ?? 0) * (1 - p)) * (Math.PI / 180);
      const pts: string[] = [];
      const steps = mask.morphRounded ? Math.max(12, sides * 3) : sides;
      for (let i = 0; i < steps; i++) {
        const a = (i / steps) * Math.PI * 2 + rot;
        const morph = mask.morphRounded
          ? 1 - 0.14 * (1 - p) * Math.abs(Math.cos(sides * a))
          : 1;
        pts.push(
          `${(cx + Math.cos(a) * radius * morph).toFixed(2)}% ${(cy + Math.sin(a) * radius * morph).toFixed(2)}%`,
        );
      }
      return { clipPath: `polygon(${pts.join(', ')})` };
    }
    case 'diagonal_blade': {
      const slant = (mask.slantRatio ?? 0.22) * 100;
      const isLTR = (mask.direction ?? 'left-to-right') === 'left-to-right';
      const sweep = p * (100 + slant) - slant;
      const edge = Math.max(0, Math.min(100 + slant, sweep));
      return {
        clipPath: isLTR
          ? `polygon(0% 0%, ${(edge + slant).toFixed(2)}% 0%, ${edge.toFixed(2)}% 100%, 0% 100%)`
          : `polygon(${(100 - edge).toFixed(2)}% 0%, 100% 0%, 100% 100%, ${(100 - edge - slant).toFixed(2)}% 100%)`,
      };
    }
    case 'radial_gradient': {
      const cx = clamp01(mask.center?.x ?? 0.5) * 100;
      const cy = clamp01(mask.center?.y ?? 0.5) * 100;
      const soft = clamp01(mask.softness ?? 0.22) * 100;
      const head = p * (115 + soft) - soft;
      const g = `radial-gradient(circle at ${cx.toFixed(1)}% ${cy.toFixed(1)}%, #000 ${Math.max(0, head).toFixed(1)}%, transparent ${(head + soft).toFixed(1)}%)`;
      return { WebkitMaskImage: g, maskImage: g };
    }
    case 'linear_gradient': {
      const angle = mask.angleDeg ?? 110;
      const soft = clamp01(mask.softness ?? 0.22) * 100;
      const head = p * (100 + soft) - soft;
      const g = `linear-gradient(${angle}deg, #000 ${Math.max(0, head).toFixed(1)}%, transparent ${(head + soft).toFixed(1)}%)`;
      return { WebkitMaskImage: g, maskImage: g };
    }
    case 'repeating_stripe': {
      const bars = Math.max(2, Math.min(24, mask.bars ?? 8));
      const barSize = 100 / bars;
      const reveal = clamp01(p * 1.15) * barSize;
      const dir = (mask.orientation ?? 'vertical') === 'horizontal' ? 'to bottom' : 'to right';
      const g = `repeating-linear-gradient(${dir}, #000 0%, #000 ${reveal.toFixed(2)}%, transparent ${reveal.toFixed(2)}%, transparent ${barSize.toFixed(2)}%)`;
      return { WebkitMaskImage: g, maskImage: g };
    }
    case 'torn_edge': {
      const seed = mask.seed ?? 19;
      const teeth = Math.max(4, mask.teeth ?? 12);
      const edge = p * 108 - 4;
      const verts: string[] = ['0% 0%'];
      for (let i = 0; i <= teeth; i++) {
        const y = (i / teeth) * 100;
        const jag = (hash01(seed, i) - 0.5) * 8.0;
        verts.push(`${(clamp01((edge + jag) / 100) * 100).toFixed(2)}% ${y.toFixed(1)}%`);
      }
      verts.push('0% 100%');
      return { clipPath: role === 'in' ? `polygon(${verts.join(', ')})` : undefined };
    }
    case 'external_matte':
      return {
        WebkitMaskImage: `url(${mask.matteSrc})`,
        maskImage: `url(${mask.matteSrc})`,
        WebkitMaskSize: 'cover',
        maskSize: 'cover',
      };
  }
}

export function compileTransformAtom(
  tf: TransformAtom | undefined,
  p: number,
  raw: number,
  role: 'in' | 'out',
): CSSProperties {
  if (!tf) return {};
  const pulse = Math.sin(raw * Math.PI);
  const parts: string[] = [];

  if (tf.translateXRatio || tf.translateYRatio) {
    const sign = role === 'in' ? 1 - p : p;
    const tx = (tf.translateXRatio ?? 0) * 100 * sign * (role === 'in' ? -1 : 1);
    const ty = (tf.translateYRatio ?? 0) * 100 * sign * (role === 'in' ? -1 : 1);
    parts.push(`translate3d(${tx.toFixed(2)}%, ${ty.toFixed(2)}%, 0)`);
  }
  if (tf.scaleFrom !== undefined || tf.scaleTo !== undefined) {
    const from = tf.scaleFrom ?? 1;
    const to = tf.scaleTo ?? 1;
    const s = from + (to - from) * p;
    parts.push(`scale(${s.toFixed(3)})`);
  }
  if (tf.rotateDeg) {
    const deg = tf.rotateDeg * (role === 'in' ? 1 - p : p);
    parts.push(`rotate(${deg.toFixed(2)}deg)`);
  }
  if (tf.skewXDeg) {
    parts.push(`skewX(${(tf.skewXDeg * pulse).toFixed(2)}deg)`);
  }

  const origin = tf.origin
    ? `${(clamp01(tf.origin.x) * 100).toFixed(1)}% ${(clamp01(tf.origin.y) * 100).toFixed(1)}%`
    : undefined;

  return {
    transform: parts.length > 0 ? parts.join(' ') : undefined,
    transformOrigin: origin,
  };
}

export function compileFilterAtom(
  flt: FilterAtom | undefined,
  p: number,
  raw: number,
  role: 'in' | 'out',
): {
  style: CSSProperties;
  svgBlur?: { id: string; stdDeviationX: number; stdDeviationY: number };
  svgDisplacement?: { id: string; scale: number; baseFrequency: number; seed: number };
} {
  if (!flt) return { style: {} };
  const pulse = Math.sin(raw * Math.PI);
  const style: CSSProperties = {};
  const filters: string[] = [];

  if (flt.opacityFrom !== undefined || flt.opacityTo !== undefined) {
    const a = flt.opacityFrom ?? (role === 'in' ? 0 : 1);
    const b = flt.opacityTo ?? (role === 'in' ? 1 : 0);
    style.opacity = clamp01(a + (b - a) * p);
  }
  if (flt.desaturate) {
    const sat = 1 - clamp01(flt.desaturate * pulse);
    filters.push(`saturate(${sat.toFixed(3)})`);
  }

  let svgBlur: { id: string; stdDeviationX: number; stdDeviationY: number } | undefined;
  if (flt.blurMaxPx && flt.blurMaxPx > 0.2) {
    const b = flt.blurMaxPx * pulse;
    if (b > 0.5) {
      const id = `atom_blur_${role}`;
      const axis = flt.blurAxis ?? 'x';
      svgBlur = {
        id,
        stdDeviationX: axis === 'y' ? 0 : b,
        stdDeviationY: axis === 'x' ? 0 : b,
      };
      filters.push(`url(#${id})`);
    }
  }

  let svgDisplacement:
    | { id: string; scale: number; baseFrequency: number; seed: number }
    | undefined;
  if (flt.displacementMaxPx && flt.displacementMaxPx > 0.2) {
    const sc = flt.displacementMaxPx * pulse;
    if (sc > 0.5) {
      const id = `atom_disp_${role}`;
      svgDisplacement = {
        id,
        scale: sc,
        baseFrequency: flt.displacementFreq ?? 0.02 + 0.02 * p,
        seed: flt.displacementSeed ?? 17,
      };
      filters.push(`url(#${id})`);
    }
  }

  if (filters.length > 0) style.filter = filters.join(' ');
  return { style, svgBlur, svgDisplacement };
}

export function compileOverlayAtom(
  ov: OverlayAtom,
  p: number,
  raw: number,
): CSSProperties | undefined {
  if (raw <= 0 || raw >= 1) return undefined;
  const pulse = Math.sin(raw * Math.PI);

  switch (ov.kind) {
    case 'solid_flash':
      return {
        position: 'absolute',
        inset: 0,
        backgroundColor: ov.color,
        opacity: pulse * clamp01(ov.peakOpacity ?? 0.85),
        mixBlendMode: ov.blendMode ?? 'screen',
        pointerEvents: 'none',
      };
    case 'flare_sweep': {
      const x = p * 120 - 10;
      const c2 = ov.secondaryColor ?? '#FF2E2E';
      return {
        position: 'absolute',
        inset: 0,
        background: `radial-gradient(ellipse 75% 42% at ${x.toFixed(1)}% 50%, ${ov.color} 0%, ${c2} 36%, transparent 72%)`,
        opacity: pulse * clamp01(ov.peakOpacity ?? 0.9),
        mixBlendMode: 'screen',
        pointerEvents: 'none',
      };
    }
    case 'rim_glow': {
      const cx = clamp01(ov.center?.x ?? 0.5) * 100;
      const cy = clamp01(ov.center?.y ?? 0.5) * 100;
      const r = p * 115;
      const w = ov.widthPct ?? 4;
      return {
        position: 'absolute',
        inset: 0,
        background: `radial-gradient(circle at ${cx.toFixed(1)}% ${cy.toFixed(1)}%, transparent ${Math.max(0, r - w).toFixed(1)}%, ${ov.color} ${r.toFixed(1)}%, transparent ${(r + w).toFixed(1)}%)`,
        opacity: pulse * clamp01(ov.peakOpacity ?? 0.78),
        mixBlendMode: 'screen',
        pointerEvents: 'none',
      };
    }
    case 'chromatic_band': {
      const seed = ov.seed ?? 77;
      const step = Math.floor(raw * 8);
      const top = Math.round(hash01(seed + 13, step) * 65);
      const bot = Math.round(top + 12 + hash01(seed + 29, step) * 24);
      const c1 = ov.primaryColor ?? 'rgba(255,46,46,0.38)';
      const c2 = ov.secondaryColor ?? 'rgba(0,229,255,0.34)';
      return {
        position: 'absolute',
        inset: 0,
        background: `linear-gradient(to bottom, transparent ${top}%, ${c1} ${top}%, ${c2} ${bot}%, transparent ${bot}%)`,
        mixBlendMode: 'screen',
        pointerEvents: 'none',
      };
    }
    case 'grid_wireframe': {
      const cols = Math.max(4, ov.cols ?? 12);
      const rows = Math.max(3, ov.rows ?? 7);
      const col = ov.color ?? 'rgba(255,216,53,0.28)';
      return {
        position: 'absolute',
        inset: 0,
        backgroundImage: `linear-gradient(to right, ${col} 1px, transparent 1px), linear-gradient(to bottom, ${col} 1px, transparent 1px)`,
        backgroundSize: `${(100 / cols).toFixed(2)}% ${(100 / rows).toFixed(2)}%`,
        opacity: pulse * clamp01(ov.peakOpacity ?? 0.85),
        pointerEvents: 'none',
      };
    }
    case 'curl_underside': {
      const band = clamp01(1 - p) * 100;
      const ang = ov.angleDeg ?? 135;
      return {
        position: 'absolute',
        inset: 0,
        background: `linear-gradient(${ang}deg, transparent ${Math.max(0, band - 10).toFixed(1)}%, ${ov.color ?? '#E5E7EB'} ${band.toFixed(1)}%, rgba(0,0,0,0.45) ${Math.min(100, band + 8).toFixed(1)}%, transparent ${Math.min(100, band + 18).toFixed(1)}%)`,
        pointerEvents: 'none',
      };
    }
    case 'scanline_pulse': {
      const steps = Math.max(6, ov.stepCount ?? 18);
      const col = ov.color ?? 'rgba(0,229,255,0.24)';
      return {
        position: 'absolute',
        inset: 0,
        backgroundImage: `repeating-linear-gradient(to bottom, ${col} 0%, ${col} 1.5px, transparent 1.5px, transparent ${(100 / steps).toFixed(2)}%)`,
        opacity: pulse * clamp01(ov.peakOpacity ?? 0.75),
        mixBlendMode: 'screen',
        pointerEvents: 'none',
      };
    }
  }
}
