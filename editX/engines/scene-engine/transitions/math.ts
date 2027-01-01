import type { CSSProperties } from 'react';
import type { TransitionSpec, VelocityVector } from '../types';
import { clamp01, easeInOutCubic, easeOutCubic, easeOutExpo } from '../viewport';
import { resolveTransitionCompiler } from './registry';

export interface BlurFilterMeta {
  id: string;
  stdDeviationX: number;
  stdDeviationY: number;
}

export interface DisplacementFilterMeta {
  id: string;
  scale: number;
  baseFrequency: number;
  seed: number;
}

export interface TransitionStyleOutput {
  containerStyle: CSSProperties;
  overlayStyle?: CSSProperties;
  edgeStyle?: CSSProperties;
  svgBlur?: BlurFilterMeta;
  svgDisplacement?: DisplacementFilterMeta;
  stutterFrameStep?: number;
  velocityCarry?: VelocityVector;
}

/** Deterministic pseudo-random helper (no Math.random()). */
function hash01(seed: number, idx: number): number {
  let x = ((seed | 0) * 374761393 + (idx | 0) * 668265263) | 0;
  x = Math.imul(x ^ (x >>> 13), 1274126177);
  return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
}

/**
 * Computes deterministic velocity-carry handshake vector so a sibling camera/
 * engine can inherit momentum seamlessly at final assembly time.
 */
export function resolveVelocityCarry(
  spec: TransitionSpec | undefined,
  progress: number,
): VelocityVector | null {
  if (!spec) return null;
  const decay = 1 - clamp01(progress);
  if (spec.type === 'whip_wipe' && spec.velocityCarry) {
    return {
      vx: spec.velocityCarry.vx * decay,
      vy: spec.velocityCarry.vy * decay,
      scaleVel: spec.velocityCarry.scaleVel * decay,
    };
  }
  if (spec.type === 'zoom_through') {
    const base = spec.velocityCarry ?? { vx: 0, vy: 0, scaleVel: 0.42 };
    return {
      vx: base.vx * decay,
      vy: base.vy * decay,
      scaleVel: base.scaleVel * decay,
    };
  }
  if (
    spec.type === 'portal_mask_morph' ||
    spec.type === 'prism_split_kaleido' ||
    spec.type === 'ripple_shockwave'
  ) {
    const defaultVel: VelocityVector =
      spec.type === 'prism_split_kaleido'
        ? { vx: 0.18, vy: 0.08, scaleVel: 0.12 }
        : { vx: 0, vy: 0, scaleVel: 0.28 };
    const base = spec.velocityCarry ?? defaultVel;
    return {
      vx: base.vx * decay,
      vy: base.vy * decay,
      scaleVel: base.scaleVel * decay,
    };
  }
  return null;
}

/**
 * Pure frame-accurate transition math for ALL Tier 1 + Tier 2 + Tier 3 + Tier 4 transitions.
 * Strictly inside scene-engine/transitions/ territory.
 */
export function computeTransitionStyle(
  spec: TransitionSpec | undefined,
  progress: number,
  role: 'in' | 'out',
): TransitionStyleOutput {
  if (!spec || spec.type === 'hard_cut' || spec.type === 'j_l_cut') {
    return { containerStyle: {} };
  }

  // Dynamic Registry + Composable Factory DSL (Tier 5 + custom_pipeline + infinite user presets)
  const registered = resolveTransitionCompiler(spec.type);
  if (registered) {
    return registered(spec, progress, role);
  }

  const raw = clamp01(progress);

  /* -------------------------- Tier 1 Transitions -------------------------- */
  if (spec.type === 'cross_dissolve') {
    const p = spec.easing === 'linear' ? raw : easeInOutCubic(raw);
    return {
      containerStyle: { opacity: role === 'in' ? p : 1 - p },
    };
  }

  if (spec.type === 'whip_wipe') {
    const p = easeOutCubic(raw);
    const pct = role === 'in' ? (1 - p) * 100 : p * 100;
    let clipPath = `inset(0 ${pct}% 0 0)`;

    switch (spec.direction) {
      case 'left':
        clipPath = role === 'in' ? `inset(0 ${pct}% 0 0)` : `inset(0 0 0 ${pct}%)`;
        break;
      case 'right':
        clipPath = role === 'in' ? `inset(0 0 0 ${pct}%)` : `inset(0 ${pct}% 0 0)`;
        break;
      case 'up':
        clipPath = role === 'in' ? `inset(${pct}% 0 0 0)` : `inset(0 0 ${pct}% 0)`;
        break;
      case 'down':
        clipPath = role === 'in' ? `inset(0 0 ${pct}% 0)` : `inset(${pct}% 0 0 0)`;
        break;
    }

    const edgeW = spec.edgeWidthPx ?? 4;
    const edgeColor = spec.edgeColor ?? '#FFD835';
    const isH = spec.direction === 'left' || spec.direction === 'right';

    return {
      containerStyle: { clipPath },
      velocityCarry: resolveVelocityCarry(spec, raw) ?? undefined,
      edgeStyle:
        raw > 0 && raw < 1 && role === 'in'
          ? {
              position: 'absolute',
              backgroundColor: edgeColor,
              boxShadow: `0 0 18px ${edgeColor}`,
              pointerEvents: 'none',
              ...(isH
                ? {
                    top: 0,
                    bottom: 0,
                    width: edgeW,
                    left: spec.direction === 'left' ? `${p * 100}%` : `${(1 - p) * 100}%`,
                  }
                : {
                    left: 0,
                    right: 0,
                    height: edgeW,
                    top: spec.direction === 'up' ? `${(1 - p) * 100}%` : `${p * 100}%`,
                  }),
            }
          : undefined,
    };
  }

  if (spec.type === 'flash_hit') {
    const peak = clamp01(spec.peakOpacity ?? 0.92);
    const intensity =
      raw <= 0.2
        ? (raw / 0.2) * peak
        : Math.pow(1 - (raw - 0.2) / 0.8, 2.2) * peak;

    return {
      containerStyle: {},
      overlayStyle:
        raw > 0 && raw < 1
          ? {
              position: 'absolute',
              inset: 0,
              backgroundColor: spec.color ?? '#FFFFFF',
              opacity: intensity,
              mixBlendMode: spec.blendMode ?? 'screen',
              pointerEvents: 'none',
            }
          : undefined,
    };
  }

  if (spec.type === 'hold_frame') {
    const scale = 1 + ((spec.microZoomScale ?? 1.04) - 1) * easeOutCubic(raw);
    const desat = clamp01((spec.desaturate ?? 0.35) * raw);
    return {
      containerStyle: {
        transform: `scale(${scale.toFixed(4)})`,
        filter: desat > 0 ? `saturate(${(1 - desat).toFixed(3)})` : undefined,
      },
    };
  }

  /* -------------------------- Tier 2 Transitions -------------------------- */
  if (spec.type === 'dip_to_color') {
    const color = spec.color ?? '#000000';
    const opacity = role === 'out' ? easeInOutCubic(raw) : 1 - easeInOutCubic(raw);
    return {
      containerStyle: {},
      overlayStyle:
        opacity > 0.001
          ? {
              position: 'absolute',
              inset: 0,
              backgroundColor: color,
              opacity,
              pointerEvents: 'none',
            }
          : undefined,
    };
  }

  if (spec.type === 'whip_pan_blur') {
    const p = easeOutCubic(raw);
    const travel = (spec.slideDistanceRatio ?? 0.35) * 100;
    const maxBlur = spec.maxBlurPx ?? 34;
    const blur = Math.sin(raw * Math.PI) * maxBlur;
    const isH = spec.direction === 'left' || spec.direction === 'right';
    const sign = spec.direction === 'left' || spec.direction === 'up' ? -1 : 1;
    const offsetPct = role === 'in' ? (1 - p) * -sign * travel : p * sign * travel;
    const filterId = `whip_blur_${role}`;

    return {
      containerStyle: {
        transform: isH
          ? `translate3d(${offsetPct.toFixed(2)}%, 0, 0)`
          : `translate3d(0, ${offsetPct.toFixed(2)}%, 0)`,
        opacity: role === 'in' ? clamp01(p * 1.4) : clamp01(1 - p * 1.15),
        filter: blur > 0.5 ? `url(#${filterId})` : undefined,
      },
      svgBlur:
        blur > 0.5
          ? {
              id: filterId,
              stdDeviationX: isH ? blur : 0,
              stdDeviationY: isH ? 0 : blur,
            }
          : undefined,
    };
  }

  if (spec.type === 'iris_reveal') {
    const p = easeInOutCubic(raw);
    const cx = clamp01(spec.center?.x ?? 0.5) * 100;
    const cy = clamp01(spec.center?.y ?? 0.5) * 100;
    const mode = spec.mode ?? (role === 'in' ? 'open' : 'close');
    const radiusPct = mode === 'open' ? p * 142 : (1 - p) * 142;

    return {
      containerStyle: {
        clipPath: `circle(${radiusPct.toFixed(2)}% at ${cx.toFixed(1)}% ${cy.toFixed(1)}%)`,
      },
    };
  }

  if (spec.type === 'diagonal_wipe') {
    const p = easeOutCubic(raw);
    const slant = (spec.slantRatio ?? 0.22) * 100;
    const isLTR = (spec.direction ?? 'left-to-right') === 'left-to-right';
    const sweep = p * (100 + slant) - slant;
    const edgePct = Math.max(0, Math.min(100 + slant, sweep));
    const clipPath = isLTR
      ? `polygon(0% 0%, ${(edgePct + slant).toFixed(2)}% 0%, ${edgePct.toFixed(2)}% 100%, 0% 100%)`
      : `polygon(${(100 - edgePct).toFixed(2)}% 0%, 100% 0%, 100% 100%, ${(100 - edgePct - slant).toFixed(2)}% 100%)`;

    return {
      containerStyle: { clipPath: role === 'in' ? clipPath : undefined },
    };
  }

  if (spec.type === 'letterbox_bars') {
    return { containerStyle: {} };
  }

  if (spec.type === 'stutter_cut') {
    return {
      containerStyle: {},
      stutterFrameStep: Math.max(2, Math.round(spec.stepFrames ?? 3)),
    };
  }

  /* -------------------------- Tier 3 Transitions -------------------------- */
  if (spec.type === 'zoom_through') {
    const fx = clamp01(spec.focalPoint?.x ?? 0.5) * 100;
    const fy = clamp01(spec.focalPoint?.y ?? 0.5) * 100;
    const maxScale = spec.maxScale ?? 2.6;
    const p = easeOutExpo(raw);

    if (role === 'out') {
      const s = 1 + (maxScale - 1) * easeInOutCubic(raw);
      return {
        containerStyle: {
          transformOrigin: `${fx.toFixed(1)}% ${fy.toFixed(1)}%`,
          transform: `scale(${s.toFixed(3)})`,
          opacity: clamp01(1 - raw * 1.15),
        },
        velocityCarry: resolveVelocityCarry(spec, raw) ?? undefined,
      };
    }

    const sIn = 0.72 + 0.28 * p;
    return {
      containerStyle: {
        transformOrigin: `${fx.toFixed(1)}% ${fy.toFixed(1)}%`,
        transform: `scale(${sIn.toFixed(3)})`,
        opacity: clamp01(p * 1.35),
      },
      velocityCarry: resolveVelocityCarry(spec, raw) ?? undefined,
    };
  }

  if (spec.type === 'luma_matte_wipe') {
    const p = easeInOutCubic(raw);
    const soft = clamp01(spec.softness ?? 0.22) * 100;
    const head = p * (100 + soft) - soft;

    if (spec.matteSrc) {
      return {
        containerStyle: {
          WebkitMaskImage: `url(${spec.matteSrc})`,
          maskImage: `url(${spec.matteSrc})`,
          WebkitMaskSize: 'cover',
          maskSize: 'cover',
          opacity: role === 'in' ? clamp01(p * 1.2) : clamp01(1 - p),
        },
      };
    }

    const gradient =
      spec.preset === 'ink_bleed'
        ? `radial-gradient(circle at 50% 50%, #000 ${Math.max(0, head).toFixed(1)}%, transparent ${(head + soft).toFixed(1)}%)`
        : `linear-gradient(110deg, #000 ${Math.max(0, head).toFixed(1)}%, transparent ${(head + soft).toFixed(1)}%)`;

    return {
      containerStyle: {
        WebkitMaskImage: gradient,
        maskImage: gradient,
      },
    };
  }

  if (spec.type === 'light_leak_wipe') {
    const p = easeInOutCubic(raw);
    const c1 = spec.color ?? '#FF8A2B';
    const c2 = spec.secondaryColor ?? '#FF2E2E';
    const peak = clamp01(spec.peakOpacity ?? 0.92);
    const envelope = Math.sin(raw * Math.PI) * peak;
    const xPct = (spec.direction ?? 'left-to-right') === 'left-to-right' ? p * 120 - 10 : 110 - p * 120;

    return {
      containerStyle: {
        opacity: role === 'in' ? (raw >= 0.45 ? 1 : 0) : (raw <= 0.55 ? 1 : 0),
      },
      overlayStyle:
        raw > 0 && raw < 1
          ? {
              position: 'absolute',
              inset: 0,
              background: `radial-gradient(ellipse 65% 120% at ${xPct.toFixed(1)}% 50%, ${c1} 0%, ${c2} 36%, transparent 74%)`,
              opacity: envelope,
              mixBlendMode: 'screen',
              pointerEvents: 'none',
            }
          : undefined,
    };
  }

  if (spec.type === 'glitch_smash') {
    const seed = spec.seed ?? 77;
    const step = Math.floor(raw * 8);
    const jitter = (hash01(seed, step) - 0.5) * 2;
    const maxShift = spec.maxShiftPx ?? 48;
    const dx = Math.sin(raw * Math.PI) * jitter * maxShift;
    const bandTop = Math.round(hash01(seed + 13, step) * 65);
    const bandBot = Math.round(bandTop + 14 + hash01(seed + 29, step) * 26);

    return {
      containerStyle: {
        transform: `translate3d(${dx.toFixed(1)}px, 0, 0)`,
        clipPath:
          raw > 0.08 && raw < 0.92
            ? `polygon(0% 0%, 100% 0%, 100% ${bandTop}%, 0% ${bandTop}%, 0% ${bandBot}%, 100% ${bandBot}%, 100% 100%, 0% 100%)`
            : undefined,
      },
      overlayStyle:
        raw > 0.1 && raw < 0.85
          ? {
              position: 'absolute',
              inset: 0,
              background: `linear-gradient(to bottom, transparent ${bandTop}%, rgba(255,46,46,0.35) ${bandTop}%, rgba(0,229,255,0.28) ${bandBot}%, transparent ${bandBot}%)`,
              mixBlendMode: 'screen',
              pointerEvents: 'none',
            }
          : undefined,
    };
  }

  if (spec.type === 'torn_paper_rip') {
    const p = easeOutCubic(raw);
    const seed = spec.seed ?? 19;
    const edge = p * 108 - 4;
    const teeth = 10;
    const verts: string[] = ['0% 0%'];
    for (let i = 0; i <= teeth; i++) {
      const y = (i / teeth) * 100;
      const jag = (hash01(seed, i) - 0.5) * 7.5;
      verts.push(`${clamp01((edge + jag) / 100) * 100}% ${y.toFixed(1)}%`);
    }
    verts.push('0% 100%');

    return {
      containerStyle: {
        clipPath: role === 'in' ? `polygon(${verts.join(', ')})` : undefined,
      },
    };
  }

  if (spec.type === 'venetian_shutter') {
    const bars = Math.max(2, Math.min(20, spec.bars ?? 8));
    const p = easeOutCubic(raw);
    const barSize = 100 / bars;
    const reveal = clamp01(p * 1.15) * barSize;
    const isH = (spec.orientation ?? 'vertical') === 'horizontal';
    const mask = isH
      ? `repeating-linear-gradient(to bottom, #000 0%, #000 ${reveal.toFixed(2)}%, transparent ${reveal.toFixed(2)}%, transparent ${barSize.toFixed(2)}%)`
      : `repeating-linear-gradient(to right, #000 0%, #000 ${reveal.toFixed(2)}%, transparent ${reveal.toFixed(2)}%, transparent ${barSize.toFixed(2)}%)`;

    return {
      containerStyle: {
        WebkitMaskImage: role === 'in' ? mask : undefined,
        maskImage: role === 'in' ? mask : undefined,
      },
    };
  }

  /* ----------------------- Tier 4 Ultra-Advanced -------------------------- */
  if (spec.type === 'portal_mask_morph') {
    const p = easeInOutCubic(raw);
    const cx = clamp01(spec.center?.x ?? 0.5) * 100;
    const cy = clamp01(spec.center?.y ?? 0.5) * 100;
    const sides = spec.shape === 'hexagon' ? 6 : 4;
    const radius = p * 145;
    const rotRad = ((spec.rotationDeg ?? 45) * (1 - p) * Math.PI) / 180;
    const verts: string[] = [];
    const ringPts = sides === 4 && spec.shape === 'rounded_rect' ? 12 : sides;
    for (let i = 0; i < ringPts; i++) {
      const a = (i / ringPts) * Math.PI * 2 + rotRad;
      const morph =
        spec.shape === 'rounded_rect'
          ? 1 - 0.14 * (1 - p) * Math.abs(Math.cos(4 * a))
          : 1;
      const x = cx + Math.cos(a) * radius * morph;
      const y = cy + Math.sin(a) * radius * morph;
      verts.push(`${x.toFixed(2)}% ${y.toFixed(2)}%`);
    }
    const rim = spec.rimColor ?? '#FFD835';
    return {
      containerStyle: {
        clipPath: role === 'in' ? `polygon(${verts.join(', ')})` : undefined,
      },
      edgeStyle:
        raw > 0.02 && raw < 0.96 && role === 'in'
          ? {
              position: 'absolute',
              inset: 0,
              background: `radial-gradient(circle at ${cx.toFixed(1)}% ${cy.toFixed(1)}%, transparent ${Math.max(0, radius * 0.72).toFixed(1)}%, ${rim} ${Math.max(0.5, radius * 0.74).toFixed(1)}%, transparent ${Math.max(1.2, radius * 0.78).toFixed(1)}%)`,
              opacity: Math.sin(raw * Math.PI) * 0.75,
              mixBlendMode: 'screen',
              pointerEvents: 'none',
            }
          : undefined,
      velocityCarry: resolveVelocityCarry(spec, raw) ?? undefined,
    };
  }

  if (spec.type === 'prism_split_kaleido') {
    const p = easeInOutCubic(raw);
    const pulse = Math.sin(raw * Math.PI);
    const spread = (spec.spreadRatio ?? 0.14) * 100 * pulse;
    const slices = Math.max(4, Math.min(10, spec.slices ?? 6));
    const sliceW = 100 / slices;
    const seamColor = spec.seamColor ?? '#00E5FF';
    const scale = 1 + 0.16 * pulse;
    const rotateDeg = pulse * 3.5 * (role === 'in' ? -1 : 1);

    return {
      containerStyle: {
        opacity: role === 'in' ? clamp01(p * 1.25) : clamp01(1 - p * 1.1),
        transform: `translate3d(${(role === 'in' ? -spread * 0.25 : spread * 0.25).toFixed(2)}%, 0, 0) scale(${scale.toFixed(3)}) rotate(${rotateDeg.toFixed(2)}deg)`,
      },
      overlayStyle:
        raw > 0.02 && raw < 0.98
          ? {
              position: 'absolute',
              inset: 0,
              background: `repeating-linear-gradient(125deg, transparent 0%, transparent ${(sliceW - 0.8).toFixed(2)}%, ${seamColor} ${sliceW.toFixed(2)}%)`,
              opacity: pulse * 0.45,
              mixBlendMode: 'screen',
              pointerEvents: 'none',
            }
          : undefined,
      velocityCarry: resolveVelocityCarry(spec, raw) ?? undefined,
    };
  }

  if (spec.type === 'pixel_mosaic_shatter') {
    const p = easeOutCubic(raw);
    const cols = Math.max(4, Math.min(24, spec.cols ?? 12));
    const rows = Math.max(3, Math.min(16, spec.rows ?? 7));
    const seed = spec.seed ?? 41;
    const tileW = 100 / cols;
    const tileH = 100 / rows;
    const rects: string[] = [];

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const wave =
          spec.waveDirection === 'radial'
            ? Math.hypot(c / cols - 0.5, r / rows - 0.5) / 0.72
            : spec.waveDirection === 'left-to-right'
              ? c / cols
              : (c / cols + r / rows) * 0.5;
        const jitter = (hash01(seed, r * cols + c) - 0.5) * 0.22;
        const threshold = clamp01(wave * 0.78 + jitter);
        if (p >= threshold) {
          rects.push(
            `M${(c * tileW).toFixed(1)},${(r * tileH).toFixed(1)}h${tileW.toFixed(1)}v${tileH.toFixed(1)}h-${tileW.toFixed(1)}z`,
          );
        }
      }
    }

    return {
      containerStyle: {
        opacity: role === 'in' ? clamp01(0.15 + p * 0.85) : clamp01(1 - p),
        transform:
          role === 'in'
            ? `scale(${(1.06 - 0.06 * p).toFixed(3)})`
            : `scale(${(1 + 0.04 * p).toFixed(3)})`,
      },
      overlayStyle:
        raw > 0.04 && raw < 0.94
          ? {
              position: 'absolute',
              inset: 0,
              backgroundImage: `linear-gradient(to right, rgba(255,216,53,0.18) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,216,53,0.18) 1px, transparent 1px)`,
              backgroundSize: `${tileW.toFixed(2)}% ${tileH.toFixed(2)}%`,
              opacity: Math.sin(raw * Math.PI) * 0.85,
              pointerEvents: 'none',
            }
          : undefined,
    };
  }

  if (spec.type === 'ripple_shockwave') {
    const p = easeOutCubic(raw);
    const pulse = Math.sin(raw * Math.PI);
    const cx = clamp01(spec.center?.x ?? 0.5) * 100;
    const cy = clamp01(spec.center?.y ?? 0.5) * 100;
    const scalePx = (spec.maxDisplacementPx ?? 36) * pulse;
    const filterId = `ripple_disp_${role}`;
    const ringRadius = p * 120;
    const ringColor = spec.ringColor ?? '#E8F7FF';

    return {
      containerStyle: {
        opacity: role === 'in' ? clamp01(p * 1.45) : clamp01(1 - p * 1.2),
        filter: scalePx > 0.5 ? `url(#${filterId})` : undefined,
      },
      svgDisplacement:
        scalePx > 0.5
          ? {
              id: filterId,
              scale: scalePx,
              baseFrequency: 0.015 + 0.025 * p,
              seed: 17,
            }
          : undefined,
      overlayStyle:
        raw > 0.02 && raw < 0.96
          ? {
              position: 'absolute',
              inset: 0,
              background: `radial-gradient(circle at ${cx.toFixed(1)}% ${cy.toFixed(1)}%, transparent ${Math.max(0, ringRadius - 6).toFixed(1)}%, ${ringColor} ${ringRadius.toFixed(1)}%, transparent ${(ringRadius + 5).toFixed(1)}%)`,
              opacity: pulse * 0.65,
              mixBlendMode: 'screen',
              pointerEvents: 'none',
            }
          : undefined,
      velocityCarry: resolveVelocityCarry(spec, raw) ?? undefined,
    };
  }

  if (spec.type === 'page_peel_curl') {
    const p = easeInOutCubic(raw);
    const sweep = p * 140;
    const corner = spec.corner ?? 'bottom-right';
    const underside = spec.undersideColor ?? '#E5E7EB';
    let clipPath = `polygon(0% 0%, 100% 0%, 100% ${(100 - sweep).toFixed(1)}%, ${(100 - sweep).toFixed(1)}% 100%, 0% 100%)`;
    if (corner === 'top-right') {
      clipPath = `polygon(0% 0%, ${(100 - sweep).toFixed(1)}% 0%, 100% ${sweep.toFixed(1)}%, 100% 100%, 0% 100%)`;
    } else if (corner === 'top-left') {
      clipPath = `polygon(${sweep.toFixed(1)}% 0%, 100% 0%, 100% 100%, 0% 100%, 0% ${sweep.toFixed(1)}%)`;
    } else if (corner === 'bottom-left') {
      clipPath = `polygon(0% 0%, 100% 0%, 100% 100%, ${sweep.toFixed(1)}% 100%, 0% ${(100 - sweep).toFixed(1)}%)`;
    }
    const bandPct = clamp01(1 - p) * 100;
    return {
      containerStyle: {
        clipPath: role === 'out' ? clipPath : undefined,
      },
      overlayStyle:
        raw > 0.02 && raw < 0.96 && role === 'out'
          ? {
              position: 'absolute',
              inset: 0,
              background: `linear-gradient(135deg, transparent ${Math.max(0, bandPct - 12).toFixed(1)}%, ${underside} ${bandPct.toFixed(1)}%, rgba(0,0,0,0.48) ${Math.min(100, bandPct + 8).toFixed(1)}%, transparent ${Math.min(100, bandPct + 18).toFixed(1)}%)`,
              pointerEvents: 'none',
            }
          : undefined,
    };
  }

  if (spec.type === 'lens_aperture_blades') {
    const p = easeInOutCubic(raw);
    const blades = Math.max(6, Math.min(12, spec.blades ?? 8));
    const cx = clamp01(spec.center?.x ?? 0.5) * 100;
    const cy = clamp01(spec.center?.y ?? 0.5) * 100;
    const radius = role === 'in' ? p * 145 : (1 - p) * 145;
    const twistRad = ((spec.twistDeg ?? 55) * (1 - p) * Math.PI) / 180;
    const verts: string[] = [];
    for (let i = 0; i < blades; i++) {
      const a = (i / blades) * Math.PI * 2 + twistRad;
      verts.push(`${(cx + Math.cos(a) * radius).toFixed(2)}% ${(cy + Math.sin(a) * radius).toFixed(2)}%`);
    }
    const bevel = spec.bevelColor ?? '#C7D2DE';
    return {
      containerStyle: {
        clipPath: `polygon(${verts.join(', ')})`,
      },
      edgeStyle:
        raw > 0.03 && raw < 0.97
          ? {
              position: 'absolute',
              inset: 0,
              background: `radial-gradient(circle at ${cx.toFixed(1)}% ${cy.toFixed(1)}%, transparent ${Math.max(0, radius * 0.68).toFixed(1)}%, ${bevel} ${Math.max(0.4, radius * 0.70).toFixed(1)}%, transparent ${Math.max(1.0, radius * 0.73).toFixed(1)}%)`,
              opacity: Math.sin(raw * Math.PI) * 0.6,
              pointerEvents: 'none',
            }
          : undefined,
    };
  }

  return { containerStyle: {} };
}
