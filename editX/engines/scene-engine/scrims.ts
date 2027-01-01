import type { CSSProperties } from 'react';
import type {
  LayoutSlots,
  LuminanceHint,
  Rect,
  ScrimConfig,
  SlotId,
  ViewportSpec,
} from './types';
import { clamp01, Z_INDEX } from './viewport';

export interface ScrimSpec {
  id: string;
  slotId?: SlotId | 'edge_top' | 'edge_bottom' | 'edge_top_left' | 'edge_vignette';
  style: CSSProperties;
}

/**
 * Base scrim alpha multipliers derived from scene luminance metadata.
 * dark   -> subtle atmospheric separation only
 * mixed  -> balanced documentary contrast guard
 * bright -> aggressive legibility scrim so white/yellow/chrome type always pops
 */
export const LUMINANCE_SCRIM_STRENGTH: Readonly<Record<LuminanceHint, number>> = {
  dark: 0.24,
  mixed: 0.56,
  bright: 0.78,
};

export function resolveScrimStrength(
  luminance: LuminanceHint = 'mixed',
  override?: number,
): number {
  if (typeof override === 'number') return clamp01(override);
  return LUMINANCE_SCRIM_STRENGTH[luminance];
}

function rgbTriplet(hex?: string): string {
  if (!hex || !hex.startsWith('#')) return '7, 9, 11';
  const clean = hex.slice(1);
  if (clean.length !== 6) return '7, 9, 11';
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) return '7, 9, 11';
  return `${r}, ${g}, ${b}`;
}

/**
 * Computes a soft radial feather scrim centered on a specific slot rect.
 * Used behind lowerThird, citation, or hero corner titles without hard box edges.
 */
export function buildSlotFeatherScrim(
  slotId: SlotId,
  rect: Rect,
  strength: number,
  colorRgb: string,
  blurPx = 0,
): ScrimSpec {
  const padX = Math.max(80, Math.round(rect.width * 0.28));
  const padY = Math.max(60, Math.round(rect.height * 0.55));
  const x = rect.x - padX;
  const y = rect.y - padY;
  const w = rect.width + padX * 2;
  const h = rect.height + padY * 2;
  const a0 = clamp01(strength).toFixed(3);
  const a1 = clamp01(strength * 0.45).toFixed(3);

  return {
    id: `scrim_${slotId}`,
    slotId,
    style: {
      position: 'absolute',
      left: x,
      top: y,
      width: w,
      height: h,
      zIndex: Z_INDEX.atmosphere - 20,
      pointerEvents: 'none',
      background: `radial-gradient(ellipse at center, rgba(${colorRgb}, ${a0}) 0%, rgba(${colorRgb}, ${a1}) 48%, rgba(${colorRgb}, 0) 78%)`,
      backdropFilter: blurPx > 0 ? `blur(${blurPx}px)` : undefined,
    },
  };
}

/**
 * Computes deterministic directional & slot-scoped legibility scrims
 * for an entire scene based on its luminance hint and resolved layout slots.
 */
export function computeSceneScrims(
  slots: LayoutSlots,
  viewport: ViewportSpec,
  config?: ScrimConfig,
): ScrimSpec[] {
  if (config?.enabled === false) return [];

  const luminance = config?.luminance ?? 'mixed';
  const baseStrength = resolveScrimStrength(luminance, config?.strength);
  const colorRgb = rgbTriplet(config?.colorHex);
  const scrims: ScrimSpec[] = [];

  // 1. Optional directional edge scrims (e.g. bright sky / studio ceiling)
  if (config?.edgeTop) {
    const a = clamp01(baseStrength * 0.92).toFixed(3);
    scrims.push({
      id: 'scrim_edge_top',
      slotId: 'edge_top',
      style: {
        position: 'absolute',
        left: 0,
        top: 0,
        width: viewport.width,
        height: Math.round(viewport.height * 0.42),
        zIndex: Z_INDEX.atmosphere - 30,
        pointerEvents: 'none',
        background: `linear-gradient(to bottom, rgba(${colorRgb}, ${a}) 0%, rgba(${colorRgb}, ${(baseStrength * 0.4).toFixed(3)}) 52%, rgba(${colorRgb}, 0) 100%)`,
      },
    });
  }

  if (config?.edgeBottom) {
    const a = clamp01(baseStrength * 0.95).toFixed(3);
    scrims.push({
      id: 'scrim_edge_bottom',
      slotId: 'edge_bottom',
      style: {
        position: 'absolute',
        left: 0,
        bottom: 0,
        width: viewport.width,
        height: Math.round(viewport.height * 0.36),
        zIndex: Z_INDEX.atmosphere - 30,
        pointerEvents: 'none',
        background: `linear-gradient(to top, rgba(${colorRgb}, ${a}) 0%, rgba(${colorRgb}, ${(baseStrength * 0.4).toFixed(3)}) 54%, rgba(${colorRgb}, 0) 100%)`,
      },
    });
  }

  if (config?.edgeTopLeft) {
    const a = clamp01(baseStrength).toFixed(3);
    scrims.push({
      id: 'scrim_edge_top_left',
      slotId: 'edge_top_left',
      style: {
        position: 'absolute',
        left: 0,
        top: 0,
        width: Math.round(viewport.width * 0.62),
        height: Math.round(viewport.height * 0.56),
        zIndex: Z_INDEX.atmosphere - 25,
        pointerEvents: 'none',
        background: `radial-gradient(ellipse at 18% 20%, rgba(${colorRgb}, ${a}) 0%, rgba(${colorRgb}, ${(baseStrength * 0.5).toFixed(3)}) 45%, rgba(${colorRgb}, 0) 76%)`,
      },
    });
  }

  // 2. Automatic slot-scoped contrast scrims
  if (slots.lowerThird && config?.protectLowerThird !== false) {
    scrims.push(
      buildSlotFeatherScrim(
        'lowerThird',
        slots.lowerThird,
        baseStrength * 0.85,
        colorRgb,
        config?.backdropBlurPx ?? 0,
      ),
    );
  }

  if (slots.caption && config?.protectCaption !== false) {
    scrims.push(
      buildSlotFeatherScrim(
        'caption',
        slots.caption,
        Math.max(0.32, baseStrength * 0.9),
        colorRgb,
        0,
      ),
    );
  }

  if (slots.citation && config?.protectCitation !== false) {
    scrims.push(
      buildSlotFeatherScrim(
        'citation',
        slots.citation,
        baseStrength * 0.72,
        colorRgb,
        0,
      ),
    );
  }

  return scrims;
}

/**
 * Returns deterministic text-shadow string tailored to scene luminance.
 */
export function getContrastTextShadow(luminance: LuminanceHint = 'mixed'): string {
  switch (luminance) {
    case 'bright':
      return '0 2px 6px rgba(0,0,0,0.92), 0 8px 28px rgba(0,0,0,0.78)';
    case 'dark':
      return '0 4px 16px rgba(0,0,0,0.55)';
    case 'mixed':
    default:
      return '0 3px 10px rgba(0,0,0,0.78), 0 10px 26px rgba(0,0,0,0.52)';
  }
}
