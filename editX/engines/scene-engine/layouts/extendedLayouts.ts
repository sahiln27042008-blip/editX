import type {
  BeforeAfterSliderLayoutConfig,
  BentoGridLayoutConfig,
  LayoutSlots,
  LetterboxFrameLayoutConfig,
  NewspaperClippingLayoutConfig,
  QuoteHeroLayoutConfig,
  SplitDiagonalLayoutConfig,
  TimelineTrackLayoutConfig,
  TripleStripLayoutConfig,
  TriptychAsymmetricLayoutConfig,
  ViewportSpec,
} from '../types';
import { Z_INDEX, clamp } from '../viewport';

/** Seeded deterministic PRNG (Mulberry32) so collage rotations never flicker. */
function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* --------------------- Tier 1 Completed Foundations ----------------------- */

export function computeLetterboxFrameLayout(
  config: LetterboxFrameLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const aspect = clamp(config.targetAspect ?? 2.39, 1.5, 3.0);
  const frameW = vp.width;
  const frameH = Math.min(vp.height, Math.round(frameW / aspect));
  const y = Math.round((vp.height - frameH) / 2);

  const slots: LayoutSlots = {
    background: {
      id: 'background',
      x: 0,
      y: 0,
      width: vp.width,
      height: vp.height,
      zIndex: Z_INDEX.background,
    },
    primary: {
      id: 'primary',
      x: 0,
      y,
      width: frameW,
      height: frameH,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    },
  };

  if (config.showHud !== false && y >= 48) {
    slots.hud = {
      id: 'hud',
      x: vp.safeZones.titleSafe.x,
      y: Math.max(12, Math.round(y * 0.28)),
      width: vp.safeZones.titleSafe.width,
      height: Math.max(28, y - 24),
      zIndex: Z_INDEX.motionGraphics,
    };
  }
  if (config.showCaption !== false) {
    slots.caption = {
      ...vp.safeZones.subtitleKeepout,
      id: 'caption',
      zIndex: Z_INDEX.text,
    };
  }
  return slots;
}

export function computeTripleStripLayout(
  config: TripleStripLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const orient = config.orientation ?? (vp.mode === '9:16' ? 'horizontal' : 'vertical');
  const gutter = Math.max(0, config.gutterPx ?? 12);
  const ts = vp.safeZones.actionSafe;

  const slots: LayoutSlots = {
    background: {
      id: 'background',
      x: 0,
      y: 0,
      width: vp.width,
      height: vp.height,
      zIndex: Z_INDEX.background,
    },
  };

  if (orient === 'vertical') {
    const colW = Math.floor((ts.width - gutter * 2) / 3);
    slots.primary = {
      id: 'primary',
      x: ts.x,
      y: ts.y,
      width: colW,
      height: ts.height,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
    slots.secondary = {
      id: 'secondary',
      x: ts.x + colW + gutter,
      y: ts.y,
      width: colW,
      height: ts.height,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
    slots.overlay = {
      id: 'overlay',
      x: ts.x + (colW + gutter) * 2,
      y: ts.y,
      width: ts.width - (colW + gutter) * 2,
      height: ts.height,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
  } else {
    const rowH = Math.floor((ts.height - gutter * 2) / 3);
    slots.primary = {
      id: 'primary',
      x: ts.x,
      y: ts.y,
      width: ts.width,
      height: rowH,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
    slots.secondary = {
      id: 'secondary',
      x: ts.x,
      y: ts.y + rowH + gutter,
      width: ts.width,
      height: rowH,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
    slots.overlay = {
      id: 'overlay',
      x: ts.x,
      y: ts.y + (rowH + gutter) * 2,
      width: ts.width,
      height: ts.height - (rowH + gutter) * 2,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
  }

  if (config.showCaption) {
    slots.caption = { ...vp.safeZones.subtitleKeepout, id: 'caption', zIndex: Z_INDEX.text };
  }
  return slots;
}

/* ------------------- Tier 2 Completed Editorial Layouts ------------------- */

export function computeQuoteHeroLayout(
  config: QuoteHeroLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const ts = vp.safeZones.titleSafe;
  const side = config.portraitSide ?? 'left';
  const ratio = clamp(config.portraitRatio ?? 0.38, 0.3, 0.48);
  const gap = 36;

  const slots: LayoutSlots = {
    background: { id: 'background', x: 0, y: 0, width: vp.width, height: vp.height, zIndex: Z_INDEX.background },
  };

  if (vp.mode === '9:16') {
    const pH = Math.round(ts.height * ratio);
    slots.primary = {
      id: 'primary',
      x: ts.x,
      y: ts.y,
      width: ts.width,
      height: pH,
      borderRadius: 16,
      overflow: 'hidden',
      zIndex: Z_INDEX.media,
      fitMode: 'cover',
    };
    slots.lowerThird = {
      id: 'lowerThird',
      x: ts.x,
      y: ts.y + pH + gap,
      width: ts.width,
      height: Math.max(160, vp.safeZones.subtitleKeepout.y - (ts.y + pH + gap) - 24),
      zIndex: Z_INDEX.text,
    };
  } else {
    const pW = Math.round(ts.width * ratio);
    const pX = side === 'left' ? ts.x : ts.x + ts.width - pW;
    const tX = side === 'left' ? ts.x + pW + gap : ts.x;
    const tW = ts.width - pW - gap;
    slots.primary = {
      id: 'primary',
      x: pX,
      y: ts.y,
      width: pW,
      height: ts.height,
      borderRadius: 16,
      overflow: 'hidden',
      zIndex: Z_INDEX.media,
      fitMode: 'cover',
    };
    slots.lowerThird = {
      id: 'lowerThird',
      x: tX,
      y: ts.y + Math.round(ts.height * 0.14),
      width: tW,
      height: Math.round(ts.height * 0.56),
      zIndex: Z_INDEX.text,
    };
  }

  if (config.showCitation !== false) {
    slots.citation = {
      id: 'citation',
      x: ts.x,
      y: ts.y + ts.height - 34,
      width: ts.width,
      height: 30,
      zIndex: Z_INDEX.text,
    };
  }
  if (config.showCaption) {
    slots.caption = { ...vp.safeZones.subtitleKeepout, id: 'caption', zIndex: Z_INDEX.text };
  }
  return slots;
}

export function computeBeforeAfterSliderLayout(
  config: BeforeAfterSliderLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const split = clamp(config.splitRatio ?? 0.5, 0.1, 0.9);
  const splitPct = (split * 100).toFixed(2);
  const divW = config.dividerWidthPx ?? 4;

  const slots: LayoutSlots = {
    background: { id: 'background', x: 0, y: 0, width: vp.width, height: vp.height, zIndex: Z_INDEX.background },
    primary: {
      id: 'primary',
      x: 0,
      y: 0,
      width: vp.width,
      height: vp.height,
      zIndex: Z_INDEX.media,
      clipPath: `inset(0 ${100 - Number(splitPct)}% 0 0)`,
      fitMode: 'cover',
    },
    secondary: {
      id: 'secondary',
      x: 0,
      y: 0,
      width: vp.width,
      height: vp.height,
      zIndex: Z_INDEX.media + 1,
      clipPath: `inset(0 0 0 ${splitPct}%)`,
      fitMode: 'cover',
    },
    hud: {
      id: 'hud',
      x: Math.round(vp.width * split - divW / 2),
      y: 0,
      width: divW,
      height: vp.height,
      zIndex: Z_INDEX.motionGraphics,
    },
  };
  if (config.showCaption) {
    slots.caption = { ...vp.safeZones.subtitleKeepout, id: 'caption', zIndex: Z_INDEX.text };
  }
  return slots;
}

export function computeTriptychAsymmetricLayout(
  config: TriptychAsymmetricLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const ts = vp.safeZones.actionSafe;
  const gap = Math.max(4, config.gutterPx ?? 14);
  const ratio = clamp(config.heroRatio ?? 0.62, 0.55, 0.72);
  const heroSide = config.heroSide ?? 'left';

  const slots: LayoutSlots = {
    background: { id: 'background', x: 0, y: 0, width: vp.width, height: vp.height, zIndex: Z_INDEX.background },
  };

  if (vp.mode === '9:16') {
    const heroH = Math.round(ts.height * ratio);
    const botH = ts.height - heroH - gap;
    const halfW = Math.floor((ts.width - gap) / 2);
    slots.primary = { id: 'primary', x: ts.x, y: ts.y, width: ts.width, height: heroH, borderRadius: 10, overflow: 'hidden', zIndex: Z_INDEX.media };
    slots.secondary = { id: 'secondary', x: ts.x, y: ts.y + heroH + gap, width: halfW, height: botH, borderRadius: 10, overflow: 'hidden', zIndex: Z_INDEX.media };
    slots.overlay = { id: 'overlay', x: ts.x + halfW + gap, y: ts.y + heroH + gap, width: ts.width - halfW - gap, height: botH, borderRadius: 10, overflow: 'hidden', zIndex: Z_INDEX.media };
  } else {
    const heroW = Math.round(ts.width * ratio);
    const sideW = ts.width - heroW - gap;
    const halfH = Math.floor((ts.height - gap) / 2);
    const heroX = heroSide === 'left' ? ts.x : ts.x + sideW + gap;
    const sideX = heroSide === 'left' ? ts.x + heroW + gap : ts.x;
    slots.primary = { id: 'primary', x: heroX, y: ts.y, width: heroW, height: ts.height, borderRadius: 10, overflow: 'hidden', zIndex: Z_INDEX.media };
    slots.secondary = { id: 'secondary', x: sideX, y: ts.y, width: sideW, height: halfH, borderRadius: 10, overflow: 'hidden', zIndex: Z_INDEX.media };
    slots.overlay = { id: 'overlay', x: sideX, y: ts.y + halfH + gap, width: sideW, height: ts.height - halfH - gap, borderRadius: 10, overflow: 'hidden', zIndex: Z_INDEX.media };
  }

  if (config.showCaption) {
    slots.caption = { ...vp.safeZones.subtitleKeepout, id: 'caption', zIndex: Z_INDEX.text };
  }
  return slots;
}

/* ---------------- Tier 3 Multi-Asset & Dynamic Layouts -------------------- */

export function computeTimelineTrackLayout(
  config: TimelineTrackLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const ts = vp.safeZones.titleSafe;
  const gap = Math.max(8, config.gutterPx ?? 16);
  const railH = 56;
  const railY = ts.y + Math.round((ts.height - railH) * 0.54);
  const topCardH = Math.max(120, railY - ts.y - gap * 2);

  const slots: LayoutSlots = {
    background: { id: 'background', x: 0, y: 0, width: vp.width, height: vp.height, zIndex: Z_INDEX.background },
    primary: {
      id: 'primary',
      x: ts.x,
      y: ts.y,
      width: Math.round(ts.width * 0.48),
      height: topCardH,
      borderRadius: 10,
      overflow: 'hidden',
      zIndex: Z_INDEX.media,
    },
    secondary: {
      id: 'secondary',
      x: ts.x + Math.round(ts.width * 0.52),
      y: ts.y,
      width: Math.round(ts.width * 0.48),
      height: topCardH,
      borderRadius: 10,
      overflow: 'hidden',
      zIndex: Z_INDEX.media,
    },
    hud: {
      id: 'hud',
      x: ts.x,
      y: railY,
      width: ts.width,
      height: railH,
      zIndex: Z_INDEX.motionGraphics,
    },
  };
  if (config.showCaption) {
    slots.caption = { ...vp.safeZones.subtitleKeepout, id: 'caption', zIndex: Z_INDEX.text };
  }
  return slots;
}

export function computeBentoGridLayout(
  config: BentoGridLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const ts = vp.safeZones.actionSafe;
  const gap = Math.max(6, config.gutterPx ?? 16);
  const rad = config.borderRadius ?? 18;
  const topVariant = config.variant === 'hero_top' || vp.mode === '9:16';

  const slots: LayoutSlots = {
    background: { id: 'background', x: 0, y: 0, width: vp.width, height: vp.height, zIndex: Z_INDEX.background },
  };

  if (topVariant) {
    const hTop = Math.round(ts.height * 0.54);
    const hBot = ts.height - hTop - gap;
    const wLeft = Math.round(ts.width * 0.56);
    slots.primary = { id: 'primary', x: ts.x, y: ts.y, width: ts.width, height: hTop, borderRadius: rad, overflow: 'hidden', zIndex: Z_INDEX.media };
    slots.secondary = { id: 'secondary', x: ts.x, y: ts.y + hTop + gap, width: wLeft, height: hBot, borderRadius: rad, overflow: 'hidden', zIndex: Z_INDEX.media };
    slots.overlay = { id: 'overlay', x: ts.x + wLeft + gap, y: ts.y + hTop + gap, width: ts.width - wLeft - gap, height: hBot, borderRadius: rad, overflow: 'hidden', zIndex: Z_INDEX.media };
  } else {
    const wHero = Math.round(ts.width * 0.58);
    const wRight = ts.width - wHero - gap;
    const hTop = Math.round(ts.height * 0.58);
    const hBot = ts.height - hTop - gap;
    slots.primary = { id: 'primary', x: ts.x, y: ts.y, width: wHero, height: ts.height, borderRadius: rad, overflow: 'hidden', zIndex: Z_INDEX.media };
    slots.secondary = { id: 'secondary', x: ts.x + wHero + gap, y: ts.y, width: wRight, height: hTop, borderRadius: rad, overflow: 'hidden', zIndex: Z_INDEX.media };
    slots.hud = { id: 'hud', x: ts.x + wHero + gap, y: ts.y + hTop + gap, width: wRight, height: hBot, borderRadius: rad, zIndex: Z_INDEX.motionGraphics };
  }

  if (config.showCaption) {
    slots.caption = { ...vp.safeZones.subtitleKeepout, id: 'caption', zIndex: Z_INDEX.text };
  }
  return slots;
}

export function computeSplitDiagonalLayout(
  config: SplitDiagonalLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const slant = clamp(config.slantRatio ?? 0.22, 0.12, 0.38) * 100;
  const topLeft = 50 + slant / 2;
  const botLeft = 50 - slant / 2;

  const slots: LayoutSlots = {
    background: { id: 'background', x: 0, y: 0, width: vp.width, height: vp.height, zIndex: Z_INDEX.background },
    primary: {
      id: 'primary',
      x: 0,
      y: 0,
      width: vp.width,
      height: vp.height,
      zIndex: Z_INDEX.media,
      clipPath: `polygon(0% 0%, ${topLeft.toFixed(1)}% 0%, ${botLeft.toFixed(1)}% 100%, 0% 100%)`,
      fitMode: 'cover',
    },
    secondary: {
      id: 'secondary',
      x: 0,
      y: 0,
      width: vp.width,
      height: vp.height,
      zIndex: Z_INDEX.media + 1,
      clipPath: `polygon(${topLeft.toFixed(1)}% 0%, 100% 0%, 100% 100%, ${botLeft.toFixed(1)}% 100%)`,
      fitMode: 'cover',
    },
  };
  if (config.showCaption) {
    slots.caption = { ...vp.safeZones.subtitleKeepout, id: 'caption', zIndex: Z_INDEX.text };
  }
  return slots;
}

export function computeNewspaperClippingLayout(
  config: NewspaperClippingLayoutConfig,
  vp: ViewportSpec,
): LayoutSlots {
  const rand = mulberry32(config.seed ?? 107);
  const ts = vp.safeZones.titleSafe;
  const r1 = (rand() - 0.5) * 6;
  const r2 = (rand() - 0.5) * 8;

  const slots: LayoutSlots = {
    background: { id: 'background', x: 0, y: 0, width: vp.width, height: vp.height, zIndex: Z_INDEX.background },
    primary: {
      id: 'primary',
      x: ts.x + Math.round(ts.width * 0.06),
      y: ts.y + Math.round(ts.height * 0.06),
      width: Math.round(ts.width * 0.62),
      height: Math.round(ts.height * 0.72),
      rotationDeg: Number(r1.toFixed(2)),
      borderRadius: 4,
      overflow: 'hidden',
      zIndex: Z_INDEX.media,
    },
    secondary: {
      id: 'secondary',
      x: ts.x + Math.round(ts.width * 0.44),
      y: ts.y + Math.round(ts.height * 0.24),
      width: Math.round(ts.width * 0.50),
      height: Math.round(ts.height * 0.60),
      rotationDeg: Number(r2.toFixed(2)),
      borderRadius: 4,
      overflow: 'hidden',
      zIndex: Z_INDEX.media + 1,
    },
  };
  if (config.showCitation !== false) {
    slots.citation = {
      id: 'citation',
      x: ts.x,
      y: ts.y + ts.height - 34,
      width: ts.width,
      height: 30,
      zIndex: Z_INDEX.text,
    };
  }
  if (config.showCaption) {
    slots.caption = { ...vp.safeZones.subtitleKeepout, id: 'caption', zIndex: Z_INDEX.text };
  }
  return slots;
}
