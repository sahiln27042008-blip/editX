import type { LayoutSlots, Split5050LayoutConfig, ViewportSpec } from '../types';
import { clamp, Z_INDEX } from '../viewport';

export function computeSplit5050Layout(
  config: Split5050LayoutConfig,
  viewport: ViewportSpec,
): LayoutSlots {
  const { width, height, safeZones } = viewport;
  const orientation =
    config.orientation ?? (viewport.mode === '16:9' ? 'vertical' : 'horizontal');
  const ratio = clamp(config.ratio ?? 0.5, 0.3, 0.7);
  const gutter = Math.max(0, config.gutterPx ?? 8);

  const slots: LayoutSlots = {
    background: {
      id: 'background',
      x: 0,
      y: 0,
      width,
      height,
      zIndex: Z_INDEX.background,
      overflow: 'hidden',
    },
  };

  if (orientation === 'vertical') {
    const usableW = width - gutter;
    const primaryW = Math.round(usableW * ratio);
    const secondaryW = usableW - primaryW;

    slots.primary = {
      id: 'primary',
      x: 0,
      y: 0,
      width: primaryW,
      height,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
    slots.secondary = {
      id: 'secondary',
      x: primaryW + gutter,
      y: 0,
      width: secondaryW,
      height,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
  } else {
    const usableH = height - gutter;
    const primaryH = Math.round(usableH * ratio);
    const secondaryH = usableH - primaryH;

    slots.primary = {
      id: 'primary',
      x: 0,
      y: 0,
      width,
      height: primaryH,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
    slots.secondary = {
      id: 'secondary',
      x: 0,
      y: primaryH + gutter,
      width,
      height: secondaryH,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    };
  }

  if (config.showHud) {
    slots.hud = {
      id: 'hud',
      ...safeZones.actionSafe,
      zIndex: Z_INDEX.text,
      overflow: 'visible',
    };
  }

  if (config.showCaption) {
    slots.caption = {
      id: 'caption',
      ...safeZones.subtitleKeepout,
      zIndex: Z_INDEX.text + 10,
      overflow: 'visible',
    };
  }

  return slots;
}
