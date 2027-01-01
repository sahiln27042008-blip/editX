import type { FullBleedLayoutConfig, LayoutSlots, ViewportSpec } from '../types';
import { Z_INDEX } from '../viewport';

export function computeFullBleedLayout(
  config: FullBleedLayoutConfig,
  viewport: ViewportSpec,
): LayoutSlots {
  const { width, height, safeZones } = viewport;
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
    primary: {
      id: 'primary',
      x: 0,
      y: 0,
      width,
      height,
      zIndex: Z_INDEX.media,
      overflow: 'hidden',
      fitMode: 'cover',
    },
  };

  if (config.showHud) {
    slots.hud = {
      id: 'hud',
      x: safeZones.actionSafe.x,
      y: safeZones.actionSafe.y,
      width: safeZones.actionSafe.width,
      height: safeZones.actionSafe.height,
      zIndex: Z_INDEX.text,
      overflow: 'visible',
    };
  }

  if (config.showLowerThird) {
    const isVertical = viewport.mode === '9:16';
    const ltWidth = isVertical ? Math.round(safeZones.titleSafe.width * 0.92) : 640;
    const ltHeight = isVertical ? 140 : 120;
    const ltY = isVertical
      ? safeZones.subtitleKeepout.y - ltHeight - 28
      : safeZones.subtitleKeepout.y - ltHeight - 24;
    slots.lowerThird = {
      id: 'lowerThird',
      x: safeZones.titleSafe.x,
      y: ltY,
      width: ltWidth,
      height: ltHeight,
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
