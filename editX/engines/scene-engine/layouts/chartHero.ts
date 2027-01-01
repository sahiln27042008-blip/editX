import type { ChartHeroLayoutConfig, LayoutSlots, ViewportSpec } from '../types';
import { Z_INDEX } from '../viewport';

export function computeChartHeroLayout(
  config: ChartHeroLayoutConfig,
  viewport: ViewportSpec,
): LayoutSlots {
  const { width, height, safeZones } = viewport;
  const headerH = config.showHeader === false ? 0 : viewport.mode === '16:9' ? 110 : 140;
  const citationH = config.showCitation === false ? 0 : 48;
  const gap = 20;

  const bottomLimit = config.showCaption
    ? safeZones.subtitleKeepout.y - gap
    : safeZones.titleSafe.y + safeZones.titleSafe.height;

  const chartY = safeZones.titleSafe.y + (headerH > 0 ? headerH + gap : 0);
  const chartH = Math.max(240, bottomLimit - chartY - (citationH > 0 ? citationH + gap : 0));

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
      x: safeZones.titleSafe.x,
      y: chartY,
      width: safeZones.titleSafe.width,
      height: chartH,
      zIndex: Z_INDEX.media,
      borderRadius: 12,
      overflow: 'hidden',
    },
  };

  if (headerH > 0) {
    slots.overlay = {
      id: 'overlay',
      x: safeZones.titleSafe.x,
      y: safeZones.titleSafe.y,
      width: safeZones.titleSafe.width,
      height: headerH,
      zIndex: Z_INDEX.text,
      overflow: 'visible',
    };
  }

  if (citationH > 0) {
    slots.citation = {
      id: 'citation',
      x: safeZones.titleSafe.x,
      y: chartY + chartH + gap,
      width: safeZones.titleSafe.width,
      height: citationH,
      zIndex: Z_INDEX.text,
      overflow: 'visible',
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
