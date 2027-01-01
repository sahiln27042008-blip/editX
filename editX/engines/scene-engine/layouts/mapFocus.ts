import type { LayoutSlots, MapFocusLayoutConfig, ViewportSpec } from '../types';
import { clamp, Z_INDEX } from '../viewport';

export function computeMapFocusLayout(
  config: MapFocusLayoutConfig,
  viewport: ViewportSpec,
): LayoutSlots {
  const { width, height, safeZones } = viewport;
  const panelSide = config.panelSide ?? (viewport.mode === '16:9' ? 'right' : 'bottom');
  const ratio = clamp(config.panelRatio ?? (panelSide === 'bottom' ? 0.28 : 0.30), 0.22, 0.42);
  const gutter = 24;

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

  if (panelSide === 'right' || panelSide === 'left') {
    const panelW = Math.round(safeZones.titleSafe.width * ratio);
    const panelH =
      config.showCaption
        ? safeZones.subtitleKeepout.y - safeZones.titleSafe.y - gutter
        : safeZones.titleSafe.height;
    const panelX =
      panelSide === 'right'
        ? safeZones.titleSafe.x + safeZones.titleSafe.width - panelW
        : safeZones.titleSafe.x;

    slots.secondary = {
      id: 'secondary',
      x: panelX,
      y: safeZones.titleSafe.y,
      width: panelW,
      height: panelH,
      zIndex: Z_INDEX.motionGraphics + 10,
      borderRadius: 10,
      overflow: 'hidden',
    };

    if (config.showLegend) {
      const legendX =
        panelSide === 'right'
          ? safeZones.titleSafe.x
          : panelX + panelW + gutter;
      const legendH = 110;
      const legendY =
        config.showCaption
          ? safeZones.subtitleKeepout.y - legendH - 12
          : safeZones.titleSafe.y + safeZones.titleSafe.height - legendH;
      slots.legend = {
        id: 'legend',
        x: legendX,
        y: legendY,
        width: 360,
        height: legendH,
        zIndex: Z_INDEX.text,
        borderRadius: 8,
        overflow: 'visible',
      };
    }
  } else {
    const bottomAnchor = config.showCaption
      ? safeZones.subtitleKeepout.y - gutter
      : safeZones.titleSafe.y + safeZones.titleSafe.height;
    const panelH = Math.round(safeZones.titleSafe.height * ratio);
    slots.secondary = {
      id: 'secondary',
      x: safeZones.titleSafe.x,
      y: bottomAnchor - panelH,
      width: safeZones.titleSafe.width,
      height: panelH,
      zIndex: Z_INDEX.motionGraphics + 10,
      borderRadius: 10,
      overflow: 'hidden',
    };

    if (config.showLegend) {
      slots.legend = {
        id: 'legend',
        x: safeZones.titleSafe.x,
        y: safeZones.titleSafe.y,
        width: Math.min(420, safeZones.titleSafe.width),
        height: 92,
        zIndex: Z_INDEX.text,
        borderRadius: 8,
        overflow: 'visible',
      };
    }
  }

  if (config.showCitation) {
    slots.citation = {
      id: 'citation',
      x: safeZones.titleSafe.x,
      y: safeZones.actionSafe.y,
      width: safeZones.titleSafe.width,
      height: 36,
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
