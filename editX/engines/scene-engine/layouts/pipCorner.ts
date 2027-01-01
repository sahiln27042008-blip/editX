import type { LayoutSlots, PipCornerLayoutConfig, ViewportSpec } from '../types';
import { clamp, Z_INDEX } from '../viewport';

export function computePipCornerLayout(
  config: PipCornerLayoutConfig,
  viewport: ViewportSpec,
): LayoutSlots {
  const { width, height, safeZones } = viewport;
  const corner = config.corner ?? 'bottom-right';
  const margin = Math.max(16, config.marginPx ?? 48);
  const scale = clamp(config.pipScale ?? (viewport.mode === '16:9' ? 0.27 : 0.38), 0.18, 0.45);

  const pipW = Math.round(width * scale);
  const pipH =
    viewport.mode === '16:9'
      ? Math.round(pipW * (9 / 16))
      : Math.round(pipW * (4 / 3));

  const isRight = corner.includes('right');
  const isBottom = corner.includes('bottom');

  const rawX = isRight ? width - margin - pipW : margin;
  let rawY = isBottom ? height - margin - pipH : margin;

  // Automatically clear subtitle keepout zone on bottom corners
  if (isBottom && config.showCaption !== false) {
    const keepoutTop = safeZones.subtitleKeepout.y - 24;
    rawY = Math.min(rawY, keepoutTop - pipH);
  }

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
    secondary: {
      id: 'secondary',
      x: Math.max(safeZones.actionSafe.x, rawX),
      y: Math.max(safeZones.actionSafe.y, rawY),
      width: pipW,
      height: pipH,
      zIndex: Z_INDEX.media + 20,
      borderRadius: 12,
      overflow: 'hidden',
      fitMode: 'cover',
    },
  };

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
