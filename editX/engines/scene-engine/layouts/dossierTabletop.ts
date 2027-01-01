import type { DossierTabletopLayoutConfig, LayoutSlots, ViewportSpec } from '../types';
import { clamp, Z_INDEX } from '../viewport';

export function computeDossierTabletopLayout(
  config: DossierTabletopLayoutConfig,
  viewport: ViewportSpec,
): LayoutSlots {
  const { width, height, safeZones } = viewport;
  const padRatio = clamp(config.cardPaddingRatio ?? 0.04, 0.02, 0.12);
  const bottomLimit = config.showCaption
    ? safeZones.subtitleKeepout.y - 24
    : safeZones.titleSafe.y + safeZones.titleSafe.height;

  const usableX = safeZones.titleSafe.x;
  const usableY = safeZones.titleSafe.y;
  const usableW = safeZones.titleSafe.width;
  const usableH = Math.max(200, bottomLimit - usableY);
  const padX = Math.round(usableW * padRatio);
  const padY = Math.round(usableH * padRatio);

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

  if (config.hasSecondaryDocument) {
    if (viewport.mode === '16:9') {
      const cardW = Math.round((usableW - padX * 3) * 0.5);
      const cardH = Math.round(usableH - padY * 2);
      slots.primary = {
        id: 'primary',
        x: usableX + padX,
        y: usableY + padY,
        width: cardW,
        height: cardH,
        zIndex: Z_INDEX.media + 2,
        borderRadius: 6,
        rotationDeg: config.primaryRotationDeg ?? -2.2,
        overflow: 'hidden',
        fitMode: 'contain',
      };
      slots.secondary = {
        id: 'secondary',
        x: usableX + padX * 2 + cardW,
        y: usableY + padY + 18,
        width: cardW,
        height: cardH - 18,
        zIndex: Z_INDEX.media + 1,
        borderRadius: 6,
        rotationDeg: config.secondaryRotationDeg ?? 2.6,
        overflow: 'hidden',
        fitMode: 'contain',
      };
    } else {
      const cardW = Math.round(usableW - padX * 2);
      const cardH = Math.round((usableH - padY * 3) * 0.5);
      slots.primary = {
        id: 'primary',
        x: usableX + padX,
        y: usableY + padY,
        width: cardW,
        height: cardH,
        zIndex: Z_INDEX.media + 2,
        borderRadius: 6,
        rotationDeg: config.primaryRotationDeg ?? -1.8,
        overflow: 'hidden',
        fitMode: 'contain',
      };
      slots.secondary = {
        id: 'secondary',
        x: usableX + padX,
        y: usableY + padY * 2 + cardH,
        width: cardW,
        height: cardH,
        zIndex: Z_INDEX.media + 1,
        borderRadius: 6,
        rotationDeg: config.secondaryRotationDeg ?? 2.1,
        overflow: 'hidden',
        fitMode: 'contain',
      };
    }
  } else {
    const targetW =
      viewport.mode === '16:9'
        ? Math.min(usableW - padX * 2, 1280)
        : usableW - padX * 2;
    const targetH = usableH - padY * 2;
    slots.primary = {
      id: 'primary',
      x: Math.round(usableX + (usableW - targetW) / 2),
      y: usableY + padY,
      width: Math.round(targetW),
      height: Math.round(targetH),
      zIndex: Z_INDEX.media + 2,
      borderRadius: 8,
      rotationDeg: config.primaryRotationDeg ?? -1.2,
      overflow: 'hidden',
      fitMode: 'contain',
    };
  }

  if (config.showLowerThird) {
    const ltWidth = viewport.mode === '9:16' ? usableW : 560;
    const ltHeight = 112;
    slots.lowerThird = {
      id: 'lowerThird',
      x: usableX,
      y: bottomLimit - ltHeight,
      width: ltWidth,
      height: ltHeight,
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
