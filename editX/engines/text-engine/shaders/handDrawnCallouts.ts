/**
 * Shader — Hand-Drawn SVG Callout Strokes (stroke-dashoffset live draw-on)
 *
 * Generates organic slightly-imperfect vector paths around any optical WorldRect:
 * underline, circle-loop, side brackets, or highlighter sweep.
 */

import { clamp, createSeededRandom } from '../math';
import type { WorldRect } from '../types';
import type { HandDrawnCalloutDescriptor, HandDrawnCalloutKind } from './types';

export interface CalloutOptions {
  strokeColor?: string;
  strokeWidthPx?: number;
  progress?: number; // 0..1 draw-on
  opacity?: number;
  paddingX?: number;
  paddingY?: number;
  seed?: number;
}

export function buildHandDrawnCallout(
  kind: HandDrawnCalloutKind,
  rect: WorldRect,
  options: CalloutOptions = {}
): HandDrawnCalloutDescriptor {
  const seed = options.seed ?? 701;
  const rand = createSeededRandom(seed);
  const px = options.paddingX ?? 16;
  const py = options.paddingY ?? 10;
  const j = () => (rand() * 2 - 1) * 3.5;

  const x0 = rect.x - px;
  const y0 = rect.y - py;
  const x1 = rect.x + rect.width + px;
  const y1 = rect.y + rect.height + py;
  const w = Math.max(10, x1 - x0);
  const h = Math.max(10, y1 - y0);

  let svgPathD = '';
  let pathLength = w;

  switch (kind) {
    case 'underline': {
      const y = rect.baselineY + 8;
      const mx = x0 + w * 0.52;
      svgPathD = `M ${(x0 + j()).toFixed(1)} ${(y + j()).toFixed(1)} Q ${mx.toFixed(1)} ${(y + 4 + j()).toFixed(1)} ${(x1 + j()).toFixed(1)} ${(y - 1 + j()).toFixed(1)}`;
      pathLength = w * 1.05;
      break;
    }
    case 'circle': {
      const cx = (x0 + x1) * 0.5;
      const cy = (y0 + y1) * 0.5;
      const rx = w * 0.56;
      const ry = h * 0.68;
      // Hand-drawn slightly overlapping oval loop
      svgPathD = [
        `M ${(cx - rx * 0.85).toFixed(1)} ${(cy - ry * 0.25).toFixed(1)}`,
        `C ${(cx - rx * 1.05).toFixed(1)} ${(cy - ry * 1.05).toFixed(1)} ${(cx + rx * 0.95).toFixed(1)} ${(cy - ry * 1.15).toFixed(1)} ${(cx + rx * 1.02).toFixed(1)} ${(cy - ry * 0.05).toFixed(1)}`,
        `C ${(cx + rx * 1.08).toFixed(1)} ${(cy + ry * 1.08).toFixed(1)} ${(cx - rx * 0.92).toFixed(1)} ${(cy + ry * 1.12).toFixed(1)} ${(cx - rx * 0.96).toFixed(1)} ${(cy + ry * 0.1).toFixed(1)}`,
        `C ${(cx - rx * 0.98).toFixed(1)} ${(cy - ry * 0.35).toFixed(1)} ${(cx - rx * 0.65).toFixed(1)} ${(cy - ry * 0.72).toFixed(1)} ${(cx - rx * 0.42).toFixed(1)} ${(cy - ry * 0.78).toFixed(1)}`,
      ].join(' ');
      pathLength = Math.PI * (3 * (rx + ry) - Math.sqrt((3 * rx + ry) * (rx + 3 * ry))) * 1.12;
      break;
    }
    case 'bracket': {
      const arm = Math.min(24, w * 0.18);
      svgPathD = `M ${(x0 + arm).toFixed(1)} ${y0.toFixed(1)} L ${x0.toFixed(1)} ${y0.toFixed(1)} L ${x0.toFixed(1)} ${y1.toFixed(1)} L ${(x0 + arm).toFixed(1)} ${y1.toFixed(1)} M ${(x1 - arm).toFixed(1)} ${y0.toFixed(1)} L ${x1.toFixed(1)} ${y0.toFixed(1)} L ${x1.toFixed(1)} ${y1.toFixed(1)} L ${(x1 - arm).toFixed(1)} ${y1.toFixed(1)}`;
      pathLength = (h + arm * 2) * 2;
      break;
    }
    case 'highlight-stroke': {
      const my = (y0 + y1) * 0.5;
      svgPathD = `M ${(x0 + j()).toFixed(1)} ${(my + j()).toFixed(1)} Q ${(x0 + w * 0.5).toFixed(1)} ${(my - 2 + j()).toFixed(1)} ${(x1 + j()).toFixed(1)} ${(my + j()).toFixed(1)}`;
      pathLength = w * 1.04;
      break;
    }
  }

  return {
    kind,
    svgPathD,
    strokeColor: options.strokeColor ?? '#F5C518',
    strokeWidthPx: options.strokeWidthPx ?? (kind === 'highlight-stroke' ? h * 0.92 : 3.5),
    progress: clamp(options.progress ?? 1, 0, 1),
    pathLength,
    opacity: clamp(options.opacity ?? 0.95, 0, 1),
    seed,
  };
}
