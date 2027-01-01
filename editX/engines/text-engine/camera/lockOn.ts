/**
 * Layer 3 Camera — Automatic Word/Block Lock-On Framing
 */

import { clamp } from '../math';
import type { WorldRect } from '../types';
import type { CameraKeyframe } from './types';

/**
 * Generates a CameraKeyframe that smoothly centers and zooms onto any exact
 * optical WorldRect (e.g. a highlighted word like "SPEED" or "1,600 HP").
 */
export function createLockOnKeyframe(
  timeMs: number,
  target: WorldRect,
  viewportWidth: number,
  viewportHeight: number,
  fillRatio = 0.55,
  maxZoom = 2.4
): CameraKeyframe {
  const cx = target.x + target.width * 0.5 - viewportWidth * 0.5;
  const cy = target.y + target.height * 0.5 - viewportHeight * 0.5;
  const zoomX = (viewportWidth * fillRatio) / Math.max(20, target.width);
  const zoomY = (viewportHeight * fillRatio) / Math.max(20, target.height);
  const zoom = clamp(Math.min(zoomX, zoomY), 1.0, maxZoom);

  return { timeMs, x: cx, y: cy, zoom };
}
