/**
 * Layer 3 Compositor — Camera Parallax Planes (Physically Consistent Z-Depth)
 */

import { clamp } from '../math';
import type { CameraState } from '../camera/types';
import type { ParallaxProjection } from './types';

/**
 * Projects a world-space point (x, y, zDepth) through a 2.5D camera rig using
 * pinhole perspective projection so background labels, midground subjects,
 * and foreground dust shift at physically consistent parallax speeds.
 */
export function projectParallaxPlane(
  worldX: number,
  worldY: number,
  zDepth: number,
  camera: CameraState
): ParallaxProjection {
  const focalLength = Math.max(100, camera.focalLengthPx);
  // Relative depth from camera lens; positive distance ahead of lens
  const relZ = Math.max(50, focalLength - (zDepth - camera.z));
  const perspective = focalLength / relZ;

  // Parallax shifts scale with perspective ratio relative to focus plane
  const dx = worldX - camera.x;
  const dy = worldY - camera.y;
  const screenX = dx * perspective * camera.zoom;
  const screenY = dy * perspective * camera.zoom;

  // Distance from active focus plane drives optional subtle rack-focus DoF blur
  const focusDist = Math.abs(zDepth - camera.focusZ);
  const dofBlurPx =
    camera.dofAperture > 0
      ? clamp((focusDist / focalLength) * camera.dofAperture * 18, 0, 14)
      : 0;

  return {
    screenX,
    screenY,
    scaleFactor: perspective * camera.zoom,
    dofBlurPx,
    zOrder: Math.round(zDepth * 10),
  };
}
