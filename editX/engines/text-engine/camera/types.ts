/**
 * Layer 3 Camera — 2.5D Rig, Keyframe & Planar Homography Types
 */

export interface Point2D {
  x: number;
  y: number;
}

/** 3x3 row-major perspective homography matrix */
export type HomographyMatrix3x3 = [
  number, number, number,
  number, number, number,
  number, number, number
];

export interface CameraState {
  x: number; // pan X in world px
  y: number; // pan Y in world px
  z: number; // dolly offset in px
  zoom: number; // 1.0 = neutral
  rotZDeg: number; // Dutch tilt / roll
  focalLengthPx: number; // e.g. 900..1400 (35mm–50mm cinema feel)
  focusZ: number; // active focal plane Z depth
  dofAperture: number; // 0 = everything sharp, 1 = shallow cinema DoF
  shakeX: number; // transient impact shake px
  shakeY: number;
}

export interface CameraKeyframe {
  timeMs: number;
  x?: number;
  y?: number;
  z?: number;
  zoom?: number;
  rotZDeg?: number;
  focusZ?: number;
}

export interface PlanarQuad {
  topLeft: Point2D;
  topRight: Point2D;
  bottomRight: Point2D;
  bottomLeft: Point2D;
}
