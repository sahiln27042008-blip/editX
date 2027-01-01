/**
 * Layer 3 Compositor — Matte Layering & Depth Plane Types
 */

export type DepthPlaneRole = 'background' | 'behind-subject' | 'midground' | 'foreground' | 'hud';

export interface MatteMaskConfig {
  /** Source URL, frame sequence path, or canvas ref for alpha foreground cutout */
  src: string;
  /** Invert matte (false = white keeps foreground subject ON TOP of text) */
  invert?: boolean;
  /** Soft edge feathering in px to prevent harsh cutout halos */
  featherPx?: number;
  /** Optional luminance threshold when using luma matte instead of alpha matte */
  lumaThreshold?: number;
}

export interface CompositeLayer {
  id: string;
  kind: 'video-bg' | 'text' | 'subject-matte' | 'particles' | 'hud';
  /** World-space Z depth (negative = further behind camera plane, 0 = focus plane, positive = closer) */
  zDepth: number;
  plane: DepthPlaneRole;
  matte?: MatteMaskConfig;
  opacity: number;
  blendMode?: string;
}

export interface ParallaxProjection {
  /** Final screen-space offset X in px after camera parallax */
  screenX: number;
  /** Final screen-space offset Y in px after camera parallax */
  screenY: number;
  /** Physically consistent scale factor from focal length & Z depth */
  scaleFactor: number;
  /** Subtle depth-of-field blur suggestion when away from focus plane */
  dofBlurPx: number;
  /** Effective draw order */
  zOrder: number;
}
