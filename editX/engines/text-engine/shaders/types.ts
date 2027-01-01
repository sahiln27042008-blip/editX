/**
 * Core Text Engine — Editorial Surface, Texture & Film Optics Types
 */

export interface FilmGrainConfig {
  enabled: boolean;
  /** 0..1 intensity (typical cinema value: 0.04..0.12) */
  intensity: number;
  /** Grain clump scale in px (1.0 = fine 35mm, 2.0 = gritty 16mm) */
  sizePx: number;
  /** True monochrome silver-halide grain vs. subtle color chroma grain */
  monochrome: boolean;
  seed: number;
}

export interface InkBleedConfig {
  enabled: boolean;
  /** SVG feTurbulence baseFrequency (e.g. 0.035..0.08) */
  frequency: number;
  numOctaves: number;
  /** SVG feDisplacementMap scale in px (0.8..3.5 for print imperfection) */
  displacementPx: number;
  /** Soft edge bleed blur in px */
  bleedBlurPx: number;
  /** Generated deterministic SVG filter ID */
  filterId: string;
}

export interface HalationConfig {
  enabled: boolean;
  /** Inner crisp warm bloom radius */
  innerRadiusPx: number;
  /** Outer red-amber film emulsion halation halo radius */
  outerRadiusPx: number;
  /** Outer halation tint (classic Kodak Vision3: '#FF3B1F' or gold '#F5A623') */
  tintColor: string;
  /** 0..1 overall strength */
  intensity: number;
}

export interface FrostedGlassPlateConfig {
  enabled: boolean;
  backdropBlurPx: number;
  tintColor: string;
  borderColor: string;
  borderWidthPx: number;
  borderRadiusPx: number;
  paddingX: number;
  paddingY: number;
  /** Subtle top hairline specular rim highlight */
  rimHighlight: boolean;
}

export type HandDrawnCalloutKind = 'underline' | 'circle' | 'bracket' | 'highlight-stroke';

export interface HandDrawnCalloutDescriptor {
  kind: HandDrawnCalloutKind;
  svgPathD: string;
  strokeColor: string;
  strokeWidthPx: number;
  /** 0..1 draw-on progress driven by stroke-dashoffset */
  progress: number;
  /** Estimated normalized path length for dashoffset math */
  pathLength: number;
  opacity: number;
  seed: number;
}

export interface FilmOpticsState {
  grain?: FilmGrainConfig;
  inkBleed?: InkBleedConfig;
  halation?: HalationConfig;
  glassPlate?: FrostedGlassPlateConfig;
  callouts?: HandDrawnCalloutDescriptor[];
}
