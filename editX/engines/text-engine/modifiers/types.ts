/**
 * Core Text Engine — Layer 2 Modifier Effects State Extension
 * Clean, renderer-agnostic data written by modifiers/ for DOM/SVG, Remotion, WebGL, or Canvas.
 */

export interface MotionBlurEffect {
  velocityX: number; // px / frame
  velocityY: number; // px / frame
  magnitudePx: number; // directional smear length
  angleDeg: number; // direction of travel
  samples: number; // recommended multi-sample ghost count
}

export interface HighlighterWipeEffect {
  progress: number; // 0..1 reveal
  color: string;
  opacity: number;
  skewDeg: number;
  paddingX: number;
  paddingY: number;
  /** Hand-drawn style rough SVG path bounds normalized 0..1 */
  svgPathD: string;
}

export interface MetallicSheenEffect {
  position: number; // -0.5 .. 1.5 sweep progress across bounding width
  angleDeg: number;
  bandWidth: number; // 0..1 fraction of glyph width
  highlightColor: string;
  intensity: number; // 0..1
}

export interface ChromaticSplitEffect {
  offsetX: number; // px separation between R and B channels
  offsetY: number;
  redColor: string;
  cyanColor: string;
  intensity: number; // 0..1
}

export interface GlitchSlice {
  yStart: number; // 0..1 normalized vertical slice start
  yEnd: number; // 0..1 normalized vertical slice end
  shiftX: number; // px horizontal offset
}

export interface GlitchEffect {
  active: boolean;
  jitterX: number;
  jitterY: number;
  slices: GlitchSlice[];
}

export interface VariableFontAxes {
  wght?: number; // 100..900
  wdth?: number; // 50..200
  slnt?: number; // -15..0
  opsz?: number;
}

export interface UnitEffectsState {
  motionBlur?: MotionBlurEffect;
  highlighter?: HighlighterWipeEffect;
  sheen?: MetallicSheenEffect;
  chromaticSplit?: ChromaticSplitEffect;
  glitch?: GlitchEffect;
  variableAxes?: VariableFontAxes;
}
