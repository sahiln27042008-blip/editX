import type { FilmOpticsState } from './shaders/types';
import type { UnitEffectsState } from './modifiers/types';
/**
 * Core Text Engine — Non-Negotiable Types & Extension Contracts (v1.1 + Optical Metrics)
 */

export type SplitGranularity = 'block' | 'line' | 'word' | 'grapheme' | 'span';
export type TextAlign = 'left' | 'center' | 'right' | 'justify';
export type TextTransform = 'none' | 'uppercase' | 'lowercase' | 'capitalize';
export type WrapStrategy = 'balance' | 'nowrap' | 'greedy';
export type OverflowPolicy = 'shrink-to-fit' | 'ellipsis' | 'clip' | 'visible';
export type StaggerOrder = 'forward' | 'reverse' | 'center-out' | 'random-seeded';
export type BlendMode =
  | 'normal'
  | 'multiply'
  | 'screen'
  | 'overlay'
  | 'darken'
  | 'lighten'
  | 'color-dodge'
  | 'color-burn'
  | 'hard-light'
  | 'soft-light'
  | 'difference'
  | 'exclusion'
  | 'subtract'
  | 'add'
  | 'plus-lighter';

export interface AnchorPoint {
  x: number; // 0 = left, 0.5 = center, 1 = right
  y: number; // 0 = top, 0.5 = center, 1 = bottom
}

/** Exact world-space bounding rectangle with optical baseline for Camera/Highlighter locking */
export interface WorldRect {
  x: number;
  y: number;
  width: number;
  height: number;
  baselineY: number;
  ascent: number;
  descent: number;
}

/** Real font glyph metrics returned by Canvas2D, opentype.js, HarfBuzz, or FreeType */
export interface MeasuredGlyphMetrics {
  width: number; // advance width (px)
  ascent: number; // px above baseline
  descent: number; // px below baseline
  leftBearing: number; // px left of origin
  rightBearing: number; // px right of origin
}

export interface TextMeasurer {
  measure(text: string, typography: TypographyProps): MeasuredGlyphMetrics;
}

export interface LineLayout {
  lineIndex: number;
  text: string;
  bounds: WorldRect;
  wordIndices: number[];
}

export interface BlockLayoutResult {
  fontSize: number;
  blockBounds: WorldRect;
  lines: LineLayout[];
  unitBounds: Map<number, WorldRect>; // keyed by unit index
}

export interface TypographyProps {
  fontFamily: string;
  fontWeight: number;
  fontStyle: 'normal' | 'italic';
  fontSize: number; // px (base before auto-fit)
  lineHeight: number; // unitless multiplier (e.g. 1.15)
  letterSpacing: number; // px
  wordSpacing: number; // px
  textTransform: TextTransform;
  tabularNums: boolean;
}

export interface BoxLayoutProps {
  maxWidth: number;
  maxHeight?: number;
  align: TextAlign;
  anchor: AnchorPoint;
  padding: { top: number; right: number; bottom: number; left: number };
  wrapStrategy: WrapStrategy;
  overflowPolicy: OverflowPolicy;
  minFontSize?: number; // used when overflowPolicy === 'shrink-to-fit'
  maxFontSize?: number;
  maxLines?: number;
  /** World-space origin position (e.g. canvas center X/Y in px) */
  originX?: number;
  originY?: number;
}

export interface StrokeProps {
  width: number;
  color: string;
  paintOrder: 'stroke fill' | 'fill stroke';
}

export interface ShadowLayer {
  offsetX: number;
  offsetY: number;
  blur: number;
  color: string;
}

export interface BackgroundPillProps {
  scope: 'none' | 'block' | 'word';
  color: string;
  borderRadius: number;
  paddingX: number;
  paddingY: number;
}

export interface GradientFill {
  type: 'linear' | 'radial';
  angleDeg?: number;
  stops: Array<{ offset: number; color: string }>;
}

export interface SurfacePaintProps {
  fill: string | GradientFill;
  stroke?: StrokeProps;
  shadows: ShadowLayer[];
  background: BackgroundPillProps;
}

export interface TransformState {
  x: number;
  y: number;
  z: number;
  scaleX: number;
  scaleY: number;
  rotX: number; // deg
  rotY: number; // deg
  rotZ: number; // deg
  skewX: number; // deg
  skewY: number; // deg
  opacity: number; // 0..1
  blurPx: number;
  clipProgress: number; // 0 = fully clipped, 1 = fully revealed
  clipDirection: 'none' | 'up' | 'down' | 'left' | 'right';
}

export type EasingConfig =
  | { type: 'linear' }
  | { type: 'bezier'; p1x: number; p1y: number; p2x: number; p2y: number }
  | { type: 'spring'; mass: number; stiffness: number; damping: number }
  | { type: 'steps'; count: number; jump?: 'start' | 'end' };

export type BaseAnimationKind =
  | 'none'
  | 'fade'
  | 'slide'
  | 'scale-pop'
  | 'mask-reveal'
  | 'blur-focus'
  | 'hard-cut';

export type ActiveAnimationKind =
  | 'none'
  | 'drift'
  | 'pulse'
  | 'karaoke-highlight'
  | 'breathing-glow';

export interface AnimationPhaseConfig {
  kind: BaseAnimationKind;
  durationMs: number;
  easing: EasingConfig;
  offsetX?: number;
  offsetY?: number;
  fromScale?: number;
  blurPx?: number;
  clipDirection?: 'up' | 'down' | 'left' | 'right';
}

export interface ActivePhaseConfig {
  kind: ActiveAnimationKind;
  amplitude?: number;
  frequencyHz?: number;
  highlightColor?: string;
}

export interface TimingProps {
  startMs: number;
  endMs: number;
  staggerMs: number;
  staggerOrder: StaggerOrder;
  staggerSeed?: number;
  maxEntranceShare?: number;
  entrance: AnimationPhaseConfig;
  active: ActivePhaseConfig;
  exit: AnimationPhaseConfig;
}

export interface WordTimestamp {
  text: string;
  startMs: number;
  endMs: number;
}

export interface RawUnit {
  text: string;
  lineIndex: number;
  wordIndex: number;
  tag?: string;
}

export interface UnitRenderState {
  id: string;
  text: string;
  index: number;
  totalUnits: number;
  lineIndex: number;
  wordIndex: number;
  tag?: string;
  isHighlighted: boolean;
  startMs: number;
  endMs: number;
  visible: boolean;
  progressIn: number;
  progressOut: number;
  transform: TransformState;
  surface: SurfacePaintProps;
  typography: TypographyProps;
  anchor: AnchorPoint;
  /** Exact measured world-space rectangle & optical baseline */
  worldBounds: WorldRect;
  /** Optional Layer 2 VFX modifier state */
  effects?: UnitEffectsState;
  /** Optional Film Optics & Surface shader state */
  optics?: FilmOpticsState;
  zIndex: number;
  blendMode: BlendMode;
}

export interface ModifierContext {
  timeMs: number;
  frame: number;
  fps: number;
  node: TextEngineNode;
}

export type TextModifier = (state: UnitRenderState, ctx: ModifierContext) => UnitRenderState;

export interface TextEngineNode {
  id: string;
  text: string;
  granularity: SplitGranularity;
  zIndex: number;
  blendMode: BlendMode;
  typography: TypographyProps;
  layout: BoxLayoutProps;
  surface: SurfacePaintProps;
  baseTransform: Partial<Omit<TransformState, 'clipProgress' | 'clipDirection'>>;
  timing: TimingProps;
  wordTimestamps?: WordTimestamp[];
  spanStyles?: Record<string, { fill?: string; fontWeight?: number; scale?: number }>;
  modifiers?: TextModifier[];
}

export interface EngineEvent {
  timeMs: number;
  frame: number;
  target: 'camera' | 'sfx';
  type: string;
  intensity: number;
  nodeId: string;
  unitIndex?: number;
  meta?: Record<string, unknown>;
}

export interface CompiledTextNode {
  nodeId: string;
  granularity: SplitGranularity;
  resolvedFontSize: number;
  effectiveStaggerMs: number;
  blockBounds: WorldRect;
  lines: LineLayout[];
  units: UnitRenderState[];
  events: EngineEvent[];
}
