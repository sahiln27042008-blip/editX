export type AspectMode = '16:9' | '9:16';

export type MediaFitMode = 'cover' | 'contain' | 'smartCrop';

export type LayoutTemplateId =
  | 'full_bleed'
  | 'split_50_50'
  | 'dossier_tabletop'
  | 'pip_corner'
  | 'map_focus'
  | 'chart_hero'
  // Completed Tier 1 + Tier 2
  | 'letterbox_frame'
  | 'triple_strip'
  | 'quote_hero'
  | 'before_after_slider'
  | 'triptych_asymmetric'
  // Tier 3 Multi-Asset & Dynamic Boards
  | 'timeline_track'
  | 'bento_grid'
  | 'split_diagonal'
  | 'newspaper_clipping';

export type SlotId =
  | 'background'
  | 'primary'
  | 'secondary'
  | 'overlay'
  | 'legend'
  | 'caption'
  | 'lowerThird'
  | 'hud'
  | 'citation';

export type ZLayerName =
  | 'background'
  | 'media'
  | 'cameraGroup'
  | 'motionGraphics'
  | 'text'
  | 'atmosphere'
  | 'transitions';

export interface Point {
  x: number;
  y: number;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SafeZones {
  titleSafe: Rect;
  actionSafe: Rect;
  subtitleKeepout: Rect;
}

export interface ViewportSpec {
  mode: AspectMode;
  width: number;
  height: number;
  fps: number;
  safeZones: SafeZones;
}

export interface SlotRect extends Rect {
  id: SlotId;
  zIndex: number;
  borderRadius?: number;
  rotationDeg?: number;
  overflow?: 'hidden' | 'visible';
  fitMode?: MediaFitMode;
  focalPoint?: Point;
  clipPath?: string;
}

export type LayoutSlots = Partial<Record<SlotId, SlotRect>>;

/* -------------------------------------------------------------------------- */
/*                                Layout Configs                              */
/* -------------------------------------------------------------------------- */

export interface FullBleedLayoutConfig {
  template: 'full_bleed';
  showLowerThird?: boolean;
  showCaption?: boolean;
  showHud?: boolean;
  vignetteStrength?: number; // 0..1
}

export interface Split5050LayoutConfig {
  template: 'split_50_50';
  orientation?: 'vertical' | 'horizontal'; // auto-defaults: vertical on 16:9, horizontal on 9:16
  gutterPx?: number;
  ratio?: number; // 0.3..0.7, default 0.5
  dividerColor?: string;
  dividerWidthPx?: number;
  showCaption?: boolean;
  showHud?: boolean;
}

export interface DossierTabletopLayoutConfig {
  template: 'dossier_tabletop';
  hasSecondaryDocument?: boolean;
  primaryRotationDeg?: number;
  secondaryRotationDeg?: number;
  cardPaddingRatio?: number;
  showLowerThird?: boolean;
  showCaption?: boolean;
  showHud?: boolean;
}

export type PipCornerPosition =
  | 'top-left'
  | 'top-right'
  | 'bottom-left'
  | 'bottom-right';

export interface PipCornerLayoutConfig {
  template: 'pip_corner';
  corner?: PipCornerPosition;
  pipScale?: number; // fraction of viewport width (16:9) or height/width clamped
  marginPx?: number;
  showCaption?: boolean;
  showHud?: boolean;
}

export interface MapFocusLayoutConfig {
  template: 'map_focus';
  panelSide?: 'left' | 'right' | 'bottom';
  panelRatio?: number; // 0.22..0.42
  showLegend?: boolean;
  showCitation?: boolean;
  showCaption?: boolean;
}

export interface ChartHeroLayoutConfig {
  template: 'chart_hero';
  showHeader?: boolean;
  showCitation?: boolean;
  showCaption?: boolean;
  showHud?: boolean;
}

export interface LetterboxFrameLayoutConfig {
  template: 'letterbox_frame';
  targetAspect?: number; // default 2.39
  showHud?: boolean;
  showCaption?: boolean;
}

export interface TripleStripLayoutConfig {
  template: 'triple_strip';
  orientation?: 'vertical' | 'horizontal';
  gutterPx?: number;
  showCaption?: boolean;
}

export interface QuoteHeroLayoutConfig {
  template: 'quote_hero';
  portraitSide?: 'left' | 'right';
  portraitRatio?: number; // 0.3..0.48
  showCitation?: boolean;
  showCaption?: boolean;
}

export interface BeforeAfterSliderLayoutConfig {
  template: 'before_after_slider';
  splitRatio?: number; // 0.1..0.9, default 0.5
  dividerWidthPx?: number;
  showHud?: boolean;
  showCaption?: boolean;
}

export interface TriptychAsymmetricLayoutConfig {
  template: 'triptych_asymmetric';
  heroSide?: 'left' | 'right';
  heroRatio?: number; // 0.55..0.72
  gutterPx?: number;
  showCaption?: boolean;
}

export interface TimelineTrackLayoutConfig {
  template: 'timeline_track';
  nodeCount?: number; // 3..6
  gutterPx?: number;
  showCaption?: boolean;
}

export interface BentoGridLayoutConfig {
  template: 'bento_grid';
  variant?: 'hero_left' | 'hero_top';
  gutterPx?: number;
  borderRadius?: number;
  showHud?: boolean;
  showCaption?: boolean;
}

export interface SplitDiagonalLayoutConfig {
  template: 'split_diagonal';
  slantRatio?: number; // 0.12..0.38
  showCaption?: boolean;
  showHud?: boolean;
}

export interface NewspaperClippingLayoutConfig {
  template: 'newspaper_clipping';
  seed?: number;
  showCitation?: boolean;
  showCaption?: boolean;
}

export type LayoutConfig =
  | FullBleedLayoutConfig
  | Split5050LayoutConfig
  | DossierTabletopLayoutConfig
  | PipCornerLayoutConfig
  | MapFocusLayoutConfig
  | ChartHeroLayoutConfig
  | LetterboxFrameLayoutConfig
  | TripleStripLayoutConfig
  | QuoteHeroLayoutConfig
  | BeforeAfterSliderLayoutConfig
  | TriptychAsymmetricLayoutConfig
  | TimelineTrackLayoutConfig
  | BentoGridLayoutConfig
  | SplitDiagonalLayoutConfig
  | NewspaperClippingLayoutConfig;

/* -------------------------------------------------------------------------- */
/*                          Motion-Graphic Primitives                         */
/* -------------------------------------------------------------------------- */

export type PacingPresetId = 'rapid_cut' | 'evidence_hold' | 'slow_reveal' | 'trailer_drop';

export interface EnvelopeTiming {
  /** Frame offset relative to scene start (default 0) */
  startFrame?: number;
  /** Frames to animate in */
  inFrames: number;
  /** Frames held at progress = 1 (optional; if omitted holds until outFrames or end of scene) */
  holdFrames?: number;
  /** Frames to animate out (default 0 = stay on screen) */
  outFrames?: number;
}

export interface BasePrimitiveSpec {
  id: string;
  /** Normalized progress override 0..1; when omitted computed from frame + timing */
  progressOverride?: number;
  timing?: EnvelopeTiming;
  /** If true, rendered in screen space instead of cameraGroup space */
  screenSpace?: boolean;
  /** Optional audio cue label emitted for cinematic_audio_engine */
  cueTag?: string;
}

export interface CalloutLineSpec extends BasePrimitiveSpec {
  kind: 'callout_line';
  /** Target anchor point in viewport pixels (or normalized 0..1 when normalized=true) */
  anchor: Point;
  /** Label box anchor point in viewport pixels (or normalized 0..1 when normalized=true) */
  labelPoint: Point;
  normalized?: boolean;
  label: string;
  sublabel?: string;
  /** Measured width from text-engine layoutBlockWithAnchors().blockBounds (no hardcoded width) */
  measuredWidth?: number;
  color?: string;
  textColor?: string;
  backgroundColor?: string;
  dotRadius?: number;
  strokeWidth?: number;
  elbow?: 'horizontal-first' | 'vertical-first' | 'straight';
}

export interface HighlighterWipeSpec extends BasePrimitiveSpec {
  kind: 'highlighter_wipe';
  rect: Rect;
  normalized?: boolean;
  color?: string;
  opacity?: number;
  direction?: 'left-to-right' | 'right-to-left' | 'top-to-bottom';
  blendMode?: 'multiply' | 'screen' | 'normal';
  skewDeg?: number;
  borderRadius?: number;
}

export interface RedactionBarSpec extends BasePrimitiveSpec {
  kind: 'redaction_bar';
  rect: Rect;
  normalized?: boolean;
  barColor?: string;
  mode: 'cover' | 'reveal' | 'cover_then_reveal';
  /** Optional frame split inside active progress when mode='cover_then_reveal' (0..1) */
  revealAt?: number;
  direction?: 'left-to-right' | 'right-to-left';
  stampLabel?: string;
  stampColor?: string;
}

export interface NumberCounterSpec extends BasePrimitiveSpec {
  kind: 'number_counter';
  position: Point;
  normalized?: boolean;
  from: number;
  to: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  separator?: string;
  fontSize?: number;
  color?: string;
  label?: string;
  easing?: 'linear' | 'easeOutCubic' | 'easeOutExpo' | 'easeInOutCubic';
  align?: 'left' | 'center' | 'right';
}

export interface TimelineMilestone {
  /** Normalized position 0..1 along the bar */
  position: number;
  label: string;
  date?: string;
  highlight?: boolean;
}

export interface TimelineBarSpec extends BasePrimitiveSpec {
  kind: 'timeline_bar';
  rect: Rect;
  normalized?: boolean;
  orientation: 'horizontal' | 'vertical';
  milestones: TimelineMilestone[];
  activePosition?: number; // 0..1
  trackColor?: string;
  fillColor?: string;
  accentColor?: string;
  textColor?: string;
  tickCount?: number;
}

export interface ProgressMeterSpec extends BasePrimitiveSpec {
  kind: 'progress_meter';
  variant: 'linear' | 'radial';
  rect: Rect;
  normalized?: boolean;
  /** Target value between 0 and maxValue */
  value: number;
  maxValue?: number;
  /** Optional threshold marker (0..maxValue) */
  threshold?: number;
  label?: string;
  valueLabel?: string;
  trackColor?: string;
  fillColor?: string;
  dangerColor?: string;
  strokeWidth?: number;
}

export interface ChamferedHudBoxSpec extends BasePrimitiveSpec {
  kind: 'chamfered_hud_box';
  rect: Rect;
  normalized?: boolean;
  chamferPx?: number;
  strokeColor?: string;
  fillColor?: string;
  strokeWidth?: number;
  cornerBracketLength?: number;
  label?: string;
  labelColor?: string;
  glow?: boolean;
}

export interface ConnectorArrowSpec extends BasePrimitiveSpec {
  kind: 'connector_arrow';
  from: Point;
  to: Point;
  normalized?: boolean;
  routing?: 'straight' | 'orthogonal' | 'curved';
  curveOffset?: number;
  color?: string;
  strokeWidth?: number;
  dashed?: boolean;
  arrowSize?: number;
  showStartDot?: boolean;
  label?: string;
}

/* ---------------- Tier 2 Investigative & Data-Cinema Primitives ----------- */

export interface TargetReticleSpec extends BasePrimitiveSpec {
  kind: 'target_reticle';
  center: Point;
  radiusPx?: number;
  normalized?: boolean;
  color?: string;
  label?: string;
  rotateDeg?: number;
}

export interface MagnifierLoupeSpec extends BasePrimitiveSpec {
  kind: 'magnifier_loupe';
  center: Point;
  radiusPx?: number;
  normalized?: boolean;
  rimColor?: string;
  zoomHint?: number;
  label?: string;
}

export interface DataSparklineSpec extends BasePrimitiveSpec {
  kind: 'data_sparkline';
  rect: Rect;
  normalized?: boolean;
  values: number[];
  color?: string;
  fillColor?: string;
  label?: string;
}

export interface ComparisonBarItem {
  label: string;
  value: number;
  color?: string;
}

export interface ComparisonBarRaceSpec extends BasePrimitiveSpec {
  kind: 'comparison_bar_race';
  rect: Rect;
  normalized?: boolean;
  items: ComparisonBarItem[];
  unitSuffix?: string;
  accentColor?: string;
}

export interface EvidencePinStringSpec extends BasePrimitiveSpec {
  kind: 'evidence_pin_string';
  points: Point[];
  normalized?: boolean;
  sagPx?: number;
  color?: string;
  pinColor?: string;
}

export interface ScannerBeamSpec extends BasePrimitiveSpec {
  kind: 'scanner_beam';
  rect: Rect;
  normalized?: boolean;
  orientation?: 'vertical' | 'horizontal';
  color?: string;
  trailRatio?: number;
}

/* --------------- Tier 3 High-Impact Telemetry & Motion Diagrams ----------- */

export interface GeoRoutePathSpec extends BasePrimitiveSpec {
  kind: 'geo_route_path';
  waypoints: Point[];
  normalized?: boolean;
  color?: string;
  arcLiftPx?: number;
  dashed?: boolean;
  labels?: string[];
}

export interface NetworkNodeItem {
  id: string;
  point: Point;
  label?: string;
  highlight?: boolean;
}

export interface NetworkEdgeItem {
  from: string;
  to: string;
}

export interface NodeNetworkGraphSpec extends BasePrimitiveSpec {
  kind: 'node_network_graph';
  nodes: NetworkNodeItem[];
  edges: NetworkEdgeItem[];
  normalized?: boolean;
  color?: string;
  highlightColor?: string;
}

export interface WaveformRibbonSpec extends BasePrimitiveSpec {
  kind: 'waveform_ribbon';
  rect: Rect;
  normalized?: boolean;
  /** Precomputed normalized amplitudes 0..1 (data-only; no audio synthesis) */
  samples: number[];
  color?: string;
  accentColor?: string;
}

export interface SplitCompareGaugeSpec extends BasePrimitiveSpec {
  kind: 'split_compare_gauge';
  rect: Rect;
  normalized?: boolean;
  leftValue: number;
  rightValue: number;
  leftLabel?: string;
  rightLabel?: string;
  leftColor?: string;
  rightColor?: string;
}

export interface StampImpactSealSpec extends BasePrimitiveSpec {
  kind: 'stamp_impact_seal';
  center: Point;
  normalized?: boolean;
  text: string;
  color?: string;
  rotationDeg?: number;
  scale?: number;
}

export interface CalloutSpotlightMaskSpec extends BasePrimitiveSpec {
  kind: 'callout_spotlight_mask';
  target: Rect;
  normalized?: boolean;
  shape?: 'rect' | 'circle';
  dimOpacity?: number;
  rimColor?: string;
}

/* -------------- Tier 4 Composable Motion-Graphics Factory DSL ------------- */

export type MotionEaseKind = 'linear' | 'easeOutCubic' | 'easeInOutCubic' | 'spring_slam';

export interface MotionNodeTiming {
  /** Normalized 0..1 start time within parent envelope (default 0) */
  inAt?: number;
  /** Normalized 0..1 end time within parent envelope (default 1) */
  outAt?: number;
  /** Number of loop cycles inside [inAt, outAt] (default 1) */
  loop?: number;
  /** Reverse direction on odd loop cycles (default false) */
  pingPong?: boolean;
  /** Per-node easing curve */
  ease?: MotionEaseKind;
  /** Optional audio cue tag emitted at inAt for cinematic_audio_engine */
  cueTag?: string;
}

export interface MotionNodeTransform {
  /** Pivot in local normalized (0..1) or px coordinates (default center 0.5, 0.5) */
  origin?: Point;
  /** X translation in px (static number or [from, to] animated range) */
  translateX?: number | [number, number];
  /** Y translation in px (static number or [from, to] animated range) */
  translateY?: number | [number, number];
  /** Rotation in degrees (static number or [from, to] animated range) */
  rotateDeg?: number | [number, number];
  /** Uniform scale (static number or [from, to] animated range) */
  scale?: number | [number, number];
  /** Opacity 0..1 (static number or [from, to] animated range) */
  opacity?: number | [number, number];
}

export type MotionGraphicAtom =
  | { op: 'line'; from: Point; to: Point; color?: string; strokeWidth?: number; dashed?: boolean; timing?: MotionNodeTiming }
  | { op: 'bezier_arc'; from: Point; control: Point; to: Point; color?: string; strokeWidth?: number; packetDot?: boolean; timing?: MotionNodeTiming }
  | { op: 'ring'; center: Point; radiusPx: number; color?: string; strokeWidth?: number; sweepDeg?: number; rotateDeg?: number; dashed?: boolean; timing?: MotionNodeTiming }
  | { op: 'radar_sweep'; center: Point; radiusPx: number; wedgeDeg?: number; color?: string; timing?: MotionNodeTiming }
  | { op: 'ruler_ticks'; rect: Rect; axis?: 'x' | 'y'; tickCount?: number; color?: string; timing?: MotionNodeTiming }
  | { op: 'chamfer_box'; rect: Rect; chamferPx?: number; strokeColor?: string; fillColor?: string; timing?: MotionNodeTiming }
  | { op: 'bar_stack'; rect: Rect; values: number[]; color?: string; timing?: MotionNodeTiming }
  | { op: 'pulse_dot'; center: Point; radiusPx?: number; color?: string; timing?: MotionNodeTiming }
  | { op: 'scan_line'; rect: Rect; axis?: 'x' | 'y'; color?: string; timing?: MotionNodeTiming }
  | { op: 'polygon_mesh'; points: Point[]; closed?: boolean; color?: string; fillColor?: string; strokeWidth?: number; dashed?: boolean; vertexDotRadiusPx?: number; timing?: MotionNodeTiming };

export type MotionGraphicNode =
  | (MotionGraphicAtom & { id?: string })
  | {
      op: 'group';
      id?: string;
      timing?: MotionNodeTiming;
      transform?: MotionNodeTransform;
      /** Fractional stagger (0..0.8) applied across direct children */
      stagger?: number;
      children: MotionGraphicNode[];
    }
  | {
      op: 'repeat_radial';
      id?: string;
      timing?: MotionNodeTiming;
      center: Point;
      count: number;
      radiusPx: number;
      startAngleDeg?: number;
      endAngleDeg?: number;
      /** Rotate each child tangent to its radial angle */
      rotateChildren?: boolean;
      stagger?: number;
      /** Child node rendered in local space around each radial point */
      item: MotionGraphicNode;
    }
  | {
      op: 'repeat_grid';
      id?: string;
      timing?: MotionNodeTiming;
      rect: Rect;
      cols: number;
      rows: number;
      stagger?: number;
      /** Child node rendered in each grid cell */
      item: MotionGraphicNode;
    };

export interface CustomMotionGraphicSpec extends BasePrimitiveSpec {
  kind: 'custom_motion_graphic';
  normalized?: boolean;
  motion?: 'easeOutCubic' | 'easeInOutCubic' | 'spring_slam' | 'stagger_cascade';
  /** Optional LayoutSlots or Layout Factory slotId; coordinates auto-reflow between 16:9 and 9:16 */
  anchorSlotId?: string;
  /** Optional fallback rect if anchorSlotId is not present in resolved slots */
  fallbackRect?: Rect;
  /** v1 flat atom list (fully backwards-compatible) */
  atoms?: MotionGraphicAtom[];
  /** v2 hierarchical node tree (groups, repeaters, per-node timelines) */
  nodes?: MotionGraphicNode[];
}

export type PrimitiveSpec =
  | CalloutLineSpec
  | HighlighterWipeSpec
  | RedactionBarSpec
  | NumberCounterSpec
  | TimelineBarSpec
  | ProgressMeterSpec
  | ChamferedHudBoxSpec
  | ConnectorArrowSpec
  | TargetReticleSpec
  | MagnifierLoupeSpec
  | DataSparklineSpec
  | ComparisonBarRaceSpec
  | EvidencePinStringSpec
  | ScannerBeamSpec
  | GeoRoutePathSpec
  | NodeNetworkGraphSpec
  | WaveformRibbonSpec
  | SplitCompareGaugeSpec
  | StampImpactSealSpec
  | CalloutSpotlightMaskSpec
  | CustomMotionGraphicSpec;

/* -------------------------------------------------------------------------- */
/*                                 Transitions                                */
/* -------------------------------------------------------------------------- */

export type TransitionType =
  | 'hard_cut'
  | 'j_l_cut'
  | 'cross_dissolve'
  | 'whip_wipe'
  | 'flash_hit'
  | 'hold_frame'
  | 'dip_to_color'
  | 'whip_pan_blur'
  | 'iris_reveal'
  | 'diagonal_wipe'
  | 'letterbox_bars'
  | 'stutter_cut'
  | 'zoom_through'
  | 'luma_matte_wipe'
  | 'light_leak_wipe'
  | 'glitch_smash'
  | 'torn_paper_rip'
  | 'venetian_shutter'
  | 'portal_mask_morph'
  | 'prism_split_kaleido'
  | 'pixel_mosaic_shatter'
  | 'ripple_shockwave'
  | 'page_peel_curl'
  | 'lens_aperture_blades'
  // Tier 5 Ultra-Advanced (composed via Factory DSL)
  | 'hyperspace_tunnel_warp'
  | 'quantum_shard_vortex'
  | 'anamorphic_flare_burn'
  | 'chrono_scan_tear'
  | 'origami_fold_flip'
  | 'cyber_grid_disintegrate'
  | 'mirror_axis_fracture'
  | 'smoke_vortex_dissolve'
  | 'strobe_iris_slam'
  | 'gravity_lens_collapse'
  // Infinite composable transition pipeline
  | 'custom_pipeline';

export type WipeDirection = 'left' | 'right' | 'up' | 'down';

export interface VelocityVector {
  vx: number;
  vy: number;
  scaleVel: number;
}

export interface HardCutTransition {
  type: 'hard_cut';
  durationInFrames: 0;
}

export interface JLCutTransition {
  type: 'j_l_cut';
  /** Positive = incoming audio starts N frames before visual cut (J-cut) */
  audioPreRollFrames?: number;
  /** Positive = outgoing audio continues N frames after visual cut (L-cut) */
  audioTailFrames?: number;
  durationInFrames: 0;
}

export interface CrossDissolveTransition {
  type: 'cross_dissolve';
  durationInFrames: number;
  easing?: 'linear' | 'easeInOutCubic';
}

export interface WhipWipeTransition {
  type: 'whip_wipe';
  durationInFrames: number;
  direction: WipeDirection;
  edgeColor?: string;
  edgeWidthPx?: number;
  velocityCarry?: VelocityVector;
}

export interface FlashHitTransition {
  type: 'flash_hit';
  durationInFrames: number; // typically 2..6 frames
  color?: string; // e.g. '#FFFFFF', '#FFD835', '#FF2E2E'
  peakOpacity?: number; // 0..1
  blendMode?: 'screen' | 'plus-lighter' | 'normal';
}

export interface HoldFrameTransition {
  type: 'hold_frame';
  /** Relative frame within the outgoing scene to freeze */
  freezeAtFrame: number;
  durationInFrames: number;
  microZoomScale?: number; // e.g. 1.04
  desaturate?: number; // 0..1
}


/* ---------------------- Tier 2 Documentary Transitions -------------------- */

export interface DipToColorTransition {
  type: 'dip_to_color';
  durationInFrames: number;
  /** Default '#000000' (dip to black) or '#FFFFFF' (dip to white) */
  color?: string;
}

export interface WhipPanBlurTransition {
  type: 'whip_pan_blur';
  durationInFrames: number;
  direction: WipeDirection;
  /** Peak directional blur in pixels at mid-transition */
  maxBlurPx?: number;
  /** Optional travel distance ratio of viewport (default 0.35) */
  slideDistanceRatio?: number;
}

export interface IrisRevealTransition {
  type: 'iris_reveal';
  durationInFrames: number;
  /** Normalized focal point 0..1 where iris opens/closes */
  center?: Point;
  /** 'open' reveals incoming scene; 'close' closes outgoing scene onto center */
  mode?: 'open' | 'close';
  /** Optional glowing rim ring color */
  ringColor?: string;
}

export interface DiagonalWipeTransition {
  type: 'diagonal_wipe';
  durationInFrames: number;
  /** Angle slant ratio (default 0.22 = ~45deg cinema blade) */
  slantRatio?: number;
  direction?: 'left-to-right' | 'right-to-left';
  edgeColor?: string;
  edgeWidthPx?: number;
}

export interface LetterboxBarsTransition {
  type: 'letterbox_bars';
  durationInFrames: number;
  /** Target cinema aspect ratio, e.g. 2.39 (anamorphic scope) or 1.777 (16:9 open) */
  targetAspect?: number;
  barColor?: string;
}

export interface StutterCutTransition {
  type: 'stutter_cut';
  durationInFrames: number;
  /** Frame quantization step (e.g. 3 holds every 3rd frame for CCTV/archival feel) */
  stepFrames?: number;
}


/* --------------------- Tier 3 High-Impact Transitions --------------------- */

export interface ZoomThroughTransition {
  type: 'zoom_through';
  durationInFrames: number;
  /** Normalized focal point 0..1 to punch through */
  focalPoint?: Point;
  /** Peak scale factor (default 2.6) */
  maxScale?: number;
  velocityCarry?: VelocityVector;
}

export interface LumaMatteWipeTransition {
  type: 'luma_matte_wipe';
  durationInFrames: number;
  /** URL/asset path to B&W matte PNG/WebM (optional; falls back to CSS radial/linear gradient) */
  matteSrc?: string;
  preset?: 'ink_bleed' | 'brush_swipe' | 'smoke_dissolve';
  softness?: number; // 0..1
}

export interface LightLeakWipeTransition {
  type: 'light_leak_wipe';
  durationInFrames: number;
  /** Warm amber/crimson flare color (default '#FF8A2B') */
  color?: string;
  secondaryColor?: string;
  direction?: 'left-to-right' | 'right-to-left';
  peakOpacity?: number;
}

export interface GlitchSmashTransition {
  type: 'glitch_smash';
  durationInFrames: number;
  /** Deterministic seed for slice offsets */
  seed?: number;
  sliceCount?: number;
  maxShiftPx?: number;
  rgbSplitPx?: number;
}

export interface TornPaperRipTransition {
  type: 'torn_paper_rip';
  durationInFrames: number;
  seed?: number;
  direction?: 'horizontal' | 'vertical';
  edgeColor?: string;
}

export interface VenetianShutterTransition {
  type: 'venetian_shutter';
  durationInFrames: number;
  /** Number of shutter bars (default 8) */
  bars?: number;
  orientation?: 'vertical' | 'horizontal';
  staggerRatio?: number; // 0..0.7
}


/* ------------------- Tier 4 Ultra-Advanced Transitions -------------------- */

export interface PortalMaskMorphTransition {
  type: 'portal_mask_morph';
  durationInFrames: number;
  /** Normalized focal center 0..1 */
  center?: Point;
  /** Starting shape morphs into an expanding circular portal */
  shape?: 'diamond' | 'hexagon' | 'rounded_rect';
  /** Degrees of geometric rotation during expansion (default 45) */
  rotationDeg?: number;
  /** Rim highlight color */
  rimColor?: string;
  velocityCarry?: VelocityVector;
}

export interface PrismSplitKaleidoTransition {
  type: 'prism_split_kaleido';
  durationInFrames: number;
  /** Number of geometric slices (default 6) */
  slices?: number;
  /** Peak diagonal separation ratio of viewport (default 0.14) */
  spreadRatio?: number;
  /** Edge seam color */
  seamColor?: string;
  velocityCarry?: VelocityVector;
}

export interface PixelMosaicShatterTransition {
  type: 'pixel_mosaic_shatter';
  durationInFrames: number;
  /** Deterministic tile grid dimensions */
  cols?: number;
  rows?: number;
  seed?: number;
  waveDirection?: 'diagonal' | 'radial' | 'left-to-right';
}

export interface RippleShockwaveTransition {
  type: 'ripple_shockwave';
  durationInFrames: number;
  /** Normalized epicenter 0..1 */
  center?: Point;
  /** Peak displacement scale for SVG feDisplacementMap (default 36) */
  maxDisplacementPx?: number;
  ringColor?: string;
  ringCount?: number;
  velocityCarry?: VelocityVector;
}

export interface PagePeelCurlTransition {
  type: 'page_peel_curl';
  durationInFrames: number;
  /** Corner origin for the 3D peel */
  corner?: 'top-right' | 'bottom-right' | 'top-left' | 'bottom-left';
  /** Fold underside tint */
  undersideColor?: string;
}

export interface LensApertureBladesTransition {
  type: 'lens_aperture_blades';
  durationInFrames: number;
  /** Number of mechanical blades (6..12, default 8) */
  blades?: number;
  center?: Point;
  /** Blade rotation sweep in degrees (default 55) */
  twistDeg?: number;
  bladeColor?: string;
  bevelColor?: string;
}


/* ---------------- Composable Transition Factory DSL (Atoms) --------------- */

export type TransitionCurveId =
  | 'linear'
  | 'easeInOutCubic'
  | 'easeOutCubic'
  | 'easeOutExpo'
  | 'pulse_sin'
  | 'quantize_step';

export type MaskAtom =
  | { kind: 'none' }
  | { kind: 'inset'; direction: WipeDirection }
  | { kind: 'circle'; center?: Point; mode?: 'open' | 'close'; maxRadiusPct?: number }
  | {
      kind: 'polygon';
      sides: number;
      center?: Point;
      rotationDeg?: number;
      twistDeg?: number;
      morphRounded?: boolean;
    }
  | { kind: 'diagonal_blade'; slantRatio?: number; direction?: 'left-to-right' | 'right-to-left' }
  | { kind: 'radial_gradient'; center?: Point; softness?: number }
  | { kind: 'linear_gradient'; angleDeg?: number; softness?: number }
  | { kind: 'repeating_stripe'; bars?: number; orientation?: 'vertical' | 'horizontal' }
  | { kind: 'torn_edge'; seed?: number; teeth?: number }
  | { kind: 'external_matte'; matteSrc: string };

export interface TransformAtom {
  translateXRatio?: number;
  translateYRatio?: number;
  scaleFrom?: number;
  scaleTo?: number;
  rotateDeg?: number;
  skewXDeg?: number;
  origin?: Point;
}

export interface FilterAtom {
  opacityFrom?: number;
  opacityTo?: number;
  desaturate?: number;
  blurMaxPx?: number;
  blurAxis?: 'x' | 'y' | 'both';
  displacementMaxPx?: number;
  displacementFreq?: number;
  displacementSeed?: number;
}

export type OverlayAtom =
  | { kind: 'solid_flash'; color: string; peakOpacity?: number; blendMode?: 'screen' | 'plus-lighter' | 'normal' }
  | { kind: 'flare_sweep'; color: string; secondaryColor?: string; angleDeg?: number; peakOpacity?: number }
  | { kind: 'rim_glow'; color: string; center?: Point; peakOpacity?: number; widthPct?: number }
  | { kind: 'chromatic_band'; seed?: number; primaryColor?: string; secondaryColor?: string }
  | { kind: 'grid_wireframe'; cols?: number; rows?: number; color?: string; peakOpacity?: number }
  | { kind: 'curl_underside'; color?: string; angleDeg?: number }
  | { kind: 'scanline_pulse'; color?: string; stepCount?: number; peakOpacity?: number };

export interface CustomPipelineTransition {
  type: 'custom_pipeline';
  durationInFrames: number;
  /** Optional preset label for cues/debugging */
  label?: string;
  curve?: TransitionCurveId;
  quantizeSteps?: number;
  mask?: MaskAtom;
  transform?: TransformAtom;
  filter?: FilterAtom;
  overlays?: OverlayAtom[];
  velocityCarry?: VelocityVector;
}

/* --------------- Tier 5 Ultra-Advanced Named Cinema Presets --------------- */

export interface Tier5NamedTransition {
  type:
    | 'hyperspace_tunnel_warp'
    | 'quantum_shard_vortex'
    | 'anamorphic_flare_burn'
    | 'chrono_scan_tear'
    | 'origami_fold_flip'
    | 'cyber_grid_disintegrate'
    | 'mirror_axis_fracture'
    | 'smoke_vortex_dissolve'
    | 'strobe_iris_slam'
    | 'gravity_lens_collapse';
  durationInFrames: number;
  center?: Point;
  seed?: number;
  primaryColor?: string;
  secondaryColor?: string;
  velocityCarry?: VelocityVector;
}

export type TransitionSpec =
  | HardCutTransition
  | JLCutTransition
  | CrossDissolveTransition
  | WhipWipeTransition
  | FlashHitTransition
  | HoldFrameTransition
  | DipToColorTransition
  | WhipPanBlurTransition
  | IrisRevealTransition
  | DiagonalWipeTransition
  | LetterboxBarsTransition
  | StutterCutTransition
  | ZoomThroughTransition
  | LumaMatteWipeTransition
  | LightLeakWipeTransition
  | GlitchSmashTransition
  | TornPaperRipTransition
  | VenetianShutterTransition
  | PortalMaskMorphTransition
  | PrismSplitKaleidoTransition
  | PixelMosaicShatterTransition
  | RippleShockwaveTransition
  | PagePeelCurlTransition
  | LensApertureBladesTransition
  | Tier5NamedTransition
  | CustomPipelineTransition;

/* -------------------------------------------------------------------------- */
/*                                Cue Manifest                                */
/* -------------------------------------------------------------------------- */

export type CueKind =
  | 'scene_enter'
  | 'transition_start'
  | 'transition_peak'
  | 'primitive_in'
  | 'primitive_land'
  | 'primitive_out'
  | 'audio_pre_roll'
  | 'audio_tail';

export interface CueEvent {
  frame: number;
  kind: CueKind;
  sceneId: string;
  sourceId: string;
  tag?: string;
  meta?: Record<string, string | number | boolean>;
}

export interface AudioStaggerManifestEntry {
  sceneId: string;
  visualStartFrame: number;
  visualEndFrame: number;
  audioStartFrame: number;
  audioEndFrame: number;
}

/* -------------------------------------------------------------------------- */
/*                               Scene Definition                             */
/* -------------------------------------------------------------------------- */

export interface MediaAssetSpec {
  id: string;
  kind: 'video' | 'image' | 'color' | 'custom';
  src?: string;
  color?: string;
  fitMode?: MediaFitMode;
  focalPoint?: Point;
  /** Playback rate computed externally via ffprobe: T_clip / T_target */
  playbackRate?: number;
  startFromFrame?: number;
  muted?: boolean;
  opacity?: number;
}

export interface CameraTransform {
  x?: number;
  y?: number;
  scale?: number;
  rotateDeg?: number;
  transformOrigin?: string;
}


export type LuminanceHint = 'dark' | 'mixed' | 'bright';

export interface ScrimConfig {
  enabled?: boolean;
  luminance?: LuminanceHint;
  strength?: number; // optional 0..1 override
  colorHex?: string; // default '#07090B'
  backdropBlurPx?: number;
  edgeTop?: boolean;
  edgeBottom?: boolean;
  edgeTopLeft?: boolean;
  protectLowerThird?: boolean;
  protectCaption?: boolean;
  protectCitation?: boolean;
}

export interface SceneSpec {
  id: string;
  durationInFrames: number;
  /** Optional pacing preset for Tier 2 Milestone 1 envelope normalization */
  pacingPreset?: PacingPresetId;
  /** Optional dynamic scrim & legibility config (Tier 2 Milestone 2) */
  scrim?: ScrimConfig;
  layout: LayoutConfig;
  media?: Partial<Record<Exclude<SlotId, 'caption' | 'hud'>, MediaAssetSpec>>;
  primitives?: PrimitiveSpec[];
  transitionIn?: TransitionSpec;
  transitionOut?: TransitionSpec;
  cameraTransform?: CameraTransform;
  captionText?: string;
  lowerThird?: {
    title: string;
    subtitle?: string;
    accentColor?: string;
  };
  citationText?: string;
  backgroundColor?: string;
  meta?: Record<string, string | number | boolean>;
}
