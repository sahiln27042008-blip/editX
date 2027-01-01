---
name: text-engine
description: Deterministic, zero-dependency TypeScript text animation, optical measurement, texture/blend shader, documentary compliance, and QA linting engine for Remotion, Canvas2D, SVG, and DOM cinema pipelines.
---

# text-engine/ — AI Operating Manual (`SKILL.md`)

Use this manual to operate `text-engine/` accurately without reading full source files. Every function is pure and frame-deterministic (zero `requestAnimationFrame`, `performance.now`, or `Math.random`), so Remotion's `useCurrentFrame()` and `fps` evaluate identically across render shards.

## 1. Strict Ownership & Boundaries
- **Owns:** Typography, font preloading (`qa/fontPreload.ts`), calligraphic presets (`presets.ts`), optical glyph measurement & DP balanced line wrapping (`measurement.ts`), unit splitting (`splitter.ts`), kinetic entrance/exit/active animation math (`animations.ts`, `compiler.ts`), composable text modifiers (`modifiers/`), film optics & texture-inside-text blend shaders (`shaders/`), matte occlusion & parallax plane projection (`compositor/`), documentary grammar rules & primitives (`rules/`, `documentary.ts`), pre-flight text QA linting (`qa/linter.ts`), and raw `EngineEvent` emission (`events.ts`).
- **Does NOT own:**
  - Full-scene layout templates, safe-zone slot orchestration, transitions, or pacing (`scene-engine/`).
  - Audio/SFX synthesis, VO ducking, pitch/volume mixing, or mastering (`cinematic_audio_engine/`).
  - Master camera rig animation (separate `camera-engine/` — `camera/` here provides lightweight co-located math helpers, see `camera/SKILL.md`).
  - Final Rec.709 / Display P3 color grading, LUTs, or FFmpeg/ProRes encoding (post-merge pass).

## 2. Zero-Read Quickstart (Remotion-Ready)
```ts
import {
  DEFAULT_TYPOGRAPHY,
  DEFAULT_LAYOUT,
  DEFAULT_SURFACE,
  DEFAULT_TIMING,
  evaluateTextNodeAtFrame,
  compileTimelineEvents,
  preloadEngineFonts,
  lintCompiledNodes,
  composeModifiers,
  withVelocityMotionBlur,
  withMetallicSheen,
  createTextureBlend,
  toCssTextTextureStyle,
  type TextEngineNode,
} from './text-engine';

const node: TextEngineNode = {
  id: 'hero-title',
  text: 'MISTRAL',
  typography: { ...DEFAULT_TYPOGRAPHY, fontFamily: 'Cinzel', fontWeight: 700, fontSize: 120 },
  layout: { ...DEFAULT_LAYOUT, maxWidth: 1600, wrapStrategy: 'balance' },
  surface: { ...DEFAULT_SURFACE, fillColor: '#FFFFFF' },
  timing: { ...DEFAULT_TIMING, startMs: 0, endMs: 4000 },
  granularity: 'word',
};

// 1. Gate headless render before Frame 0 (inside Remotion delayRender / continueRender)
await preloadEngineFonts([node]);

// 2. Evaluate exact deterministic state for Remotion frame
const mod = composeModifiers(withVelocityMotionBlur(), withMetallicSheen());
const compiled = evaluateTextNodeAtFrame(node, frame, fps, mod);
const events = compileTimelineEvents([node], fps);

// 3. Apply a texture STRICTLY inside glyphs (zero bleed onto background)
const grunge = createTextureBlend('/textures/distressed_concrete_grunge.jpg', {
  blendMode: 'overlay',
  scale: 1,
});
const cssFill = toCssTextTextureStyle(grunge, '#DAA248');

// 4. Pre-flight QA gate (collisions, contrast, safe-zones, auto-scrim suggestions)
const report = lintCompiledNodes([compiled], {
  viewportWidth: 1920,
  viewportHeight: 1080,
  backgroundHex: '#0B0B0D',
});
```

## 3. Public API & Module Map
All symbols below are re-exported from `index.ts`:

### Core Compiler, Layout & Measurement
- `evaluateTextNodeAtFrame(node, frame, fps, modifier?)` → `CompiledTextNode` (`compiler.ts`)
- `compileTimelineEvents(nodes, fps)` → `EngineEvent[]` (`events.ts`)
- `DEFAULT_TYPOGRAPHY`, `DEFAULT_LAYOUT`, `DEFAULT_SURFACE`, `DEFAULT_TIMING`, `createBaseTransform` (`defaults.ts`)
- `clamp`, `lerp`, `createSeededRandom`, `evaluateCubicBezier`, `evaluateSpring`, `evaluateEasing` (`math.ts`)
- `splitGraphemes`, `applyTextTransform`, `parseInlineSpans`, `splitTextToUnits` (`splitter.ts`)
- `buildStaggerOrder`, `autoFitFontSize`, `computeEffectiveStaggerMs` (`layout.ts`)
- `createCanvasMeasurer`, `createFallbackMeasurer`, `getDefaultMeasurer`, `wrapWordsBalanced`, `wrapWordsGreedy`, `wrapLinesByStrategy`, `layoutBlockWithAnchors` (`measurement.ts`) — outputs exact `WorldRect` (`{ x, y, width, height, baselineY, ascent, descent }`)
- `applyEntrance`, `applyExit`, `applyActive` (`animations.ts`)
- `CALLIGRAPHIC_FONTS`, `applyCalligraphicTypography`, `createCalligraphicTitleNode` (`presets.ts`) — ships `fonts/PinyonScript-Regular.ttf`

### Layer 2 — Modifiers (`modifiers/`)
- `composeModifiers(...mods: TextModifier[]): TextModifier`
- `withVelocityMotionBlur(options?)` / `computeMotionBlur(...)` (180° shutter-angle feel)
- `withHighlighterWipe(options?)` (SVG sweep mask behind/across phrases)
- `withMetallicSheen(options?)` (specular chrome/gold highlight sweep)
- `withChromaticSplit(options?)` (RGB fringe on fast hits)
- `withGlitch(options?)` (seeded horizontal slice glitch)
- `withVariableWeightMorph(options?)` (variable-font `wght` axis morph)

### Layer 2B — Film Optics, Blend Modes & Textures (`shaders/`)
- `createFilmGrain`, `createInkBleed`, `buildInkBleedSvgFilter`, `createHalation`, `createFrostedGlassPlate`, `glassPlateToCss`, `buildHandDrawnCallout`
- **15 Blend Modes (`shaders/blendModes.ts`):** `CinemaBlendMode` (`normal`, `multiply`, `screen`, `overlay`, `darken`, `lighten`, `color-dodge`, `color-burn`, `hard-light`, `soft-light`, `difference`, `exclusion`, `subtract`, `add`, `plus-lighter`), `blendChannel(b, s, mode)`, `blendRgb(...)`, `toCssBlendMode(mode)`
- **Texture-Inside-Text (`shaders/textureBlend.ts`):**
  - `createTextureBlend(textureSrc, options?)` → `TextureBlendConfig`
  - `toCssTextTextureStyle(config, tintColor?)` → CSS `backgroundClip: 'text'` properties (keeps background untouched)
  - `buildTextureBlendSvgFilter(filterId, config)` → SVG `<filter>` with `<feImage>` + `<feBlend>` + `<feComposite operator="in" />`
- **Bundled 1920×1080 Textures (`textures/`):**
  - `distressed_concrete_grunge.jpg`
  - `brushed_gunmetal_steel.jpg`
  - `archival_parchment.jpg`
  - `obsidian_gold_foil.jpg` (speckled gold dust over dark obsidian)

### Layer 3 — Compositor & Camera (`compositor/`, `camera/`)
- `buildOcclusionStack(input)` (`compositor/matteLayering.ts`) — orders Background → Text → Foreground Subject Matte
- `projectParallaxPlane(...)` (`compositor/parallaxPlanes.ts`) — z-depth consistent pan/zoom projection
- `camera/` — see `camera/SKILL.md` for `DEFAULT_CAMERA`, `evaluateCameraAtTime`, `createLockOnKeyframe`, `computePlanarHomography`, `homographyToCssMatrix3d`, `projectPoint`

### Layer 4 — Documentary Grammar & Primitives (`rules/`, `documentary.ts`)
- Reading speed (CPS): `countReadableChars`, `checkReadingSpeed`, `autoExtendForCps` (`rules/readingSpeed.ts`)
- Cut snapping: `snapToShotCuts` (`rules/shotSnap.ts`)
- Safe zones: `getSafeAreaBounds(profile: 'cinema-16x9' | 'vertical-9x16', ...)`, `clampToTitleSafe` (`rules/safeAreas.ts`)
- International shaping: `resolveShapingProfile(text)` (`rules/intlShaping.ts` — `latin`, `rtl`, `devanagari`, `tamil`, `cjk`)
- Primitives (`documentary.ts`): `createLowerThirdNodes`, `createArchivalStampNode`, `createDossierQuoteNode`, `evaluateRollingCounter`

### Layer 6 — Render Reliability & QA (`qa/`)
- `collectRequiredFonts(nodes)` and `preloadEngineFonts(...)` (`qa/fontPreload.ts`)
- `getRelativeLuminance`, `computeContrastRatio`, `rectsOverlap`, `lintCompiledNodes` (`qa/linter.ts`) → `{ passed, errors, warnings, autoScrims }`

## 4. Extensibility / Registry Hooks
- **Custom modifiers:** Implement `TextModifier = (state: UnitRenderState, ctx: ModifierContext) => UnitRenderState` and chain via `composeModifiers(...)`.
- **Custom optical measurer:** Pass any `TextMeasurer` (e.g., opentype.js, HarfBuzz, FreeType) instead of `createCanvasMeasurer()` for Node/headless parity.
- **Custom blend textures:** Pass any `staticFile()` URL, path, or data URI into `createTextureBlend(textureSrc, options)`.

## 5. Cross-Engine Handoff Contracts
- **To `camera-engine/`:**
  - Supply `WorldRect` from `CompiledTextNode` (`blockBounds` / line/unit rects) to `createLockOnKeyframe(...)`.
  - Supply `EngineEvent[]` (`target: 'camera'`, `type: 'micro-shake'`) to `evaluateCameraAtTime(...)`.
- **To `cinematic_audio_engine/`:**
  - Supply `EngineEvent[]` (`target: 'sfx'`) with exact `timeMs`, `frame`, `intensity`, and `nodeId` so audio mixing/ducking stays outside `text-engine/`.
- **To `scene-engine/`:**
  - Respect safe-zone slot rects passed in by `scene-engine/` and surface `autoScrims` from `lintCompiledNodes(...)` when background luminance causes low contrast.

## 6. Design & Quality Guardrails
- Never exceed Netflix Timed Text reading-speed guidelines (~17–20 CPS); run `checkReadingSpeed` / `autoExtendForCps` on documentary captions.
- Keep `lintCompiledNodes(...)` contrast checks enabled over bright footage; apply returned `autoScrims` rather than dimming the entire video.
- For textured titles on clean/dark backgrounds, always mask textures **inside** the glyphs (`toCssTextTextureStyle` or `<feComposite operator="in" />`) rather than putting the texture behind the frame.
- Avoid visual clutter (anti-rangoli restraint): combine at most 1–2 surface effects per hero title (e.g., concrete + overlay gold OR brushed steel + subtle sheen).

## 7. Pre-Flight Validation & Footguns
- **Footgun 1 — Unloaded fonts in headless Chromium:** Always await `preloadEngineFonts(nodes)` inside Remotion `delayRender()` / `continueRender()` before Frame 0 to prevent fallback-font flicker and wrong `WorldRect` metrics.
- **Footgun 2 — `<feImage>` texture timing in SVG filters:** When using `buildTextureBlendSvgFilter(...)` in Remotion, pass a resolved `staticFile()` URL (or base64 data URI) and preload the image. Prefer `toCssTextTextureStyle(...)` for static textured fills in Chromium.
- **Footgun 3 — Browser globals in pure Node:** Only `measurement.ts` (safely guarded via `typeof OffscreenCanvas` / `typeof document`) and `qa/fontPreload.ts` (`document.fonts`) touch DOM globals.
- **Footgun 4 — Text clipped across hard cuts:** Always run `snapToShotCuts(...)` when captions sit near video edit points so text never flashes for 2–4 frames across a cut.
