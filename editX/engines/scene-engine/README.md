# `scene-engine/` (Complete Pure Layout + Motion Graphics + Transitions Layer)

Strict, JSON-driven layout, motion-graphic, transition, pacing, scrim, and validation engine for Remotion.

## Territory Boundaries
**Owns:**
- Locked 16:9 (`1920x1080`) & 9:16 (`1080x1920`) viewport/safe-zone math + canonical `Z_INDEX` stack (`viewport.ts`)
- 6 layout templates + N-artifact Evidence Board (`layouts/` including `evidenceBoard.ts`)
- 8 motion-graphic primitives (`primitives/`)
- 6 frame-accurate transition wrappers (`transitions/`)
- Unified envelope & short-cut pacing guard (`pacing.ts`)
- Directional & slot-scoped legibility scrims (`scrims.ts` + `compositor/LegibilityLayer.tsx`)
- Frame-exact cue & J/L-cut stagger manifest exporter (`compositor/cues.ts`)
- Pre-flight JSON validator (`validate.ts`)

**Strictly Out of Scope (owned by sibling engines at final merge):**
- `text-engine/` — fonts, calligraphy, glyph metrics, text shaders
- `camera/` — camera moves, zoom/pan/shake/tracking math
- `cinematic_audio_engine` — SFX synthesis, mixing, mastering
- Later post-processing — color grading, LUTs, film look

## Verification
Run inside your Remotion repo (`c:\Users\dell\Desktop\reallllll`):
```bash
npx tsc --noEmit --strict
```
