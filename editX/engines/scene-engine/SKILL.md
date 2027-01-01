---
name: scene-engine
version: 13.0
role: Remotion Layout, Transition, Motion-Graphic Primitives, Pacing, Scrim & Timeline Assembly Engine
entry_point: ./index.ts
---

# `scene-engine/` — AI Agent Operating Manual

Read this file instead of scanning the 40+ TypeScript files in `scene-engine/`. Everything you need to direct scenes, compose all 3 DSLs, validate timelines, and hand off to sibling engines is documented below.

---

## 1. Strict Ownership & Boundaries (NEVER VIOLATE)

- **OWNS**:
  - Layout templates, safe-zone slot rects, and **Layout Factory DSL** (`16:9` & `9:16` auto-reflow)
  - Motion-graphic primitives (Tiers 1–3) and **Motion Graphics DSL v2** (nested groups, repeaters, per-node timelines, slot-anchoring)
  - Scene transitions (Tiers 1–5) and **Transition Factory DSL** (composable pipelines + overlap math)
  - Pacing/envelope clamping (`pacing.ts`), legibility scrims (`scrims.ts`), multi-scene assembly (`TimelineAssembler`), cue extraction (`cues.ts`), and pre-flight validation (`validate.ts`)
- **OFF-LIMITS (delegate to sibling engines via handoff contracts in §6)**:
  - `text-engine/` — fonts, calligraphy, glyph metrics, kinetic typography shaders
  - `camera/` — camera moves, zoom/pan/shake/tracking math (only pass `cameraTransform` into `SceneSpec` or consume `onVelocityCarry`)
  - `cinematic_audio_engine/` — SFX synthesis, risers, mixing, mastering (only consume `CueEvent[]` from `buildTimelineManifest` / `extractCustomPrimitiveCues`)
  - Post-merge color grading / LUTs

---

## 2. Zero-Read Quickstart (3-Step Pipeline)

Import everything from `./index.ts`:

```tsx
import {
  getViewport,
  validateTimeline,
  buildTimelineManifest,
  TimelineAssembler,
  ULTRA_LAYOUT_PRESETS,
  ULTRA_MOTION_GRAPH_V2_PRESETS,
  PERMUTATION_MATRIX,
  createMotionGraph,
  resolveLayoutTree,
} from './scene-engine';
```

1. **Create viewport**: `const viewport = getViewport('16:9', 25)` (or `'9:16'`).
2. **Pre-flight validate BEFORE rendering**:
   ```ts
   const report = validateTimeline(scenes, viewport);
   if (!report.valid) throw new Error(report.issues.map(i => i.message).join('\n'));
   ```
3. **Render with automatic transition overlaps + sibling handoffs**:
   ```tsx
   <TimelineAssembler
     scenes={scenes}
     viewport={viewport}
     renderCustomSlot={(slot, asset) => /* optional text-engine / R3F hook */}
     onVelocityCarry={(handoff) => /* feed to camera/ */}
     onManifestReady={(manifest) => /* feed manifest.cues to cinematic_audio_engine */}
   />
   ```

---

## 3. DSL #1 — Layout Factory DSL (`layouts/factory.ts`)

### Core Named Layouts (22 total via `resolveLayout(config, viewport)`)
- **Tiers 1–3 (`LayoutConfig.template`)**: `full_bleed`, `split_50_50`, `pip_corner`, `card_grid`, `lower_third_only`, `evidence_board`, `letterbox_frame`, `triple_strip`, `quote_hero`, `before_after_slider`, `triptych_asymmetric`, `timeline_track`, `bento_grid`, `split_diagonal`, `newspaper_clipping`.
- **Tier 4 Procedural (`layouts/proceduralLayouts.ts`)**: `computeRadialHubLayout`, `computePerspectiveWallLayout`, `computeGoldenSpiralLayout`, `computeMasonryWaterfallLayout`, `computeFocusSpotlightStackLayout`, `computeSmartAutoPackerLayout`.

### Recursive Layout Factory Tree (`resolveLayoutTree(node, viewport)`)
Every node resolves to exact pixel `FactoryResolvedSlot[]` with **automatic `9:16` reflow** (e.g., `row` stacks vertically on `9:16` unless `stackOnVertical: false`).

- **Node `type`s**:
  - `slot`: `{ type: 'slot', id: string, weight?: number, borderRadius?: number, zIndex?: number, fitMode?: 'cover'|'contain' }`
  - `row`: `{ type: 'row', children: LayoutNode[], gapPx?: number, paddingPx?: number, stackOnVertical?: boolean }`
  - `col`: `{ type: 'col', children: LayoutNode[], gapPx?: number, paddingPx?: number }`
  - `grid`: `{ type: 'grid', cols: number, rows?: number, colsVertical?: number, gapPx?: number, children: LayoutNode[] }`
  - `overlay`: `{ type: 'overlay', base: LayoutNode, overlays: Array<{ anchor: OverlayAnchor, widthFrac: number, heightFrac: number, marginPx?: number, node: LayoutNode }> }`
  - `radial`: `{ type: 'radial', hub: LayoutNode, satellites: LayoutNode[], radiusFrac?: number }`
  - `spiral`: `{ type: 'spiral', children: LayoutNode[] }`
  - `shape`: `{ type: 'shape', preset: 'hex'|'diamond'|'slant_left'|'slant_right'|'pill', child: LayoutNode }`
- **5 Built-in Ultra Presets (`ULTRA_LAYOUT_PRESETS`)**: `command_center_cockpit`, `forensic_war_room`, `cinema_magazine_spread`, `cyber_hex_matrix`, `orbital_bento_command`.

---

## 4. DSL #2 — Motion Graphics DSL v2 (`primitives/factory.tsx`)

### Named Primitives (20 total via `PrimitiveSpec.kind`)
- **Tier 1**: `callout_line`, `highlighter_wipe`, `redaction_bar`, `number_counter`, `timeline_bar`, `progress_meter`, `chamfered_hud_box`, `connector_arrow`.
- **Tier 2**: `target_reticle`, `magnifier_loupe`, `data_sparkline`, `comparison_bar_race`, `evidence_pin_string`, `scanner_beam`.
- **Tier 3**: `geo_route_path`, `node_network_graph`, `waveform_ribbon`, `split_compare_gauge`, `stamp_impact_seal`, `callout_spotlight_mask`.

### Hierarchical Motion Graphics DSL v2 (`createMotionGraph(id, nodes, options)`)
Use `kind: 'custom_motion_graphic'` with a recursive `nodes: MotionGraphicNode[]` tree (v1 flat `atoms` is still supported):

- **Container & Repeater Nodes**:
  - `group`: `{ op: 'group', id?, timing?, transform?: { origin?, translateX?, translateY?, rotateDeg?, scale?, opacity? }, stagger?: 0..0.8, children: MotionGraphicNode[] }` — numeric fields accept static `number` or animated `[from, to]`.
  - `repeat_radial`: `{ op: 'repeat_radial', center, count, radiusPx, startAngleDeg?, endAngleDeg?, rotateChildren?, stagger?, timing?, item: MotionGraphicNode }`.
  - `repeat_grid`: `{ op: 'repeat_grid', rect, cols, rows, stagger?, timing?, item: MotionGraphicNode }`.
- **10 Leaf Atoms**: `line`, `bezier_arc` (`packetDot`), `ring` (`sweepDeg`, `rotateDeg`, `dashed`), `radar_sweep` (`wedgeDeg`), `ruler_ticks` (`axis`, `tickCount`), `chamfer_box` (`chamferPx`), `bar_stack` (`values`), `pulse_dot`, `scan_line` (`axis`), `polygon_mesh` (`points`, `closed`, `vertexDotRadiusPx`).
- **Per-Node Timing (`timing?: MotionNodeTiming`)**: `{ inAt?: 0..1, outAt?: 0..1, loop?: number, pingPong?: boolean, ease?: 'linear'|'easeOutCubic'|'easeInOutCubic'|'spring_slam', cueTag?: string }`.
- **Slot-Anchored `16:9` ↔ `9:16` Auto-Reflow**: Set `anchorSlotId: 'primary'` (or any slot key in `slots`). `SceneRenderer` forwards `slots` automatically; `resolveAnchorFrame()` maps `0..1` coordinates and scales `radiusPx`/`chamferPx` proportionally inside that slot.
- **Presets**:
  - `ULTRA_MOTION_GRAPHIC_PRESETS` (v1, 6): `tactical_radar_lock`, `forensic_dossier_hud`, `chokepoint_flow_matrix`, `biometric_telemetry_ring`, `orbital_threat_radar`, `cyber_blueprint_wireframe`.
  - `ULTRA_MOTION_GRAPH_V2_PRESETS` (v2, 6): `orbital_gyro_rig`, `forensic_matrix_grid`, `chokepoint_orbital_network`, `telemetry_chrono_dial`, `blueprint_triangulation_rig`, `slot_reflow_hud_cluster`.
- **Runtime plugin hook**: `registerPrimitive(kind, renderer)`.

---

## 5. DSL #3 — Transition Factory DSL (`transitions/factory.ts` & `registry.ts`)

- **34 Named Presets (`TransitionSpec.type`)**:
  - **Tiers 1–3**: `hard_cut`, `j_l_cut`, `cross_dissolve`, `whip_wipe`, `flash_hit`, `hold_frame`, `dip_to_color`, `whip_pan_blur`, `iris_reveal`, `diagonal_wipe`, `letterbox_bars`, `stutter_cut`, `zoom_through`, `luma_matte_wipe`, `light_leak_wipe`, `glitch_smash`, `torn_paper_rip`, `venetian_shutter`.
  - **Tier 4**: `portal_mask_morph`, `prism_split_kaleido`, `pixel_mosaic_shatter`, `ripple_shockwave`, `page_peel_curl`, `lens_aperture_blades`.
  - **Tier 5 Ultra**: `hyperspace_tunnel_warp`, `quantum_shard_vortex`, `anamorphic_flare_burn`, `chrono_scan_tear`, `origami_fold_flip`, `cyber_grid_disintegrate`, `mirror_axis_fracture`, `smoke_vortex_dissolve`, `strobe_iris_slam`, `gravity_lens_collapse`.
- **Composable Factory (`type: 'custom_pipeline'`)**:
  - `createPermutationSpec({ mask, motion, effect, durationInFrames, direction? })`
  - `PERMUTATION_MATRIX` (pre-baked ultra combinations)
  - `registerTransition(type, compiler)` for runtime custom transitions.
- **Overlap Rule**: Never hand-calculate sequence offsets. Always use `getTransitionOverlapFrames(scene.transitionIn)` or let `<TimelineAssembler />` compute placements automatically.

---

## 6. Cross-Engine Handoff Contracts

| Sibling Engine | Handoff Mechanism in `scene-engine/` | Data Passed |
|---|---|---|
| **`text-engine/`** | `SceneRenderer` / `TimelineAssembler` prop `renderCustomSlot(slot, asset)` + `scrims.ts` (`computeSceneScrims`, `getContrastTextShadow`) | Exact safe-zone `SlotRect` (`x, y, width, height, zIndex`) + legibility scrim strength |
| **`camera/`** | `SceneSpec.cameraTransform` (input) & `onVelocityCarry(handoff)` (output) | `{ sceneId, velocity: { vx, vy, scaleVel, rotateVel } }` for momentum-matched cuts |
| **`cinematic_audio_engine/`** | `buildTimelineManifest(scenes, fps)` & `extractCustomPrimitiveCues(spec, sceneId, startFrame, duration)` | Frame-accurate `CueEvent[]` (`frame`, `kind`, `sceneId`, `sourceId`, `tag`) |

---

## 7. Editorial & Anti-Rangoli Rules (Mandatory for AI Directors)

1. **No Decorative Clutter ("No Rangoli")**: Never stack unrelated rings, radars, and grids over footage. Limit each shot to **1–2 purposeful motion-graphic primitives** anchored to an actual visual subject or data point.
2. **Strict 3-Tone Cinema Palette**: Dark Obsidian (`#0E1014`), Chalk White (`#F1F5F9`), 1 Brand Accent (`#F5C542` Amber or `#00E5FF` Cyan), and Crimson (`#E63946`) reserved *only* for a single warning/chokepoint.
3. **Legibility First**: Always enable `scrim` on text-bearing scenes (`computeSceneScrims`) instead of placing raw text over busy video.
4. **Motivated Cuts**: Match transition energy to beat intensity (use `hard_cut` / `luma_matte_wipe` / `diagonal_wipe` for editorial beats; save `whip_pan_blur` / Tier 4–5 transitions for major chapter shifts).
5. **Always Pre-Flight Validate**: Run `validateTimeline(scenes, viewport)` before every render to catch slot overflows, invalid durations, or bad transition overlaps.
