import { resolveLayout } from './layouts';
import { applyPacingToScene } from './pacing';
import type { Point, PrimitiveSpec, Rect, SceneSpec, ViewportSpec } from './types';
import { buildTimelineManifest } from './compositor/cues';
import { rectsOverlap } from './viewport';

export type ValidationSeverity = 'error' | 'warning';

export interface ValidationIssue {
  severity: ValidationSeverity;
  sceneId: string;
  path: string;
  message: string;
}

export interface ValidationResult {
  ok: boolean;
  errors: ValidationIssue[];
  warnings: ValidationIssue[];
}

function checkNormalizedPoint(
  pt: Point,
  sceneId: string,
  path: string,
  issues: ValidationIssue[],
): void {
  if (pt.x < 0 || pt.x > 1 || pt.y < 0 || pt.y > 1 || Number.isNaN(pt.x) || Number.isNaN(pt.y)) {
    issues.push({
      severity: 'error',
      sceneId,
      path,
      message: `Normalized point (${pt.x}, ${pt.y}) is out of bounds [0, 1].`,
    });
  }
}

function checkNormalizedRect(
  rect: Rect,
  sceneId: string,
  path: string,
  issues: ValidationIssue[],
): void {
  if (
    rect.x < 0 ||
    rect.y < 0 ||
    rect.width <= 0 ||
    rect.height <= 0 ||
    rect.x + rect.width > 1.001 ||
    rect.y + rect.height > 1.001
  ) {
    issues.push({
      severity: 'error',
      sceneId,
      path,
      message: `Normalized rect {x:${rect.x}, y:${rect.y}, w:${rect.width}, h:${rect.height}} exceeds [0, 1] viewport.`,
    });
  }
}

function validatePrimitive(
  prim: PrimitiveSpec,
  sceneId: string,
  issues: ValidationIssue[],
): void {
  const base = `primitives[${prim.id}]`;

  if (prim.normalized) {
    switch (prim.kind) {
      case 'callout_line':
        checkNormalizedPoint(prim.anchor, sceneId, `${base}.anchor`, issues);
        checkNormalizedPoint(prim.labelPoint, sceneId, `${base}.labelPoint`, issues);
        break;
      case 'highlighter_wipe':
      case 'redaction_bar':
      case 'timeline_bar':
      case 'progress_meter':
      case 'chamfered_hud_box':
        checkNormalizedRect(prim.rect, sceneId, `${base}.rect`, issues);
        break;
      case 'number_counter':
        checkNormalizedPoint(prim.position, sceneId, `${base}.position`, issues);
        break;
      case 'connector_arrow':
        checkNormalizedPoint(prim.from, sceneId, `${base}.from`, issues);
        checkNormalizedPoint(prim.to, sceneId, `${base}.to`, issues);
        break;
      case 'target_reticle':
      case 'magnifier_loupe':
      case 'stamp_impact_seal':
        checkNormalizedPoint(prim.center, sceneId, `${base}.center`, issues);
        break;
      case 'data_sparkline':
      case 'comparison_bar_race':
      case 'scanner_beam':
      case 'waveform_ribbon':
      case 'split_compare_gauge':
        checkNormalizedRect(prim.rect, sceneId, `${base}.rect`, issues);
        break;
      case 'callout_spotlight_mask':
        checkNormalizedRect(prim.target, sceneId, `${base}.target`, issues);
        break;
      case 'evidence_pin_string':
        prim.points.forEach((pt, idx) => checkNormalizedPoint(pt, sceneId, `${base}.points[${idx}]`, issues));
        break;
      case 'geo_route_path':
        prim.waypoints.forEach((pt, idx) => checkNormalizedPoint(pt, sceneId, `${base}.waypoints[${idx}]`, issues));
        break;
      case 'node_network_graph':
        prim.nodes.forEach((n, idx) => checkNormalizedPoint(n.point, sceneId, `${base}.nodes[${idx}].point`, issues));
        break;
      case 'custom_motion_graphic':
        break;
    }
  }

  if (prim.kind === 'progress_meter' && prim.maxValue !== undefined && prim.maxValue <= 0) {
    issues.push({
      severity: 'error',
      sceneId,
      path: `${base}.maxValue`,
      message: `maxValue must be > 0 (got ${prim.maxValue}).`,
    });
  }

  if (prim.kind === 'timeline_bar' && prim.milestones.length === 0) {
    issues.push({
      severity: 'warning',
      sceneId,
      path: `${base}.milestones`,
      message: 'timeline_bar has zero milestones.',
    });
  }
}

/**
 * Pure pre-flight validator runnable before `npx remotion render`.
 * Catches structural JSON errors, missing media paths, bad playback rates,
 * out-of-bounds normalized coordinates, slot overlaps, and pacing overflows.
 */
export function validateScenes(
  scenes: SceneSpec[],
  viewport: ViewportSpec,
): ValidationResult {
  const issues: ValidationIssue[] = [];
  const seenSceneIds = new Set<string>();

  for (const scene of scenes) {
    const sid = scene.id || '<missing-id>';

    if (!scene.id || scene.id.trim().length === 0) {
      issues.push({
        severity: 'error',
        sceneId: sid,
        path: 'id',
        message: 'Scene id is required and cannot be empty.',
      });
    } else if (seenSceneIds.has(scene.id)) {
      issues.push({
        severity: 'error',
        sceneId: sid,
        path: 'id',
        message: `Duplicate scene id "${scene.id}".`,
      });
    }
    seenSceneIds.add(scene.id);

    if (!Number.isFinite(scene.durationInFrames) || scene.durationInFrames <= 0) {
      issues.push({
        severity: 'error',
        sceneId: sid,
        path: 'durationInFrames',
        message: `durationInFrames must be > 0 (got ${scene.durationInFrames}).`,
      });
      continue;
    }

    // Validate media assets
    for (const [slotKey, asset] of Object.entries(scene.media ?? {})) {
      if (!asset) continue;
      const mPath = `media.${slotKey}`;
      if ((asset.kind === 'video' || asset.kind === 'image') && !asset.src) {
        issues.push({
          severity: 'error',
          sceneId: sid,
          path: `${mPath}.src`,
          message: `Media asset of kind "${asset.kind}" is missing src.`,
        });
      }
      if (asset.startFromFrame !== undefined && asset.startFromFrame < 0) {
        issues.push({
          severity: 'error',
          sceneId: sid,
          path: `${mPath}.startFromFrame`,
          message: `startFromFrame must be >= 0 (got ${asset.startFromFrame}).`,
        });
      }
      if (
        asset.playbackRate !== undefined &&
        (asset.playbackRate <= 0 || asset.playbackRate > 8 || !Number.isFinite(asset.playbackRate))
      ) {
        issues.push({
          severity: 'error',
          sceneId: sid,
          path: `${mPath}.playbackRate`,
          message: `playbackRate must be within (0, 8] (got ${asset.playbackRate}).`,
        });
      }
    }

    // Validate transition durations against scene duration
    if (
      scene.transitionIn &&
      scene.transitionIn.durationInFrames >= scene.durationInFrames
    ) {
      issues.push({
        severity: 'error',
        sceneId: sid,
        path: 'transitionIn.durationInFrames',
        message: `transitionIn (${scene.transitionIn.durationInFrames}f) must be shorter than scene duration (${scene.durationInFrames}f).`,
      });
    }
    if (
      scene.transitionOut &&
      scene.transitionOut.durationInFrames >= scene.durationInFrames
    ) {
      issues.push({
        severity: 'error',
        sceneId: sid,
        path: 'transitionOut.durationInFrames',
        message: `transitionOut (${scene.transitionOut.durationInFrames}f) must be shorter than scene duration (${scene.durationInFrames}f).`,
      });
    }
    if (
      scene.transitionIn &&
      scene.transitionOut &&
      scene.transitionIn.durationInFrames + scene.transitionOut.durationInFrames >
        scene.durationInFrames
    ) {
      issues.push({
        severity: 'warning',
        sceneId: sid,
        path: 'transitions',
        message: `transitionIn (${scene.transitionIn.durationInFrames}f) + transitionOut (${scene.transitionOut.durationInFrames}f) exceed scene duration (${scene.durationInFrames}f).`,
      });
    }

    // Validate resolved layout slots do not overlap caption keepout (except full_bleed/split bg media)
    const slots = resolveLayout(scene.layout, viewport);
    if (slots.caption && slots.lowerThird && rectsOverlap(slots.caption, slots.lowerThird, 2)) {
      issues.push({
        severity: 'error',
        sceneId: sid,
        path: 'layout',
        message: 'Resolved lowerThird slot overlaps caption keepout zone.',
      });
    }
    if (
      slots.caption &&
      slots.secondary &&
      scene.layout.template !== 'split_50_50' &&
      rectsOverlap(slots.caption, slots.secondary, 2)
    ) {
      issues.push({
        severity: 'warning',
        sceneId: sid,
        path: 'layout.secondary',
        message: `Secondary slot overlaps caption keepout in "${scene.layout.template}".`,
      });
    }

    // Validate primitives + uniqueness
    const seenPrimIds = new Set<string>();
    for (const prim of scene.primitives ?? []) {
      if (seenPrimIds.has(prim.id)) {
        issues.push({
          severity: 'error',
          sceneId: sid,
          path: `primitives[${prim.id}]`,
          message: `Duplicate primitive id "${prim.id}" inside scene "${sid}".`,
        });
      }
      seenPrimIds.add(prim.id);
      validatePrimitive(prim, sid, issues);
    }

    // Surface pacing guard auto-clamping warnings
    const { report } = applyPacingToScene(scene, viewport.fps);
    for (const w of report.warnings) {
      issues.push({
        severity: 'warning',
        sceneId: sid,
        path: 'pacing',
        message: w,
      });
    }
  }

  const errors = issues.filter((i) => i.severity === 'error');
  const warnings = issues.filter((i) => i.severity === 'warning');

  return {
    ok: errors.length === 0,
    errors,
    warnings,
  };
}

export interface TimelineValidationResult extends ValidationResult {
  totalDurationInFrames: number;
  overlappingSceneCount: number;
}

/**
 * Validates all scenes AND verifies computed timeline overlap placements.
 */
export function validateTimeline(
  scenes: SceneSpec[],
  viewport: ViewportSpec,
): TimelineValidationResult {
  const base = validateScenes(scenes, viewport);
  const manifest = buildTimelineManifest(scenes, viewport.fps);
  const overlappingSceneCount = manifest.placements.filter(
    (p) => p.overlapInFrames > 0,
  ).length;
  return {
    ...base,
    totalDurationInFrames: manifest.totalDurationInFrames,
    overlappingSceneCount,
  };
}
