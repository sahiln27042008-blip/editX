import type {
  AudioStaggerManifestEntry,
  CueEvent,
  SceneSpec,
  TransitionSpec,
} from '../types';
import { applyPacingToScene } from '../pacing';

const NON_OVERLAPPING_TRANSITIONS = new Set<string>([
  'hard_cut',
  'j_l_cut',
  'hold_frame',
  'letterbox_bars',
  'stutter_cut',
]);

/**
 * Returns how many frames an incoming transition should overlap the preceding
 * scene on the timeline. All cross-scene visual transitions (Tiers 1–5 and
 * `custom_pipeline`) overlap by `durationInFrames`; in-place transitions return 0.
 */
export function getTransitionOverlapFrames(transitionIn?: TransitionSpec): number {
  if (!transitionIn || NON_OVERLAPPING_TRANSITIONS.has(transitionIn.type)) {
    return 0;
  }
  return Math.max(0, Math.round(transitionIn.durationInFrames ?? 0));
}

export interface TimelineScenePlacement {
  sceneId: string;
  index: number;
  startFrame: number;
  endFrame: number;
  durationInFrames: number;
  overlapInFrames: number;
  audioStartFrame: number;
  audioEndFrame: number;
  scene: SceneSpec;
}

export interface TimelineManifest {
  totalDurationInFrames: number;
  placements: TimelineScenePlacement[];
  audioStagger: AudioStaggerManifestEntry[];
  cues: CueEvent[];
}

/**
 * Extracts frame-accurate SFX cues, scene overlap placements, and J/L-cut
 * audio stagger windows across an ordered array of SceneSpecs.
 */
export function buildTimelineManifest(scenes: SceneSpec[], fps = 30): TimelineManifest {
  const cues: CueEvent[] = [];
  const audioStagger: AudioStaggerManifestEntry[] = [];
  const placements: TimelineScenePlacement[] = [];
  let cursor = 0;

  for (let i = 0; i < scenes.length; i++) {
    const rawScene = scenes[i];
    const { scene } = applyPacingToScene(rawScene, fps);
    const visualStart = cursor;
    const rawOverlap = i === 0 ? 0 : getTransitionOverlapFrames(scene.transitionIn);
    const prevDuration = i > 0 ? placements[i - 1].durationInFrames : 0;
    const overlapIn = i === 0 ? 0 : Math.min(rawOverlap, Math.max(0, prevDuration - 1));

    const effectiveStart = Math.max(0, visualStart - overlapIn);
    const visualEnd = effectiveStart + scene.durationInFrames;

    cues.push({
      frame: effectiveStart,
      kind: 'scene_enter',
      sceneId: scene.id,
      sourceId: scene.layout.template,
    });

    // J-cut pre-roll & L-cut tail tracking
    let audioStart = effectiveStart;
    let audioEnd = visualEnd;

    if (scene.transitionIn?.type === 'j_l_cut' && scene.transitionIn.audioPreRollFrames) {
      const pre = Math.max(0, scene.transitionIn.audioPreRollFrames);
      audioStart = Math.max(0, effectiveStart - pre);
      cues.push({
        frame: audioStart,
        kind: 'audio_pre_roll',
        sceneId: scene.id,
        sourceId: 'j_cut',
        meta: { preRollFrames: pre },
      });
    }

    if (scene.transitionOut?.type === 'j_l_cut' && scene.transitionOut.audioTailFrames) {
      const tail = Math.max(0, scene.transitionOut.audioTailFrames);
      audioEnd = visualEnd + tail;
      cues.push({
        frame: visualEnd,
        kind: 'audio_tail',
        sceneId: scene.id,
        sourceId: 'l_cut',
        meta: { tailFrames: tail },
      });
    }

    placements.push({
      sceneId: scene.id,
      index: i,
      startFrame: effectiveStart,
      endFrame: visualEnd,
      durationInFrames: scene.durationInFrames,
      overlapInFrames: overlapIn,
      audioStartFrame: audioStart,
      audioEndFrame: audioEnd,
      scene,
    });

    audioStagger.push({
      sceneId: scene.id,
      visualStartFrame: effectiveStart,
      visualEndFrame: visualEnd,
      audioStartFrame: audioStart,
      audioEndFrame: audioEnd,
    });

    // Transition cues
    if (
      scene.transitionIn &&
      scene.transitionIn.type !== 'hard_cut' &&
      scene.transitionIn.type !== 'j_l_cut'
    ) {
      cues.push({
        frame: effectiveStart,
        kind: 'transition_start',
        sceneId: scene.id,
        sourceId: scene.transitionIn.type,
        meta: {
          durationInFrames: scene.transitionIn.durationInFrames,
          overlapInFrames: overlapIn,
        },
      });
      if (
        scene.transitionIn.type === 'flash_hit' ||
        scene.transitionIn.type === 'strobe_iris_slam'
      ) {
        cues.push({
          frame:
            effectiveStart +
            Math.max(1, Math.round(scene.transitionIn.durationInFrames * 0.25)),
          kind: 'transition_peak',
          sceneId: scene.id,
          sourceId: scene.transitionIn.type,
        });
      }
    }

    // Primitive cues
    for (const prim of scene.primitives ?? []) {
      const startFrame = effectiveStart + (prim.timing?.startFrame ?? 0);
      const inFrames = Math.max(1, prim.timing?.inFrames ?? 12);

      cues.push({
        frame: startFrame,
        kind: 'primitive_in',
        sceneId: scene.id,
        sourceId: prim.id,
        tag: prim.cueTag ?? prim.kind,
      });

      cues.push({
        frame: startFrame + inFrames,
        kind: 'primitive_land',
        sceneId: scene.id,
        sourceId: prim.id,
        tag: prim.cueTag ?? prim.kind,
      });

      if (prim.timing?.outFrames && prim.timing.outFrames > 0) {
        const holdEnd =
          typeof prim.timing.holdFrames === 'number'
            ? startFrame + inFrames + prim.timing.holdFrames
            : visualEnd - prim.timing.outFrames;
        cues.push({
          frame: Math.max(startFrame + inFrames, holdEnd),
          kind: 'primitive_out',
          sceneId: scene.id,
          sourceId: prim.id,
          tag: prim.cueTag ?? prim.kind,
        });
      }
    }

    cursor = visualEnd;
  }

  cues.sort((a, b) => a.frame - b.frame);

  return {
    totalDurationInFrames: cursor,
    placements,
    audioStagger,
    cues,
  };
}
