import React, { useMemo } from 'react';
import { AbsoluteFill, Sequence, useVideoConfig } from 'remotion';
import type { SceneSpec, VelocityVector, ViewportSpec } from '../types';
import { Z_INDEX, getViewport } from '../viewport';
import { buildTimelineManifest, type TimelineManifest } from './cues';
import { SceneRenderer } from './SceneRenderer';

export interface SceneVelocityHandoff {
  sceneId: string;
  sceneIndex: number;
  velocity: VelocityVector;
}

export interface TimelineAssemblerProps {
  scenes: SceneSpec[];
  /** Optional override; defaults to Remotion video config */
  viewport?: ViewportSpec;
  /** Optional callback receiving the unified timeline manifest (for cinematic_audio_engine merge) */
  onManifestReady?: (manifest: TimelineManifest) => void;
  /** Optional handshake hook exposing transition velocity vectors for sibling camera/ engine */
  onVelocityCarry?: (handoff: SceneVelocityHandoff) => void;
}

/**
 * Multi-scene Remotion sequencer strictly inside scene-engine/.
 * Automatically overlaps consecutive scenes by `transitionIn.durationInFrames`
 * across all Tier 1–5 and `custom_pipeline` transitions without touching
 * text-engine/, camera/, cinematic_audio_engine, or color grading.
 */
export const TimelineAssembler: React.FC<TimelineAssemblerProps> = ({
  scenes,
  viewport: viewportOverride,
  onManifestReady,
  onVelocityCarry,
}) => {
  const { width, height, fps } = useVideoConfig();

  const viewport = useMemo<ViewportSpec>(() => {
    if (viewportOverride) return viewportOverride;
    const mode = height > width ? '9:16' : '16:9';
    return getViewport(mode, fps);
  }, [viewportOverride, width, height, fps]);

  const manifest = useMemo(() => {
    const m = buildTimelineManifest(scenes, viewport.fps);
    if (onManifestReady) onManifestReady(m);
    return m;
  }, [scenes, viewport.fps, onManifestReady]);

  return (
    <AbsoluteFill style={{ backgroundColor: '#000000' }}>
      {manifest.placements.map((placement) => {
        const scene = placement.scene;
        const transitionHostZ = Z_INDEX.background + placement.index;
        return (
          <Sequence
            key={placement.sceneId}
            name={placement.sceneId}
            from={placement.startFrame}
            durationInFrames={placement.durationInFrames}
            layout="none"
          >
            <AbsoluteFill style={{ zIndex: transitionHostZ }}>
              <SceneRenderer
                scene={scene}
                viewport={viewport}
                onVelocityCarry={
                  onVelocityCarry
                    ? (velocity) =>
                        onVelocityCarry({
                          sceneId: placement.sceneId,
                          sceneIndex: placement.index,
                          velocity,
                        })
                    : undefined
                }
              />
            </AbsoluteFill>
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};
