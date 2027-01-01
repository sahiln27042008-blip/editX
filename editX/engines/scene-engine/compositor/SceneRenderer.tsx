import React from 'react';
import { AbsoluteFill, Img, OffthreadVideo, useCurrentFrame } from 'remotion';
import { resolveLayout } from '../layouts';
import { applyPacingToScene } from '../pacing';
import { LegibilityLayer } from './LegibilityLayer';
import { PrimitiveRenderer } from '../primitives';
import { TransitionHost } from '../transitions/TransitionHost';
import type { MediaAssetSpec, SceneSpec, SlotRect, VelocityVector, ViewportSpec } from '../types';
import {
  Z_INDEX,
  focalPointToObjectPosition,
  resolveEnvelopeProgress,
} from '../viewport';

export interface SceneRendererProps {
  scene: SceneSpec;
  viewport: ViewportSpec;
  /** Optional custom slot renderer override (e.g. R3F, charts, text-engine blocks) */
  renderCustomSlot?: (slot: SlotRect, asset?: MediaAssetSpec) => React.ReactNode;
  /** Forwarded to TransitionHost for sibling camera/ engine momentum handoff */
  onVelocityCarry?: (velocity: VelocityVector) => void;
}

const SlotMedia: React.FC<{
  slot: SlotRect;
  asset?: MediaAssetSpec;
  renderCustomSlot?: (slot: SlotRect, asset?: MediaAssetSpec) => React.ReactNode;
}> = ({ slot, asset, renderCustomSlot }) => {
  const rotation = slot.rotationDeg ? `rotate(${slot.rotationDeg}deg)` : undefined;

  const boxStyle: React.CSSProperties = {
    position: 'absolute',
    left: slot.x,
    top: slot.y,
    width: slot.width,
    height: slot.height,
    zIndex: slot.zIndex,
    borderRadius: slot.borderRadius,
    overflow: slot.overflow ?? 'hidden',
    transform: rotation,
    boxShadow:
      slot.rotationDeg !== undefined
        ? '0 22px 60px rgba(0, 0, 0, 0.55)'
        : undefined,
  };

  if (renderCustomSlot) {
    const custom = renderCustomSlot(slot, asset);
    if (custom !== undefined && custom !== null) {
      return <div style={boxStyle}>{custom}</div>;
    }
  }

  if (!asset) {
    return null;
  }

  const fit = asset.fitMode ?? slot.fitMode ?? 'cover';
  const objectFit: React.CSSProperties['objectFit'] =
    fit === 'contain' ? 'contain' : 'cover';
  const objectPosition = focalPointToObjectPosition(
    asset.focalPoint ?? slot.focalPoint,
  );

  if (asset.kind === 'color') {
    return (
      <div
        style={{
          ...boxStyle,
          backgroundColor: asset.color ?? '#141518',
          opacity: asset.opacity ?? 1,
        }}
      />
    );
  }

  if (asset.kind === 'video' && asset.src) {
    return (
      <div style={boxStyle}>
        <OffthreadVideo
          src={asset.src}
          startFrom={asset.startFromFrame}
          playbackRate={asset.playbackRate ?? 1}
          muted={asset.muted ?? true}
          style={{
            width: '100%',
            height: '100%',
            objectFit,
            objectPosition,
            opacity: asset.opacity ?? 1,
          }}
        />
      </div>
    );
  }

  if (asset.kind === 'image' && asset.src) {
    return (
      <div style={boxStyle}>
        <Img
          src={asset.src}
          style={{
            width: '100%',
            height: '100%',
            objectFit,
            objectPosition,
            opacity: asset.opacity ?? 1,
          }}
        />
      </div>
    );
  }

  return null;
};

export const SceneRenderer: React.FC<SceneRendererProps> = ({
  scene,
  viewport,
  renderCustomSlot,
  onVelocityCarry,
}) => {
  const frame = useCurrentFrame();
  const { scene: pacedScene } = applyPacingToScene(scene, viewport.fps);
  const slots = resolveLayout(pacedScene.layout, viewport);
  const cam = scene.cameraTransform;

  const cameraStyle: React.CSSProperties = cam
    ? {
        position: 'absolute',
        inset: 0,
        transformOrigin: cam.transformOrigin ?? '50% 50%',
        transform: `translate3d(${cam.x ?? 0}px, ${cam.y ?? 0}px, 0) scale(${cam.scale ?? 1}) rotate(${cam.rotateDeg ?? 0}deg)`,
        willChange: 'transform',
      }
    : { position: 'absolute', inset: 0 };

  const worldPrimitives = (pacedScene.primitives ?? []).filter((p) => !p.screenSpace);
  const screenPrimitives = (pacedScene.primitives ?? []).filter((p) => p.screenSpace);

  const vignette =
    scene.layout.template === 'full_bleed'
      ? (scene.layout.vignetteStrength ?? 0.38)
      : 0;

  return (
    <TransitionHost
      durationInFrames={scene.durationInFrames}
      transitionIn={scene.transitionIn}
      transitionOut={scene.transitionOut}
      onVelocityCarry={onVelocityCarry}
    >
      <AbsoluteFill
        style={{
          backgroundColor: scene.backgroundColor ?? '#0B0B0C',
          overflow: 'hidden',
        }}
      >
        {/* Background Layer */}
        {slots.background && (
          <SlotMedia
            slot={slots.background}
            asset={scene.media?.background}
            renderCustomSlot={renderCustomSlot}
          />
        )}

        {/* Camera-coupled World Group (Media + World Motion Graphics) */}
        <div style={{ ...cameraStyle, zIndex: Z_INDEX.cameraGroup }}>
          {slots.primary && (
            <SlotMedia
              slot={slots.primary}
              asset={scene.media?.primary}
              renderCustomSlot={renderCustomSlot}
            />
          )}
          {slots.secondary && (
            <SlotMedia
              slot={slots.secondary}
              asset={scene.media?.secondary}
              renderCustomSlot={renderCustomSlot}
            />
          )}
          {slots.overlay && (
            <SlotMedia
              slot={slots.overlay}
              asset={scene.media?.overlay}
              renderCustomSlot={renderCustomSlot}
            />
          )}
          {slots.legend && (
            <SlotMedia
              slot={slots.legend}
              asset={scene.media?.legend}
              renderCustomSlot={renderCustomSlot}
            />
          )}

          {/* World-space Primitives (move naturally with camera zoom/pan) */}
          <div style={{ position: 'absolute', inset: 0, zIndex: Z_INDEX.motionGraphics, pointerEvents: 'none' }}>
            {worldPrimitives.map((prim) => {
              const p = resolveEnvelopeProgress(
                frame,
                scene.durationInFrames,
                prim.timing,
                prim.progressOverride,
              );
              return (
                <PrimitiveRenderer
                  key={prim.id}
                  spec={prim}
                  viewport={viewport}
                  progress={p}
                  slots={slots}
                />
              );
            })}
          </div>
        </div>

        {/* Split 50/50 Divider */}
        {scene.layout.template === 'split_50_50' && (scene.layout.gutterPx ?? 8) > 0 && slots.primary && (
          <div
            style={{
              position: 'absolute',
              zIndex: Z_INDEX.motionGraphics + 5,
              backgroundColor: scene.layout.dividerColor ?? '#FFD835',
              pointerEvents: 'none',
              ...((scene.layout.orientation ?? (viewport.mode === '16:9' ? 'vertical' : 'horizontal')) === 'vertical'
                ? {
                    left: slots.primary.x + slots.primary.width,
                    top: 0,
                    width: scene.layout.gutterPx ?? 8,
                    height: viewport.height,
                  }
                : {
                    left: 0,
                    top: slots.primary.y + slots.primary.height,
                    width: viewport.width,
                    height: scene.layout.gutterPx ?? 8,
                  }),
            }}
          />
        )}

        {/* Atmosphere Vignette */}
        {vignette > 0 && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              zIndex: Z_INDEX.atmosphere,
              pointerEvents: 'none',
              background: `radial-gradient(ellipse at center, rgba(0,0,0,0) 48%, rgba(0,0,0,${vignette}) 100%)`,
            }}
          />
        )}

        {/* Dynamic Scrim & Legibility Layer (Tier 2 Milestone 2) */}
        <LegibilityLayer slots={slots} viewport={viewport} scrim={pacedScene.scrim} />

        {/* Screen-space Primitives */}
        {screenPrimitives.length > 0 && (
          <div style={{ position: 'absolute', inset: 0, zIndex: Z_INDEX.text - 10, pointerEvents: 'none' }}>
            {screenPrimitives.map((prim) => {
              const p = resolveEnvelopeProgress(
                frame,
                scene.durationInFrames,
                prim.timing,
                prim.progressOverride,
              );
              return (
                <PrimitiveRenderer
                  key={prim.id}
                  spec={prim}
                  viewport={viewport}
                  progress={p}
                  slots={slots}
                />
              );
            })}
          </div>
        )}

        {/* Lower Third Slot */}
        {slots.lowerThird && scene.lowerThird && (
          <div
            style={{
              position: 'absolute',
              left: slots.lowerThird.x,
              top: slots.lowerThird.y,
              maxWidth: slots.lowerThird.width,
              zIndex: slots.lowerThird.zIndex,
              padding: '16px 24px',
              backgroundColor: 'rgba(11, 11, 12, 0.84)',
              backdropFilter: 'blur(12px)',
              borderLeft: `4px solid ${scene.lowerThird.accentColor ?? '#FFD835'}`,
              borderRadius: 4,
              color: '#FFFFFF',
              fontFamily: 'Inter, system-ui, sans-serif',
            }}
          >
            <div style={{ fontSize: 30, fontWeight: 800, lineHeight: 1.15 }}>
              {scene.lowerThird.title}
            </div>
            {scene.lowerThird.subtitle && (
              <div style={{ fontSize: 18, fontWeight: 500, opacity: 0.78, marginTop: 4 }}>
                {scene.lowerThird.subtitle}
              </div>
            )}
          </div>
        )}

        {/* Citation Strip */}
        {slots.citation && scene.citationText && (
          <div
            style={{
              position: 'absolute',
              left: slots.citation.x,
              top: slots.citation.y,
              width: slots.citation.width,
              zIndex: slots.citation.zIndex,
              color: 'rgba(255,255,255,0.6)',
              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
              fontSize: 14,
              letterSpacing: '0.04em',
            }}
          >
            {scene.citationText}
          </div>
        )}

        {/* Caption Keepout Slot */}
        {slots.caption && scene.captionText && (
          <div
            style={{
              position: 'absolute',
              left: slots.caption.x,
              top: slots.caption.y,
              width: slots.caption.width,
              height: slots.caption.height,
              zIndex: slots.caption.zIndex,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              textAlign: 'center',
              color: '#FFFFFF',
              fontFamily: 'Inter, system-ui, sans-serif',
              fontSize: viewport.mode === '9:16' ? 56 : 42,
              fontWeight: 900,
              textTransform: 'uppercase',
              textShadow: '0 4px 16px rgba(0,0,0,0.85)',
              pointerEvents: 'none',
            }}
          >
            {scene.captionText}
          </div>
        )}
      </AbsoluteFill>
    </TransitionHost>
  );
};