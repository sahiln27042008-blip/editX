import React from 'react';
import { AbsoluteFill, Freeze, useCurrentFrame, useVideoConfig } from 'remotion';
import type { TransitionSpec, VelocityVector } from '../types';
import { Z_INDEX, clamp01 } from '../viewport';
import { LetterboxBars } from './LetterboxBars';
import { computeTransitionStyle } from './math';

export interface TransitionHostProps {
  durationInFrames: number;
  transitionIn?: TransitionSpec;
  transitionOut?: TransitionSpec;
  /** Optional handshake hook for sibling camera/ engine at final merge time */
  onVelocityCarry?: (velocity: VelocityVector) => void;
  children: React.ReactNode;
}

/**
 * Wraps a single scene inside Remotion and applies deterministic
 * frame-accurate Tier 1 + Tier 2 + Tier 3 + Tier 4 enter/exit transitions.
 */
export const TransitionHost: React.FC<TransitionHostProps> = ({
  durationInFrames,
  transitionIn,
  transitionOut,
  onVelocityCarry,
  children,
}) => {
  const frame = useCurrentFrame();
  const { width, height } = useVideoConfig();

  const inDur = transitionIn?.durationInFrames ?? 0;
  const outDur = transitionOut?.durationInFrames ?? 0;

  const isEntering = inDur > 0 && frame < inDur;
  const isExiting = outDur > 0 && frame >= durationInFrames - outDur;

  const inOut = isEntering
    ? computeTransitionStyle(transitionIn, clamp01(frame / inDur), 'in')
    : { containerStyle: {} };

  const outOut = isExiting
    ? computeTransitionStyle(
        transitionOut,
        clamp01((frame - (durationInFrames - outDur)) / outDur),
        'out',
      )
    : { containerStyle: {} };

  const carry = inOut.velocityCarry ?? outOut.velocityCarry;
  if (carry && onVelocityCarry) {
    onVelocityCarry(carry);
  }

  let content = children;
  if (
    transitionOut?.type === 'hold_frame' &&
    frame >= durationInFrames - transitionOut.durationInFrames
  ) {
    content = <Freeze frame={transitionOut.freezeAtFrame}>{children}</Freeze>;
  } else if (
    transitionIn?.type === 'stutter_cut' &&
    isEntering &&
    inOut.stutterFrameStep
  ) {
    const step = inOut.stutterFrameStep;
    const quantized = Math.floor(frame / step) * step;
    content = <Freeze frame={quantized}>{children}</Freeze>;
  }

  const showLetterboxIn = transitionIn?.type === 'letterbox_bars';
  const letterboxProgress = showLetterboxIn
    ? clamp01(frame / Math.max(1, inDur))
    : 0;

  const activeBlur = inOut.svgBlur ?? outOut.svgBlur;
  const activeDisplacement = inOut.svgDisplacement ?? outOut.svgDisplacement;

  return (
    <AbsoluteFill
      style={{
        ...inOut.containerStyle,
        ...outOut.containerStyle,
      }}
    >
      {(activeBlur || activeDisplacement) && (
        <svg width={0} height={0} style={{ position: 'absolute' }}>
          <defs>
            {activeBlur && (
              <filter id={activeBlur.id}>
                <feGaussianBlur
                  stdDeviation={`${activeBlur.stdDeviationX.toFixed(1)} ${activeBlur.stdDeviationY.toFixed(1)}`}
                />
              </filter>
            )}
            {activeDisplacement && (
              <filter id={activeDisplacement.id}>
                <feTurbulence
                  type="fractalNoise"
                  baseFrequency={activeDisplacement.baseFrequency.toFixed(4)}
                  numOctaves={2}
                  seed={activeDisplacement.seed}
                  result="turb"
                />
                <feDisplacementMap
                  in="SourceGraphic"
                  in2="turb"
                  scale={activeDisplacement.scale.toFixed(1)}
                  xChannelSelector="R"
                  yChannelSelector="G"
                />
              </filter>
            )}
          </defs>
        </svg>
      )}

      {content}

      {showLetterboxIn && transitionIn?.type === 'letterbox_bars' && (
        <LetterboxBars
          progress={letterboxProgress}
          viewportWidth={width}
          viewportHeight={height}
          targetAspect={transitionIn.targetAspect}
          barColor={transitionIn.barColor}
        />
      )}

      {inOut.edgeStyle && (
        <div style={{ ...inOut.edgeStyle, zIndex: Z_INDEX.transitions + 1 }} />
      )}
      {outOut.edgeStyle && (
        <div style={{ ...outOut.edgeStyle, zIndex: Z_INDEX.transitions + 1 }} />
      )}
      {inOut.overlayStyle && (
        <div style={{ ...inOut.overlayStyle, zIndex: Z_INDEX.transitions + 2 }} />
      )}
      {outOut.overlayStyle && (
        <div style={{ ...outOut.overlayStyle, zIndex: Z_INDEX.transitions + 2 }} />
      )}
    </AbsoluteFill>
  );
};
