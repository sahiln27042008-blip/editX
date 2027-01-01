/**
 * Layer 2 Modifier — Velocity-Based Directional Motion Blur (180° Shutter Angle)
 *
 * Computes exact pixel displacement vector from the previous frame's transform delta
 * (or phase velocity approximation) so fast slides and spring slams produce crisp
 * cinema smear instead of flat uniform Gaussian blur.
 */

import { clamp } from '../math';
import type { ModifierContext, TextModifier, UnitRenderState } from '../types';
import type { MotionBlurEffect } from './types';

export interface MotionBlurOptions {
  /** 180 = standard cinema film shutter; 360 = heavy dream smear */
  shutterAngleDeg?: number;
  /** Clamp max blur trail length in px */
  maxBlurPx?: number;
  /** Minimum pixel speed per frame before smear activates */
  thresholdPx?: number;
  /** Max ghost sub-samples for renderer */
  maxSamples?: number;
}

export function computeMotionBlur(
  state: UnitRenderState,
  prevX: number,
  prevY: number,
  options: MotionBlurOptions = {}
): MotionBlurEffect | undefined {
  const shutter = (options.shutterAngleDeg ?? 180) / 360;
  const maxBlur = options.maxBlurPx ?? 28;
  const threshold = options.thresholdPx ?? 1.25;
  const maxSamples = options.maxSamples ?? 9;

  const vx = state.transform.x - prevX;
  const vy = state.transform.y - prevY;
  const rawSpeed = Math.hypot(vx, vy);

  if (rawSpeed < threshold) return undefined;

  const magnitudePx = clamp(rawSpeed * shutter * 1.4, 0, maxBlur);
  const angleDeg = (Math.atan2(vy, vx) * 180) / Math.PI;
  const samples = Math.max(3, Math.min(maxSamples, Math.ceil(magnitudePx / 3) | 1));

  return { velocityX: vx, velocityY: vy, magnitudePx, angleDeg, samples };
}

/**
 * Pure frame-deterministic velocity motion blur modifier.
 * Approximates entrance/exit slide velocity directly from progressIn/progressOut.
 */
export function withVelocityMotionBlur(options: MotionBlurOptions = {}): TextModifier {
  return (state: UnitRenderState, ctx: ModifierContext): UnitRenderState => {
    const { entrance, exit } = ctx.node.timing;
    let vx = 0;
    let vy = 0;

    if (state.progressIn > 0 && state.progressIn < 1 && entrance.kind === 'slide') {
      const inv = 1 - state.progressIn;
      const framesIn = Math.max(1, (entrance.durationMs / 1000) * ctx.fps);
      vx += ((entrance.offsetX ?? 0) * inv * 2.2) / framesIn;
      vy += ((entrance.offsetY ?? 36) * inv * 2.2) / framesIn;
    }

    if (state.progressOut > 0 && state.progressOut < 1 && exit.kind === 'slide') {
      const framesOut = Math.max(1, (exit.durationMs / 1000) * ctx.fps);
      vx += ((exit.offsetX ?? 0) * state.progressOut * 2.2) / framesOut;
      vy += ((exit.offsetY ?? -28) * state.progressOut * 2.2) / framesOut;
    }

    const speed = Math.hypot(vx, vy);
    const threshold = options.thresholdPx ?? 0.6;
    if (speed < threshold) return state;

    const shutter = (options.shutterAngleDeg ?? 180) / 360;
    const magnitudePx = clamp(speed * shutter * 1.8, 0, options.maxBlurPx ?? 28);
    const angleDeg = (Math.atan2(vy, vx) * 180) / Math.PI;
    const samples = Math.max(3, Math.min(options.maxSamples ?? 9, Math.ceil(magnitudePx / 3) | 1));

    return {
      ...state,
      effects: {
        ...state.effects,
        motionBlur: { velocityX: vx, velocityY: vy, magnitudePx, angleDeg, samples },
      },
    };
  };
}
