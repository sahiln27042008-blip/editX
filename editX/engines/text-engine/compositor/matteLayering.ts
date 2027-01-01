/**
 * Layer 3 Compositor — Subject Occlusion (Background -> Text -> Foreground Subject Mask)
 */

import type { CompositeLayer, MatteMaskConfig } from './types';

export interface OcclusionStackInput {
  bgId?: string;
  textId: string;
  textZDepth?: number;
  subjectMatte: MatteMaskConfig;
  hudId?: string;
}

/**
 * Builds the deterministic cinema occlusion stack so titles pass physically BEHIND
 * segmented people, buildings, vehicles, or chess pieces.
 */
export function buildOcclusionStack(input: OcclusionStackInput): CompositeLayer[] {
  const stack: CompositeLayer[] = [
    {
      id: input.bgId ?? 'bg_footage',
      kind: 'video-bg',
      zDepth: -100,
      plane: 'background',
      opacity: 1,
    },
    {
      id: input.textId,
      kind: 'text',
      zDepth: input.textZDepth ?? -20,
      plane: 'behind-subject',
      opacity: 1,
    },
    {
      id: 'fg_subject_matte',
      kind: 'subject-matte',
      zDepth: 0,
      plane: 'midground',
      matte: input.subjectMatte,
      opacity: 1,
    },
  ];

  if (input.hudId) {
    stack.push({
      id: input.hudId,
      kind: 'hud',
      zDepth: 100,
      plane: 'hud',
      opacity: 1,
    });
  }

  return stack.sort((a, b) => a.zDepth - b.zDepth);
}
