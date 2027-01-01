/**
 * Shader — Print-Press Ink Bleed & Roughened Paper Edges
 *
 * Generates SVG <filter> markup using feTurbulence + feDisplacementMap + soft edge blur
 * so digital vector type blends organically onto archival footage and dossiers.
 */

import type { InkBleedConfig } from './types';

export function createInkBleed(
  filterId: string,
  options: Partial<Omit<InkBleedConfig, 'enabled' | 'filterId'>> = {}
): InkBleedConfig {
  return {
    enabled: true,
    filterId,
    frequency: options.frequency ?? 0.055,
    numOctaves: options.numOctaves ?? 2,
    displacementPx: options.displacementPx ?? 1.8,
    bleedBlurPx: options.bleedBlurPx ?? 0.45,
  };
}

/** Emits a ready-to-embed SVG <filter> string for DOM/Remotion/SVG pipelines */
export function buildInkBleedSvgFilter(config: InkBleedConfig): string {
  return `<filter id="${config.filterId}" x="-15%" y="-15%" width="130%" height="130%">
  <feTurbulence type="fractalNoise" baseFrequency="${config.frequency}" numOctaves="${config.numOctaves}" result="noise" />
  <feDisplacementMap in="SourceGraphic" in2="noise" scale="${config.displacementPx}" xChannelSelector="R" yChannelSelector="G" result="roughened" />
  <feGaussianBlur in="roughened" stdDeviation="${config.bleedBlurPx}" result="bleed" />
  <feMerge>
    <feMergeNode in="bleed" />
    <feMergeNode in="roughened" />
  </feMerge>
</filter>`;
}
