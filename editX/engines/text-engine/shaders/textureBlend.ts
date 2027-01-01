/**
 * Layer 2B Shaders — Texture-Inside-Text & Grunge Surface Blending
 *
 * Allows concrete, brushed steel, parchment, or gold foil textures to erode,
 * scratch, or illuminate directly inside/across glyph silhouettes.
 */

import { clamp } from '../math';
import type { CinemaBlendMode } from './blendModes';

export interface TextureBlendConfig {
  /** Image/video URL or asset key (e.g. grunge concrete, brushed steel, gold foil) */
  textureSrc: string;
  /** Blend mode compositing the texture onto/through the text glyphs */
  blendMode: CinemaBlendMode;
  /** 0..1 texture influence strength */
  opacity: number;
  /** Scale multiplier for texture UV tiling */
  scale: number;
  /** Contrast multiplier applied to texture luminance before blending */
  contrast: number;
  /** Invert texture luminance (great for turning black scratches into eroded alpha holes) */
  invert?: boolean;
  /** Use texture luminance as an alpha-mask erosion map on the glyphs */
  erodeAlpha?: boolean;
}

export interface CssTextTextureStyle {
  backgroundImage: string;
  backgroundColor?: string;
  backgroundBlendMode?: string;
  backgroundSize: string;
  backgroundPosition: string;
  backgroundClip: 'text';
  WebkitBackgroundClip: 'text';
  color: 'transparent';
  WebkitTextFillColor: 'transparent';
}

export function createTextureBlend(
  textureSrc: string,
  options: Partial<Omit<TextureBlendConfig, 'textureSrc'>> = {}
): TextureBlendConfig {
  return {
    textureSrc,
    blendMode: options.blendMode ?? 'overlay',
    opacity: clamp(options.opacity ?? 0.85, 0, 1),
    scale: Math.max(0.1, options.scale ?? 1),
    contrast: Math.max(0.1, options.contrast ?? 1.2),
    invert: options.invert ?? false,
    erodeAlpha: options.erodeAlpha ?? false,
  };
}

/**
 * Generates CSS properties that clip a texture strictly inside the text glyphs
 * (leaving the background completely untouched). Ideal for DOM / Remotion HTML.
 */
export function toCssTextTextureStyle(
  config: TextureBlendConfig,
  tintColor?: string
): CssTextTextureStyle {
  const sizePct = Math.round(config.scale * 100);
  const style: CssTextTextureStyle = {
    backgroundImage: `url("${config.textureSrc}")`,
    backgroundSize: config.scale === 1 ? 'cover' : `${sizePct}% auto`,
    backgroundPosition: 'center',
    backgroundClip: 'text',
    WebkitBackgroundClip: 'text',
    color: 'transparent',
    WebkitTextFillColor: 'transparent',
  };

  if (tintColor) {
    style.backgroundColor = tintColor;
    style.backgroundBlendMode = config.blendMode;
  }

  return style;
}

/** Emits a ready-to-embed SVG <filter> blending an external texture image into SourceGraphic */
export function buildTextureBlendSvgFilter(
  filterId: string,
  config: TextureBlendConfig
): string {
  const feMode =
    config.blendMode === 'screen' ||
    config.blendMode === 'multiply' ||
    config.blendMode === 'overlay' ||
    config.blendMode === 'darken' ||
    config.blendMode === 'lighten' ||
    config.blendMode === 'color-dodge' ||
    config.blendMode === 'color-burn' ||
    config.blendMode === 'hard-light' ||
    config.blendMode === 'soft-light' ||
    config.blendMode === 'difference' ||
    config.blendMode === 'exclusion'
      ? config.blendMode
      : 'normal';

  return `<filter id="${filterId}" x="0%" y="0%" width="100%" height="100%">
  <feImage href="${config.textureSrc}" result="tex" preserveAspectRatio="xMidYMid slice" />
  <feBlend in="SourceGraphic" in2="tex" mode="${feMode}" result="blended" />
  <feComposite in="blended" in2="SourceAlpha" operator="in" />
</filter>`;
}
