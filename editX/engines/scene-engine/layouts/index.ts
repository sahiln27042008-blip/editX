import type { LayoutConfig, LayoutSlots, ViewportSpec } from '../types';
import { computeChartHeroLayout } from './chartHero';
import { computeDossierTabletopLayout } from './dossierTabletop';
import {
  computeBeforeAfterSliderLayout,
  computeBentoGridLayout,
  computeLetterboxFrameLayout,
  computeNewspaperClippingLayout,
  computeQuoteHeroLayout,
  computeSplitDiagonalLayout,
  computeTimelineTrackLayout,
  computeTripleStripLayout,
  computeTriptychAsymmetricLayout,
} from './extendedLayouts';
import { computeFullBleedLayout } from './fullBleed';
import { computeMapFocusLayout } from './mapFocus';
import { computePipCornerLayout } from './pipCorner';
import { computeSplit5050Layout } from './split5050';

export function resolveLayout(config: LayoutConfig, viewport: ViewportSpec): LayoutSlots {
  switch (config.template) {
    case 'full_bleed':
      return computeFullBleedLayout(config, viewport);
    case 'split_50_50':
      return computeSplit5050Layout(config, viewport);
    case 'dossier_tabletop':
      return computeDossierTabletopLayout(config, viewport);
    case 'pip_corner':
      return computePipCornerLayout(config, viewport);
    case 'map_focus':
      return computeMapFocusLayout(config, viewport);
    case 'chart_hero':
      return computeChartHeroLayout(config, viewport);
    case 'letterbox_frame':
      return computeLetterboxFrameLayout(config, viewport);
    case 'triple_strip':
      return computeTripleStripLayout(config, viewport);
    case 'quote_hero':
      return computeQuoteHeroLayout(config, viewport);
    case 'before_after_slider':
      return computeBeforeAfterSliderLayout(config, viewport);
    case 'triptych_asymmetric':
      return computeTriptychAsymmetricLayout(config, viewport);
    case 'timeline_track':
      return computeTimelineTrackLayout(config, viewport);
    case 'bento_grid':
      return computeBentoGridLayout(config, viewport);
    case 'split_diagonal':
      return computeSplitDiagonalLayout(config, viewport);
    case 'newspaper_clipping':
      return computeNewspaperClippingLayout(config, viewport);
  }
}

export {
  computeFullBleedLayout,
  computeSplit5050Layout,
  computeDossierTabletopLayout,
  computePipCornerLayout,
  computeMapFocusLayout,
  computeChartHeroLayout,
  computeLetterboxFrameLayout,
  computeTripleStripLayout,
  computeQuoteHeroLayout,
  computeBeforeAfterSliderLayout,
  computeTriptychAsymmetricLayout,
  computeTimelineTrackLayout,
  computeBentoGridLayout,
  computeSplitDiagonalLayout,
  computeNewspaperClippingLayout,
};

export * from './evidenceBoard';
export * from './proceduralLayouts';
export * from './factory';
