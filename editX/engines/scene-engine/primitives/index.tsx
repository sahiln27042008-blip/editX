import React from 'react';
import type { PrimitiveSpec, SlotRect, ViewportSpec } from '../types';
import { CalloutLine } from './CalloutLine';
import { ChamferedHudBox } from './ChamferedHudBox';
import { ConnectorArrow } from './ConnectorArrow';
import { CustomMotionGraphic, resolveRegisteredPrimitive } from './factory';
import { HighlighterWipe } from './HighlighterWipe';
import { NumberCounter } from './NumberCounter';
import { ProgressMeter } from './ProgressMeter';
import { RedactionBar } from './RedactionBar';
import {
  ComparisonBarRace,
  DataSparkline,
  EvidencePinString,
  MagnifierLoupe,
  ScannerBeam,
  TargetReticle,
} from './Tier2Primitives';
import {
  CalloutSpotlightMask,
  GeoRoutePath,
  NodeNetworkGraph,
  SplitCompareGauge,
  StampImpactSeal,
  WaveformRibbon,
} from './Tier3Primitives';
import { TimelineBar } from './TimelineBar';

export interface PrimitiveRendererProps {
  spec: PrimitiveSpec;
  viewport: ViewportSpec;
  progress: number;
  slots?: Record<string, SlotRect | undefined>;
}

export const PrimitiveRenderer: React.FC<PrimitiveRendererProps> = ({
  spec,
  viewport,
  progress,
  slots,
}) => {
  const registered = resolveRegisteredPrimitive(spec.kind);
  if (registered) {
    return <>{registered(spec, viewport, progress, slots)}</>;
  }

  switch (spec.kind) {
    // Tier 1
    case 'callout_line':
      return <CalloutLine spec={spec} viewport={viewport} progress={progress} />;
    case 'highlighter_wipe':
      return <HighlighterWipe spec={spec} viewport={viewport} progress={progress} />;
    case 'redaction_bar':
      return <RedactionBar spec={spec} viewport={viewport} progress={progress} />;
    case 'number_counter':
      return <NumberCounter spec={spec} viewport={viewport} progress={progress} />;
    case 'timeline_bar':
      return <TimelineBar spec={spec} viewport={viewport} progress={progress} />;
    case 'progress_meter':
      return <ProgressMeter spec={spec} viewport={viewport} progress={progress} />;
    case 'chamfered_hud_box':
      return <ChamferedHudBox spec={spec} viewport={viewport} progress={progress} />;
    case 'connector_arrow':
      return <ConnectorArrow spec={spec} viewport={viewport} progress={progress} />;
    // Tier 2
    case 'target_reticle':
      return <TargetReticle spec={spec} viewport={viewport} progress={progress} />;
    case 'magnifier_loupe':
      return <MagnifierLoupe spec={spec} viewport={viewport} progress={progress} />;
    case 'data_sparkline':
      return <DataSparkline spec={spec} viewport={viewport} progress={progress} />;
    case 'comparison_bar_race':
      return <ComparisonBarRace spec={spec} viewport={viewport} progress={progress} />;
    case 'evidence_pin_string':
      return <EvidencePinString spec={spec} viewport={viewport} progress={progress} />;
    case 'scanner_beam':
      return <ScannerBeam spec={spec} viewport={viewport} progress={progress} />;
    // Tier 3
    case 'geo_route_path':
      return <GeoRoutePath spec={spec} viewport={viewport} progress={progress} />;
    case 'node_network_graph':
      return <NodeNetworkGraph spec={spec} viewport={viewport} progress={progress} />;
    case 'waveform_ribbon':
      return <WaveformRibbon spec={spec} viewport={viewport} progress={progress} />;
    case 'split_compare_gauge':
      return <SplitCompareGauge spec={spec} viewport={viewport} progress={progress} />;
    case 'stamp_impact_seal':
      return <StampImpactSeal spec={spec} viewport={viewport} progress={progress} />;
    case 'callout_spotlight_mask':
      return <CalloutSpotlightMask spec={spec} viewport={viewport} progress={progress} />;
    // Tier 4 Factory DSL
    case 'custom_motion_graphic':
      return <CustomMotionGraphic spec={spec} viewport={viewport} progress={progress} slots={slots} />;
  }
};

export {
  CalloutLine,
  HighlighterWipe,
  RedactionBar,
  NumberCounter,
  TimelineBar,
  ProgressMeter,
  ChamferedHudBox,
  ConnectorArrow,
  TargetReticle,
  MagnifierLoupe,
  DataSparkline,
  ComparisonBarRace,
  EvidencePinString,
  ScannerBeam,
  GeoRoutePath,
  NodeNetworkGraph,
  WaveformRibbon,
  SplitCompareGauge,
  StampImpactSeal,
  CalloutSpotlightMask,
};

export * from './factory';
