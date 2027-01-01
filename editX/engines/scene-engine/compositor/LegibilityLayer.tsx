import React from 'react';
import { computeSceneScrims } from '../scrims';
import type { LayoutSlots, ScrimConfig, ViewportSpec } from '../types';

export interface LegibilityLayerProps {
  slots: LayoutSlots;
  viewport: ViewportSpec;
  scrim?: ScrimConfig;
}

/**
 * Automatic contrast-protection layer placed strictly beneath text/HUD
 * slots and above camera-coupled media. Never requires ad-hoc gradient divs.
 */
export const LegibilityLayer: React.FC<LegibilityLayerProps> = ({
  slots,
  viewport,
  scrim,
}) => {
  const scrims = computeSceneScrims(slots, viewport, scrim);
  if (scrims.length === 0) return null;

  return (
    <>
      {scrims.map((s) => (
        <div key={s.id} style={s.style} />
      ))}
    </>
  );
};
