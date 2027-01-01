import React from "react";
import { Composition } from "remotion";
import { HeroTitleOverlay } from "./overlays/HeroTitleOverlay";
import { HudCalloutOverlay } from "./overlays/HudCalloutOverlay";

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="HeroTitleOverlay"
        component={HeroTitleOverlay}
        durationInFrames={90}
        fps={30}
        width={1080}
        height={1920}
        defaultProps={{
          eyebrow: "BUGATTI MOLSHEIM",
          title: "CHIRON",
          accentColor: "#F5C542",
          textColor: "#F8FAFC",
          scrimOpacity: 0.34,
        }}
      />
      <Composition
        id="HudCalloutOverlay"
        component={HudCalloutOverlay}
        durationInFrames={90}
        fps={30}
        width={1080}
        height={1920}
        defaultProps={{
          label: "POWERPLANT · W16",
          value: "1,500 HP · QUAD-TURBO",
          region: "bottom_left",
          accentColor: "#F5C542",
          textColor: "#F8FAFC",
        }}
      />
    </>
  );
};
