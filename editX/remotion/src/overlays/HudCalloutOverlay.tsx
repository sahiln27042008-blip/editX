import React from "react";
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

export type HudRegion =
  | "top_left"
  | "top_right"
  | "bottom_left"
  | "bottom_right"
  | "center_top";

export type HudCalloutProps = {
  label: string;
  value: string;
  region: HudRegion;
  accentColor: string;
  textColor: string;
};

const REGION_STYLE: Record<HudRegion, React.CSSProperties> = {
  top_left: { top: 88, left: 48 },
  top_right: { top: 88, right: 48 },
  bottom_left: { bottom: 136, left: 48 },
  bottom_right: { bottom: 136, right: 48 },
  center_top: { top: 88, left: "50%", transform: "translateX(-50%)" },
};

export const HudCalloutOverlay: React.FC<HudCalloutProps> = ({
  label,
  value,
  region,
  accentColor,
  textColor,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  // Fast ~0.15s ease-out entrance
  const enter = spring({
    frame,
    fps,
    durationInFrames: Math.max(4, Math.round(fps * 0.18)),
    config: { damping: 20, stiffness: 280, mass: 0.5 },
  });
  const exit = interpolate(
    frame,
    [Math.max(0, durationInFrames - 5), durationInFrames - 1],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
  );

  const opacity = Math.min(1, enter) * exit;
  const shiftX = interpolate(enter, [0, 1], [-22, 0]);
  const pos = REGION_STYLE[region];

  return (
    <AbsoluteFill style={{ backgroundColor: "transparent" }}>
      <div
        style={{
          position: "absolute",
          ...pos,
          opacity,
          transform:
            region === "center_top"
              ? `translateX(-50%) translateY(${shiftX}px)`
              : `translateX(${shiftX}px)`,
          padding: "18px 26px",
          borderRadius: 12,
          backgroundColor: "rgba(10, 14, 20, 0.72)",
          borderLeft: `5px solid ${accentColor}`,
          boxShadow: "0 12px 32px rgba(0, 0, 0, 0.45)",
          fontFamily: "'Segoe UI', 'Inter', Arial, sans-serif",
          minWidth: 320,
        }}
      >
        <div
          style={{
            fontSize: 20,
            fontWeight: 700,
            letterSpacing: "0.22em",
            color: accentColor,
            textTransform: "uppercase",
            marginBottom: 6,
          }}
        >
          {label}
        </div>
        <div
          style={{
            fontSize: 38,
            fontWeight: 800,
            letterSpacing: "0.02em",
            color: textColor,
            lineHeight: 1.1,
          }}
        >
          {value}
        </div>
      </div>
    </AbsoluteFill>
  );
};
