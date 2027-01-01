import React from "react";
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

export type HeroTitleProps = {
  eyebrow: string;
  title: string;
  accentColor: string;
  textColor: string;
  scrimOpacity: number;
};

export const HeroTitleOverlay: React.FC<HeroTitleProps> = ({
  eyebrow,
  title,
  accentColor,
  textColor,
  scrimOpacity,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const enter = spring({
    frame,
    fps,
    config: { damping: 16, stiffness: 180, mass: 0.7 },
  });
  const exit = interpolate(
    frame,
    [Math.max(0, durationInFrames - 8), durationInFrames - 1],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
  );

  const opacity = Math.min(1, enter) * exit;
  const translateY = interpolate(enter, [0, 1], [34, 0]);
  const letterSpacing = interpolate(enter, [0, 1], [0.22, 0.06]);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: "transparent",
        justifyContent: "flex-start",
        alignItems: "center",
        paddingTop: "18%",
        fontFamily: "'Segoe UI', 'Inter', Arial, sans-serif",
      }}
    >
      <div
        style={{
          position: "absolute",
          top: "13%",
          width: "90%",
          height: "24%",
          borderRadius: 999,
          background: `radial-gradient(ellipse at center, rgba(0,0,0,${scrimOpacity}) 0%, rgba(0,0,0,0) 72%)`,
          opacity,
          pointerEvents: "none",
        }}
      />
      <div
        style={{
          position: "relative",
          textAlign: "center",
          opacity,
          transform: `translateY(${translateY}px)`,
        }}
      >
        <div
          style={{
            fontSize: 34,
            fontWeight: 700,
            letterSpacing: "0.28em",
            color: accentColor,
            textTransform: "uppercase",
            textShadow: "0 3px 14px rgba(0,0,0,0.65)",
            marginBottom: 14,
          }}
        >
          {eyebrow}
        </div>
        <div
          style={{
            fontSize: 138,
            fontWeight: 900,
            lineHeight: 0.96,
            letterSpacing: `${letterSpacing}em`,
            color: textColor,
            textTransform: "uppercase",
            textShadow: "0 10px 30px rgba(0,0,0,0.72)",
          }}
        >
          {title}
        </div>
      </div>
    </AbsoluteFill>
  );
};
