/**
 * Layer 4 Rules — Broadcast Safe Areas (16:9 Cinema + 9:16 Reels/Shorts/TikTok)
 */

export type SafeAreaProfile = 'cinema-16x9' | 'vertical-9x16';

export interface SafeZoneBounds {
  profile: SafeAreaProfile;
  /** Innermost guaranteed-readable box for titles/captions */
  titleSafe: { x: number; y: number; width: number; height: number };
  /** Outer box keeping graphics inside overscan/action margins */
  actionSafe: { x: number; y: number; width: number; height: number };
}

/**
 * Computes exact pixel safe-zone rectangles:
 * - 16:9 cinema: SMPTE Action-Safe (90%) and Title-Safe (80%)
 * - 9:16 vertical: clears top status bar, bottom caption/audio bar, and right icon rail
 */
export function getSafeAreaBounds(
  viewportWidth: number,
  viewportHeight: number,
  profile: SafeAreaProfile = 'cinema-16x9'
): SafeZoneBounds {
  if (profile === 'vertical-9x16') {
    const padL = viewportWidth * 0.06;
    const padR = viewportWidth * 0.16; // clears Shorts/Reels/TikTok action buttons
    const padT = viewportHeight * 0.11;
    const padB = viewportHeight * 0.22; // clears handle, caption, and scrub bar
    return {
      profile,
      actionSafe: {
        x: viewportWidth * 0.04,
        y: viewportHeight * 0.06,
        width: viewportWidth * 0.92,
        height: viewportHeight * 0.88,
      },
      titleSafe: {
        x: padL,
        y: padT,
        width: viewportWidth - padL - padR,
        height: viewportHeight - padT - padB,
      },
    };
  }

  // Standard SMPTE 16:9 cinema/broadcast safe areas
  return {
    profile,
    actionSafe: {
      x: viewportWidth * 0.05,
      y: viewportHeight * 0.05,
      width: viewportWidth * 0.9,
      height: viewportHeight * 0.9,
    },
    titleSafe: {
      x: viewportWidth * 0.1,
      y: viewportHeight * 0.1,
      width: viewportWidth * 0.8,
      height: viewportHeight * 0.8,
    },
  };
}

/** Clamps a point (x, y) into the Title-Safe rectangle */
export function clampToTitleSafe(
  x: number,
  y: number,
  bounds: SafeZoneBounds
): { x: number; y: number } {
  const ts = bounds.titleSafe;
  return {
    x: Math.max(ts.x, Math.min(ts.x + ts.width, x)),
    y: Math.max(ts.y, Math.min(ts.y + ts.height, y)),
  };
}
