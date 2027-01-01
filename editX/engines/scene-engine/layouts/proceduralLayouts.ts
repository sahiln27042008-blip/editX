import type { Point, Rect, ViewportSpec } from '../types';
import { Z_INDEX, clamp } from '../viewport';

export interface ProceduralSlot extends Rect {
  id: string;
  zIndex: number;
  borderRadius?: number;
  rotationDeg?: number;
  scale?: number;
  opacity?: number;
  /** Optional CSS 3D transform metadata (for perspective_wall / spotlight_stack) */
  transform3d?: string;
}

export interface ConnectorEdge {
  fromId: string;
  toId: string;
  from: Point;
  to: Point;
}

export interface ProceduralLayoutResult {
  kind:
    | 'radial_hub'
    | 'perspective_wall'
    | 'golden_spiral_focus'
    | 'masonry_waterfall'
    | 'focus_spotlight_stack'
    | 'smart_auto_packer';
  slots: ProceduralSlot[];
  edges?: ConnectorEdge[];
  perspectivePx?: number;
}

/* 1. Radial Hub: 1 central anchor node + N orbiting satellites */
export function computeRadialHubLayout(
  vp: ViewportSpec,
  satelliteCount = 6,
  orbitScale = 0.72,
): ProceduralLayoutResult {
  const ts = vp.safeZones.titleSafe;
  const cx = ts.x + ts.width / 2;
  const cy = ts.y + ts.height / 2;
  const count = Math.max(2, Math.min(12, Math.round(satelliteCount)));
  const hubW = Math.round(Math.min(ts.width, ts.height) * 0.34);
  const hubH = Math.round(hubW * 0.68);
  const satW = Math.round(hubW * 0.62);
  const satH = Math.round(hubH * 0.68);
  const rx = Math.round((ts.width * 0.5 - satW * 0.6) * clamp(orbitScale, 0.45, 0.95));
  const ry = Math.round((ts.height * 0.5 - satH * 0.6) * clamp(orbitScale, 0.45, 0.95));

  const hub: ProceduralSlot = {
    id: 'hub',
    x: Math.round(cx - hubW / 2),
    y: Math.round(cy - hubH / 2),
    width: hubW,
    height: hubH,
    borderRadius: 16,
    zIndex: Z_INDEX.media + 2,
  };

  const slots: ProceduralSlot[] = [hub];
  const edges: ConnectorEdge[] = [];

  for (let i = 0; i < count; i++) {
    const a = (i / count) * Math.PI * 2 - Math.PI / 2;
    const scx = cx + Math.cos(a) * rx;
    const scy = cy + Math.sin(a) * ry;
    const id = `sat_${i + 1}`;
    slots.push({
      id,
      x: Math.round(scx - satW / 2),
      y: Math.round(scy - satH / 2),
      width: satW,
      height: satH,
      borderRadius: 12,
      zIndex: Z_INDEX.media + 1,
    });
    edges.push({
      fromId: 'hub',
      toId: id,
      from: { x: Math.round(cx), y: Math.round(cy) },
      to: { x: Math.round(scx), y: Math.round(scy) },
    });
  }

  return { kind: 'radial_hub', slots, edges };
}

/* 2. Perspective Wall: 3D skewed multi-column evidence wall */
export function computePerspectiveWallLayout(
  vp: ViewportSpec,
  cols = 3,
  rows = 2,
  tiltYDeg = -16,
  tiltXDeg = 6,
): ProceduralLayoutResult {
  const ts = vp.safeZones.actionSafe;
  const gap = 18;
  const cw = Math.floor((ts.width - gap * (cols - 1)) / cols);
  const ch = Math.floor((ts.height - gap * (rows - 1)) / rows);
  const slots: ProceduralSlot[] = [];

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const colBias = cols > 1 ? (c / (cols - 1)) * 2 - 1 : 0;
      const ry = Number((tiltYDeg * (1 - 0.18 * colBias)).toFixed(2));
      const rx = Number((tiltXDeg * (r === 0 ? 1 : -0.6)).toFixed(2));
      slots.push({
        id: `wall_${r}_${c}`,
        x: ts.x + c * (cw + gap),
        y: ts.y + r * (ch + gap),
        width: cw,
        height: ch,
        borderRadius: 10,
        zIndex: Z_INDEX.media + r * cols + c,
        transform3d: `perspective(1200px) rotateY(${ry}deg) rotateX(${rx}deg)`,
      });
    }
  }
  return { kind: 'perspective_wall', slots, perspectivePx: 1200 };
}

/* 3. Golden Spiral Focus: Fibonacci 1.618:1 recursive subdivision */
export function computeGoldenSpiralLayout(
  vp: ViewportSpec,
  depth = 4,
  gutterPx = 12,
): ProceduralLayoutResult {
  const PHI = 1.61803398875;
  let rem: Rect = { ...vp.safeZones.actionSafe };
  const slots: ProceduralSlot[] = [];
  const levels = Math.max(2, Math.min(6, Math.round(depth)));

  for (let i = 0; i < levels; i++) {
    const isLast = i === levels - 1;
    if (isLast) {
      slots.push({
        id: `phi_${i + 1}`,
        x: Math.round(rem.x),
        y: Math.round(rem.y),
        width: Math.max(16, Math.round(rem.width)),
        height: Math.max(16, Math.round(rem.height)),
        borderRadius: Math.max(6, 16 - i * 2),
        zIndex: Z_INDEX.media + i,
      });
      break;
    }

    const splitVert = rem.width >= rem.height;
    if (splitVert) {
      const wMain = Math.round(rem.width / PHI) - Math.round(gutterPx / 2);
      slots.push({
        id: `phi_${i + 1}`,
        x: Math.round(rem.x),
        y: Math.round(rem.y),
        width: Math.max(16, wMain),
        height: Math.max(16, Math.round(rem.height)),
        borderRadius: Math.max(6, 16 - i * 2),
        zIndex: Z_INDEX.media + i,
      });
      rem = {
        x: rem.x + wMain + gutterPx,
        y: rem.y,
        width: rem.width - wMain - gutterPx,
        height: rem.height,
      };
    } else {
      const hMain = Math.round(rem.height / PHI) - Math.round(gutterPx / 2);
      slots.push({
        id: `phi_${i + 1}`,
        x: Math.round(rem.x),
        y: Math.round(rem.y),
        width: Math.max(16, Math.round(rem.width)),
        height: Math.max(16, hMain),
        borderRadius: Math.max(6, 16 - i * 2),
        zIndex: Z_INDEX.media + i,
      });
      rem = {
        x: rem.x,
        y: rem.y + hMain + gutterPx,
        width: rem.width,
        height: rem.height - hMain - gutterPx,
      };
    }
  }
  return { kind: 'golden_spiral_focus', slots };
}

/* 4. Masonry Waterfall: greedy shortest-column archive packer */
export function computeMasonryWaterfallLayout(
  vp: ViewportSpec,
  aspects: number[] = [1.5, 0.78, 1.25, 1.65, 0.85, 1.4],
  cols = 3,
  gutterPx = 14,
): ProceduralLayoutResult {
  const ts = vp.safeZones.actionSafe;
  const colCount = Math.max(2, Math.min(5, vp.mode === '9:16' ? Math.min(cols, 2) : cols));
  const colW = Math.floor((ts.width - gutterPx * (colCount - 1)) / colCount);
  const heights = new Array<number>(colCount).fill(ts.y);
  const slots: ProceduralSlot[] = [];

  aspects.forEach((rawAsp, i) => {
    const asp = clamp(rawAsp, 0.55, 2.4);
    let minCol = 0;
    for (let c = 1; c < colCount; c++) {
      if (heights[c] < heights[minCol]) minCol = c;
    }
    const cardH = Math.round(colW / asp);
    const y = heights[minCol];
    if (y + cardH <= ts.y + ts.height + 60) {
      slots.push({
        id: `tile_${i + 1}`,
        x: ts.x + minCol * (colW + gutterPx),
        y,
        width: colW,
        height: Math.min(cardH, Math.max(60, ts.y + ts.height - y)),
        borderRadius: 12,
        zIndex: Z_INDEX.media + i,
      });
    }
    heights[minCol] = y + cardH + gutterPx;
  });

  return { kind: 'masonry_waterfall', slots };
}

/* 5. Focus Spotlight Stack: Z-depth fanned card deck */
export function computeFocusSpotlightStackLayout(
  vp: ViewportSpec,
  cardCount = 5,
  activeIndex = 2,
): ProceduralLayoutResult {
  const ts = vp.safeZones.titleSafe;
  const count = Math.max(3, Math.min(9, Math.round(cardCount)));
  const active = Math.max(0, Math.min(count - 1, activeIndex));
  const cx = ts.x + ts.width / 2;
  const cy = ts.y + ts.height / 2;
  const baseW = Math.round(ts.width * (vp.mode === '9:16' ? 0.68 : 0.42));
  const baseH = Math.round(ts.height * (vp.mode === '9:16' ? 0.48 : 0.68));
  const stepX = Math.round(ts.width * (vp.mode === '9:16' ? 0.14 : 0.13));

  const slots: ProceduralSlot[] = [];
  for (let i = 0; i < count; i++) {
    const delta = i - active;
    const dist = Math.abs(delta);
    const scale = Number(clamp(1 - dist * 0.13, 0.55, 1).toFixed(3));
    const w = Math.round(baseW * scale);
    const h = Math.round(baseH * scale);
    slots.push({
      id: `card_${i + 1}`,
      x: Math.round(cx + delta * stepX - w / 2),
      y: Math.round(cy - h / 2 + dist * 16),
      width: w,
      height: h,
      scale,
      opacity: Number(clamp(1 - dist * 0.22, 0.32, 1).toFixed(2)),
      rotationDeg: Number((delta * 4.5).toFixed(2)),
      borderRadius: 16,
      zIndex: Z_INDEX.media + (count - dist) * 2,
    });
  }
  return { kind: 'focus_spotlight_stack', slots };
}

/* 6. Smart Auto-Packer: picks optimal geometry purely from asset count + aspect ratios */
export function computeSmartAutoPackerLayout(
  vp: ViewportSpec,
  assets: Array<{ id: string; aspect: number }>,
): ProceduralLayoutResult {
  const n = assets.length;
  if (n <= 1) {
    return {
      kind: 'smart_auto_packer',
      slots: [
        {
          id: assets[0]?.id ?? 'hero',
          ...vp.safeZones.actionSafe,
          borderRadius: 14,
          zIndex: Z_INDEX.media,
        },
      ],
    };
  }
  if (n === 2) {
    const ts = vp.safeZones.actionSafe;
    const gap = 16;
    const hw = Math.floor((ts.width - gap) / 2);
    return {
      kind: 'smart_auto_packer',
      slots: [
        { id: assets[0].id, x: ts.x, y: ts.y, width: hw, height: ts.height, borderRadius: 12, zIndex: Z_INDEX.media },
        { id: assets[1].id, x: ts.x + hw + gap, y: ts.y, width: ts.width - hw - gap, height: ts.height, borderRadius: 12, zIndex: Z_INDEX.media },
      ],
    };
  }
  if (n <= 4) {
    const res = computeGoldenSpiralLayout(vp, n, 14);
    return {
      kind: 'smart_auto_packer',
      slots: res.slots.map((s, idx) => ({ ...s, id: assets[idx]?.id ?? s.id })),
    };
  }
  const res = computeMasonryWaterfallLayout(
    vp,
    assets.map((a) => a.aspect),
    vp.mode === '9:16' ? 2 : 3,
    14,
  );
  return {
    kind: 'smart_auto_packer',
    slots: res.slots.map((s, idx) => ({ ...s, id: assets[idx]?.id ?? s.id })),
  };
}
