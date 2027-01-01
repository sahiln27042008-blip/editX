import type { Point, Rect, ViewportSpec } from '../types';
import { Z_INDEX, clamp } from '../viewport';
import type { ConnectorEdge, ProceduralSlot } from './proceduralLayouts';

/* -------------------------------------------------------------------------- */
/*                       Composable Layout Factory DSL                        */
/* -------------------------------------------------------------------------- */

export type LayoutNode =
  | LayoutSlotLeaf
  | LayoutRowNode
  | LayoutColNode
  | LayoutGridNode
  | LayoutOverlayNode
  | LayoutRadialNode
  | LayoutSpiralNode
  | LayoutShapeNode;

export interface LayoutSlotLeaf {
  op: 'slot';
  id: string;
  borderRadius?: number;
  zOffset?: number;
  opacity?: number;
}

export interface LayoutRowNode {
  op: 'row';
  weights?: number[];
  gutterPx?: number;
  /** When true (default), auto-flips horizontal rows to vertical cols on 9:16 */
  autoReflow?: boolean;
  children: LayoutNode[];
}

export interface LayoutColNode {
  op: 'col';
  weights?: number[];
  gutterPx?: number;
  children: LayoutNode[];
}

export interface LayoutGridNode {
  op: 'grid';
  cols: number;
  rows: number;
  gutterPx?: number;
  prefix?: string;
  /** Auto-caps cols to 2 on 9:16 when true (default) */
  autoReflow?: boolean;
  borderRadius?: number;
}

export type OverlayAnchor =
  | 'top-left'
  | 'top-right'
  | 'bottom-left'
  | 'bottom-right'
  | 'center';

export interface LayoutOverlayItem {
  anchor: OverlayAnchor;
  widthRatio: number; // 0.1..0.95 of parent rect
  heightRatio: number; // 0.1..0.95 of parent rect
  marginPx?: number;
  zOffset?: number;
  node: LayoutNode;
}

export interface LayoutOverlayNode {
  op: 'overlay';
  base: LayoutNode;
  overlays: LayoutOverlayItem[];
}

export interface LayoutRadialNode {
  op: 'radial';
  prefix?: string;
  satellites: number;
  orbitScale?: number;
  hubScale?: number;
  satScale?: number;
}

export interface LayoutSpiralNode {
  op: 'spiral';
  prefix?: string;
  depth: number;
  gutterPx?: number;
}

export interface LayoutShapeNode {
  op: 'shape';
  clipPath?: string;
  rotationDeg?: number;
  borderRadius?: number;
  transform3d?: string;
  opacity?: number;
  zOffset?: number;
  insetPx?: number;
  child: LayoutNode;
}

export interface FactoryResolvedSlot extends ProceduralSlot {
  clipPath?: string;
}

export interface LayoutFactoryResult {
  name?: string;
  mode: ViewportSpec['mode'];
  slots: FactoryResolvedSlot[];
  edges: ConnectorEdge[];
}

function normalizeWeights(count: number, weights?: number[]): number[] {
  if (!weights || weights.length !== count) {
    return new Array<number>(count).fill(1 / count);
  }
  const sum = weights.reduce((acc, w) => acc + Math.max(0.01, w), 0);
  return weights.map((w) => Math.max(0.01, w) / sum);
}

function resolveAnchorRect(parent: Rect, item: LayoutOverlayItem): Rect {
  const m = Math.max(0, item.marginPx ?? 16);
  const w = Math.max(24, Math.round(parent.width * clamp(item.widthRatio, 0.1, 0.95)));
  const h = Math.max(24, Math.round(parent.height * clamp(item.heightRatio, 0.1, 0.95)));

  switch (item.anchor) {
    case 'top-left':
      return { x: parent.x + m, y: parent.y + m, width: w, height: h };
    case 'top-right':
      return { x: parent.x + parent.width - w - m, y: parent.y + m, width: w, height: h };
    case 'bottom-left':
      return { x: parent.x + m, y: parent.y + parent.height - h - m, width: w, height: h };
    case 'bottom-right':
      return { x: parent.x + parent.width - w - m, y: parent.y + parent.height - h - m, width: w, height: h };
    case 'center':
    default:
      return {
        x: parent.x + Math.round((parent.width - w) / 2),
        y: parent.y + Math.round((parent.height - h) / 2),
        width: w,
        height: h,
      };
  }
}

interface InheritedStyle {
  clipPath?: string;
  rotationDeg?: number;
  borderRadius?: number;
  transform3d?: string;
  opacity?: number;
  zOffset: number;
}

function evalNode(
  node: LayoutNode,
  rect: Rect,
  vp: ViewportSpec,
  style: InheritedStyle,
  outSlots: FactoryResolvedSlot[],
  outEdges: ConnectorEdge[],
): void {
  switch (node.op) {
    case 'slot': {
      outSlots.push({
        id: node.id,
        x: Math.round(rect.x),
        y: Math.round(rect.y),
        width: Math.max(12, Math.round(rect.width)),
        height: Math.max(12, Math.round(rect.height)),
        zIndex: Z_INDEX.media + style.zOffset + (node.zOffset ?? 0),
        borderRadius: node.borderRadius ?? style.borderRadius,
        rotationDeg: style.rotationDeg,
        clipPath: style.clipPath,
        transform3d: style.transform3d,
        opacity: node.opacity ?? style.opacity,
      });
      return;
    }

    case 'row': {
      const n = node.children.length;
      if (n === 0) return;
      const shouldFlip = vp.mode === '9:16' && node.autoReflow !== false && n >= 2;
      if (shouldFlip) {
        evalNode(
          { op: 'col', weights: node.weights, gutterPx: node.gutterPx, children: node.children },
          rect,
          vp,
          style,
          outSlots,
          outEdges,
        );
        return;
      }
      const gap = Math.max(0, node.gutterPx ?? 12);
      const avail = Math.max(n * 12, rect.width - gap * (n - 1));
      const ws = normalizeWeights(n, node.weights);
      let cursor = rect.x;
      for (let i = 0; i < n; i++) {
        const w = i === n - 1 ? rect.x + rect.width - cursor : Math.round(avail * ws[i]);
        evalNode(
          node.children[i],
          { x: cursor, y: rect.y, width: Math.max(12, w), height: rect.height },
          vp,
          style,
          outSlots,
          outEdges,
        );
        cursor += w + gap;
      }
      return;
    }

    case 'col': {
      const n = node.children.length;
      if (n === 0) return;
      const gap = Math.max(0, node.gutterPx ?? 12);
      const avail = Math.max(n * 12, rect.height - gap * (n - 1));
      const ws = normalizeWeights(n, node.weights);
      let cursor = rect.y;
      for (let i = 0; i < n; i++) {
        const h = i === n - 1 ? rect.y + rect.height - cursor : Math.round(avail * ws[i]);
        evalNode(
          node.children[i],
          { x: rect.x, y: cursor, width: rect.width, height: Math.max(12, h) },
          vp,
          style,
          outSlots,
          outEdges,
        );
        cursor += h + gap;
      }
      return;
    }

    case 'grid': {
      const rawCols = Math.max(1, Math.round(node.cols));
      const rawRows = Math.max(1, Math.round(node.rows));
      const total = rawCols * rawRows;
      const cols = vp.mode === '9:16' && node.autoReflow !== false ? Math.min(rawCols, 2) : rawCols;
      const rows = Math.ceil(total / cols);
      const gap = Math.max(0, node.gutterPx ?? 10);
      const cw = Math.floor((rect.width - gap * (cols - 1)) / cols);
      const ch = Math.floor((rect.height - gap * (rows - 1)) / rows);
      const prefix = node.prefix ?? 'cell';

      for (let i = 0; i < total; i++) {
        const r = Math.floor(i / cols);
        const c = i % cols;
        outSlots.push({
          id: `${prefix}_${r}_${c}`,
          x: Math.round(rect.x + c * (cw + gap)),
          y: Math.round(rect.y + r * (ch + gap)),
          width: Math.max(12, cw),
          height: Math.max(12, ch),
          zIndex: Z_INDEX.media + style.zOffset + i,
          borderRadius: node.borderRadius ?? style.borderRadius ?? 8,
          rotationDeg: style.rotationDeg,
          clipPath: style.clipPath,
          transform3d: style.transform3d,
          opacity: style.opacity,
        });
      }
      return;
    }

    case 'overlay': {
      evalNode(node.base, rect, vp, style, outSlots, outEdges);
      for (const item of node.overlays) {
        const oRect = resolveAnchorRect(rect, item);
        evalNode(
          item.node,
          oRect,
          vp,
          { ...style, zOffset: style.zOffset + (item.zOffset ?? 5) },
          outSlots,
          outEdges,
        );
      }
      return;
    }

    case 'radial': {
      const prefix = node.prefix ?? 'rad';
      const sats = Math.max(2, Math.min(10, Math.round(node.satellites)));
      const cx = rect.x + rect.width / 2;
      const cy = rect.y + rect.height / 2;
      const hubW = Math.round(Math.min(rect.width, rect.height) * clamp(node.hubScale ?? 0.34, 0.2, 0.52));
      const hubH = Math.round(hubW * 0.72);
      const satW = Math.round(hubW * clamp(node.satScale ?? 0.58, 0.35, 0.85));
      const satH = Math.round(hubH * clamp(node.satScale ?? 0.65, 0.35, 0.85));
      const orbit = clamp(node.orbitScale ?? 0.76, 0.45, 0.96);
      const rx = Math.max(20, (rect.width * 0.5 - satW * 0.55) * orbit);
      const ry = Math.max(20, (rect.height * 0.5 - satH * 0.55) * orbit);

      outSlots.push({
        id: `${prefix}_hub`,
        x: Math.round(cx - hubW / 2),
        y: Math.round(cy - hubH / 2),
        width: hubW,
        height: hubH,
        zIndex: Z_INDEX.media + style.zOffset + 3,
        borderRadius: style.borderRadius ?? 12,
        opacity: style.opacity,
      });

      const hubPt: Point = { x: Math.round(cx), y: Math.round(cy) };
      for (let i = 0; i < sats; i++) {
        const a = (i / sats) * Math.PI * 2 - Math.PI / 2;
        const sx = cx + Math.cos(a) * rx;
        const sy = cy + Math.sin(a) * ry;
        const sid = `${prefix}_sat_${i + 1}`;
        outSlots.push({
          id: sid,
          x: Math.round(sx - satW / 2),
          y: Math.round(sy - satH / 2),
          width: satW,
          height: satH,
          zIndex: Z_INDEX.media + style.zOffset + 2,
          borderRadius: Math.max(6, (style.borderRadius ?? 12) - 2),
          opacity: style.opacity,
        });
        outEdges.push({
          fromId: `${prefix}_hub`,
          toId: sid,
          from: hubPt,
          to: { x: Math.round(sx), y: Math.round(sy) },
        });
      }
      return;
    }

    case 'spiral': {
      const PHI = 1.61803398875;
      const prefix = node.prefix ?? 'phi';
      const levels = Math.max(2, Math.min(6, Math.round(node.depth)));
      const gap = Math.max(0, node.gutterPx ?? 10);
      let rem: Rect = { ...rect };

      for (let i = 0; i < levels; i++) {
        if (i === levels - 1) {
          outSlots.push({
            id: `${prefix}_${i + 1}`,
            x: Math.round(rem.x),
            y: Math.round(rem.y),
            width: Math.max(12, Math.round(rem.width)),
            height: Math.max(12, Math.round(rem.height)),
            zIndex: Z_INDEX.media + style.zOffset + i,
            borderRadius: style.borderRadius ?? Math.max(6, 14 - i * 2),
            rotationDeg: style.rotationDeg,
            opacity: style.opacity,
          });
          break;
        }
        if (rem.width >= rem.height) {
          const wMain = Math.max(12, Math.round(rem.width / PHI) - Math.round(gap / 2));
          outSlots.push({
            id: `${prefix}_${i + 1}`,
            x: Math.round(rem.x),
            y: Math.round(rem.y),
            width: wMain,
            height: Math.max(12, Math.round(rem.height)),
            zIndex: Z_INDEX.media + style.zOffset + i,
            borderRadius: style.borderRadius ?? Math.max(6, 14 - i * 2),
            rotationDeg: style.rotationDeg,
            opacity: style.opacity,
          });
          rem = { x: rem.x + wMain + gap, y: rem.y, width: Math.max(12, rem.width - wMain - gap), height: rem.height };
        } else {
          const hMain = Math.max(12, Math.round(rem.height / PHI) - Math.round(gap / 2));
          outSlots.push({
            id: `${prefix}_${i + 1}`,
            x: Math.round(rem.x),
            y: Math.round(rem.y),
            width: Math.max(12, Math.round(rem.width)),
            height: hMain,
            zIndex: Z_INDEX.media + style.zOffset + i,
            borderRadius: style.borderRadius ?? Math.max(6, 14 - i * 2),
            rotationDeg: style.rotationDeg,
            opacity: style.opacity,
          });
          rem = { x: rem.x, y: rem.y + hMain + gap, width: rem.width, height: Math.max(12, rem.height - hMain - gap) };
        }
      }
      return;
    }

    case 'shape': {
      const ins = Math.max(0, node.insetPx ?? 0);
      const nextRect: Rect = {
        x: rect.x + ins,
        y: rect.y + ins,
        width: Math.max(12, rect.width - ins * 2),
        height: Math.max(12, rect.height - ins * 2),
      };
      evalNode(
        node.child,
        nextRect,
        vp,
        {
          clipPath: node.clipPath ?? style.clipPath,
          rotationDeg: (style.rotationDeg ?? 0) + (node.rotationDeg ?? 0),
          borderRadius: node.borderRadius ?? style.borderRadius,
          transform3d: node.transform3d ?? style.transform3d,
          opacity: node.opacity ?? style.opacity,
          zOffset: style.zOffset + (node.zOffset ?? 0),
        },
        outSlots,
        outEdges,
      );
      return;
    }
  }
}

/**
 * Resolves any declarative Layout Factory DSL JSON tree into exact pixel slots
 * strictly inside `actionSafe` (or custom `bounds`) with automatic 9:16 reflow.
 */
export function resolveLayoutTree(
  tree: LayoutNode,
  vp: ViewportSpec,
  options?: { name?: string; bounds?: Rect },
): LayoutFactoryResult {
  const bounds = options?.bounds ?? vp.safeZones.actionSafe;
  const slots: FactoryResolvedSlot[] = [];
  const edges: ConnectorEdge[] = [];

  evalNode(tree, bounds, vp, { zOffset: 0 }, slots, edges);

  return {
    name: options?.name,
    mode: vp.mode,
    slots,
    edges,
  };
}

/* -------------------------------------------------------------------------- */
/*              5 Ultra-Complex Declarative DSL Showcase Presets              */
/* -------------------------------------------------------------------------- */

export const ULTRA_LAYOUT_PRESETS: Record<string, LayoutNode> = {
  /** 1. Command Center Cockpit: HUD top bar + 3-wing cockpit (telemetry col | radial center | 2x2 angled grid) */
  command_center_cockpit: {
    op: 'col',
    weights: [0.14, 0.86],
    gutterPx: 14,
    children: [
      { op: 'slot', id: 'top_hud_rail', borderRadius: 10 },
      {
        op: 'row',
        weights: [0.22, 0.5, 0.28],
        gutterPx: 14,
        children: [
          {
            op: 'col',
            weights: [0.35, 0.35, 0.3],
            gutterPx: 12,
            children: [
              { op: 'slot', id: 'left_cam_1', borderRadius: 10 },
              { op: 'slot', id: 'left_cam_2', borderRadius: 10 },
              { op: 'slot', id: 'left_hud_metric', borderRadius: 10 },
            ],
          },
          {
            op: 'overlay',
            base: { op: 'radial', prefix: 'core', satellites: 4, orbitScale: 0.8, hubScale: 0.42 },
            overlays: [
              { anchor: 'top-right', widthRatio: 0.26, heightRatio: 0.16, marginPx: 10, node: { op: 'slot', id: 'core_badge', borderRadius: 8 } },
            ],
          },
          {
            op: 'shape',
            transform3d: 'perspective(1200px) rotateY(-12deg)',
            child: { op: 'grid', prefix: 'wing', cols: 2, rows: 2, gutterPx: 10, borderRadius: 10 },
          },
        ],
      },
    ],
  },

  /** 2. Forensic War Room: Full base + skewed dossier + spiral evidence inset + orbital cluster */
  forensic_war_room: {
    op: 'overlay',
    base: { op: 'slot', id: 'war_bg', borderRadius: 14 },
    overlays: [
      {
        anchor: 'top-left',
        widthRatio: 0.36,
        heightRatio: 0.54,
        marginPx: 22,
        zOffset: 6,
        node: {
          op: 'shape',
          rotationDeg: -3,
          borderRadius: 10,
          child: { op: 'slot', id: 'dossier_card' },
        },
      },
      {
        anchor: 'bottom-right',
        widthRatio: 0.44,
        heightRatio: 0.46,
        marginPx: 22,
        zOffset: 8,
        node: { op: 'spiral', prefix: 'ev', depth: 4, gutterPx: 8 },
      },
      {
        anchor: 'top-right',
        widthRatio: 0.28,
        heightRatio: 0.36,
        marginPx: 22,
        zOffset: 7,
        node: { op: 'radial', prefix: 'pin', satellites: 3, orbitScale: 0.78, hubScale: 0.38 },
      },
    ],
  },

  /** 3. Cinema Magazine Spread: Rotated portrait hero + nested spiral header & 2x2 contact sheet */
  cinema_magazine_spread: {
    op: 'row',
    weights: [0.46, 0.54],
    gutterPx: 20,
    children: [
      {
        op: 'overlay',
        base: {
          op: 'shape',
          rotationDeg: -2,
          borderRadius: 16,
          insetPx: 8,
          child: { op: 'slot', id: 'mag_hero' },
        },
        overlays: [
          { anchor: 'bottom-left', widthRatio: 0.38, heightRatio: 0.16, marginPx: 18, node: { op: 'slot', id: 'mag_stamp', borderRadius: 8 } },
        ],
      },
      {
        op: 'col',
        weights: [0.54, 0.46],
        gutterPx: 14,
        children: [
          { op: 'spiral', prefix: 'spread', depth: 3, gutterPx: 10 },
          { op: 'grid', prefix: 'contact', cols: 2, rows: 2, gutterPx: 10, borderRadius: 10 },
        ],
      },
    ],
  },

  /** 4. Cyber Hex Matrix: Perspective left wing + diamond-clipped center hero + telemetry right wing */
  cyber_hex_matrix: {
    op: 'row',
    weights: [0.26, 0.48, 0.26],
    gutterPx: 16,
    children: [
      {
        op: 'shape',
        transform3d: 'perspective(1100px) rotateY(14deg)',
        child: { op: 'grid', prefix: 'lwing', cols: 1, rows: 3, gutterPx: 12, borderRadius: 10 },
      },
      {
        op: 'overlay',
        base: {
          op: 'shape',
          clipPath: 'polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%)',
          child: { op: 'slot', id: 'diamond_core' },
        },
        overlays: [
          { anchor: 'top-left', widthRatio: 0.28, heightRatio: 0.22, marginPx: 6, node: { op: 'slot', id: 'hex_tl', borderRadius: 8 } },
          { anchor: 'bottom-right', widthRatio: 0.28, heightRatio: 0.22, marginPx: 6, node: { op: 'slot', id: 'hex_br', borderRadius: 8 } },
        ],
      },
      {
        op: 'shape',
        transform3d: 'perspective(1100px) rotateY(-14deg)',
        child: { op: 'grid', prefix: 'rwing', cols: 1, rows: 3, gutterPx: 12, borderRadius: 10 },
      },
    ],
  },

  /** 5. Orbital Bento Command: Golden spiral stage + left 3-card bento rail + right orbital cluster */
  orbital_bento_command: {
    op: 'overlay',
    base: { op: 'spiral', prefix: 'stage', depth: 4, gutterPx: 12 },
    overlays: [
      {
        anchor: 'top-left',
        widthRatio: 0.24,
        heightRatio: 0.88,
        marginPx: 18,
        zOffset: 6,
        node: {
          op: 'col',
          weights: [0.34, 0.34, 0.32],
          gutterPx: 10,
          children: [
            { op: 'slot', id: 'rail_1', borderRadius: 12 },
            { op: 'slot', id: 'rail_2', borderRadius: 12 },
            { op: 'slot', id: 'rail_3', borderRadius: 12 },
          ],
        },
      },
      {
        anchor: 'bottom-right',
        widthRatio: 0.34,
        heightRatio: 0.56,
        marginPx: 18,
        zOffset: 7,
        node: { op: 'radial', prefix: 'orb', satellites: 5, orbitScale: 0.82, hubScale: 0.36 },
      },
    ],
  },
};
