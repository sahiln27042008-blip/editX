import React from 'react';
import type {
  CueEvent,
  CustomMotionGraphicSpec,
  MotionEaseKind,
  MotionGraphicAtom,
  MotionGraphicNode,
  MotionNodeTiming,
  MotionNodeTransform,
  Point,
  PrimitiveSpec,
  Rect,
  SlotRect,
  ViewportSpec,
} from '../types';
import {
  clamp01,
  easeInOutCubic,
  easeOutCubic,
} from '../viewport';

export type CustomPrimitiveRenderer = (
  spec: PrimitiveSpec,
  viewport: ViewportSpec,
  progress: number,
  slots?: Record<string, SlotRect | undefined>,
) => React.ReactNode;

const PRIMITIVE_REGISTRY = new Map<string, CustomPrimitiveRenderer>();

/** Register a custom motion-graphic primitive at runtime without editing PrimitiveRenderer. */
export function registerPrimitive(kind: string, renderer: CustomPrimitiveRenderer): void {
  PRIMITIVE_REGISTRY.set(kind, renderer);
}

export function resolveRegisteredPrimitive(kind: string): CustomPrimitiveRenderer | undefined {
  return PRIMITIVE_REGISTRY.get(kind);
}

export function listRegisteredPrimitives(): string[] {
  return Array.from(PRIMITIVE_REGISTRY.keys());
}

/** v1 Factory helper for flat declarative JSON motion-graphics specs. */
export function createCustomPrimitive(
  id: string,
  atoms: MotionGraphicAtom[],
  options?: {
    normalized?: boolean;
    motion?: CustomMotionGraphicSpec['motion'];
    anchorSlotId?: string;
    fallbackRect?: Rect;
    cueTag?: string;
  },
): CustomMotionGraphicSpec {
  return {
    id,
    kind: 'custom_motion_graphic',
    normalized: options?.normalized ?? true,
    motion: options?.motion ?? 'stagger_cascade',
    anchorSlotId: options?.anchorSlotId,
    fallbackRect: options?.fallbackRect,
    cueTag: options?.cueTag,
    atoms,
  };
}

/** v2 Hierarchical Motion Graphics DSL builder (groups, repeaters, per-node timelines, slot anchoring). */
export function createMotionGraph(
  id: string,
  nodes: MotionGraphicNode[],
  options?: {
    normalized?: boolean;
    motion?: CustomMotionGraphicSpec['motion'];
    anchorSlotId?: string;
    fallbackRect?: Rect;
    cueTag?: string;
  },
): CustomMotionGraphicSpec {
  return {
    id,
    kind: 'custom_motion_graphic',
    normalized: options?.normalized ?? true,
    motion: options?.motion ?? 'easeOutCubic',
    anchorSlotId: options?.anchorSlotId,
    fallbackRect: options?.fallbackRect,
    cueTag: options?.cueTag,
    nodes,
  };
}

/* -------------------------------------------------------------------------- */
/*                       Anchor Frame & 9:16 Auto-Reflow                      */
/* -------------------------------------------------------------------------- */

export interface AnchorFrame {
  x: number;
  y: number;
  width: number;
  height: number;
  /** Uniform scale factor relative to a 1080p reference short edge so radii/chamfers auto-fit 9:16 slots */
  scaleFactor: number;
  anchored: boolean;
}

/**
 * Resolves the active coordinate frame for a CustomMotionGraphicSpec.
 * When `anchorSlotId` is provided and present in `slots`, all normalized (0..1)
 * coordinates and pixel radii automatically reflow inside that slot across 16:9 and 9:16.
 */
export function resolveAnchorFrame(
  spec: CustomMotionGraphicSpec,
  viewport: ViewportSpec,
  slots?: Record<string, SlotRect | undefined>,
): AnchorFrame {
  const refShortEdge = Math.min(viewport.width, viewport.height);
  if (spec.anchorSlotId && slots) {
    const slot = slots[spec.anchorSlotId];
    if (slot) {
      const slotShort = Math.min(slot.width, slot.height);
      return {
        x: slot.x,
        y: slot.y,
        width: slot.width,
        height: slot.height,
        scaleFactor: Math.max(0.25, slotShort / Math.max(1, refShortEdge)),
        anchored: true,
      };
    }
  }
  if (spec.fallbackRect) {
    const norm = spec.normalized ?? true;
    const fx = norm ? spec.fallbackRect.x * viewport.width : spec.fallbackRect.x;
    const fy = norm ? spec.fallbackRect.y * viewport.height : spec.fallbackRect.y;
    const fw = norm ? spec.fallbackRect.width * viewport.width : spec.fallbackRect.width;
    const fh = norm ? spec.fallbackRect.height * viewport.height : spec.fallbackRect.height;
    return {
      x: fx,
      y: fy,
      width: fw,
      height: fh,
      scaleFactor: Math.max(0.25, Math.min(fw, fh) / Math.max(1, refShortEdge)),
      anchored: true,
    };
  }
  return {
    x: 0,
    y: 0,
    width: viewport.width,
    height: viewport.height,
    scaleFactor: Math.max(0.45, refShortEdge / 1080),
    anchored: false,
  };
}

function resolvePointInFrame(pt: Point, frame: AnchorFrame, normalized: boolean): Point {
  if (!normalized) {
    return { x: frame.x + pt.x, y: frame.y + pt.y };
  }
  return {
    x: frame.x + pt.x * frame.width,
    y: frame.y + pt.y * frame.height,
  };
}

function resolveRectInFrame(rect: Rect, frame: AnchorFrame, normalized: boolean): Rect {
  if (!normalized) {
    return {
      x: frame.x + rect.x,
      y: frame.y + rect.y,
      width: rect.width,
      height: rect.height,
    };
  }
  return {
    x: frame.x + rect.x * frame.width,
    y: frame.y + rect.y * frame.height,
    width: rect.width * frame.width,
    height: rect.height * frame.height,
  };
}

/* -------------------------------------------------------------------------- */
/*                       Timeline Window, Loop & Easing                       */
/* -------------------------------------------------------------------------- */

function applyEase(t: number, ease: MotionEaseKind): number {
  const c = clamp01(t);
  switch (ease) {
    case 'linear':
      return c;
    case 'easeInOutCubic':
      return easeInOutCubic(c);
    case 'spring_slam':
      return c < 0.35
        ? 1.15 * (c / 0.35)
        : 1.15 - 0.15 * easeOutCubic((c - 0.35) / 0.65);
    case 'easeOutCubic':
    default:
      return easeOutCubic(c);
  }
}

export function resolveNodeTimelineProgress(
  parentProgress: number,
  timing: MotionNodeTiming | undefined,
  siblingIndex: number,
  siblingCount: number,
  parentStagger: number,
  fallbackMotion: CustomMotionGraphicSpec['motion'],
): { rawLocal: number; eased: number; active: boolean } {
  const p = clamp01(parentProgress);

  // Stagger window inside parent [0..1]
  const staggerSpan = clamp01(parentStagger);
  const staggerStart =
    siblingCount > 1 && staggerSpan > 0
      ? (siblingIndex / siblingCount) * staggerSpan
      : 0;
  const staggered =
    staggerStart > 0 ? clamp01((p - staggerStart) / Math.max(1e-4, 1 - staggerStart)) : p;

  const inAt = clamp01(timing?.inAt ?? 0);
  const outAt = Math.max(inAt + 1e-4, clamp01(timing?.outAt ?? 1));

  if (staggered < inAt) {
    return { rawLocal: 0, eased: 0, active: false };
  }

  let local = clamp01((staggered - inAt) / (outAt - inAt));
  const loops = Math.max(1, timing?.loop ?? 1);
  if (loops > 1) {
    const scaled = local * loops;
    const cycleIdx = Math.min(Math.floor(scaled), loops - 1);
    let frac = scaled - cycleIdx;
    if (local >= 1) {
      frac = timing?.pingPong && (loops - 1) % 2 === 1 ? 0 : 1;
    } else if (timing?.pingPong && cycleIdx % 2 === 1) {
      frac = 1 - frac;
    }
    local = clamp01(frac);
  }

  const easeKind: MotionEaseKind =
    timing?.ease ??
    (fallbackMotion === 'easeInOutCubic'
      ? 'easeInOutCubic'
      : fallbackMotion === 'spring_slam'
        ? 'spring_slam'
        : 'easeOutCubic');

  return {
    rawLocal: local,
    eased: clamp01(applyEase(local, easeKind)),
    active: local > 0.001,
  };
}

function interpTransformVal(val: number | [number, number] | undefined, t: number, fallback: number): number {
  if (val === undefined) return fallback;
  if (typeof val === 'number') return val;
  return val[0] + (val[1] - val[0]) * t;
}

/* -------------------------------------------------------------------------- */
/*                      Audio / SFX Cue Extraction (v1 + v2)                  */
/* -------------------------------------------------------------------------- */

function collectNodeCues(
  nodes: MotionGraphicNode[],
  specId: string,
  defaultCueTag: string | undefined,
  sceneId: string,
  windowStart: number,
  windowSpan: number,
  parentStagger: number,
  out: CueEvent[],
  prefix: string,
): void {
  const total = Math.max(1, nodes.length);
  nodes.forEach((node, idx) => {
    const staggerFrac = total > 1 && parentStagger > 0 ? (idx / total) * parentStagger : 0;
    const nodeInAt = clamp01(node.timing?.inAt ?? 0);
    const nodeOutAt = Math.max(nodeInAt + 0.01, clamp01(node.timing?.outAt ?? 1));
    const localStart = windowStart + Math.round((staggerFrac + (1 - staggerFrac) * nodeInAt) * windowSpan);
    const localSpan = Math.max(1, Math.round((1 - staggerFrac) * (nodeOutAt - nodeInAt) * windowSpan));
    const nodeKey = node.id ?? `${prefix}${node.op}_${idx}`;

    if (node.op === 'group') {
      if (node.timing?.cueTag) {
        out.push({
          frame: localStart,
          kind: 'primitive_in',
          sceneId,
          sourceId: `${specId}:${nodeKey}`,
          tag: node.timing.cueTag,
        });
      }
      collectNodeCues(
        node.children,
        specId,
        defaultCueTag,
        sceneId,
        localStart,
        localSpan,
        node.stagger ?? 0,
        out,
        `${nodeKey}/`,
      );
      return;
    }

    if (node.op === 'repeat_radial' || node.op === 'repeat_grid') {
      const count =
        node.op === 'repeat_radial'
          ? Math.max(1, node.count)
          : Math.max(1, node.cols * node.rows);
      out.push({
        frame: localStart,
        kind: 'primitive_in',
        sceneId,
        sourceId: `${specId}:${nodeKey}`,
        tag: node.timing?.cueTag ?? defaultCueTag ?? `${node.op}:${count}`,
      });
      return;
    }

    out.push({
      frame: localStart,
      kind: 'primitive_in',
      sceneId,
      sourceId: `${specId}:${nodeKey}`,
      tag: node.timing?.cueTag ?? defaultCueTag ?? node.op,
    });
  });
}

/**
 * Emits frame-accurate CueEvents for both v1 flat `atoms` and v2 hierarchical `nodes`
 * so cinematic_audio_engine can sync micro-SFX to individual HUD ticks, sweeps, and groups.
 */
export function extractCustomPrimitiveCues(
  spec: CustomMotionGraphicSpec,
  sceneId: string,
  startFrame: number,
  durationInFrames: number,
): CueEvent[] {
  const cues: CueEvent[] = [];
  if (spec.nodes && spec.nodes.length > 0) {
    const rootStagger = spec.motion === 'stagger_cascade' ? 0.45 : 0;
    collectNodeCues(
      spec.nodes,
      spec.id,
      spec.cueTag,
      sceneId,
      startFrame,
      durationInFrames,
      rootStagger,
      cues,
      '',
    );
    return cues;
  }

  const atoms = spec.atoms ?? [];
  const total = Math.max(1, atoms.length);
  atoms.forEach((atom, i) => {
    const stagger =
      spec.motion === 'stagger_cascade' && total > 1
        ? (i / total) * 0.45
        : 0;
    const inAt = clamp01(atom.timing?.inAt ?? 0);
    const offset = Math.round((stagger + (1 - stagger) * inAt) * durationInFrames);
    cues.push({
      frame: startFrame + offset,
      kind: 'primitive_in',
      sceneId,
      sourceId: `${spec.id}:${atom.op}_${i}`,
      tag: atom.timing?.cueTag ?? spec.cueTag ?? atom.op,
    });
  });
  return cues;
}

/* -------------------------------------------------------------------------- */
/*                         Leaf Atom & Tree Renderers                         */
/* -------------------------------------------------------------------------- */

function renderAtom(
  atom: MotionGraphicAtom,
  key: string,
  frame: AnchorFrame,
  normalized: boolean,
  p: number,
  rawLocal: number,
): React.ReactNode {
  const sf = frame.scaleFactor;

  switch (atom.op) {
    case 'line': {
      const a = resolvePointInFrame(atom.from, frame, normalized);
      const b = resolvePointInFrame(atom.to, frame, normalized);
      return (
        <line
          key={key}
          x1={a.x}
          y1={a.y}
          x2={a.x + (b.x - a.x) * p}
          y2={a.y + (b.y - a.y) * p}
          stroke={atom.color ?? '#00E5FF'}
          strokeWidth={(atom.strokeWidth ?? 3) * sf}
          strokeDasharray={atom.dashed ? '10 6' : undefined}
        />
      );
    }
    case 'bezier_arc': {
      const a = resolvePointInFrame(atom.from, frame, normalized);
      const c = resolvePointInFrame(atom.control, frame, normalized);
      const b = resolvePointInFrame(atom.to, frame, normalized);
      const d = `M${a.x},${a.y} Q${c.x},${c.y} ${b.x},${b.y}`;
      const u = p;
      const px = (1 - u) * (1 - u) * a.x + 2 * (1 - u) * u * c.x + u * u * b.x;
      const py = (1 - u) * (1 - u) * a.y + 2 * (1 - u) * u * c.y + u * u * b.y;
      const col = atom.color ?? '#FFD835';
      return (
        <g key={key}>
          <path
            d={d}
            fill="none"
            stroke={col}
            strokeWidth={(atom.strokeWidth ?? 3) * sf}
            pathLength={1}
            strokeDasharray={1}
            strokeDashoffset={1 - p}
          />
          {atom.packetDot !== false && (
            <circle cx={px} cy={py} r={6 * sf} fill={col} />
          )}
        </g>
      );
    }
    case 'ring': {
      const c = resolvePointInFrame(atom.center, frame, normalized);
      const r = atom.radiusPx * sf;
      const circ = 2 * Math.PI * r;
      const frac = clamp01((atom.sweepDeg ?? 360) / 360) * p;
      const rot = (atom.rotateDeg ?? 0) * p;
      return (
        <circle
          key={key}
          cx={c.x}
          cy={c.y}
          r={r}
          fill="none"
          stroke={atom.color ?? '#FFD835'}
          strokeWidth={(atom.strokeWidth ?? 3) * sf}
          strokeDasharray={
            atom.dashed
              ? `${(12 * sf).toFixed(1)} ${(8 * sf).toFixed(1)}`
              : `${(circ * frac).toFixed(1)} ${circ.toFixed(1)}`
          }
          transform={`rotate(${rot.toFixed(1)} ${c.x} ${c.y})`}
        />
      );
    }
    case 'radar_sweep': {
      const c = resolvePointInFrame(atom.center, frame, normalized);
      const r = atom.radiusPx * sf;
      const wedge = ((atom.wedgeDeg ?? 42) * Math.PI) / 180;
      const head = rawLocal * Math.PI * 2 - Math.PI / 2;
      const tail = head - wedge;
      const x1 = c.x + Math.cos(tail) * r;
      const y1 = c.y + Math.sin(tail) * r;
      const x2 = c.x + Math.cos(head) * r;
      const y2 = c.y + Math.sin(head) * r;
      const d = `M${c.x},${c.y} L${x1.toFixed(1)},${y1.toFixed(1)} A${r},${r} 0 0 1 ${x2.toFixed(1)},${y2.toFixed(1)} Z`;
      return (
        <path
          key={key}
          d={d}
          fill={atom.color ?? 'rgba(0,229,255,0.28)'}
          stroke={atom.color ?? '#00E5FF'}
          strokeWidth={1.5 * sf}
        />
      );
    }
    case 'ruler_ticks': {
      const r = resolveRectInFrame(atom.rect, frame, normalized);
      const count = Math.max(4, atom.tickCount ?? 20);
      const isX = (atom.axis ?? 'x') === 'x';
      const col = atom.color ?? 'rgba(226,232,240,0.65)';
      const active = Math.ceil(count * p);
      return (
        <g key={key}>
          {Array.from({ length: active }).map((_, ti) => {
            const major = ti % 5 === 0;
            if (isX) {
              const x = r.x + (ti / (count - 1)) * r.width;
              const len = major ? r.height : r.height * 0.45;
              return <line key={ti} x1={x} y1={r.y} x2={x} y2={r.y + len} stroke={col} strokeWidth={major ? 2 : 1} />;
            }
            const y = r.y + (ti / (count - 1)) * r.height;
            const len = major ? r.width : r.width * 0.45;
            return <line key={ti} x1={r.x} y1={y} x2={r.x + len} y2={y} stroke={col} strokeWidth={major ? 2 : 1} />;
          })}
        </g>
      );
    }
    case 'chamfer_box': {
      const r = resolveRectInFrame(atom.rect, frame, normalized);
      const ch = Math.min((atom.chamferPx ?? 16) * sf, r.width / 3, r.height / 3);
      const pts = [
        `${r.x + ch},${r.y}`,
        `${r.x + r.width},${r.y}`,
        `${r.x + r.width},${r.y + r.height - ch}`,
        `${r.x + r.width - ch},${r.y + r.height}`,
        `${r.x},${r.y + r.height}`,
        `${r.x},${r.y + ch}`,
      ].join(' ');
      return (
        <polygon
          key={key}
          points={pts}
          fill={atom.fillColor ?? 'rgba(10,14,20,0.45)'}
          stroke={atom.strokeColor ?? '#00E5FF'}
          strokeWidth={2.5 * sf}
          opacity={p}
        />
      );
    }
    case 'bar_stack': {
      const r = resolveRectInFrame(atom.rect, frame, normalized);
      const maxV = Math.max(1e-5, ...atom.values);
      const bw = r.width / Math.max(1, atom.values.length);
      return (
        <g key={key}>
          {atom.values.map((v, bi) => {
            const bh = (v / maxV) * r.height * p;
            return (
              <rect
                key={bi}
                x={r.x + bi * bw + 2}
                y={r.y + r.height - bh}
                width={Math.max(2, bw - 4)}
                height={bh}
                fill={atom.color ?? '#FFD835'}
                rx={2}
              />
            );
          })}
        </g>
      );
    }
    case 'pulse_dot': {
      const c = resolvePointInFrame(atom.center, frame, normalized);
      const rad = (atom.radiusPx ?? 7) * sf;
      return (
        <g key={key}>
          <circle cx={c.x} cy={c.y} r={rad} fill={atom.color ?? '#FF2E2E'} />
          <circle
            cx={c.x}
            cy={c.y}
            r={rad * (1 + p * 1.8)}
            fill="none"
            stroke={atom.color ?? '#FF2E2E'}
            strokeWidth={2 * sf}
            opacity={1 - p}
          />
        </g>
      );
    }
    case 'scan_line': {
      const r = resolveRectInFrame(atom.rect, frame, normalized);
      const isX = (atom.axis ?? 'x') === 'x';
      const pos = isX ? r.x + r.width * p : r.y + r.height * p;
      return (
        <line
          key={key}
          x1={isX ? pos : r.x}
          y1={isX ? r.y : pos}
          x2={isX ? pos : r.x + r.width}
          y2={isX ? r.y + r.height : pos}
          stroke={atom.color ?? '#00E5FF'}
          strokeWidth={2.5 * sf}
        />
      );
    }
    case 'polygon_mesh': {
      const pts = atom.points.map((pt) => resolvePointInFrame(pt, frame, normalized));
      if (pts.length < 2) return null;
      const d =
        pts.map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ') +
        (atom.closed !== false ? ' Z' : '');
      const col = atom.color ?? '#00E5FF';
      const dotR = (atom.vertexDotRadiusPx ?? 5) * sf;
      return (
        <g key={key}>
          <path
            d={d}
            fill={atom.fillColor ?? 'rgba(0,229,255,0.08)'}
            fillOpacity={p}
            stroke={col}
            strokeWidth={(atom.strokeWidth ?? 2) * sf}
            strokeDasharray={atom.dashed ? '8 5' : undefined}
            pathLength={1}
            strokeDashoffset={atom.dashed ? undefined : 1 - p}
          />
          {dotR > 0 &&
            pts.map((pt, vi) => (
              <circle key={vi} cx={pt.x} cy={pt.y} r={dotR * p} fill={col} />
            ))}
        </g>
      );
    }
  }
}

function buildGroupTransform(
  tr: MotionNodeTransform | undefined,
  frame: AnchorFrame,
  normalized: boolean,
  p: number,
): { transform?: string; opacity?: number } {
  if (!tr) return {};
  const originPt = tr.origin
    ? resolvePointInFrame(tr.origin, frame, normalized)
    : { x: frame.x + frame.width / 2, y: frame.y + frame.height / 2 };

  const tx = interpTransformVal(tr.translateX, p, 0) * frame.scaleFactor;
  const ty = interpTransformVal(tr.translateY, p, 0) * frame.scaleFactor;
  const rot = interpTransformVal(tr.rotateDeg, p, 0);
  const sc = interpTransformVal(tr.scale, p, 1);
  const opacity = tr.opacity !== undefined ? clamp01(interpTransformVal(tr.opacity, p, 1)) : undefined;

  const parts: string[] = [];
  if (Math.abs(tx) > 0.01 || Math.abs(ty) > 0.01) {
    parts.push(`translate(${tx.toFixed(2)} ${ty.toFixed(2)})`);
  }
  if (Math.abs(rot) > 0.01) {
    parts.push(`rotate(${rot.toFixed(2)} ${originPt.x.toFixed(1)} ${originPt.y.toFixed(1)})`);
  }
  if (Math.abs(sc - 1) > 0.001) {
    parts.push(
      `translate(${originPt.x.toFixed(1)} ${originPt.y.toFixed(1)}) scale(${sc.toFixed(4)}) translate(${(-originPt.x).toFixed(1)} ${(-originPt.y).toFixed(1)})`,
    );
  }
  return {
    transform: parts.length > 0 ? parts.join(' ') : undefined,
    opacity,
  };
}

function renderNode(
  node: MotionGraphicNode,
  key: string,
  frame: AnchorFrame,
  normalized: boolean,
  parentProgress: number,
  siblingIndex: number,
  siblingCount: number,
  parentStagger: number,
  fallbackMotion: CustomMotionGraphicSpec['motion'],
): React.ReactNode {
  const { rawLocal, eased, active } = resolveNodeTimelineProgress(
    parentProgress,
    node.timing,
    siblingIndex,
    siblingCount,
    parentStagger,
    fallbackMotion,
  );
  if (!active) return null;

  if (node.op === 'group') {
    const { transform, opacity } = buildGroupTransform(node.transform, frame, normalized, eased);
    return (
      <g key={key} transform={transform} opacity={opacity}>
        {node.children.map((child, ci) =>
          renderNode(
            child,
            `${key}_c${ci}`,
            frame,
            normalized,
            rawLocal,
            ci,
            node.children.length,
            node.stagger ?? 0,
            fallbackMotion,
          ),
        )}
      </g>
    );
  }

  if (node.op === 'repeat_radial') {
    const center = resolvePointInFrame(node.center, frame, normalized);
    const count = Math.max(1, node.count);
    const r = node.radiusPx * frame.scaleFactor;
    const startDeg = node.startAngleDeg ?? 0;
    const endDeg = node.endAngleDeg ?? 360;
    const span = endDeg - startDeg;
    const fullCircle = Math.abs(span) >= 359.9;
    const localSize = Math.max(32, r * 0.4);

    return (
      <g key={key}>
        {Array.from({ length: count }).map((_, ri) => {
          const frac = fullCircle ? ri / count : count > 1 ? ri / (count - 1) : 0;
          const deg = startDeg + frac * span;
          const rad = ((deg - 90) * Math.PI) / 180;
          const cx = center.x + Math.cos(rad) * r;
          const cy = center.y + Math.sin(rad) * r;
          const itemFrame: AnchorFrame = {
            x: cx - localSize / 2,
            y: cy - localSize / 2,
            width: localSize,
            height: localSize,
            scaleFactor: frame.scaleFactor,
            anchored: true,
          };
          const rotTransform = node.rotateChildren
            ? `rotate(${deg.toFixed(2)} ${cx.toFixed(1)} ${cy.toFixed(1)})`
            : undefined;
          return (
            <g key={`${key}_r${ri}`} transform={rotTransform}>
              {renderNode(
                node.item,
                `${key}_r${ri}_item`,
                itemFrame,
                true,
                rawLocal,
                ri,
                count,
                node.stagger ?? 0.35,
                fallbackMotion,
              )}
            </g>
          );
        })}
      </g>
    );
  }

  if (node.op === 'repeat_grid') {
    const gridRect = resolveRectInFrame(node.rect, frame, normalized);
    const cols = Math.max(1, node.cols);
    const rows = Math.max(1, node.rows);
    const cellW = gridRect.width / cols;
    const cellH = gridRect.height / rows;
    const total = cols * rows;

    return (
      <g key={key}>
        {Array.from({ length: total }).map((_, gi) => {
          const col = gi % cols;
          const row = Math.floor(gi / cols);
          const cellFrame: AnchorFrame = {
            x: gridRect.x + col * cellW,
            y: gridRect.y + row * cellH,
            width: cellW,
            height: cellH,
            scaleFactor: frame.scaleFactor,
            anchored: true,
          };
          return renderNode(
            node.item,
            `${key}_g${gi}`,
            cellFrame,
            true,
            rawLocal,
            gi,
            total,
            node.stagger ?? 0.45,
            fallbackMotion,
          );
        })}
      </g>
    );
  }

  return renderAtom(node, key, frame, normalized, eased, rawLocal);
}

/* -------------------------------------------------------------------------- */
/*                            React SVG Host Component                        */
/* -------------------------------------------------------------------------- */

export const CustomMotionGraphic: React.FC<{
  spec: CustomMotionGraphicSpec;
  viewport: ViewportSpec;
  progress: number;
  slots?: Record<string, SlotRect | undefined>;
}> = ({ spec, viewport, progress, slots }) => {
  const raw = clamp01(progress);
  const hasNodes = Boolean(spec.nodes && spec.nodes.length > 0);
  const hasAtoms = Boolean(spec.atoms && spec.atoms.length > 0);
  if (raw <= 0.001 || (!hasNodes && !hasAtoms)) return null;

  const normalized = spec.normalized ?? true;
  const anchorFrame = resolveAnchorFrame(spec, viewport, slots);
  const rootStagger = spec.motion === 'stagger_cascade' ? 0.45 : 0;

  return (
    <svg
      width={viewport.width}
      height={viewport.height}
      style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
    >
      {hasNodes &&
        spec.nodes!.map((node, i) =>
          renderNode(
            node,
            `n_${i}`,
            anchorFrame,
            normalized,
            raw,
            i,
            spec.nodes!.length,
            rootStagger,
            spec.motion,
          ),
        )}
      {!hasNodes &&
        spec.atoms!.map((atom, i) =>
          renderNode(
            atom,
            `a_${i}`,
            anchorFrame,
            normalized,
            raw,
            i,
            spec.atoms!.length,
            rootStagger,
            spec.motion,
          ),
        )}
    </svg>
  );
};

/* -------------------------------------------------------------------------- */
/*                   v1 Tier 4 Presets (Backwards Compatible)                 */
/* -------------------------------------------------------------------------- */

export const ULTRA_MOTION_GRAPHIC_PRESETS: Record<string, CustomMotionGraphicSpec> = {
  tactical_radar_lock: createCustomPrimitive('tactical_radar_lock', [
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 220, color: '#00E5FF', strokeWidth: 3, sweepDeg: 320, rotateDeg: 90 },
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 145, color: '#FFD835', strokeWidth: 2, dashed: true, rotateDeg: -120 },
    { op: 'radar_sweep', center: { x: 0.5, y: 0.52 }, radiusPx: 220, wedgeDeg: 48, color: 'rgba(0,229,255,0.28)' },
    { op: 'pulse_dot', center: { x: 0.5, y: 0.52 }, radiusPx: 9, color: '#FF2E2E' },
    { op: 'ruler_ticks', rect: { x: 0.14, y: 0.88, width: 0.72, height: 0.03 }, axis: 'x', tickCount: 36, color: '#00E5FF' },
  ]),

  forensic_dossier_hud: createCustomPrimitive('forensic_dossier_hud', [
    { op: 'chamfer_box', rect: { x: 0.06, y: 0.16, width: 0.34, height: 0.66 }, strokeColor: '#FFD835', fillColor: 'rgba(10,14,20,0.58)' },
    { op: 'scan_line', rect: { x: 0.06, y: 0.16, width: 0.34, height: 0.66 }, axis: 'y', color: '#00E5FF' },
    { op: 'bar_stack', rect: { x: 0.09, y: 0.58, width: 0.28, height: 0.18 }, values: [35, 62, 48, 94, 78, 86, 60, 99], color: '#FFD835' },
    { op: 'bezier_arc', from: { x: 0.4, y: 0.36 }, control: { x: 0.56, y: 0.22 }, to: { x: 0.68, y: 0.48 }, color: '#FF2E2E', strokeWidth: 3 },
    { op: 'pulse_dot', center: { x: 0.68, y: 0.48 }, radiusPx: 10, color: '#FF2E2E' },
  ]),

  chokepoint_flow_matrix: createCustomPrimitive('chokepoint_flow_matrix', [
    { op: 'bezier_arc', from: { x: 0.12, y: 0.28 }, control: { x: 0.34, y: 0.18 }, to: { x: 0.5, y: 0.5 }, color: '#00E5FF', strokeWidth: 4 },
    { op: 'bezier_arc', from: { x: 0.12, y: 0.72 }, control: { x: 0.34, y: 0.82 }, to: { x: 0.5, y: 0.5 }, color: '#FFD835', strokeWidth: 4 },
    { op: 'bezier_arc', from: { x: 0.5, y: 0.5 }, control: { x: 0.7, y: 0.24 }, to: { x: 0.88, y: 0.34 }, color: '#FF2E2E', strokeWidth: 4 },
    { op: 'bezier_arc', from: { x: 0.5, y: 0.5 }, control: { x: 0.7, y: 0.76 }, to: { x: 0.88, y: 0.68 }, color: '#00E5FF', strokeWidth: 4 },
    { op: 'ring', center: { x: 0.5, y: 0.5 }, radiusPx: 54, color: '#FFD835', strokeWidth: 4 },
    { op: 'pulse_dot', center: { x: 0.5, y: 0.5 }, radiusPx: 11, color: '#FF2E2E' },
  ]),

  biometric_telemetry_ring: createCustomPrimitive('biometric_telemetry_ring', [
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 255, color: '#00E5FF', strokeWidth: 8, sweepDeg: 270, rotateDeg: 60 },
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 210, color: '#FFD835', strokeWidth: 12, sweepDeg: 220, rotateDeg: -95 },
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 162, color: '#FF2E2E', strokeWidth: 6, sweepDeg: 140, rotateDeg: 140 },
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 118, color: '#E2E8F0', strokeWidth: 2, dashed: true, rotateDeg: -45 },
    { op: 'pulse_dot', center: { x: 0.5, y: 0.52 }, radiusPx: 8, color: '#00E5FF' },
  ]),

  orbital_threat_radar: createCustomPrimitive('orbital_threat_radar', [
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 260, color: 'rgba(0,229,255,0.65)', strokeWidth: 2 },
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 175, color: 'rgba(0,229,255,0.45)', strokeWidth: 1.5, dashed: true },
    { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 90, color: 'rgba(0,229,255,0.45)', strokeWidth: 1.5 },
    { op: 'radar_sweep', center: { x: 0.5, y: 0.52 }, radiusPx: 260, wedgeDeg: 55, color: 'rgba(0,229,255,0.34)' },
    { op: 'pulse_dot', center: { x: 0.43, y: 0.41 }, radiusPx: 7, color: '#FFD835' },
    { op: 'pulse_dot', center: { x: 0.58, y: 0.44 }, radiusPx: 8, color: '#FF2E2E' },
    { op: 'pulse_dot', center: { x: 0.55, y: 0.65 }, radiusPx: 7, color: '#FFD835' },
  ]),

  cyber_blueprint_wireframe: createCustomPrimitive('cyber_blueprint_wireframe', [
    { op: 'ruler_ticks', rect: { x: 0.06, y: 0.08, width: 0.88, height: 0.03 }, axis: 'x', tickCount: 44, color: '#00E5FF' },
    { op: 'ruler_ticks', rect: { x: 0.04, y: 0.12, width: 0.02, height: 0.78 }, axis: 'y', tickCount: 28, color: '#00E5FF' },
    { op: 'line', from: { x: 0.24, y: 0.58 }, to: { x: 0.48, y: 0.34 }, color: '#FFD835', strokeWidth: 2, dashed: true },
    { op: 'line', from: { x: 0.48, y: 0.34 }, to: { x: 0.76, y: 0.46 }, color: '#FFD835', strokeWidth: 2, dashed: true },
    { op: 'line', from: { x: 0.76, y: 0.46 }, to: { x: 0.62, y: 0.74 }, color: '#00E5FF', strokeWidth: 2, dashed: true },
    { op: 'line', from: { x: 0.62, y: 0.74 }, to: { x: 0.24, y: 0.58 }, color: '#00E5FF', strokeWidth: 2, dashed: true },
    { op: 'pulse_dot', center: { x: 0.24, y: 0.58 }, radiusPx: 8, color: '#FFD835' },
    { op: 'pulse_dot', center: { x: 0.48, y: 0.34 }, radiusPx: 8, color: '#00E5FF' },
    { op: 'pulse_dot', center: { x: 0.76, y: 0.46 }, radiusPx: 8, color: '#FF2E2E' },
    { op: 'pulse_dot', center: { x: 0.62, y: 0.74 }, radiusPx: 8, color: '#00E5FF' },
  ]),
};

/** Backwards-compatible alias */
export const MOTION_GRAPHIC_DSL_PRESETS = ULTRA_MOTION_GRAPHIC_PRESETS;

/* -------------------------------------------------------------------------- */
/*              v2 Hierarchical Motion Graphics DSL Presets (6)               */
/* -------------------------------------------------------------------------- */

export const ULTRA_MOTION_GRAPH_V2_PRESETS: Record<string, CustomMotionGraphicSpec> = {
  /** 1. Nested counter-rotating groups + 16-spoke radial repeater + looping sweep */
  orbital_gyro_rig: createMotionGraph('orbital_gyro_rig', [
    {
      op: 'group',
      id: 'outer_gyro',
      transform: { origin: { x: 0.5, y: 0.52 }, rotateDeg: [0, 90], scale: [0.85, 1] },
      stagger: 0.2,
      children: [
        { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 250, color: '#00E5FF', strokeWidth: 3, sweepDeg: 300 },
        {
          op: 'repeat_radial',
          id: 'outer_ticks',
          center: { x: 0.5, y: 0.52 },
          count: 16,
          radiusPx: 268,
          rotateChildren: true,
          stagger: 0.35,
          item: { op: 'line', from: { x: 0.5, y: 0.2 }, to: { x: 0.5, y: 0.8 }, color: '#00E5FF', strokeWidth: 2 },
        },
      ],
    },
    {
      op: 'group',
      id: 'inner_gyro',
      timing: { inAt: 0.12, outAt: 1, ease: 'easeInOutCubic', cueTag: 'gyro_lock' },
      transform: { origin: { x: 0.5, y: 0.52 }, rotateDeg: [0, -140] },
      children: [
        { op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 165, color: '#FFD835', strokeWidth: 3, dashed: true },
        { op: 'radar_sweep', center: { x: 0.5, y: 0.52 }, radiusPx: 165, wedgeDeg: 52, color: 'rgba(0,229,255,0.32)', timing: { loop: 2, ease: 'linear' } },
      ],
    },
    { op: 'pulse_dot', id: 'core_lock', center: { x: 0.5, y: 0.52 }, radiusPx: 10, color: '#FF2E2E', timing: { inAt: 0.25, loop: 3, pingPong: true } },
  ]),

  /** 2. 6x4 procedural grid repeater + ping-pong laser scanner + chamfer frame */
  forensic_matrix_grid: createMotionGraph('forensic_matrix_grid', [
    { op: 'chamfer_box', id: 'frame', rect: { x: 0.08, y: 0.16, width: 0.42, height: 0.68 }, strokeColor: '#FFD835', fillColor: 'rgba(10,14,20,0.62)', timing: { inAt: 0, outAt: 0.4, ease: 'spring_slam', cueTag: 'hud_slam' } },
    {
      op: 'repeat_grid',
      id: 'telemetry_cells',
      rect: { x: 0.11, y: 0.22, width: 0.36, height: 0.34 },
      cols: 6,
      rows: 4,
      stagger: 0.5,
      timing: { inAt: 0.15, outAt: 0.9, cueTag: 'matrix_pop' },
      item: { op: 'chamfer_box', rect: { x: 0.12, y: 0.12, width: 0.76, height: 0.76 }, chamferPx: 4, strokeColor: '#00E5FF', fillColor: 'rgba(0,229,255,0.12)' },
    },
    { op: 'bar_stack', id: 'eq', rect: { x: 0.11, y: 0.62, width: 0.36, height: 0.16 }, values: [42, 78, 55, 96, 84, 62, 91, 70, 88], color: '#FFD835', timing: { inAt: 0.25, outAt: 0.85 } },
    { op: 'scan_line', id: 'laser', rect: { x: 0.08, y: 0.16, width: 0.42, height: 0.68 }, axis: 'y', color: '#FF2E2E', timing: { inAt: 0.1, outAt: 1, loop: 2, pingPong: true, ease: 'linear', cueTag: 'laser_sweep' } },
  ]),

  /** 3. Tilting parent orbital group + 8-node radial repeater + 4 energy conduits */
  chokepoint_orbital_network: createMotionGraph('chokepoint_orbital_network', [
    {
      op: 'group',
      id: 'conduit_rig',
      stagger: 0.18,
      children: [
        { op: 'bezier_arc', from: { x: 0.1, y: 0.25 }, control: { x: 0.32, y: 0.15 }, to: { x: 0.5, y: 0.5 }, color: '#00E5FF', strokeWidth: 4, timing: { loop: 2 } },
        { op: 'bezier_arc', from: { x: 0.1, y: 0.75 }, control: { x: 0.32, y: 0.85 }, to: { x: 0.5, y: 0.5 }, color: '#FFD835', strokeWidth: 4, timing: { loop: 2 } },
        { op: 'bezier_arc', from: { x: 0.5, y: 0.5 }, control: { x: 0.72, y: 0.22 }, to: { x: 0.9, y: 0.32 }, color: '#FF2E2E', strokeWidth: 4, timing: { inAt: 0.25, loop: 2 } },
        { op: 'bezier_arc', from: { x: 0.5, y: 0.5 }, control: { x: 0.72, y: 0.78 }, to: { x: 0.9, y: 0.68 }, color: '#00E5FF', strokeWidth: 4, timing: { inAt: 0.25, loop: 2 } },
      ],
    },
    {
      op: 'group',
      id: 'orbital_ring',
      transform: { origin: { x: 0.5, y: 0.5 }, rotateDeg: [0, 180] },
      children: [
        { op: 'ring', center: { x: 0.5, y: 0.5 }, radiusPx: 115, color: '#FFD835', strokeWidth: 3, dashed: true },
        {
          op: 'repeat_radial',
          center: { x: 0.5, y: 0.5 },
          count: 8,
          radiusPx: 115,
          stagger: 0.3,
          item: { op: 'pulse_dot', center: { x: 0.5, y: 0.5 }, radiusPx: 6, color: '#00E5FF' },
        },
      ],
    },
    { op: 'pulse_dot', center: { x: 0.5, y: 0.5 }, radiusPx: 12, color: '#FF2E2E', timing: { loop: 3, pingPong: true } },
  ]),

  /** 4. Triple counter-rotating chrono dials + 24-tick radial bezel */
  telemetry_chrono_dial: createMotionGraph('telemetry_chrono_dial', [
    {
      op: 'repeat_radial',
      id: 'bezel_24',
      center: { x: 0.5, y: 0.52 },
      count: 24,
      radiusPx: 265,
      rotateChildren: true,
      stagger: 0.4,
      item: { op: 'line', from: { x: 0.5, y: 0.15 }, to: { x: 0.5, y: 0.85 }, color: 'rgba(226,232,240,0.75)', strokeWidth: 2 },
    },
    {
      op: 'group',
      transform: { origin: { x: 0.5, y: 0.52 }, rotateDeg: [0, 180] },
      children: [{ op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 230, color: '#00E5FF', strokeWidth: 9, sweepDeg: 250 }],
    },
    {
      op: 'group',
      transform: { origin: { x: 0.5, y: 0.52 }, rotateDeg: [0, -240] },
      timing: { inAt: 0.1, cueTag: 'dial_spin' },
      children: [{ op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 185, color: '#FFD835', strokeWidth: 11, sweepDeg: 200 }],
    },
    {
      op: 'group',
      transform: { origin: { x: 0.5, y: 0.52 }, rotateDeg: [0, 320] },
      timing: { inAt: 0.2 },
      children: [{ op: 'ring', center: { x: 0.5, y: 0.52 }, radiusPx: 138, color: '#FF2E2E', strokeWidth: 6, sweepDeg: 135 }],
    },
  ]),

  /** 5. Wireframe polygon_mesh + 4x3 calibration grid + precision ruler axes */
  blueprint_triangulation_rig: createMotionGraph('blueprint_triangulation_rig', [
    { op: 'ruler_ticks', rect: { x: 0.06, y: 0.08, width: 0.88, height: 0.03 }, axis: 'x', tickCount: 44, color: '#00E5FF', timing: { inAt: 0, outAt: 0.45 } },
    { op: 'ruler_ticks', rect: { x: 0.04, y: 0.12, width: 0.02, height: 0.78 }, axis: 'y', tickCount: 28, color: '#00E5FF', timing: { inAt: 0, outAt: 0.45 } },
    {
      op: 'repeat_grid',
      id: 'calibration_crosses',
      rect: { x: 0.12, y: 0.18, width: 0.76, height: 0.64 },
      cols: 4,
      rows: 3,
      stagger: 0.35,
      timing: { inAt: 0.1, outAt: 0.7 },
      item: { op: 'pulse_dot', center: { x: 0.5, y: 0.5 }, radiusPx: 4, color: 'rgba(255,216,53,0.75)' },
    },
    {
      op: 'polygon_mesh',
      id: 'chassis_mesh',
      points: [
        { x: 0.22, y: 0.58 },
        { x: 0.46, y: 0.32 },
        { x: 0.78, y: 0.44 },
        { x: 0.64, y: 0.74 },
        { x: 0.36, y: 0.72 },
      ],
      closed: true,
      color: '#00E5FF',
      fillColor: 'rgba(0,229,255,0.12)',
      strokeWidth: 3,
      vertexDotRadiusPx: 7,
      timing: { inAt: 0.2, outAt: 0.85, cueTag: 'mesh_lock' },
    },
  ]),

  /** 6. Slot-anchored HUD cluster that auto-reflows between 16:9 and 9:16 via anchorSlotId */
  slot_reflow_hud_cluster: createMotionGraph(
    'slot_reflow_hud_cluster',
    [
      { op: 'chamfer_box', rect: { x: 0.04, y: 0.06, width: 0.92, height: 0.88 }, chamferPx: 22, strokeColor: '#00E5FF', fillColor: 'rgba(10,14,20,0.34)' },
      {
        op: 'group',
        transform: { origin: { x: 0.5, y: 0.46 }, rotateDeg: [0, 120] },
        children: [
          { op: 'ring', center: { x: 0.5, y: 0.46 }, radiusPx: 185, color: '#FFD835', strokeWidth: 4, sweepDeg: 290 },
          {
            op: 'repeat_radial',
            center: { x: 0.5, y: 0.46 },
            count: 12,
            radiusPx: 205,
            rotateChildren: true,
            item: { op: 'line', from: { x: 0.5, y: 0.2 }, to: { x: 0.5, y: 0.8 }, color: '#00E5FF', strokeWidth: 2 },
          },
        ],
      },
      { op: 'bar_stack', rect: { x: 0.14, y: 0.76, width: 0.72, height: 0.12 }, values: [40, 68, 92, 74, 88, 60, 95, 81], color: '#FFD835', timing: { inAt: 0.2, outAt: 0.9 } },
      { op: 'scan_line', rect: { x: 0.04, y: 0.06, width: 0.92, height: 0.88 }, axis: 'y', color: '#FF2E2E', timing: { loop: 2, pingPong: true, ease: 'linear' } },
    ],
    { anchorSlotId: 'primary', cueTag: 'slot_hud' },
  ),
};
