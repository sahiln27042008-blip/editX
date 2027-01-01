import type { ConnectorArrowSpec, Point, Rect, ViewportSpec } from '../types';
import { clamp, Z_INDEX } from '../viewport';

export interface EvidenceArtifactSpec {
  id: string;
  src?: string;
  label?: string;
  /** Optional width/height ratio hint (default 0.78 portrait dossier) */
  aspectRatio?: number;
  /** Explicit pin location inside the card (normalized 0..1, default top-center) */
  pinNormalized?: Point;
  /** Optional custom drop-in frame offset */
  dropStartFrame?: number;
}

export interface EvidenceConnectionSpec {
  fromId: string;
  toId: string;
  label?: string;
  color?: string;
  dashed?: boolean;
}

export interface EvidenceBoardConfig {
  artifacts: EvidenceArtifactSpec[];
  connections?: EvidenceConnectionSpec[];
  /** Currently focused artifact ID; others dim smoothly */
  activeId?: string;
  /** Dim opacity applied to non-active artifacts when activeId is set (default 0.55) */
  dimOpacity?: number;
  /** Deterministic seed for micro-rotations and slight jitter */
  seed?: number;
  /** Reserve subtitleKeepout area */
  showCaption?: boolean;
  /** Base stagger gap between dropped artifacts (frames) */
  staggerFrames?: number;
  /** Enter animation length per card (frames) */
  dropDurationFrames?: number;
}

export interface PlacedEvidenceArtifact {
  id: string;
  rect: Rect;
  rotationDeg: number;
  zIndex: number;
  opacity: number;
  pinPoint: Point;
  dropStartFrame: number;
  dropDurationFrames: number;
  isActive: boolean;
}

export interface EvidenceBoardResult {
  artifacts: PlacedEvidenceArtifact[];
  connectors: ConnectorArrowSpec[];
}

/** Deterministic Mulberry32 PRNG — never uses Math.random(). */
function createSeededRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Computes deterministic, non-crowded tabletop coordinates for N evidence artifacts
 * inside titleSafe (clearing subtitleKeepout when showCaption=true), plus pin-to-pin
 * ConnectorArrowSpecs between named artifact IDs.
 */
export function computeEvidenceBoardLayout(
  config: EvidenceBoardConfig,
  viewport: ViewportSpec,
): EvidenceBoardResult {
  const items = config.artifacts;
  if (items.length === 0) {
    return { artifacts: [], connectors: [] };
  }

  const rng = createSeededRng(config.seed ?? 42);
  const { safeZones, mode } = viewport;
  const bottomLimit = config.showCaption
    ? safeZones.subtitleKeepout.y - 28
    : safeZones.titleSafe.y + safeZones.titleSafe.height;

  const usableX = safeZones.titleSafe.x;
  const usableY = safeZones.titleSafe.y;
  const usableW = safeZones.titleSafe.width;
  const usableH = Math.max(220, bottomLimit - usableY);

  const count = items.length;
  const cols =
    mode === '16:9'
      ? Math.min(count, count <= 3 ? count : count <= 6 ? 3 : 4)
      : Math.min(count, count <= 2 ? 1 : 2);
  const rows = Math.ceil(count / cols);

  const gapX = Math.round(usableW * 0.035);
  const gapY = Math.round(usableH * 0.05);
  const cellW = (usableW - gapX * (cols - 1)) / cols;
  const cellH = (usableH - gapY * (rows - 1)) / rows;

  const stagger = Math.max(0, config.staggerFrames ?? 6);
  const dropDur = Math.max(1, config.dropDurationFrames ?? 12);
  const dimOpacity = clamp(config.dimOpacity ?? 0.55, 0.15, 1.0);
  const hasFocus = Boolean(config.activeId);

  const placedMap = new Map<string, PlacedEvidenceArtifact>();
  const placed: PlacedEvidenceArtifact[] = items.map((item, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const itemsInRow = row === rows - 1 ? count - row * cols : cols;
    const rowOffset =
      itemsInRow < cols ? ((cols - itemsInRow) * (cellW + gapX)) / 2 : 0;

    const ar = clamp(item.aspectRatio ?? 0.78, 0.45, 2.2);
    let w = cellW * 0.88;
    let h = w / ar;
    if (h > cellH * 0.88) {
      h = cellH * 0.88;
      w = h * ar;
    }

    const jitterX = (rng() - 0.5) * Math.min(26, cellW * 0.06);
    const jitterY = (rng() - 0.5) * Math.min(22, cellH * 0.06);
    const rotationDeg = Number(((rng() - 0.5) * 7.2).toFixed(2));

    const cx = usableX + rowOffset + col * (cellW + gapX) + cellW / 2 + jitterX;
    const cy = usableY + row * (cellH + gapY) + cellH / 2 + jitterY;

    const x = Math.round(clamp(cx - w / 2, usableX, usableX + usableW - w));
    const y = Math.round(clamp(cy - h / 2, usableY, bottomLimit - h));
    const rect: Rect = {
      x,
      y,
      width: Math.round(w),
      height: Math.round(h),
    };

    const pinNorm = item.pinNormalized ?? { x: 0.5, y: 0.06 };
    const pinPoint: Point = {
      x: Math.round(rect.x + rect.width * clamp(pinNorm.x, 0, 1)),
      y: Math.round(rect.y + rect.height * clamp(pinNorm.y, 0, 1)),
    };

    const isActive = hasFocus && item.id === config.activeId;
    const entry: PlacedEvidenceArtifact = {
      id: item.id,
      rect,
      rotationDeg: isActive ? Number((rotationDeg * 0.35).toFixed(2)) : rotationDeg,
      zIndex: isActive ? Z_INDEX.media + 40 : Z_INDEX.media + idx,
      opacity: hasFocus ? (isActive ? 1 : dimOpacity) : 1,
      pinPoint,
      dropStartFrame: item.dropStartFrame ?? idx * stagger,
      dropDurationFrames: dropDur,
      isActive,
    };

    placedMap.set(item.id, entry);
    return entry;
  });

  const connectors: ConnectorArrowSpec[] = [];
  for (const [idx, conn] of (config.connections ?? []).entries()) {
    const from = placedMap.get(conn.fromId);
    const to = placedMap.get(conn.toId);
    if (!from || !to) continue;

    connectors.push({
      id: `evidence_link_${idx}_${conn.fromId}_${conn.toId}`,
      kind: 'connector_arrow',
      from: from.pinPoint,
      to: to.pinPoint,
      normalized: false,
      routing: 'curved',
      color: conn.color ?? '#FF3B30',
      strokeWidth: 3,
      dashed: conn.dashed,
      showStartDot: true,
      label: conn.label,
      timing: {
        startFrame: Math.max(from.dropStartFrame, to.dropStartFrame) + dropDur,
        inFrames: 18,
      },
    });
  }

  return { artifacts: placed, connectors };
}
