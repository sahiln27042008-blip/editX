/**
 * Layer 3 Camera — Planar Homography & CSS matrix3d() Perspective Projection
 *
 * Maps any flat text rectangle (0,0)-(w,h) onto a tilted 4-corner quad
 * (newspapers, legal dossiers, whiteboards, screens, maps) with exact math.
 */

import type { HomographyMatrix3x3, PlanarQuad, Point2D } from './types';

/** Solves an 8x8 linear system (Gaussian elimination with partial pivoting) */
function solveLinear8(A: number[][], b: number[]): number[] | null {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivotRow][col])) pivotRow = r;
    }
    if (Math.abs(M[pivotRow][col]) < 1e-10) return null;
    [M[col], M[pivotRow]] = [M[pivotRow], M[col]];

    const div = M[col][col];
    for (let c = col; c <= n; c++) M[col][c] /= div;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }

  return M.map((row) => row[n]);
}

/** Computes the exact 3x3 homography mapping (0,0),(w,0),(w,h),(0,h) -> target quad */
export function computePlanarHomography(
  srcWidth: number,
  srcHeight: number,
  dst: PlanarQuad
): HomographyMatrix3x3 | null {
  const src: Point2D[] = [
    { x: 0, y: 0 },
    { x: srcWidth, y: 0 },
    { x: srcWidth, y: srcHeight },
    { x: 0, y: srcHeight },
  ];
  const d = [dst.topLeft, dst.topRight, dst.bottomRight, dst.bottomLeft];

  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const { x, y } = src[i];
    const { x: u, y: v } = d[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  const h = solveLinear8(A, b);
  if (!h) return null;
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

/** Converts a 3x3 row-major homography into a ready-to-use CSS matrix3d(...) transform */
export function homographyToCssMatrix3d(H: HomographyMatrix3x3): string {
  const [h0, h1, h2, h3, h4, h5, h6, h7, h8] = H;
  // Column-major 4x4 CSS matrix3d embed
  const m = [
    h0, h3, 0, h6,
    h1, h4, 0, h7,
    0,  0,  1, 0,
    h2, h5, 0, h8,
  ];
  return `matrix3d(${m.map((v) => Number(v.toFixed(6))).join(', ')})`;
}

/** Applies a homography matrix to a single 2D point */
export function projectPoint(H: HomographyMatrix3x3, p: Point2D): Point2D {
  const w = H[6] * p.x + H[7] * p.y + H[8];
  const invW = Math.abs(w) < 1e-8 ? 1 : 1 / w;
  return {
    x: (H[0] * p.x + H[1] * p.y + H[2]) * invW,
    y: (H[3] * p.x + H[4] * p.y + H[5]) * invW,
  };
}
