/**
 * Core Text Engine — Deterministic Math, PRNG, Bezier & Spring Solvers
 */

import type { EasingConfig } from './types';

export function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** Deterministic Mulberry32 PRNG */
export function createSeededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Cubic Bezier solver via Newton-Raphson with bisection fallback */
export function evaluateCubicBezier(
  t: number,
  p1x: number,
  p1y: number,
  p2x: number,
  p2y: number
): number {
  if (t <= 0) return 0;
  if (t >= 1) return 1;

  const cx = 3 * p1x;
  const bx = 3 * (p2x - p1x) - cx;
  const ax = 1 - cx - bx;

  const cy = 3 * p1y;
  const by = 3 * (p2y - p1y) - cy;
  const ay = 1 - cy - by;

  const sampleX = (u: number) => ((ax * u + bx) * u + cx) * u;
  const sampleY = (u: number) => ((ay * u + by) * u + cy) * u;
  const sampleDX = (u: number) => (3 * ax * u + 2 * bx) * u + cx;

  let u = t;
  for (let i = 0; i < 6; i++) {
    const err = sampleX(u) - t;
    if (Math.abs(err) < 1e-6) break;
    const dx = sampleDX(u);
    if (Math.abs(dx) < 1e-6) break;
    u -= err / dx;
  }

  if (u < 0 || u > 1) {
    let lo = 0;
    let hi = 1;
    u = t;
    for (let i = 0; i < 16; i++) {
      const x = sampleX(u);
      if (Math.abs(x - t) < 1e-6) break;
      if (x < t) lo = u;
      else hi = u;
      u = (lo + hi) * 0.5;
    }
  }

  return sampleY(clamp(u, 0, 1));
}

/** Analytical damped harmonic oscillator mapped over normalized progress t in [0, 1] */
export function evaluateSpring(
  t: number,
  mass: number,
  stiffness: number,
  damping: number
): number {
  if (t <= 0) return 0;
  if (t >= 1) return 1;

  const m = Math.max(0.01, mass);
  const k = Math.max(0.01, stiffness);
  const c = Math.max(0, damping);

  const w0 = Math.sqrt(k / m);
  const zeta = c / (2 * Math.sqrt(k * m));
  const simTime = t * 0.6;

  if (zeta < 1) {
    const wd = w0 * Math.sqrt(1 - zeta * zeta);
    const env = Math.exp(-zeta * w0 * simTime);
    return 1 - env * (Math.cos(wd * simTime) + ((zeta * w0) / wd) * Math.sin(wd * simTime));
  } else if (zeta === 1) {
    const env = Math.exp(-w0 * simTime);
    return 1 - env * (1 + w0 * simTime);
  } else {
    const wd = w0 * Math.sqrt(zeta * zeta - 1);
    const r1 = -zeta * w0 + wd;
    const r2 = -zeta * w0 - wd;
    const c2 = r1 / (r1 - r2);
    const c1 = 1 - c2;
    return 1 - (c1 * Math.exp(r1 * simTime) + c2 * Math.exp(r2 * simTime));
  }
}

export function evaluateEasing(t: number, config: EasingConfig): number {
  const p = clamp(t, 0, 1);
  switch (config.type) {
    case 'linear':
      return p;
    case 'bezier':
      return evaluateCubicBezier(p, config.p1x, config.p1y, config.p2x, config.p2y);
    case 'spring':
      return evaluateSpring(p, config.mass, config.stiffness, config.damping);
    case 'steps': {
      const count = Math.max(1, Math.floor(config.count));
      if (config.jump === 'start') return Math.min(1, Math.ceil(p * count) / count);
      return Math.min(1, Math.floor(p * count) / count);
    }
  }
}
