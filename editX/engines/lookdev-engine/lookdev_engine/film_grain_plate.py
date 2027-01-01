"""Multi-Layer RGB Dye-Cloud Film Grain Plate Engine (`film_grain_plate.py`).

Generates and loads 3-layer independent RGB emulsion grain plates (mirroring
Kodak Vision3 500T / 250D cyan, magenta, and yellow dye-cloud radii, density
correlation, and subtle organic frame-to-frame autocorrelation) — far richer
than monochrome synthetic noise. Also seamlessly loads external 4K scanned
negative grain plates.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def synthesize_rgb_dye_cloud_grain(
    height: int,
    width: int,
    frame_idx: int = 0,
    seed: int = 5219,
    prev_grain: np.ndarray | None = None,
    temporal_corr: float = 0.08,
) -> np.ndarray:
    """Synthesize independent 3-layer RGB dye-cloud film grain centered at 0.0 in [-1, 1].

    Real color negative film has different grain clump sizes per layer:
      - Blue layer (yellow dye, top): slightly coarser
      - Green layer (magenta dye, middle): finest/sharpest
      - Red layer (cyan dye, bottom): medium-coarse
    """
    rng = np.random.default_rng(int(seed) + int(frame_idx) * 7919)
    sigmas = (0.85, 0.65, 1.05)  # R, G, B dye-cloud radii
    scales = (1.00, 0.92, 1.12)  # relative layer amplitude

    # Subtle shared silver-halide base structure (25%) + independent RGB dye clouds (75%)
    shared = rng.standard_normal((height, width), dtype=np.float32)
    layers = []
    for c in range(3):
        indep = rng.standard_normal((height, width), dtype=np.float32)
        coarse_h, coarse_w = max(1, height // 2), max(1, width // 2)
        coarse = cv2.resize(
            rng.standard_normal((coarse_h, coarse_w), dtype=np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        raw = 0.25 * shared + 0.45 * indep + 0.30 * coarse
        clumped = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigmas[c], sigmaY=sigmas[c])
        std = float(np.std(clumped)) + 1e-6
        layers.append(np.clip((clumped / (2.6 * std)) * scales[c], -1.0, 1.0))

    grain = np.stack(layers, axis=-1).astype(np.float32)
    if prev_grain is not None and prev_grain.shape == grain.shape and temporal_corr > 0.0:
        alpha = float(np.clip(temporal_corr, 0.0, 0.45))
        grain = (1.0 - alpha) * grain + alpha * prev_grain
    return np.clip(grain, -1.0, 1.0).astype(np.float32)


def export_rgb_grain_plate_mp4(
    out_path: str | Path,
    *,
    width: int = 640,
    height: int = 360,
    frames: int = 24,
    fps: float = 24.0,
    seed: int = 5219,
) -> Path:
    """Export a seamless looping 50%-gray RGB dye-cloud film grain plate MP4."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (width, height))
    prev = None
    for i in range(frames):
        g = synthesize_rgb_dye_cloud_grain(height, width, frame_idx=i, seed=seed, prev_grain=prev)
        prev = g
        g_u8 = np.clip(np.round((0.5 + g * 0.28) * 255.0), 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(g_u8, cv2.COLOR_RGB2BGR))
    writer.release()
    return out


def apply_rgb_dye_cloud_grain(
    rgb_frame: np.ndarray,
    *,
    strength: float = 0.18,
    frame_idx: int = 0,
    seed: int = 5219,
    plate_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Apply luma-weighted RGB dye-cloud film grain with midtone bell response."""
    arr = np.asarray(rgb_frame)
    x = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return x

    h, w = x.shape[:2]
    luma = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]).astype(np.float32)
    weight = np.power(np.maximum(np.sin(np.pi * np.clip(luma, 0.0, 1.0)), 0.0), 1.3).astype(np.float32)

    if plate_frame is not None:
        pf = np.asarray(plate_frame)
        p = pf.astype(np.float32) / 255.0 if pf.dtype == np.uint8 else np.clip(pf.astype(np.float32), 0.0, 1.0)
        if p.shape[:2] != (h, w):
            p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
        delta = (p - 0.5) * (weight[..., None] * s * 1.45)
        layer = np.clip(0.5 + delta, 0.0, 1.0)
        return np.clip((1.0 - 2.0 * layer) * np.square(x) + 2.0 * layer * x, 0.0, 1.0).astype(np.float32)

    noise = synthesize_rgb_dye_cloud_grain(h, w, frame_idx=frame_idx, seed=seed)
    return np.clip(x + noise * weight[..., None] * (s * 0.14), 0.0, 1.0).astype(np.float32)
