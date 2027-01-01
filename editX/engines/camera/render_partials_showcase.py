#!/usr/bin/env python3
"""Render all 4 completed Partial Camera FX items onto a video clip.

Segments (1280x720 @ 30fps, H.264, 4.0s each = 16.0s total):
1. #3  Anamorphic Characteristics (FULL: oval bokeh + edge softness + streak flare)
2. #12 2D Planar Corner-Pin Tracking (FULL: multi-point LK + RANSAC homography card)
3. #18 Cross-Clip Crash-Zoom / Hyper-Lapse Transition
4. #26 Volumetric / Atmospheric Scattering (FULL: depth fog + god-rays + drifting dust)
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

from engine import (
    apply_2d_camera,
    apply_subtle_vignette,
    apply_zoom_blur,
    build_atmosphere_particles,
    ease_in_expo,
    ease_out_expo,
    make_synthetic_depth_map,
    overlay_atmosphere,
)
from partials_fx import (
    PlanarCornerPinTracker,
    apply_anamorphic_full,
    apply_volumetric_scattering,
    draw_planar_corner_pin,
)
from render_film_fx_showcase import load_clip_frames
from render_showcase import draw_hud


def render_partials_showcase(video_path: Path, out_mp4: Path, width: int = 1280, height: int = 720, fps: int = 30) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    frames = load_clip_frames(video_path, width, height)
    n = len(frames)
    depth = make_synthetic_depth_map(width, height)
    particles = build_atmosphere_particles(count=54, seed=91)

    seg_sec = 4.0
    seg_n = int(round(fps * seg_sec))
    total_segs = 4
    total_frames = seg_n * total_segs

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    written = 0

    def emit(img: np.ndarray, seg_idx: int, cat: str, title: str, tel: str) -> None:
        nonlocal written
        out = apply_subtle_vignette(img, strength=0.18)
        out = draw_hud(out, seg_idx, total_segs, cat, title, tel)
        bar_w = int(((written + 1) / total_frames) * width)
        cv2.rectangle(out, (0, height - 4), (bar_w, height), (72, 196, 255), -1)
        proc.stdin.write(out.tobytes())
        written += 1

    try:
        # 1. #3 FULL Anamorphic Characteristics (taillight bar + highlights)
        base_idx = min(n - 1, int(0.49 * n))
        for i in range(seg_n):
            u = i / max(seg_n - 1, 1)
            f = frames[(base_idx + int(i * 0.5)) % n]
            flare = 0.35 + 0.65 * math.sin(math.pi * u)
            bokeh = 0.30 + 0.45 * math.sin(math.pi * u)
            f = apply_anamorphic_full(f, flare_strength=flare, edge_softness=0.80, oval_bokeh_strength=bokeh)
            emit(f, 1, "COMPLETED #3", "Anamorphic FULL (Oval Bokeh + Flare)", f"flare {flare:.2f}  ovalBokeh {bokeh:.2f}  edgeSoft 0.80")

        # 2. #12 FULL 4-Corner Planar Homography Corner-Pin Tracking (wheel/caliper shot)
        base_idx = min(n - 1, int(0.24 * n))
        tracker = PlanarCornerPinTracker(frames[base_idx], roi_frac=(0.25, 0.22, 0.72, 0.74))
        for i in range(seg_n):
            f = frames[(base_idx + int(i * 0.55)) % n]
            corners, inliers = tracker.update(f)
            f = draw_planar_corner_pin(f, corners, inliers, label="BUGATTI TRACK", sublabel="4-Corner RANSAC")
            emit(f, 2, "COMPLETED #12", "Planar Corner-Pin (RANSAC Homography)", f"inliers {inliers} pts  4-corner warp")

        # 3. #18 FULL Cross-Clip Crash-Zoom / Hyper-Lapse Transition
        cut = seg_n // 2
        idx_a = min(n - 1, int(0.05 * n))
        idx_b = min(n - 1, int(0.60 * n))
        for i in range(seg_n):
            if i < cut:
                u = i / max(cut - 1, 1)
                e = ease_in_expo(u)
                # Hyper-lapse frame skipping ramps up toward cut
                src_i = int(idx_a + u * u * 75) % n
                scale = 1.02 + 1.10 * e
                blur = 0.065 * e
                f = apply_2d_camera(frames[src_i], width, height, scale=scale)
                f = apply_zoom_blur(f, strength=blur)
                phase = "SHOT A hyper-crash in"
            else:
                u = (i - cut) / max(seg_n - cut - 1, 1)
                e = ease_out_expo(u)
                src_i = int(idx_b + (1.0 - e) * 45 + u * 25) % n
                scale = 2.00 - 0.96 * e
                blur = 0.060 * (1.0 - e)
                f = apply_2d_camera(frames[src_i], width, height, scale=scale)
                f = apply_zoom_blur(f, strength=blur)
                phase = "SHOT B burst settle"
            emit(f, 3, "COMPLETED #18", "Cross-Clip Crash-Zoom / Hyper-Lapse", f"{phase}  scale {scale:.2f}x")

        # 4. #26 FULL Volumetric / Atmospheric Scattering (depth fog + god-rays + dust)
        base_idx = min(n - 1, int(0.84 * n))
        for i in range(seg_n):
            t_sec = i / fps
            u = i / max(seg_n - 1, 1)
            f = frames[(base_idx + int(i * 0.45)) % n]
            f = apply_2d_camera(f, width, height, scale=1.02 + 0.08 * u)
            f = apply_volumetric_scattering(f, depth, t_sec=t_sec, fog_density=0.45, shaft_strength=0.52)
            f = overlay_atmosphere(f, particles, t=t_sec)
            emit(f, 4, "COMPLETED #26", "Volumetric Scattering + God-Rays", f"fog 0.45  shafts 0.52  dust 54 pts")
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed (exit {rc})")

    print(f"Rendered 4 completed partials ({written} frames, {written/fps:.1f}s) -> {out_mp4}")


def main() -> None:
    p = argparse.ArgumentParser(description="Render 4 completed partial camera FX items.")
    p.add_argument("--video", required=True)
    p.add_argument("--out", default=str(CAMERA_DIR / "outputs" / "mistral_partials_completed_showcase.mp4"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()
    render_partials_showcase(Path(args.video), Path(args.out), args.width, args.height, args.fps)


if __name__ == "__main__":
    main()
