#!/usr/bin/env python3
"""Render the High-ROI Film Camera FX Showcase MP4 on any video clip.

Segments (1280x720 @ 30fps, H.264):
1. Optical-Flow Speed Ramp (1.0x -> 0.25x -> 3.0x -> 1.0x, Farneback interpolation)
2. Film Halation + Anamorphic Streak Flare (on bright specular/taillight highlights)
3. Chromatic Aberration + Barrel/Pincushion Lens Breathing
4. Planar / Feature Object Tracking (Lucas-Kanade locked chamfered callout)
5. Match-Cut Velocity Carry (seamless velocity-matched transition across two shots)
6. Dynamic Aspect-Ratio Reveal (2.39:1 -> 16:9 cinema letterbox breathing)
7. Real Camera-Shake Profiles (tripod_bump -> car_hood_mount -> handheld_doc -> shockwave_impact)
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

from engine import apply_2d_camera, apply_motion_blur_linear, apply_subtle_vignette, ease_in_out_cubic
from film_fx import (
    FeatureCalloutTracker,
    apply_anamorphic_flare,
    apply_chromatic_aberration,
    apply_dynamic_letterbox,
    apply_film_halation,
    apply_lens_distortion,
    build_speed_ramp_curve,
    draw_tracked_callout,
    interpolate_flow,
    sample_shake_profile,
)
from render_showcase import draw_hud


def load_clip_frames(video_path: Path, width: int, height: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames: List[np.ndarray] = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        raise RuntimeError("No frames decoded from video.")
    return frames


def sample_frame(frames: List[np.ndarray], idx_float: float) -> np.ndarray:
    n = len(frames)
    i0 = int(math.floor(idx_float)) % n
    i1 = (i0 + 1) % n
    alpha = idx_float - math.floor(idx_float)
    return interpolate_flow(frames[i0], frames[i1], alpha)


def render_film_fx_showcase(video_path: Path, out_mp4: Path, width: int = 1280, height: int = 720, fps: int = 30) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    frames = load_clip_frames(video_path, width, height)
    n = len(frames)
    print(f"Loaded {n} frames from {video_path} ({width}x{height})")

    # Build segment lengths (seconds * fps)
    total_segs = 7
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

    total_frames = (4 * fps) + (3 * fps) + (3 * fps) + (3 * fps) + (3 * fps) + (3 * fps) + (4 * fps)
    written = 0

    def emit(img: np.ndarray, seg_idx: int, cat: str, title: str, tel: str) -> None:
        nonlocal written
        out = apply_subtle_vignette(img, strength=0.20)
        out = draw_hud(out, seg_idx, total_segs, cat, title, tel)
        bar_w = int(((written + 1) / total_frames) * width)
        cv2.rectangle(out, (0, height - 4), (bar_w, height), (72, 196, 255), -1)
        proc.stdin.write(out.tobytes())
        written += 1

    try:
        # 1. Optical-Flow Speed Ramp (4s) — starting near wheel/body shot (~2.5s)
        seg_n = 4 * fps
        offsets, speeds = build_speed_ramp_curve(seg_n)
        base_idx = min(n - 1, int(0.18 * n))
        for i in range(seg_n):
            f = sample_frame(frames, base_idx + offsets[i] * 0.85)
            emit(f, 1, "TEMPORAL", "Optical-Flow Speed Ramp", f"speed {speeds[i]:.2f}x  (Farneback interp)")

        # 2. Film Halation + Anamorphic Streak Flare (3s) — taillight/highlights (~6.5s)
        seg_n = 3 * fps
        base_idx = min(n - 1, int(0.49 * n))
        for i in range(seg_n):
            u = i / max(seg_n - 1, 1)
            f = frames[(base_idx + int(i * 0.7)) % n]
            h_str = 0.25 + 0.65 * math.sin(math.pi * u)
            a_str = 0.30 + 0.70 * math.sin(math.pi * u)
            f = apply_film_halation(f, threshold=170, strength=h_str)
            f = apply_anamorphic_flare(f, threshold=195, strength=a_str, streak_color_bgr=(1.0, 0.58, 0.20))
            emit(f, 2, "LENS OPTICS", "Halation + Anamorphic Flare", f"halation {h_str:.2f}  flare {a_str:.2f}")

        # 3. Chromatic Aberration + Lens Breathing (3s) — engine/interior (~3.8s)
        seg_n = 3 * fps
        base_idx = min(n - 1, int(0.36 * n))
        for i in range(seg_n):
            u = i / max(seg_n - 1, 1)
            t = i / fps
            f = frames[(base_idx + int(i * 0.8)) % n]
            k1 = -0.18 * math.sin(math.pi * 2.0 * u)
            ca = 2.0 + 7.0 * abs(math.sin(math.pi * 2.0 * u))
            f = apply_lens_distortion(f, k1=k1, zoom_comp=1.10)
            f = apply_chromatic_aberration(f, shift_px=ca)
            emit(f, 3, "LENS OPTICS", "Chromatic Aberration + Breathing", f"k1 {k1:+.3f}  CA {ca:.1f}px")

        # 4. Planar Feature Tracking Callout (3s) — wheel caliper / badge (~2.5s)
        seg_n = 3 * fps
        base_idx = min(n - 1, int(0.24 * n))
        init_f = frames[base_idx]
        tracker = FeatureCalloutTracker(init_f, roi_frac=(0.30, 0.25, 0.70, 0.70))
        for i in range(seg_n):
            f = frames[(base_idx + int(i * 0.6)) % n]
            tx, ty = tracker.update(f)
            f = draw_tracked_callout(f, tx, ty, title="LOCKED TARGET", subtitle=f"x={tx:.0f} y={ty:.0f} (LK Flow)")
            emit(f, 4, "TRACKING", "Planar Object Tracking Callout", f"track ({tx:.0f}, {ty:.0f}) px")

        # 5. Match-Cut Velocity Carry (3s) — whip Shot A into Shot B seamlessly
        seg_n = 3 * fps
        cut = seg_n // 2
        idx_a = min(n - 1, int(0.22 * n))
        idx_b = min(n - 1, int(0.62 * n))
        for i in range(seg_n):
            if i < cut:
                u = i / max(cut - 1, 1)
                vel = u * u
                tx = -0.14 * vel
                f = apply_2d_camera(frames[(idx_a + int(i * 0.8)) % n], width, height, scale=1.30, tx_frac=tx)
                blur_k = int(1 + vel * 24)
                f = apply_motion_blur_linear(f, ksize=blur_k, angle_deg=0.0)
                phase = "SHOT A accel out"
            else:
                u = (i - cut) / max(seg_n - cut - 1, 1)
                vel = (1.0 - u) * (1.0 - u)
                tx = 0.14 * vel
                f = apply_2d_camera(frames[(idx_b + int((i - cut) * 0.8)) % n], width, height, scale=1.30, tx_frac=tx)
                blur_k = int(1 + vel * 24)
                f = apply_motion_blur_linear(f, ksize=blur_k, angle_deg=0.0)
                phase = "SHOT B decel in"
            emit(f, 5, "TRANSITION", "Match-Cut Velocity Carry", f"{phase}  blur {blur_k}px")

        # 6. Dynamic Aspect-Ratio Reveal (3s) — studio full car reveal (~11.5s)
        seg_n = 3 * fps
        base_idx = min(n - 1, int(0.84 * n))
        for i in range(seg_n):
            u = ease_in_out_cubic(i / max(seg_n - 1, 1))
            ratio = 2.39 - (2.39 - 1.778) * u
            scale = 1.02 + 0.08 * u
            f = apply_2d_camera(frames[(base_idx + int(i * 0.5)) % n], width, height, scale=scale)
            f = apply_dynamic_letterbox(f, ratio=ratio)
            emit(f, 6, "FRAMING", "Dynamic Aspect-Ratio Reveal", f"aspect {ratio:.2f}:1 -> 16:9")

        # 7. Real Camera-Shake Profile Library (4s — 1s per physical rig)
        profiles = [
            ("tripod_bump", "Tripod Floor Bump"),
            ("car_hood_mount", "Car Hood Mount"),
            ("handheld_doc", "Handheld Doc Rig"),
            ("shockwave_impact", "Shockwave Bass Hit"),
        ]
        base_idx = min(n - 1, int(0.80 * n))
        for p_idx, (prof_id, prof_name) in enumerate(profiles):
            for j in range(fps):
                t_loc = j / fps
                tx, ty, roll, extra_s = sample_shake_profile(prof_id, t_loc)
                f = apply_2d_camera(
                    frames[(base_idx + p_idx * 10 + int(j * 0.6)) % n],
                    width, height,
                    scale=extra_s, tx_frac=tx, ty_frac=ty, angle_deg=roll,
                )
                emit(f, 7, "RIG SHAKES", f"Profile: {prof_name}", f"dx {tx*width:+.1f}px  dy {ty*height:+.1f}px  roll {roll:+.2f}°")
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed (exit {rc})")

    print(f"Rendered High-ROI Film FX showcase ({written} frames, {written/fps:.1f}s) -> {out_mp4}")


def main() -> None:
    p = argparse.ArgumentParser(description="Render high-ROI film camera FX showcase MP4.")
    p.add_argument("--video", required=True)
    p.add_argument("--out", default=str(CAMERA_DIR / "outputs" / "mistral_film_fx_showcase.mp4"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()
    render_film_fx_showcase(Path(args.video), Path(args.out), args.width, args.height, args.fps)


if __name__ == "__main__":
    main()
