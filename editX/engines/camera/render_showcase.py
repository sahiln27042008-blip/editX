#!/usr/bin/env python3
"""Render a labeled MP4 showcase reel applying all 16 camera moves to an image or video clip.

Usage:
  python3 camera/render_showcase.py --image path/to/image.png --out camera/outputs/camera_showcase_reel.mp4
  python3 camera/render_showcase.py --video path/to/clip.mp4  --out camera/outputs/camera_showcase_clip.mp4
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

CAMERA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMERA_DIR))

from engine import (
    SHOWCASE_MOVES,
    apply_subtle_vignette,
    build_atmosphere_particles,
    make_synthetic_depth_map,
    render_move_frame,
)


def draw_hud(frame: np.ndarray, idx: int, total: int, category: str, title: str, telemetry: str) -> np.ndarray:
    """Crisp, minimal Fern-style top-left HUD badge + thin bottom progress bar."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Semi-transparent dark backing card
    overlay = out.copy()
    cv2.rectangle(overlay, (24, 22), (490, 96), (16, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
    # Accent left bar
    cv2.rectangle(out, (24, 22), (28, 96), (72, 196, 255), -1)

    header = f"{idx:02d}/{total:02d}  |  {category}"
    cv2.putText(out, header, (40, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(out, title, (40, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 247, 250), 2, cv2.LINE_AA)
    cv2.putText(out, telemetry, (40, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 192, 204), 1, cv2.LINE_AA)
    return out


def render_showcase(
    image_path: Path | None,
    video_path: Path | None,
    depth_path: Path | None,
    out_mp4: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    sec_per_move: float = 2.0,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    cap = None
    still_img = None
    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        ret, first = cap.read()
        if not ret:
            raise RuntimeError(f"Could not read first frame from: {video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        src_h, src_w = first.shape[:2]
    elif image_path is not None:
        still_img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if still_img is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        src_h, src_w = still_img.shape[:2]
    else:
        raise ValueError("Provide either --image or --video.")

    if depth_path is not None and depth_path.exists():
        d_raw = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE)
        depth = d_raw.astype(np.float32) / 255.0
    else:
        depth = make_synthetic_depth_map(src_w, src_h)

    particles = build_atmosphere_particles(count=46, seed=77)
    frames_per_move = int(round(fps * sec_per_move))
    total_moves = len(SHOWCASE_MOVES)
    total_frames = frames_per_move * total_moves

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    frame_idx = 0
    try:
        for m_idx, (move_id, category, title) in enumerate(SHOWCASE_MOVES, start=1):
            for f in range(frames_per_move):
                t_norm = f / max(frames_per_move - 1, 1)
                t_abs = frame_idx / fps

                if cap is not None:
                    ret, src = cap.read()
                    if not ret:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        _, src = cap.read()
                else:
                    src = still_img

                rendered, telemetry = render_move_frame(
                    move_id=move_id,
                    src_img=src,
                    depth=depth,
                    particles=particles,
                    out_w=width,
                    out_h=height,
                    t_norm=t_norm,
                    t_abs_sec=t_abs,
                )
                rendered = apply_subtle_vignette(rendered, strength=0.22)
                rendered = draw_hud(rendered, m_idx, total_moves, category, title, telemetry)

                # Thin progress bar along bottom edge
                bar_w = int(((frame_idx + 1) / total_frames) * width)
                cv2.rectangle(rendered, (0, height - 4), (bar_w, height), (72, 196, 255), -1)

                proc.stdin.write(rendered.tobytes())
                frame_idx += 1
    finally:
        if cap is not None:
            cap.release()
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed with exit code {rc}")

    print(f"Rendered {total_moves} camera moves ({total_frames} frames, {total_frames/fps:.1f}s) -> {out_mp4}")


def main() -> None:
    p = argparse.ArgumentParser(description="Render labeled camera movement showcase MP4.")
    p.add_argument("--image", default=None, help="Input image path.")
    p.add_argument("--video", default=None, help="Input video clip path.")
    p.add_argument("--depth", default=None, help="Optional grayscale depth map PNG.")
    p.add_argument("--out", default=str(CAMERA_DIR / "outputs" / "camera_showcase_reel.mp4"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--sec-per-move", type=float, default=2.0)
    args = p.parse_args()

    render_showcase(
        image_path=Path(args.image) if args.image else None,
        video_path=Path(args.video) if args.video else None,
        depth_path=Path(args.depth) if args.depth else None,
        out_mp4=Path(args.out),
        width=args.width,
        height=args.height,
        fps=args.fps,
        sec_per_move=args.sec_per_move,
    )


if __name__ == "__main__":
    main()
