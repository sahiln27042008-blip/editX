"""Shared OpenCV/FFmpeg 8-bit / 10-bit / 16-bit video I/O helpers for lookdev-engine."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable, Dict

import cv2
import numpy as np


def read_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image file as uint8 RGB."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def probe_video(path: str | Path) -> Dict:
    """Probe basic video metadata via OpenCV."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "frame_count": count,
        "duration": round(count / max(fps, 1e-3), 4),
    }


def stream_process_video(
    in_path: str | Path,
    out_path: str | Path,
    frame_fn: Callable[[np.ndarray, int, float], np.ndarray],
    *,
    crf: int = 18,
    bit_depth: int = 8,
    codec: str = "h264",
    pix_fmt: str | None = None,
) -> Dict:
    """Stream frames through ``frame_fn(rgb_u8, frame_idx, fps) -> rgb_f32_or_u8``.

    Supports true **10-bit / 16-bit end-to-end finishing**:
      - ``bit_depth=10`` pipes ``rgb48le`` (16-bit per channel) into FFmpeg
        ``yuv420p10le`` (libx264/libx265) or ``yuv422p10le`` (ProRes 422 HQ) to
        eliminate 8-bit macroblock banding on matte blacks and dark gradients.
      - ``bit_depth=8`` pipes ``rgb24`` into ``yuv420p`` for fast previews.
    """
    src = Path(in_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {src}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ffmpeg_bin = shutil.which("ffmpeg")
    processed = 0
    is_hi_bit = int(bit_depth) >= 10
    codec_key = codec.strip().lower()

    if ffmpeg_bin:
        in_pix_fmt = "rgb48le" if is_hi_bit else "rgb24"
        if codec_key in ("prores", "prores_hq"):
            vcodec_args = ["-c:v", "prores_ks", "-profile:v", "3"]
            out_pix_fmt = pix_fmt or "yuv422p10le"
        elif codec_key in ("h265", "hevc", "libx265"):
            vcodec_args = ["-c:v", "libx265", "-preset", "medium", "-crf", str(int(crf))]
            out_pix_fmt = pix_fmt or ("yuv420p10le" if is_hi_bit else "yuv420p")
        else:
            vcodec_args = ["-c:v", "libx264", "-preset", "fast", "-crf", str(int(crf))]
            out_pix_fmt = pix_fmt or ("yuv420p10le" if is_hi_bit else "yuv420p")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            in_pix_fmt,
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "-",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            *vcodec_args,
            "-pix_fmt",
            out_pix_fmt,
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(dst),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                out_rgb = frame_fn(rgb, processed, fps)
                assert proc.stdin is not None
                if is_hi_bit:
                    if out_rgb.dtype == np.uint8:
                        out_u16 = (out_rgb.astype(np.uint16)) * 257
                    elif out_rgb.dtype == np.uint16:
                        out_u16 = out_rgb
                    else:
                        out_u16 = np.clip(np.round(out_rgb * 65535.0), 0, 65535).astype(np.uint16)
                    proc.stdin.write(out_u16.astype("<u2", copy=False).tobytes())
                else:
                    if out_rgb.dtype != np.uint8:
                        out_u8 = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)
                    else:
                        out_u8 = out_rgb
                    proc.stdin.write(out_u8.tobytes())
                processed += 1
        finally:
            cap.release()
            if proc.stdin is not None:
                proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"FFmpeg encode failed with exit code {rc}")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dst), fourcc, fps, (w, h))
        out_pix_fmt = "mp4v"
        try:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                out_rgb = frame_fn(rgb, processed, fps)
                if out_rgb.dtype != np.uint8:
                    out_u8 = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)
                else:
                    out_u8 = out_rgb
                writer.write(cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR))
                processed += 1
        finally:
            cap.release()
            writer.release()

    return {
        "input": str(src),
        "output": str(dst),
        "frames_processed": processed,
        "width": w,
        "height": h,
        "fps": fps,
        "bit_depth": 10 if is_hi_bit else 8,
        "pix_fmt": out_pix_fmt,
        "codec": codec_key,
    }
