"""Shared types, metadata structures, and FFmpeg video I/O utilities for compositing-engine."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

import cv2
import numpy as np

AlphaCodec = Literal["vp9", "prores4444"]


@dataclass(frozen=True)
class VideoMeta:
    """Immutable metadata for a video stream."""

    width: int
    height: int
    fps: float
    frame_count: int
    pix_fmt: str = "yuv420p"
    has_alpha: bool = False


@dataclass(frozen=True)
class TargetPrompt:
    """Per-frame target prompt from engines/vision-director/."""

    bbox: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2)
    points: tuple[tuple[int, int, int], ...] = field(default_factory=tuple)  # (x, y, label)
    track_id: int | None = None


def probe_video(path: str | Path) -> VideoMeta:
    """Inspect video stream metadata deterministically via ffprobe."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video not found: {p}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,pix_fmt:stream_tags=alpha_mode",
        "-of",
        "json",
        str(p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {p}")
    st = streams[0]
    width = int(st["width"])
    height = int(st["height"])
    pix_fmt = str(st.get("pix_fmt", "yuv420p"))

    # Parse rational fps like "24000/1001" or "24/1"
    rate_str = str(st.get("r_frame_rate", "24/1"))
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        fps = float(num) / float(den) if float(den) != 0 else 24.0
    else:
        fps = float(rate_str)

    nb_frames_raw = st.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        frame_count = int(nb_frames_raw)
    else:
        # Count packets if container (e.g. WebM) omits nb_frames header
        count_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-count_packets",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(p),
        ]
        c_res = subprocess.run(count_cmd, capture_output=True, text=True, check=True)
        txt = c_res.stdout.strip()
        frame_count = int(txt) if txt.isdigit() else 0

    alpha_mode = str(st.get("tags", {}).get("alpha_mode", "0"))
    if alpha_mode == "1" and pix_fmt == "yuv420p":
        pix_fmt = "yuva420p"
    has_alpha = (
        alpha_mode == "1"
        or "yuva" in pix_fmt
        or "rgba" in pix_fmt
        or "argb" in pix_fmt
        or "bgra" in pix_fmt
    )
    return VideoMeta(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        pix_fmt=pix_fmt,
        has_alpha=has_alpha,
    )


def read_video_frames(
    path: str | Path,
    *,
    as_rgba: bool = False,
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], VideoMeta]:
    """Read video frames as uint8 RGB or RGBA arrays.

    Uses FFmpeg rawvideo piping so VP9 yuva420p and ProRes 4444 alpha channels
    are decoded losslessly without OpenCV VideoCapture dropping alpha.
    """
    meta = probe_video(path)
    p = Path(path)

    # Detect VP9 to explicitly force libvpx-vp9 decoder so alpha is preserved
    decoder_args: list[str] = []
    if p.suffix.lower() == ".webm" or meta.has_alpha:
        codec_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            str(p),
        ]
        c_res = subprocess.run(codec_cmd, capture_output=True, text=True, check=True)
        codec_name = c_res.stdout.strip()
        if codec_name == "vp9":
            decoder_args = ["-c:v", "libvpx-vp9"]

    pix_fmt = "rgba" if as_rgba else "rgb24"
    channels = 4 if as_rgba else 3
    frame_bytes = meta.width * meta.height * channels

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        *decoder_args,
        "-i",
        str(p),
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    frames: list[np.ndarray] = []
    try:
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(meta.height, meta.width, channels).copy()
            frames.append(arr)
    finally:
        proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait()

    updated_meta = VideoMeta(
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        frame_count=len(frames),
        pix_fmt=meta.pix_fmt,
        has_alpha=meta.has_alpha,
    )
    return frames, updated_meta


def write_rgb_video(
    frames_rgb: list[np.ndarray] | Iterator[np.ndarray],
    out_path: str | Path,
    fps: float,
    *,
    crf: int = 18,
    grayscale: bool = False,
) -> Path:
    """Encode uint8 RGB or grayscale frames to H.264 MP4 deterministically."""
    frame_list = list(frames_rgb)
    if not frame_list:
        raise ValueError("Cannot write an empty frame sequence")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = frame_list[0]
    h, w = first.shape[:2]

    # Ensure even dimensions for yuv420p compatibility
    pad_h = h % 2
    pad_w = w % 2
    out_h = h + pad_h
    out_w = w + pad_w

    in_pix_fmt = "gray" if grayscale else "rgb24"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{out_w}x{out_h}",
        "-pix_fmt",
        in_pix_fmt,
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frame_list:
            arr = np.asarray(fr, dtype=np.uint8)
            if grayscale and arr.ndim == 3:
                arr = arr[:, :, 0]
            if pad_h or pad_w:
                if grayscale:
                    arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")
                else:
                    arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            proc.stdin.write(np.ascontiguousarray(arr).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg RGB encode failed ({ret}): {stderr}")
    finally:
        if proc.stderr is not None:
            proc.stderr.close()
    return out


def write_rgba_video(
    frames_rgba: list[np.ndarray] | Iterator[np.ndarray],
    out_path: str | Path,
    fps: float,
    *,
    codec: AlphaCodec = "vp9",
) -> Path:
    """Encode uint8 RGBA frames to VP9 yuva420p (.webm) or ProRes 4444 (.mov)."""
    frame_list = list(frames_rgba)
    if not frame_list:
        raise ValueError("Cannot write an empty RGBA frame sequence")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = frame_list[0]
    h, w = first.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    out_h = h + pad_h
    out_w = w + pad_w

    if codec == "prores4444" or out.suffix.lower() == ".mov":
        codec_args = [
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4",
            "-vendor",
            "apl0",
            "-bits_per_mb",
            "8000",
            "-pix_fmt",
            "yuva444p10le",
        ]
    else:
        codec_args = [
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-auto-alt-ref",
            "0",
            "-b:v",
            "0",
            "-crf",
            "24",
            "-deadline",
            "realtime",
            "-cpu-used",
            "4",
        ]

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{out_w}x{out_h}",
        "-pix_fmt",
        "rgba",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        *codec_args,
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frame_list:
            arr = np.asarray(fr, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 4:
                raise ValueError(f"Expected RGBA (H, W, 4), got shape {arr.shape}")
            if pad_h or pad_w:
                arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            proc.stdin.write(np.ascontiguousarray(arr).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg RGBA encode failed ({ret}): {stderr}")
    finally:
        if proc.stderr is not None:
            proc.stderr.close()
    return out


def parse_hex_color(hex_str: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or 'RRGGBB' into an (R, G, B) uint8 tuple."""
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color: {hex_str!r}")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def load_bbox_prompts(json_path: str | Path) -> dict[int, TargetPrompt]:
    """Load optional per-frame bounding boxes / track_ids from engines/vision-director/.

    Supported JSON formats:
    - {"frames": {"0": {"bbox": [x1, y1, x2, y2], "track_id": 1}, ...}}
    - [{"frame": 0, "bbox": [x1, y1, x2, y2], "track_id": 1}, ...]
    - {"0": [x1, y1, x2, y2], ...}
    """
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    prompts: dict[int, TargetPrompt] = {}

    if isinstance(raw, dict) and "frames" in raw and isinstance(raw["frames"], dict):
        items = raw["frames"].items()
        for k, v in items:
            idx = int(k)
            bbox = tuple(int(c) for c in v["bbox"]) if v.get("bbox") else None
            pts = tuple(tuple(int(c) for c in pt) for pt in v.get("points", []))
            prompts[idx] = TargetPrompt(
                bbox=bbox,  # type: ignore[arg-type]
                points=pts,  # type: ignore[arg-type]
                track_id=v.get("track_id"),
            )
    elif isinstance(raw, list):
        for entry in raw:
            idx = int(entry["frame"])
            bbox = tuple(int(c) for c in entry["bbox"]) if entry.get("bbox") else None
            pts = tuple(tuple(int(c) for c in pt) for pt in entry.get("points", []))
            prompts[idx] = TargetPrompt(
                bbox=bbox,  # type: ignore[arg-type]
                points=pts,  # type: ignore[arg-type]
                track_id=entry.get("track_id"),
            )
    elif isinstance(raw, dict):
        for k, v in raw.items():
            idx = int(k)
            if isinstance(v, list) and len(v) == 4:
                prompts[idx] = TargetPrompt(bbox=(int(v[0]), int(v[1]), int(v[2]), int(v[3])))
            elif isinstance(v, dict):
                bbox = tuple(int(c) for c in v["bbox"]) if v.get("bbox") else None
                prompts[idx] = TargetPrompt(bbox=bbox, track_id=v.get("track_id"))  # type: ignore[arg-type]
    return prompts


def read_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image file as uint8 RGB."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_rgba_png16_sequence(
    frames_rgba_float: list[np.ndarray],
    out_dir: str | Path,
) -> list[Path]:
    """Export 16-bit lossless RGBA PNG sequence (0..65535) for archival/cinema handoff."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, fr in enumerate(frames_rgba_float):
        arr = np.clip(np.asarray(fr, dtype=np.float32), 0.0, 1.0)
        u16 = np.rint(arr * 65535.0).astype(np.uint16)
        # OpenCV imwrite expects BGRA order
        bgra16 = u16[..., [2, 1, 0, 3]]
        p = dest / f"frame_{idx:06d}.png"
        cv2.imwrite(str(p), bgra16)
        paths.append(p)
    return paths
