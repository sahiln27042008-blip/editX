"""Deterministic synthetic video fixture generators for vision-director tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _write_frames(path: Path, frames: list[np.ndarray], fps: float = 20.0) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for fr in frames:
        writer.write(fr)
    writer.release()
    return str(path)


def make_moving_subject_video(path: Path, width: int = 640, height: int = 360, n_frames: int = 40, fps: float = 20.0) -> str:
    """16:9 video with a single distinct subject moving smoothly from far left to far right."""
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        bg = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
        cx = int(90 + (width - 180) * (i / max(1, n_frames - 1)))
        cy = height // 2
        # High-contrast subject silhouette + skin-tone face oval
        cv2.rectangle(bg, (cx - 28, cy - 10), (cx + 28, cy + 75), (210, 80, 40), -1)
        cv2.ellipse(bg, (cx, cy - 35), (24, 30), 0, 0, 360, (145, 175, 225), -1)  # BGR skin tone
        frames.append(bg)
    return _write_frames(path, frames, fps=fps)


def make_two_subject_wide_video(path: Path, width: int = 640, height: int = 360, n_frames: int = 40, fps: float = 20.0) -> str:
    """16:9 video with two high-importance subjects separated far apart (left & right)."""
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        bg = np.full((height, width, 3), (34, 38, 44), dtype=np.uint8)
        jitter = int(4 * np.sin(i * 0.25))
        # Left subject at x=100
        lx, ly = 100 + jitter, height // 2
        cv2.rectangle(bg, (lx - 26, ly - 10), (lx + 26, ly + 75), (220, 90, 50), -1)
        cv2.ellipse(bg, (lx, ly - 35), (22, 28), 0, 0, 360, (145, 175, 225), -1)
        # Right subject at x=540 (span ~490px >> 9:16 crop width 202px)
        rx, ry = 540 - jitter, height // 2
        cv2.rectangle(bg, (rx - 26, ry - 10), (rx + 26, ry + 75), (50, 190, 220), -1)
        cv2.ellipse(bg, (rx, ry - 35), (22, 28), 0, 0, 360, (145, 175, 225), -1)
        frames.append(bg)
    return _write_frames(path, frames, fps=fps)


def make_aerial_flyover_video(path: Path, width: int = 480, height: int = 270, n_frames: int = 36, fps: float = 18.0) -> str:
    """Smooth vertical glide over a green stadium pitch texture (aerial_flyover telemetry)."""
    rng = np.random.default_rng(7)
    # Tall textured green stadium pitch with white yard lines
    canvas_h = height + n_frames * 4 + 40
    canvas = np.full((canvas_h, width, 3), (42, 130, 52), dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(canvas_h, width, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for y in range(20, canvas_h, 42):
        cv2.line(canvas, (30, y), (width - 30, y), (220, 230, 220), 2)
    cv2.rectangle(canvas, (30, 10), (width - 30, canvas_h - 10), (225, 235, 225), 2)

    frames = []
    for i in range(n_frames):
        y0 = i * 3
        frames.append(canvas[y0 : y0 + height, 0:width].copy())
    return _write_frames(path, frames, fps=fps)


def make_running_players_video(path: Path, width: int = 480, height: int = 270, n_frames: int = 36, fps: float = 18.0) -> str:
    """High-motion erratic handheld action video with multiple moving players on a pitch."""
    frames = []
    for i in range(n_frames):
        bg = np.full((height, width, 3), (40, 125, 48), dtype=np.uint8)
        # Simulated handheld camera shake + fast opposite-direction moving players
        shake_x = int(10 * np.sin(i * 1.7))
        shake_y = int(7 * np.cos(i * 2.1))
        cv2.line(bg, (0, 135 + shake_y), (width, 135 + shake_y), (220, 230, 220), 2)
        p1x = (60 + i * 11 + shake_x) % (width - 60) + 30
        p2x = (width - 60 - i * 13 + shake_x) % (width - 60) + 30
        cv2.rectangle(bg, (p1x - 18, 90 + shake_y), (p1x + 18, 175 + shake_y), (35, 45, 230), -1)
        cv2.rectangle(bg, (p2x - 18, 100 - shake_y), (p2x + 18, 185 - shake_y), (235, 220, 35), -1)
        frames.append(bg)
    return _write_frames(path, frames, fps=fps)


def make_multicut_video(path: Path, width: int = 320, height: int = 180, fps: float = 15.0) -> str:
    """Video with 2 hard cuts (3 distinct color/scene shots) for shot segmentation test."""
    frames: list[np.ndarray] = []
    # Shot 1: dark blue scene (18 frames)
    for _ in range(18):
        frames.append(np.full((height, width, 3), (180, 40, 20), dtype=np.uint8))
    # Shot 2: bright warm yellow scene (18 frames)
    for _ in range(18):
        frames.append(np.full((height, width, 3), (30, 210, 235), dtype=np.uint8))
    # Shot 3: green scene (18 frames)
    for _ in range(18):
        frames.append(np.full((height, width, 3), (45, 190, 60), dtype=np.uint8))
    return _write_frames(path, frames, fps=fps)


def make_buggy_overlay_video(
    path: Path,
    face_box: tuple[int, int, int, int] = (260, 105, 84, 104),
    overflow_slot: tuple[int, int, int, int] = (250, 185, 120, 46),
    width: int = 640,
    height: int = 360,
    n_frames: int = 24,
    fps: float = 20.0,
) -> str:
    """Rendered video with intentional face-occluding + overflowing HUD text bug for QA testing."""
    frames = []
    fx, fy, fw, fh = face_box
    sx, sy, sw, sh = overflow_slot
    for i in range(n_frames):
        # Slight ambient gradient shift so frames are live video, not frozen duplicates
        shift = (i % 6)
        frame = np.full((height, width, 3), (32 + shift, 36 + shift, 42 + shift), dtype=np.uint8)
        # Draw skin-tone face in center
        cv2.ellipse(
            frame,
            (fx + fw // 2, fy + fh // 2),
            (fw // 2, fh // 2),
            0,
            0,
            360,
            (145, 175, 225),
            -1,
        )
        # Draw declared HUD box overlapping lower chin of the face AND text intentionally overflowing right past sx+sw
        cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), (60, 64, 70), -1)
        cv2.putText(
            frame,
            "OVERFLOWING_TEXT_BEYOND_BOX_BOUNDARY!!!",
            (sx + 4, sy + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (250, 250, 250),
            2,
            cv2.LINE_AA,
        )
        frames.append(frame)
    return _write_frames(path, frames, fps=fps)


def make_two_speaker_interview_video(
    path: Path, width: int = 640, height: int = 360, n_frames: int = 60, fps: float = 20.0
) -> str:
    """16:9 two-person interview: left speaker talks frames 0..29, right speaker talks frames 30..59."""
    frames = []
    for i in range(n_frames):
        bg = np.full((height, width, 3), (28, 32, 40), dtype=np.uint8)
        # Left speaker (x=120)
        lx, ly = 120, 175
        cv2.rectangle(bg, (lx - 32, ly + 10), (lx + 32, ly + 110), (165, 85, 45), -1)
        cv2.ellipse(bg, (lx, ly - 25), (30, 38), 0, 0, 360, (145, 175, 225), -1)
        # Mouth movement on left speaker during first half
        mouth_open_l = 10 if (i < 30 and (i % 2 == 0)) else 2
        cv2.ellipse(bg, (lx, ly - 4), (12, mouth_open_l), 0, 0, 360, (40, 30, 50), -1)

        # Right speaker (x=520)
        rx, ry = 520, 175
        cv2.rectangle(bg, (rx - 32, ry + 10), (rx + 32, ry + 110), (50, 145, 170), -1)
        cv2.ellipse(bg, (rx, ry - 25), (30, 38), 0, 0, 360, (145, 175, 225), -1)
        # Mouth movement on right speaker during second half
        mouth_open_r = 10 if (i >= 30 and (i % 2 == 0)) else 2
        cv2.ellipse(bg, (rx, ry - 4), (12, mouth_open_r), 0, 0, 360, (40, 30, 50), -1)

        frames.append(bg)
    return _write_frames(path, frames, fps=fps)
