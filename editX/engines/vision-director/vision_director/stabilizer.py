"""Gap 4 (v0.5.0): Optical-Flow Affine Stabilization & Match-on-Action Peak Kinetic Detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter


@dataclass
class StabilizationReport:
    frames_processed: int
    raw_jitter_px: float
    stabilized_jitter_px: float
    jitter_reduction_pct: float
    output_path: str | None = None


def compute_and_stabilize_video(
    video_path: str,
    out_video_path: str | None = None,
    smoothing_window: int = 15,
    border_zoom: float = 1.06,
) -> StabilizationReport:
    """Stabilize shaky handheld footage via LK optical flow + affine trajectory smoothing."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()

    n = len(frames)
    if n < 3:
        return StabilizationReport(n, 0.0, 0.0, 0.0, out_video_path)

    transforms = np.zeros((n - 1, 3), dtype=np.float64)  # dx, dy, da
    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)

    for i in range(1, n):
        curr_gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=180, qualityLevel=0.01, minDistance=20, blockSize=3)
        if pts is not None and len(pts) >= 6:
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None)
            valid = status.flatten() == 1
            if np.count_nonzero(valid) >= 4:
                m, _ = cv2.estimateAffinePartial2D(pts[valid], curr_pts[valid])
                if m is not None:
                    dx = float(m[0, 2])
                    dy = float(m[1, 2])
                    da = float(np.arctan2(m[1, 0], m[0, 0]))
                    transforms[i - 1] = [dx, dy, da]
        prev_gray = curr_gray

    trajectory = np.cumsum(transforms, axis=0)
    win = min(smoothing_window, len(trajectory) if len(trajectory) % 2 == 1 else len(trajectory) - 1)
    if win >= 5:
        smooth_traj = np.column_stack(
            [savgol_filter(trajectory[:, c], window_length=win, polyorder=2) for c in range(3)]
        )
    else:
        smooth_traj = trajectory.copy()

    diff = smooth_traj - trajectory
    smooth_transforms = transforms + diff

    raw_jitter = float(np.mean(np.hypot(np.diff(transforms[:, 0]), np.diff(transforms[:, 1])))) if len(transforms) > 1 else 0.0
    stab_jitter = float(np.mean(np.hypot(np.diff(smooth_transforms[:, 0]), np.diff(smooth_transforms[:, 1])))) if len(smooth_transforms) > 1 else 0.0
    reduction = float(np.clip((1.0 - stab_jitter / max(1e-6, raw_jitter)) * 100.0, 0.0, 100.0)) if raw_jitter > 1e-4 else 0.0

    if out_video_path:
        Path(out_video_path).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        scale_mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, border_zoom)
        writer.write(cv2.warpAffine(frames[0], scale_mat, (w, h), borderMode=cv2.BORDER_REFLECT))
        for i in range(n - 1):
            dx, dy, da = diff[i]
            m = np.array(
                [[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]],
                dtype=np.float64,
            )
            stab = cv2.warpAffine(frames[i + 1], m, (w, h), borderMode=cv2.BORDER_REFLECT)
            stab = cv2.warpAffine(stab, scale_mat, (w, h), borderMode=cv2.BORDER_REFLECT)
            writer.write(stab)
        writer.release()

    return StabilizationReport(
        frames_processed=n,
        raw_jitter_px=round(raw_jitter, 3),
        stabilized_jitter_px=round(stab_jitter, 3),
        jitter_reduction_pct=round(reduction, 1),
        output_path=out_video_path,
    )


def detect_peak_action_time_sec(video_path: str, start_sec: float = 0.0, end_sec: float | None = None) -> float:
    """Find exact peak kinetic motion timestamp for Match-on-Action cutting across angles."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return start_sec
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = max(0, int(round(start_sec * fps)))
    f1 = total if end_sec is None else min(total, int(round(end_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    prev_g: np.ndarray | None = None
    best_e = -1.0
    best_f = f0
    for fidx in range(f0, f1):
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 90))
        if prev_g is not None:
            e = float(np.mean(cv2.absdiff(prev_g, g)))
            if e > best_e:
                best_e = e
                best_f = fidx
        prev_g = g
    cap.release()
    return round(best_f / max(1.0, fps), 4)
