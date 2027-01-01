"""Module 2: Per-Clip & Scene-Cut-Aware Shot Matching (CIE LAB / MKL Transfer).

Matches mismatched stock, AI B-roll, or screen-capture clips to a single hero
reference frame or Look Bible target using Monge-Kantorovich Linear (MKL)
covariance transfer in CIE LAB space. Includes automatic hard-cut detection so
multi-shot clips get one temporally stable matrix *per scene segment* instead
of averaging incompatible lighting setups together.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class MKLTransferParams:
    """Temporally stable affine color-transfer parameters in CIE LAB."""

    src_mean: np.ndarray     # shape (3,)
    tgt_mean: np.ndarray     # shape (3,)
    matrix: np.ndarray       # shape (3, 3) MKL transport matrix T


def _rgb_to_lab_f32(rgb_u8_or_f32: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_u8_or_f32)
    if arr.dtype != np.float32:
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return cv2.cvtColor(np.clip(arr, 0.0, 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)


def _lab_to_rgb_f32(lab_f32: np.ndarray) -> np.ndarray:
    lab = lab_f32.astype(np.float32).copy()
    lab[..., 0] = np.clip(lab[..., 0], 0.0, 100.0)
    lab[..., 1] = np.clip(lab[..., 1], -127.0, 127.0)
    lab[..., 2] = np.clip(lab[..., 2], -127.0, 127.0)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)


def _sym_matrix_sqrt(mat: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T


def _sym_matrix_inv_sqrt(mat: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    return eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T


def compute_lab_stats(lab_pixels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pts = lab_pixels.reshape(-1, 3).astype(np.float64)
    mean = np.mean(pts, axis=0)
    if pts.shape[0] < 4:
        cov = np.eye(3, dtype=np.float64)
    else:
        cov = np.cov(pts, rowvar=False)
        cov = 0.5 * (cov + cov.T) + np.eye(3, dtype=np.float64) * 1e-4
    return mean, cov


def compute_mkl_params(
    src_mean: np.ndarray,
    src_cov: np.ndarray,
    tgt_mean: np.ndarray,
    tgt_cov: np.ndarray,
    max_eigen_ratio: float = 3.5,
) -> MKLTransferParams:
    a = 0.5 * (src_cov + src_cov.T) + np.eye(3) * 1e-4
    b = 0.5 * (tgt_cov + tgt_cov.T) + np.eye(3) * 1e-4

    a_sqrt = _sym_matrix_sqrt(a)
    a_inv_sqrt = _sym_matrix_inv_sqrt(a)
    middle = _sym_matrix_sqrt(a_sqrt @ b @ a_sqrt)
    t = a_inv_sqrt @ middle @ a_inv_sqrt

    u, s, vt = np.linalg.svd(t)
    s_clamped = np.clip(s, 1.0 / max_eigen_ratio, max_eigen_ratio)
    t_safe = (u @ np.diag(s_clamped) @ vt).astype(np.float32)

    return MKLTransferParams(
        src_mean=src_mean.astype(np.float32),
        tgt_mean=tgt_mean.astype(np.float32),
        matrix=t_safe,
    )


def apply_mkl_transfer(
    frame_rgb: np.ndarray,
    params: MKLTransferParams,
    strength: float = 0.65,
) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    arr = np.asarray(frame_rgb)
    f32 = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    if strength <= 0.0:
        return f32

    lab = _rgb_to_lab_f32(f32)
    flat = lab.reshape(-1, 3)
    transformed = (flat - params.src_mean) @ params.matrix.T + params.tgt_mean
    blended = flat + (transformed - flat) * strength
    return _lab_to_rgb_f32(blended.reshape(lab.shape))


def detect_scene_segments(
    video_path: str | Path,
    cut_threshold: float = 0.35,
    min_segment_frames: int = 4,
) -> List[Tuple[int, int]]:
    """Detect hard scene cuts via HSV histogram correlation delta.

    Returns a list of ``(start_frame, end_frame_exclusive)`` tuples covering the
    entire clip. Fast single sequential pass on downsampled thumbnails.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video clip: {video_path}")

    segments: List[Tuple[int, int]] = []
    seg_start = 0
    prev_hist = None
    idx = 0

    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        thumb = cv2.resize(bgr, (96, 54), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        if prev_hist is not None:
            # Bhattacharyya distance in [0, 1]; > cut_threshold signals a hard cut
            dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if dist >= cut_threshold and (idx - seg_start) >= min_segment_frames:
                segments.append((seg_start, idx))
                seg_start = idx
        prev_hist = hist
        idx += 1

    cap.release()
    if idx == 0:
        return [(0, 1)]
    segments.append((seg_start, idx))
    return segments


def compute_clip_lab_stats(
    video_path: str | Path,
    num_samples: int = 16,
    max_pixels_per_frame: int = 20000,
    frame_range: Tuple[int, int] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample frames evenly across a clip (or segment range) and return pooled LAB stats."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video clip: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    if frame_range is None:
        start, end = 0, total_frames
    else:
        start = max(0, int(frame_range[0]))
        end = min(total_frames, max(start + 1, int(frame_range[1])))

    indices = np.unique(np.linspace(start, max(end - 1, start), max(1, num_samples)).astype(int))
    chunks = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lab = _rgb_to_lab_f32(rgb).reshape(-1, 3)
        if lab.shape[0] > max_pixels_per_frame:
            step = max(1, lab.shape[0] // max_pixels_per_frame)
            lab = lab[::step]
        chunks.append(lab)
    cap.release()

    if not chunks:
        raise RuntimeError(f"No readable frames sampled from {video_path}")
    return compute_lab_stats(np.concatenate(chunks, axis=0))


def compute_reference_lab_stats(ref_frame_rgb: np.ndarray, max_pixels: int = 60000) -> Tuple[np.ndarray, np.ndarray]:
    lab = _rgb_to_lab_f32(ref_frame_rgb).reshape(-1, 3)
    if lab.shape[0] > max_pixels:
        step = max(1, lab.shape[0] // max_pixels)
        lab = lab[::step]
    return compute_lab_stats(lab)


def match_frame_to_ref(
    frame_rgb: np.ndarray,
    ref_frame_rgb: np.ndarray,
    strength: float = 0.65,
) -> np.ndarray:
    src_mean, src_cov = compute_reference_lab_stats(frame_rgb)
    tgt_mean, tgt_cov = compute_reference_lab_stats(ref_frame_rgb)
    params = compute_mkl_params(src_mean, src_cov, tgt_mean, tgt_cov)
    return apply_mkl_transfer(frame_rgb, params, strength=strength)


def smooth_transfer_params(
    params_sequence: Iterable[MKLTransferParams],
    window: int = 1,
) -> MKLTransferParams:
    seq = list(params_sequence)
    if not seq:
        raise ValueError("params_sequence cannot be empty")
    if len(seq) == 1 or window <= 1:
        return seq[0]
    src_mean = np.mean([p.src_mean for p in seq], axis=0).astype(np.float32)
    tgt_mean = np.mean([p.tgt_mean for p in seq], axis=0).astype(np.float32)
    matrix = np.mean([p.matrix for p in seq], axis=0).astype(np.float32)
    return MKLTransferParams(src_mean=src_mean, tgt_mean=tgt_mean, matrix=matrix)


def match_clip(
    video_path: str | Path,
    ref_path: str | Path,
    out_path: str | Path,
    strength: float = 0.65,
    num_samples: int = 16,
    scene_cut_aware: bool = True,
    cut_threshold: float = 0.35,
    crf: int = 18,
) -> dict:
    """Match a video clip to a hero reference frame, optionally per scene segment."""
    from .video_io import read_image_rgb, stream_process_video

    ref_rgb = read_image_rgb(ref_path)
    tgt_mean, tgt_cov = compute_reference_lab_stats(ref_rgb)

    if scene_cut_aware:
        segments = detect_scene_segments(video_path, cut_threshold=cut_threshold)
    else:
        segments = [(0, 10**9)]

    seg_params: List[Tuple[int, int, MKLTransferParams]] = []
    for start, end in segments:
        rng = None if not scene_cut_aware else (start, end)
        src_mean, src_cov = compute_clip_lab_stats(
            video_path,
            num_samples=max(4, min(num_samples, end - start)),
            frame_range=rng,
        )
        seg_params.append((start, end, compute_mkl_params(src_mean, src_cov, tgt_mean, tgt_cov)))

    def _pick_params(idx: int) -> MKLTransferParams:
        for start, end, p in seg_params:
            if start <= idx < end:
                return p
        return seg_params[-1][2]

    def _fn(frame_rgb: np.ndarray, idx: int, _fps: float) -> np.ndarray:
        return apply_mkl_transfer(frame_rgb, _pick_params(idx), strength=strength)

    info = stream_process_video(video_path, out_path, _fn, crf=crf)
    info["strength"] = float(strength)
    info["scene_cut_aware"] = bool(scene_cut_aware)
    info["segments_detected"] = len(seg_params)
    info["tgt_lab_mean"] = [round(float(v), 3) for v in tgt_mean]
    return info
