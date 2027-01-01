"""Module 3 (Tier 3): ByteTrack Multi-Object Tracking, Active-Speaker Lip Detection & Silhouette Masks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, Protocol

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .schemas import BBox, FramePerception, WordAlignment


# =====================================================================
# Saliency, Silhouette & Utility Helpers
# =====================================================================


def compute_spectral_saliency(frame_bgr: np.ndarray, target_size: tuple[int, int] = (128, 72)) -> np.ndarray:
    """Deterministic OpenCV spectral-residual saliency returning float32[H, W] in [0, 1]."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA).astype(np.float32)

    fft = np.fft.fft2(small)
    log_amp = np.log(np.abs(fft) + 1e-6)
    phase = np.angle(fft)
    avg_log_amp = cv2.blur(log_amp, (3, 3))
    spectral_residual = log_amp - avg_log_amp

    saliency_small = np.abs(np.fft.ifft2(np.exp(spectral_residual + 1j * phase))) ** 2
    saliency_small = cv2.GaussianBlur(saliency_small.astype(np.float32), (9, 9), 2.5)

    max_val = float(saliency_small.max())
    if max_val > 1e-8:
        saliency_small = saliency_small / max_val
    else:
        saliency_small = np.zeros_like(saliency_small, dtype=np.float32)

    return cv2.resize(saliency_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def compute_silhouette_mask(frame_bgr: np.ndarray, subjects: list[BBox]) -> np.ndarray:
    """Tier-3 pixel-accurate foreground silhouette mask (CPU LAB-contour fallback for SAM 2)."""
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if not subjects:
        return mask

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_med = np.median(lab.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(lab - bg_med, axis=2)

    for s in subjects:
        x1 = max(0, int(s.x))
        y1 = max(0, int(s.y))
        x2 = min(w, int(np.ceil(s.x2)))
        y2 = min(h, int(np.ceil(s.y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        roi_dist = dist[y1:y2, x1:x2]
        thr = max(14.0, float(np.percentile(roi_dist, 35)))
        sub_mask = (roi_dist >= thr).astype(np.uint8)
        if np.count_nonzero(sub_mask) < 0.15 * sub_mask.size:
            sub_mask[:] = 1
        mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], sub_mask)
    return mask


def bbox_iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 1e-6 else 0.0


def nms_boxes(boxes: list[BBox], iou_threshold: float = 0.45) -> list[BBox]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (b.confidence, b.area), reverse=True)
    kept: list[BBox] = []
    for cand in ordered:
        if all(bbox_iou(cand, k) < iou_threshold for k in kept):
            kept.append(cand)
    return kept


def detect_burned_in_text(frame_bgr: np.ndarray) -> list[BBox]:
    """Detect existing burned-in text, logos, or scoreboards via gradient + morphology."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    abs_grad = cv2.convertScaleAbs(sobel_x)
    _, thresh = cv2.threshold(abs_grad, 65, 255, cv2.THRESH_BINARY)

    kx = max(9, int(w * 0.018) | 1)
    ky = max(3, int(h * 0.006) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[BBox] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1.0, float(bh))
        area_frac = (bw * bh) / float(w * h)
        if 2.4 <= aspect <= 22.0 and 10 <= bh <= int(h * 0.14) and 0.002 <= area_frac <= 0.18:
            roi = thresh[y : y + bh, x : x + bw]
            edge_density = float(np.count_nonzero(roi)) / max(1.0, float(bw * bh))
            if edge_density >= 0.18:
                boxes.append(
                    BBox(
                        x=float(x),
                        y=float(y),
                        width=float(bw),
                        height=float(bh),
                        label="burned_text",
                        confidence=min(1.0, edge_density * 2.0),
                    )
                )
    return nms_boxes(boxes, iou_threshold=0.35)


def compute_lip_activity(
    face: BBox,
    gray: np.ndarray,
    prev_gray: np.ndarray | None,
    audio_active: bool = True,
) -> float:
    """Estimate active-speaker lip motion in the lower 45% of a face box fused with voice activity."""
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 0.0
    h, w = gray.shape[:2]
    x1 = max(0, int(face.x + face.width * 0.18))
    x2 = min(w, int(face.x + face.width * 0.82))
    y1 = max(0, int(face.y + face.height * 0.55))
    y2 = min(h, int(face.y + face.height * 0.96))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return 0.0

    # Compare mouth-region temporal diff against upper-face forehead diff to cancel head bobbing
    mouth_diff = float(np.mean(cv2.absdiff(gray[y1:y2, x1:x2], prev_gray[y1:y2, x1:x2])))
    fy1 = max(0, int(face.y + face.height * 0.10))
    fy2 = max(fy1 + 2, int(face.y + face.height * 0.40))
    forehead_diff = float(np.mean(cv2.absdiff(gray[fy1:fy2, x1:x2], prev_gray[fy1:fy2, x1:x2])))

    net_lip_motion = max(0.0, mouth_diff - 0.65 * forehead_diff)
    raw_score = float(np.clip(net_lip_motion / 14.0, 0.0, 1.0))
    return round(raw_score if audio_active else raw_score * 0.25, 4)


# =====================================================================
# Pluggable Detector Backends
# =====================================================================


class DetectorBackend(Protocol):
    def detect(
        self,
        frame_bgr: np.ndarray,
        prev_gray: np.ndarray | None = None,
    ) -> tuple[list[BBox], list[BBox], float]:
        """Returns (subjects, faces, motion_energy)."""
        ...


class OpenCVFallbackDetector:
    """Zero-download, CPU-only detector using Haar faces + optical flow + foreground saliency."""

    def __init__(self, min_subject_area_frac: float = 0.004) -> None:
        self.min_subject_area_frac = min_subject_area_frac
        self._face_cascades: list[Any] = []
        if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
            return
        cascade_dir = getattr(cv2.data, "haarcascades", "")
        for fname in (
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        ):
            path = os.path.join(cascade_dir, fname)
            if os.path.isfile(path):
                clf = cv2.CascadeClassifier(path)
                if not clf.empty():
                    self._face_cascades.append(clf)

    def _detect_faces(self, gray: np.ndarray) -> list[BBox]:
        h, w = gray.shape[:2]
        min_dim = max(24, int(min(h, w) * 0.04))
        faces: list[BBox] = []
        for clf in self._face_cascades[:2]:
            rects = clf.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=4,
                minSize=(min_dim, min_dim),
            )
            for x, y, fw, fh in rects:
                faces.append(
                    BBox(
                        x=float(x),
                        y=float(y),
                        width=float(fw),
                        height=float(fh),
                        label="face",
                        confidence=0.85,
                    )
                )
        return nms_boxes(faces, iou_threshold=0.35)

    def _detect_skin_or_face_ovals(self, frame_bgr: np.ndarray) -> list[BBox]:
        """Secondary deterministic face-region detector for stylized/synthetic faces."""
        h, w = frame_bgr.shape[:2]
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, np.array([70, 133, 77]), np.array([255, 173, 127]))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        faces: list[BBox] = []
        frame_area = float(w * h)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < frame_area * 0.004 or area > frame_area * 0.35:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(1.0, float(bh))
            extent = area / max(1.0, float(bw * bh))
            if 0.55 <= aspect <= 1.55 and extent >= 0.48:
                faces.append(
                    BBox(
                        x=float(x),
                        y=float(y),
                        width=float(bw),
                        height=float(bh),
                        label="face",
                        confidence=0.72,
                    )
                )
        return faces

    def _detect_foreground_subjects(
        self,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        prev_gray: np.ndarray | None,
    ) -> tuple[list[BBox], float]:
        h, w = gray.shape[:2]
        frame_area = float(w * h)
        subjects: list[BBox] = []
        motion_energy = 0.0

        if prev_gray is not None and prev_gray.shape == gray.shape:
            small_w, small_h = 160, max(90, int(160 * h / max(1, w)))
            g0 = cv2.resize(prev_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
            flow = cv2.calcOpticalFlowFarneback(
                g0, g1, None, 0.5, 2, 11, 2, 5, 1.1, 0
            )
            mag = np.hypot(flow[..., 0], flow[..., 1])
            motion_energy = float(np.clip(np.mean(mag) / 6.0, 0.0, 1.0))

            med_vx = float(np.median(flow[..., 0]))
            med_vy = float(np.median(flow[..., 1]))
            rel_mag = np.hypot(flow[..., 0] - med_vx, flow[..., 1] - med_vy)
            fg_mask = (rel_mag > max(1.0, float(np.percentile(rel_mag, 88)))).astype(np.uint8) * 255
            fg_mask = cv2.morphologyEx(
                fg_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            )
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            sx, sy = w / float(small_w), h / float(small_h)
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                area = (bw * sx) * (bh * sy)
                if frame_area * self.min_subject_area_frac <= area <= frame_area * 0.55:
                    subjects.append(
                        BBox(
                            x=float(x * sx),
                            y=float(y * sy),
                            width=float(bw * sx),
                            height=float(bh * sy),
                            label="person",
                            confidence=0.80,
                        )
                    )

        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_med = np.median(lab.reshape(-1, 3), axis=0)
        dist = np.linalg.norm(lab - bg_med, axis=2)
        thresh_val = max(24.0, float(np.percentile(dist, 90)))
        sal_mask = (dist > thresh_val).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        sal_mask = cv2.morphologyEx(sal_mask, cv2.MORPH_OPEN, kernel)
        sal_mask = cv2.morphologyEx(sal_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(sal_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = float(bw * bh)
            aspect = bw / max(1.0, float(bh))
            if (
                frame_area * self.min_subject_area_frac <= area <= frame_area * 0.45
                and 0.25 <= aspect <= 3.5
            ):
                subjects.append(
                    BBox(
                        x=float(x),
                        y=float(y),
                        width=float(bw),
                        height=float(bh),
                        label="person",
                        confidence=0.75,
                    )
                )

        return nms_boxes(subjects, iou_threshold=0.40), motion_energy

    def detect(
        self,
        frame_bgr: np.ndarray,
        prev_gray: np.ndarray | None = None,
    ) -> tuple[list[BBox], list[BBox], float]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._detect_faces(gray)
        if not faces:
            faces = self._detect_skin_or_face_ovals(frame_bgr)
        subjects, motion_energy = self._detect_foreground_subjects(frame_bgr, gray, prev_gray)
        combined_subjects = list(subjects)
        for f in faces:
            if not any(bbox_iou(f, s) > 0.35 for s in combined_subjects):
                combined_subjects.append(
                    BBox(
                        x=f.x,
                        y=f.y,
                        width=f.width,
                        height=f.height,
                        label="face",
                        confidence=f.confidence,
                    )
                )
        return nms_boxes(combined_subjects, iou_threshold=0.45), faces, motion_energy


class Tier3NeuralDetector:
    """Optional YOLOv11 / RT-DETR detector (ultralytics) with CUDA acceleration & CPU fallback."""

    CLASS_MAP = {
        0: "person",
        2: "vehicle",
        3: "vehicle",
        5: "vehicle",
        7: "vehicle",
        32: "sports_ball",
    }

    def __init__(self, model_name: str = "yolo11n.pt") -> None:
        self._fallback = OpenCVFallbackDetector()
        self._model = None
        try:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(model_name)
        except Exception:
            self._model = None

    def detect(
        self,
        frame_bgr: np.ndarray,
        prev_gray: np.ndarray | None = None,
    ) -> tuple[list[BBox], list[BBox], float]:
        if self._model is None:
            return self._fallback.detect(frame_bgr, prev_gray)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._fallback._detect_faces(gray)
        _, motion_energy = self._fallback._detect_foreground_subjects(frame_bgr, gray, prev_gray)
        results = self._model.predict(frame_bgr, verbose=False, conf=0.15)
        subjects: list[BBox] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                label = self.CLASS_MAP.get(cls_id, "object")
                subjects.append(
                    BBox(
                        x=x1,
                        y=y1,
                        width=max(1.0, x2 - x1),
                        height=max(1.0, y2 - y1),
                        label=label,
                        confidence=conf,
                    )
                )
        return nms_boxes(subjects, iou_threshold=0.45), faces, motion_energy


# Backwards-compatible alias
ONNXYOLODetector = Tier3NeuralDetector


def get_default_detector(prefer_yolo: bool = False) -> DetectorBackend:
    if prefer_yolo:
        det = Tier3NeuralDetector()
        if det._model is not None:
            return det
    return OpenCVFallbackDetector()


# =====================================================================
# Tier-3 ByteTrack Two-Stage Kalman Tracker
# =====================================================================


@dataclass
class _KalmanTrack:
    track_id: int
    state: np.ndarray  # [cx, cy, vx, vy]
    cov: np.ndarray  # 4x4
    width: float
    height: float
    label: str
    confidence: float
    speaking_score: float = 0.0
    missed: int = 0
    hits: int = 1

    def predict(self, dt: float = 1.0) -> None:
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        Q = np.diag([2.0, 2.0, 6.0, 6.0])
        self.state = F @ self.state
        self.cov = F @ self.cov @ F.T + Q

    def update(self, box: BBox) -> None:
        z = np.array([box.cx, box.cy], dtype=np.float64)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([4.0, 4.0])
        y = z - H @ self.state
        S = H @ self.cov @ H.T + R
        K = self.cov @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.cov = (np.eye(4) - K @ H) @ self.cov
        self.width = 0.65 * box.width + 0.35 * self.width
        self.height = 0.65 * box.height + 0.35 * self.height
        self.label = box.label
        self.confidence = box.confidence
        # Exponential smoothing on active speaker score
        self.speaking_score = 0.6 * box.speaking_score + 0.4 * self.speaking_score
        self.missed = 0
        self.hits += 1

    def to_bbox(self) -> BBox:
        vx = float(self.state[2])
        vy = float(self.state[3])
        facing: Literal["left", "right", "center"] = (
            "right" if vx > 1.5 else ("left" if vx < -1.5 else "center")
        )
        return BBox(
            x=float(self.state[0] - self.width * 0.5),
            y=float(self.state[1] - self.height * 0.5),
            width=float(self.width),
            height=float(self.height),
            label=self.label,
            confidence=self.confidence,
            track_id=self.track_id,
            vx=round(vx, 3),
            vy=round(vy, 3),
            speaking_score=round(self.speaking_score, 4),
            facing_dir=facing,
        )


class ByteTrackTracker:
    """Two-stage ByteTrack association (high-conf + low-conf occlusion recovery) with Kalman velocity."""

    def __init__(
        self,
        high_thresh: float = 0.50,
        low_thresh: float = 0.15,
        max_missed: int = 8,
        max_dist_px: float = 160.0,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_missed = max_missed
        self.max_dist_px = max_dist_px
        self._next_id = 1
        self._tracks: list[_KalmanTrack] = []

    def _associate(
        self,
        track_indices: list[int],
        dets: list[BBox],
        cost_limit: float = 0.95,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_indices or not dets:
            return [], list(track_indices), list(range(len(dets)))

        cost = np.full((len(track_indices), len(dets)), 1e6, dtype=np.float64)
        for ri, ti in enumerate(track_indices):
            tbox = self._tracks[ti].to_bbox()
            for ci, det in enumerate(dets):
                iou = bbox_iou(tbox, det)
                dist = float(np.hypot(tbox.cx - det.cx, tbox.cy - det.cy))
                if iou > 0.05 or dist <= self.max_dist_px:
                    cost[ri, ci] = (1.0 - iou) * 0.6 + min(1.0, dist / self.max_dist_px) * 0.4

        row_ind, col_ind = linear_sum_assignment(cost)
        matches: list[tuple[int, int]] = []
        matched_r: set[int] = set()
        matched_c: set[int] = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < cost_limit:
                matches.append((track_indices[r], c))
                matched_r.add(r)
                matched_c.add(c)

        unmatched_tracks = [track_indices[r] for r in range(len(track_indices)) if r not in matched_r]
        unmatched_dets = [c for c in range(len(dets)) if c not in matched_c]
        return matches, unmatched_tracks, unmatched_dets

    def update(self, detections: list[BBox]) -> list[BBox]:
        for tr in self._tracks:
            tr.predict(dt=1.0)

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        all_track_idxs = list(range(len(self._tracks)))

        # Stage 1: Match high-confidence detections to all tracks
        matches1, unmatched_tracks, unmatched_high = self._associate(all_track_idxs, high_dets)
        for ti, di in matches1:
            self._tracks[ti].update(high_dets[di])

        # Stage 2 (ByteTrack): Recover occluded tracks using low-confidence detections
        matches2, still_unmatched_tracks, _ = self._associate(unmatched_tracks, low_dets, cost_limit=0.85)
        for ti, di in matches2:
            self._tracks[ti].update(low_dets[di])

        for ti in still_unmatched_tracks:
            self._tracks[ti].missed += 1

        # Spawn new tracks only from unmatched high-confidence detections
        for di in unmatched_high:
            self._create_track(high_dets[di])

        self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed]
        return [tr.to_bbox() for tr in self._tracks if tr.missed <= 3]

    def _create_track(self, box: BBox) -> None:
        tr = _KalmanTrack(
            track_id=self._next_id,
            state=np.array([box.cx, box.cy, 0.0, 0.0], dtype=np.float64),
            cov=np.diag([25.0, 25.0, 100.0, 100.0]),
            width=box.width,
            height=box.height,
            label=box.label,
            confidence=box.confidence,
            speaking_score=box.speaking_score,
        )
        self._next_id += 1
        self._tracks.append(tr)


# Backwards-compatible alias
IOUKalmanTracker = ByteTrackTracker


# =====================================================================
# Video Perception & Temporal Occupancy Heatmap
# =====================================================================


@dataclass
class TemporalMasks:
    width: int
    height: int
    saliency_map: np.ndarray  # float32[H, W] in [0, 1]
    face_mask: np.ndarray  # uint8[H, W] in {0, 1}
    subject_mask: np.ndarray  # uint8[H, W] in {0, 1}
    silhouette_mask: np.ndarray  # uint8[H, W] in {0, 1}
    burned_text_mask: np.ndarray  # uint8[H, W] in {0, 1}
    mean_frame_bgr: np.ndarray  # float32[H, W, 3]


def _is_audio_speaking(t_sec: float, words: list[WordAlignment] | None) -> bool:
    if not words:
        return True
    return any(w.start - 0.08 <= t_sec <= w.end + 0.08 for w in words)


def analyze_video_perception(
    video_path: str,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    sample_fps: float | None = None,
    detector: DetectorBackend | None = None,
    words: list[WordAlignment] | None = None,
) -> tuple[list[FramePerception], dict[str, float]]:
    """Run per-frame detection + ByteTrack + active-speaker lip detection across a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0.0

    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = total_frames if end_sec is None else min(total_frames, int(round(end_sec * fps)) + 1)
    stride = 1 if not sample_fps or sample_fps >= fps else max(1, int(round(fps / sample_fps)))

    det = detector or get_default_detector(prefer_yolo=False)
    tracker = ByteTrackTracker()
    records: list[FramePerception] = []

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    prev_gray: np.ndarray | None = None
    frame_idx = start_frame
    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        if (frame_idx - start_frame) % stride == 0:
            t_sec = round(frame_idx / fps, 4)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            subjects, faces, motion_energy = det.detect(frame, prev_gray)

            # Compute active-speaker lip activity on every detected face and project onto nearest subject
            audio_on = _is_audio_speaking(t_sec, words)
            scored_faces: list[BBox] = []
            for f in faces:
                sp = compute_lip_activity(f, gray, prev_gray, audio_active=audio_on)
                scored_faces.append(f.model_copy(update={"speaking_score": sp}))

            enriched_subjects: list[BBox] = []
            for s in subjects:
                best_sp = s.speaking_score
                for f in scored_faces:
                    if bbox_iou(s, f) > 0.08 or (
                        abs(s.cx - f.cx) < max(s.width, f.width) * 0.75
                        and abs(s.cy - f.cy) < max(s.height, f.height) * 1.15
                    ):
                        best_sp = max(best_sp, f.speaking_score)
                enriched_subjects.append(s.model_copy(update={"speaking_score": best_sp}))

            tracked_subjects = tracker.update(enriched_subjects)
            burned = detect_burned_in_text(frame)

            active_speaker_id: int | None = None
            speakers = [s for s in tracked_subjects if s.speaking_score >= 0.12]
            if speakers:
                active_speaker_id = max(speakers, key=lambda x: x.speaking_score).track_id

            records.append(
                FramePerception(
                    frame_idx=frame_idx,
                    time_sec=t_sec,
                    width=width,
                    height=height,
                    subjects=tracked_subjects,
                    faces=scored_faces,
                    burned_text=burned,
                    active_speaker_track_id=active_speaker_id,
                    motion_energy=round(motion_energy, 4),
                    mean_luma=round(float(np.mean(gray)) / 255.0, 4),
                )
            )
            prev_gray = gray
        frame_idx += 1

    cap.release()
    meta = {
        "fps": fps,
        "width": float(width),
        "height": float(height),
        "total_frames": float(total_frames),
        "duration": duration,
    }
    return records, meta


def compute_temporal_masks(
    video_path: str,
    records: list[FramePerception],
    start_sec: float,
    end_sec: float,
    face_pad_px: int = 12,
    subject_pad_px: int = 8,
) -> TemporalMasks:
    """Compute temporal max-union forbidden masks, silhouette mask & occupancy heatmap."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    saliency_union = np.zeros((height, width), dtype=np.float32)
    face_mask = np.zeros((height, width), dtype=np.uint8)
    subject_mask = np.zeros((height, width), dtype=np.uint8)
    silhouette_mask = np.zeros((height, width), dtype=np.uint8)
    burned_text_mask = np.zeros((height, width), dtype=np.uint8)
    frame_sum = np.zeros((height, width, 3), dtype=np.float64)
    sampled_count = 0

    window_recs = [r for r in records if start_sec - 1e-3 <= r.time_sec <= end_sec + 1e-3]
    if not window_recs and records:
        window_recs = [min(records, key=lambda r: abs(r.time_sec - (start_sec + end_sec) * 0.5))]

    rec_by_fidx = {r.frame_idx: r for r in window_recs}
    sample_indices = np.linspace(0, max(0, len(window_recs) - 1), min(len(window_recs), 12), dtype=int)
    sampled_frame_ids = {window_recs[i].frame_idx for i in sample_indices} if window_recs else set()

    for rec in window_recs:
        for f in rec.faces:
            x1 = max(0, int(f.x) - face_pad_px)
            y1 = max(0, int(f.y) - face_pad_px)
            x2 = min(width, int(np.ceil(f.x2)) + face_pad_px)
            y2 = min(height, int(np.ceil(f.y2)) + face_pad_px)
            face_mask[y1:y2, x1:x2] = 1
        for s in rec.subjects:
            x1 = max(0, int(s.x) - subject_pad_px)
            y1 = max(0, int(s.y) - subject_pad_px)
            x2 = min(width, int(np.ceil(s.x2)) + subject_pad_px)
            y2 = min(height, int(np.ceil(s.y2)) + subject_pad_px)
            subject_mask[y1:y2, x1:x2] = 1
        for bt in rec.burned_text:
            x1 = max(0, int(bt.x) - 4)
            y1 = max(0, int(bt.y) - 4)
            x2 = min(width, int(np.ceil(bt.x2)) + 4)
            y2 = min(height, int(np.ceil(bt.y2)) + 4)
            burned_text_mask[y1:y2, x1:x2] = 1

    for fidx in sorted(sampled_frame_ids):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        sal = compute_spectral_saliency(frame)
        saliency_union = np.maximum(saliency_union, sal)
        rec = rec_by_fidx.get(fidx)
        if rec and rec.subjects:
            sil = compute_silhouette_mask(frame, rec.subjects)
            silhouette_mask = np.maximum(silhouette_mask, sil)
        frame_sum += frame.astype(np.float64)
        sampled_count += 1

    cap.release()
    mean_frame = (frame_sum / max(1, sampled_count)).astype(np.float32)
    return TemporalMasks(
        width=width,
        height=height,
        saliency_map=np.clip(saliency_union, 0.0, 1.0),
        face_mask=face_mask,
        subject_mask=subject_mask,
        silhouette_mask=silhouette_mask,
        burned_text_mask=burned_text_mask,
        mean_frame_bgr=mean_frame,
    )
