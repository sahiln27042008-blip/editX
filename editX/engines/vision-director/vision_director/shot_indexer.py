"""Module 1 (Tier 3): Shot Segmentation, Dense Vector Embeddings (SigLIP/VLM) & Visual Catalog."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable, Literal, Protocol

import cv2
import numpy as np

from .perception import DetectorBackend, get_default_detector
from .schemas import CameraMotionType, ClipIndex, KeyframeRef, ShotRecord, ShotSizeType

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


# =====================================================================
# Pluggable Semantic Caption / Dense Embedding Providers
# =====================================================================


class SemanticProvider(Protocol):
    backend_name: str

    def describe_shot(
        self,
        keyframes_bgr: list[np.ndarray],
        telemetry: dict,
        src_path: str,
    ) -> tuple[str, str, list[str], str, list[float]]:
        """Returns (shot_type, scene_setting, action_tags, semantic_caption, embedding)."""
        ...


def deterministic_dense_embedding(text: str, dim: int = 128) -> list[float]:
    """Deterministic 128-dim L2-normalized dense concept embedding (zero external dependencies)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    # Include unigrams + bigrams for sharper semantic retrieval
    ngrams = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    for tok in ngrams:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx1 = h % dim
        idx2 = (h >> 16) % dim
        sign1 = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        sign2 = 1.0 if ((h >> 24) & 1) == 0 else -1.0
        vec[idx1] += sign1
        vec[idx2] += 0.5 * sign2
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return [round(float(v), 5) for v in vec]


# Backwards-compatible alias
deterministic_text_embedding = deterministic_dense_embedding


class OfflineHeuristicSemanticProvider:
    """Deterministic offline semantic tagger driven by optical-flow & visual telemetry."""

    backend_name = "dense_concept_128"

    def describe_shot(
        self,
        keyframes_bgr: list[np.ndarray],
        telemetry: dict,
        src_path: str,
    ) -> tuple[str, str, list[str], str, list[float]]:
        cam_motion: str = telemetry["camera_motion"]
        motion_energy: float = telemetry["motion_energy"]
        subject_counts: dict[str, int] = telemetry["subject_counts"]
        mean_luma: float = telemetry["mean_luma"]
        palette: list[str] = telemetry["dominant_palette"]
        shot_size: str = telemetry.get("shot_size", "medium")

        people = subject_counts.get("person", 0)
        faces = subject_counts.get("face", 0)
        balls = subject_counts.get("sports_ball", 0)

        avg_bgr = (
            np.mean([cv2.mean(kf)[:3] for kf in keyframes_bgr], axis=0)
            if keyframes_bgr
            else np.array([128.0, 128.0, 128.0])
        )
        b, g, r = float(avg_bgr[0]), float(avg_bgr[1]), float(avg_bgr[2])
        is_green_field = g > r * 1.15 and g > b * 1.15 and g > 60
        is_sky_blue = b > r * 1.15 and b > 90

        tags: list[str] = [cam_motion, shot_size]
        if cam_motion == "aerial_flyover":
            shot_type = "aerial_flyover"
            scene_setting = "stadium_exterior_aerial" if is_green_field else "wide_aerial_landscape"
            tags.extend(["aerial", "flyover", "drone", "establishing", "wide", "overview", "panoramic"])
            if is_green_field:
                tags.extend(["stadium", "field", "pitch"])
        elif cam_motion == "handheld_action" or (people >= 1 and motion_energy >= 0.30):
            shot_type = "action_tracking"
            scene_setting = "sports_field_action" if is_green_field else "dynamic_action_scene"
            tags.extend(["action", "running", "movement", "dynamic", "energetic", "fast"])
            if people >= 1:
                tags.extend(["players", "people", "athletes"])
            if balls >= 1 or is_green_field:
                tags.extend(["football", "soccer", "pitch", "sprint"])
        elif faces >= 1 and motion_energy < 0.25:
            shot_type = "closeup_speaker"
            scene_setting = "portrait_interview"
            tags.extend(["closeup", "face", "speaker", "talking", "steady", "calm", "interview"])
        elif cam_motion in ("pan_left", "pan_right"):
            shot_type = "establishing_pan"
            scene_setting = "outdoor_wide" if (is_green_field or is_sky_blue) else "indoor_pan"
            tags.extend(["pan", "establishing", "wide", "sweep"])
        elif cam_motion == "zoom":
            shot_type = "dramatic_zoom"
            scene_setting = "focused_subject"
            tags.extend(["zoom", "reveal", "focus", "dramatic"])
        else:
            shot_type = "static_medium"
            scene_setting = "steady_scene"
            tags.extend(["static", "steady", "calm", "medium"])

        if mean_luma < 0.28:
            tags.append("dark_moody")
        elif mean_luma > 0.72:
            tags.append("bright_daylight")

        seen: set[str] = set()
        unique_tags = [t for t in tags if not (t in seen or seen.add(t))]

        caption = (
            f"{shot_type.replace('_', ' ')} ({shot_size}) shot in {scene_setting.replace('_', ' ')} "
            f"with {cam_motion.replace('_', ' ')} camera motion, "
            f"motion energy {motion_energy:.2f}, "
            f"subjects: {people} people and {faces} faces, "
            f"palette {' '.join(palette[:2])}. "
            f"tags: {' '.join(unique_tags)}"
        )
        embedding = deterministic_dense_embedding(caption, dim=128)
        return shot_type, scene_setting, unique_tags, caption, embedding


class SigLIPSemanticProvider:
    """Tier-3 open_clip / SigLIP visual embedding provider with automatic offline fallback."""

    backend_name = "siglip_open_clip"

    def __init__(self, model_name: str = "ViT-B-16-SigLIP", pretrained: str = "webli") -> None:
        self._fallback = OfflineHeuristicSemanticProvider()
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = "cpu"
        try:
            import open_clip  # type: ignore
            import torch  # type: ignore

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained, device=self._device
            )
            self._tokenizer = open_clip.get_tokenizer(model_name)
            self._model.eval()
        except Exception:
            self._model = None
            self.backend_name = self._fallback.backend_name

    def embed_text(self, text: str) -> list[float]:
        if self._model is None or self._tokenizer is None:
            return deterministic_dense_embedding(text, dim=128)
        import torch  # type: ignore

        with torch.no_grad():
            toks = self._tokenizer([text]).to(self._device)
            feats = self._model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return [round(float(x), 5) for x in feats[0].cpu().numpy().tolist()]

    def describe_shot(
        self,
        keyframes_bgr: list[np.ndarray],
        telemetry: dict,
        src_path: str,
    ) -> tuple[str, str, list[str], str, list[float]]:
        shot_type, scene_setting, tags, caption, fb_emb = self._fallback.describe_shot(
            keyframes_bgr, telemetry, src_path
        )
        if self._model is None or self._preprocess is None or not keyframes_bgr:
            return shot_type, scene_setting, tags, caption, fb_emb

        from PIL import Image
        import torch  # type: ignore

        tensors = []
        for kf in keyframes_bgr[:3]:
            rgb = cv2.cvtColor(kf, cv2.COLOR_BGR2RGB)
            tensors.append(self._preprocess(Image.fromarray(rgb)))
        batch = torch.stack(tensors).to(self._device)
        with torch.no_grad():
            feats = self._model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            mean_feat = feats.mean(dim=0)
            mean_feat = mean_feat / mean_feat.norm()
            emb = [round(float(x), 5) for x in mean_feat.cpu().numpy().tolist()]
        return shot_type, scene_setting, tags, caption, emb


class VLMCallbackSemanticProvider:
    """Clean hook for external VLM (Gemini / Qwen2.5-VL) captioning backends."""

    backend_name = "vlm_callback"

    def __init__(
        self,
        callback: Callable[[list[np.ndarray], dict, str], tuple[str, str, list[str], str, list[float]]],
    ) -> None:
        self._callback = callback

    def describe_shot(
        self,
        keyframes_bgr: list[np.ndarray],
        telemetry: dict,
        src_path: str,
    ) -> tuple[str, str, list[str], str, list[float]]:
        return self._callback(keyframes_bgr, telemetry, src_path)


# =====================================================================
# Telemetry Helpers
# =====================================================================


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_dominant_palette(frame_bgr: np.ndarray, k: int = 3) -> list[str]:
    small = cv2.resize(frame_bgr, (48, 27), interpolation=cv2.INTER_AREA)
    pixels = small.reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    hexes: list[str] = []
    for idx in order:
        b, g, r = [int(np.clip(round(v), 0, 255)) for v in centers[idx]]
        hexes.append(f"#{r:02x}{g:02x}{b:02x}")
    return hexes


def classify_camera_motion(flow_stats: list[dict[str, float]], avg_subject_count: float) -> CameraMotionType:
    """Classify shot camera motion from per-pair dense optical-flow field statistics."""
    if not flow_stats:
        return "static"

    mean_speed = float(np.mean([s["mean_speed"] for s in flow_stats]))
    mean_vx = float(np.mean([s["mean_vx"] for s in flow_stats]))
    mean_vy = float(np.mean([s["mean_vy"] for s in flow_stats]))
    coherence = float(np.mean([s["coherence"] for s in flow_stats]))
    divergence = float(np.mean([abs(s["divergence"]) for s in flow_stats]))
    vx_std_time = float(np.std([s["mean_vx"] for s in flow_stats]))
    spatial_std = float(np.mean([s["spatial_std"] for s in flow_stats]))
    rel_spatial_std = spatial_std / (mean_speed + 1e-6)

    if mean_speed < 0.35:
        return "static"
    if divergence > 0.45 and coherence < 0.60 and divergence > max(abs(mean_vx), abs(mean_vy)) * 0.5:
        return "zoom"
    if coherence >= 0.78 and rel_spatial_std < 0.65 and vx_std_time < 1.0:
        if abs(mean_vy) >= abs(mean_vx) * 0.45 and abs(mean_vy) >= 0.45:
            return "aerial_flyover"
    if coherence >= 0.70 and abs(mean_vx) > abs(mean_vy) * 1.6 and abs(mean_vx) >= 0.5:
        return "pan_right" if mean_vx < 0 else "pan_left"
    if coherence < 0.68 or rel_spatial_std >= 0.75 or vx_std_time >= 1.0:
        return "handheld_action"
    return "aerial_flyover" if mean_speed >= 0.5 and avg_subject_count < 2.0 else "static"


def _infer_shot_size(max_face_area_frac: float, max_subj_area_frac: float, cam_motion: str) -> ShotSizeType:
    if cam_motion == "aerial_flyover":
        return "extreme_wide"
    if max_face_area_frac >= 0.14:
        return "extreme_closeup"
    if max_face_area_frac >= 0.045:
        return "closeup"
    if max_subj_area_frac >= 0.12:
        return "medium"
    return "wide"


# =====================================================================
# Shot Segmentation & Indexing
# =====================================================================


def segment_and_index_video(
    video_path: str,
    content_hash: str | None = None,
    cut_threshold: float = 0.52,
    min_shot_sec: float = 0.5,
    detector: DetectorBackend | None = None,
    semantic_provider: SemanticProvider | None = None,
) -> list[ShotRecord]:
    """Split a video into atomic shots and extract Tier-3 telemetry + dense embeddings."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    file_hash = content_hash or sha256_file(video_path)
    det = detector or get_default_detector(prefer_yolo=False)
    sem = semantic_provider or OfflineHeuristicSemanticProvider()

    cut_frames: list[int] = [0]
    min_shot_frames = max(2, int(round(min_shot_sec * fps)))
    prev_hist: np.ndarray | None = None
    prev_small_gray: np.ndarray | None = None
    motion_per_frame: list[float] = []

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        frame_diff_energy = 0.0
        if prev_hist is not None and prev_small_gray is not None:
            hist_corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            hist_diff = 1.0 - max(0.0, hist_corr)
            mad = float(np.mean(cv2.absdiff(prev_small_gray, small_gray))) / 255.0
            frame_diff_energy = mad
            cut_score = 0.65 * hist_diff + 0.35 * min(1.0, mad * 2.5)
            if cut_score >= cut_threshold and (idx - cut_frames[-1]) >= min_shot_frames:
                cut_frames.append(idx)

        motion_per_frame.append(frame_diff_energy)
        prev_hist = hist
        prev_small_gray = small_gray
        idx += 1

    actual_frames = idx
    if actual_frames <= 0:
        cap.release()
        return []
    cut_frames.append(actual_frames)

    shots: list[ShotRecord] = []
    stem = Path(video_path).stem
    frame_area = float(max(1, width * height))

    for s_idx in range(len(cut_frames) - 1):
        f_start = cut_frames[s_idx]
        f_end = cut_frames[s_idx + 1]
        if f_end - f_start < 2:
            continue

        f_mid = (f_start + f_end - 1) // 2
        f_last = f_end - 1
        shot_diffs = motion_per_frame[f_start:f_end]
        f_peak = f_start + int(np.argmax(shot_diffs)) if shot_diffs else f_mid

        sample_fidxs = sorted(
            set(np.linspace(f_start, max(f_start, f_last - 1), min(8, max(1, f_end - f_start - 1)), dtype=int).tolist())
        )
        needed = set(sample_fidxs + [f_start, f_mid, f_last, f_peak])
        for fidx in sample_fidxs:
            if fidx + 1 < f_end:
                needed.add(fidx + 1)
        sampled_frames: dict[int, np.ndarray] = {}
        for fidx in sorted(needed):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, fr = cap.read()
            if ok:
                sampled_frames[fidx] = fr

        if not sampled_frames:
            continue

        flow_stats: list[dict[str, float]] = []
        subject_counts: dict[str, int] = {"face": 0, "person": 0, "vehicle": 0, "sports_ball": 0, "burned_text": 0}
        luma_vals: list[float] = []
        contrast_vals: list[float] = []
        max_spread = 0.0
        max_face_frac = 0.0
        max_subj_frac = 0.0
        prev_g: np.ndarray | None = None

        for fidx in sample_fidxs:
            fr = sampled_frames.get(fidx)
            if fr is None:
                continue
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            luma_vals.append(float(np.mean(gray)) / 255.0)
            contrast_vals.append(float(np.std(gray)) / 255.0)

            subjects, faces, _ = det.detect(fr, prev_g)
            subject_counts["face"] = max(subject_counts["face"], len(faces))
            for f in faces:
                max_face_frac = max(max_face_frac, f.area / frame_area)
            for sub in subjects:
                max_subj_frac = max(max_subj_frac, sub.area / frame_area)
                if sub.label in subject_counts:
                    subject_counts[sub.label] = max(
                        subject_counts[sub.label], sum(1 for x in subjects if x.label == sub.label)
                    )
            if len(subjects) >= 2:
                xs = [s.cx for s in subjects]
                spread = (max(xs) - min(xs)) / max(1.0, float(width))
                max_spread = max(max_spread, spread)

            next_fr = sampled_frames.get(fidx + 1)
            if next_fr is not None:
                next_g = cv2.cvtColor(next_fr, cv2.COLOR_BGR2GRAY)
                g0 = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
                g1 = cv2.resize(next_g, (160, 90), interpolation=cv2.INTER_AREA)
                flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                vx, vy = flow[..., 0], flow[..., 1]
                speed = np.hypot(vx, vy)
                mean_speed = float(np.mean(speed))
                mean_vx = float(np.mean(vx))
                mean_vy = float(np.mean(vy))
                coherence = float(np.hypot(mean_vx, mean_vy) / (mean_speed + 1e-6))
                yy, xx = np.mgrid[0:90, 0:160]
                rx = (xx - 80.0) / 80.0
                ry = (yy - 45.0) / 45.0
                divergence = float(np.mean(vx * rx + vy * ry))
                spatial_std = float(np.std(speed))
                flow_stats.append(
                    {
                        "mean_speed": mean_speed,
                        "mean_vx": mean_vx,
                        "mean_vy": mean_vy,
                        "coherence": coherence,
                        "divergence": divergence,
                        "spatial_std": spatial_std,
                    }
                )
            prev_g = gray

        avg_subj = float(subject_counts["person"] + subject_counts["face"])
        cam_motion = classify_camera_motion(flow_stats, avg_subj)
        shot_size = _infer_shot_size(max_face_frac, max_subj_frac, cam_motion)
        mean_luma = float(np.mean(luma_vals)) if luma_vals else 0.5
        lighting_mood: Literal["dark_moody", "balanced", "bright_daylight"] = (
            "dark_moody" if mean_luma < 0.28 else ("bright_daylight" if mean_luma > 0.72 else "balanced")
        )

        dom_dir: Literal["left", "right", "up", "down", "static"] = "static"
        if flow_stats:
            mvx = float(np.mean([s["mean_vx"] for s in flow_stats]))
            mvy = float(np.mean([s["mean_vy"] for s in flow_stats]))
            if max(abs(mvx), abs(mvy)) >= 0.4:
                if abs(mvx) >= abs(mvy):
                    dom_dir = "right" if mvx < 0 else "left"
                else:
                    dom_dir = "down" if mvy < 0 else "up"

        motion_energy = float(
            np.clip(
                (np.mean([s["mean_speed"] for s in flow_stats]) / 5.0) if flow_stats else 0.0,
                0.0,
                1.0,
            )
        )
        mid_frame = sampled_frames.get(f_mid, next(iter(sampled_frames.values())))
        palette = extract_dominant_palette(mid_frame, k=3)

        telemetry = {
            "camera_motion": cam_motion,
            "shot_size": shot_size,
            "motion_energy": motion_energy,
            "subject_counts": subject_counts,
            "mean_luma": mean_luma,
            "contrast_std": float(np.mean(contrast_vals)) if contrast_vals else 0.1,
            "dominant_palette": palette,
        }
        kf_imgs = [sampled_frames[k] for k in (f_start, f_mid, f_last, f_peak) if k in sampled_frames]
        shot_type, scene_setting, action_tags, caption, embedding = sem.describe_shot(
            kf_imgs, telemetry, video_path
        )

        in_sec = round(f_start / fps, 4)
        out_sec = round(f_end / fps, 4)
        shots.append(
            ShotRecord(
                shot_id=f"{stem}_shot_{s_idx:03d}",
                src=str(Path(video_path).resolve()),
                content_hash=file_hash,
                in_sec=in_sec,
                out_sec=out_sec,
                duration=round(out_sec - in_sec, 4),
                width=width,
                height=height,
                fps=round(fps, 3),
                aspect_ratio=round(width / max(1.0, float(height)), 4),
                camera_motion=cam_motion,
                shot_size=shot_size,
                lighting_mood=lighting_mood,
                dominant_motion_dir=dom_dir,
                motion_energy=round(motion_energy, 4),
                mean_luma=round(mean_luma, 4),
                contrast_std=round(telemetry["contrast_std"], 4),
                dominant_palette=palette,
                subject_counts=subject_counts,
                max_horizontal_spread_frac=round(max_spread, 4),
                keyframes=[
                    KeyframeRef(role="start", frame_idx=f_start, time_sec=round(f_start / fps, 4)),
                    KeyframeRef(role="mid", frame_idx=f_mid, time_sec=round(f_mid / fps, 4)),
                    KeyframeRef(role="end", frame_idx=f_last, time_sec=round(f_last / fps, 4)),
                    KeyframeRef(role="peak_motion", frame_idx=f_peak, time_sec=round(f_peak / fps, 4)),
                ],
                shot_type=shot_type,
                scene_setting=scene_setting,
                action_tags=action_tags,
                semantic_caption=caption,
                embedding_backend=getattr(sem, "backend_name", "dense_concept_128"),
                embedding=embedding,
            )
        )

    cap.release()
    return shots


def build_or_update_clip_index(
    clips_dir: str,
    out_path: str | None = None,
    detector: DetectorBackend | None = None,
    semantic_provider: SemanticProvider | None = None,
) -> ClipIndex:
    """Incrementally index all videos in clips_dir, skipping unchanged content hashes."""
    clips_root = Path(clips_dir).resolve()
    existing_index: ClipIndex | None = None
    if out_path and os.path.isfile(out_path):
        try:
            existing_index = ClipIndex.model_validate_json(Path(out_path).read_text(encoding="utf-8"))
        except Exception:
            existing_index = None

    existing_by_hash: dict[str, list[ShotRecord]] = {}
    if existing_index:
        for shot in existing_index.shots:
            existing_by_hash.setdefault(shot.content_hash, []).append(shot)

    video_files = sorted(
        p for p in clips_root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    new_hashes: dict[str, str] = {}
    all_shots: list[ShotRecord] = []

    for vpath in video_files:
        resolved = str(vpath.resolve())
        h = sha256_file(resolved)
        new_hashes[resolved] = h
        if h in existing_by_hash:
            for s in existing_by_hash[h]:
                all_shots.append(s.model_copy(update={"src": resolved}))
        else:
            all_shots.extend(
                segment_and_index_video(
                    resolved,
                    content_hash=h,
                    detector=detector,
                    semantic_provider=semantic_provider,
                )
            )

    index = ClipIndex(
        clips_dir=str(clips_root),
        file_hashes=new_hashes,
        shots=all_shots,
    )
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(
            json.dumps(index.model_dump(), indent=2),
            encoding="utf-8",
        )
    return index
