"""Gap 2 (v0.5.0): Multimodal Gemini VLM Captioner, Director Critic & Blink-Frame Avoidance."""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .editorial_director import DeterministicFilmCritic
from .schemas import EditorialContinuityMetrics, EditorialCutDecision
from .shot_indexer import OfflineHeuristicSemanticProvider, deterministic_dense_embedding


def _encode_keyframes_strip_b64(keyframes_bgr: list[np.ndarray], max_frames: int = 4) -> str:
    chosen = keyframes_bgr[:max_frames]
    if not chosen:
        blank = np.zeros((180, 320, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", blank)
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
    tiles = [cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA) for fr in chosen]
    strip = np.hstack(tiles)
    ok, buf = cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _call_gemini_json(
    prompt: str,
    image_b64: str | None = None,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
    timeout_sec: float = 25.0,
) -> dict | None:
    """Zero-dependency HTTP call to Gemini REST API returning parsed JSON (or None if offline)."""
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    parts: list[dict] = [{"text": prompt}]
    if image_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_b64}})
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    except Exception:
        return None


class GeminiVLMSemanticProvider:
    """Multimodal Gemini VLM shot captioner extracting subtext, emotion, archival era & tags."""

    backend_name = "gemini_2.5_vlm"

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key
        self._fallback = OfflineHeuristicSemanticProvider()

    def describe_shot(
        self,
        keyframes_bgr: list[np.ndarray],
        telemetry: dict,
        src_path: str,
    ) -> tuple[str, str, list[str], str, list[float]]:
        strip_b64 = _encode_keyframes_strip_b64(keyframes_bgr)
        prompt = (
            "You are a documentary film editor analyzing a 4-frame keyframe strip from one video shot. "
            "Return strict JSON with keys: shot_type (string), scene_setting (string), "
            "subtext_emotion (string), archival_era (string), action_tags (list of 5-8 concise tags), "
            "semantic_caption (1-2 sentence vivid visual + emotional description)."
        )
        res = _call_gemini_json(prompt, image_b64=strip_b64, model=self.model, api_key=self.api_key)
        if isinstance(res, dict) and "semantic_caption" in res:
            shot_type = str(res.get("shot_type", "medium_shot"))
            scene_setting = str(res.get("scene_setting", "documentary_scene"))
            tags = [str(t).lower() for t in res.get("action_tags", [])]
            if res.get("subtext_emotion"):
                tags.append(str(res["subtext_emotion"]).lower())
            if res.get("archival_era"):
                tags.append(str(res["archival_era"]).lower())
            caption = str(res["semantic_caption"])
            emb = deterministic_dense_embedding(caption + " " + " ".join(tags), dim=128)
            return shot_type, scene_setting, tags, caption, emb

        # Graceful deterministic offline fallback when GEMINI_API_KEY is unset
        return self._fallback.describe_shot(keyframes_bgr, telemetry, src_path)


class GeminiVLMDirectorCritic:
    """Multimodal Director Critic reviewing the edited cut plan + contact sheet via Gemini VLM."""

    def __init__(
        self,
        contact_sheet_path: str | None = None,
        model: str = "gemini-2.5-pro",
        api_key: str | None = None,
    ) -> None:
        self.contact_sheet_path = contact_sheet_path
        self.model = model
        self.api_key = api_key
        self._fallback = DeterministicFilmCritic()

    def critique_cut_plan(
        self,
        decisions: list[EditorialCutDecision],
        metrics: EditorialContinuityMetrics,
    ) -> tuple[str, list[str]]:
        img_b64 = None
        if self.contact_sheet_path and Path(self.contact_sheet_path).is_file():
            img_b64 = base64.b64encode(Path(self.contact_sheet_path).read_bytes()).decode("ascii")

        summary = {
            "metrics": metrics.model_dump(),
            "cuts": [
                {
                    "beat": d.beat_id,
                    "shot_size": d.shot_size,
                    "cut_style": d.cut_style,
                    "emotional_hold": d.emotional_hold,
                    "color_delta_e": d.color_delta_e,
                }
                for d in decisions
            ],
        }
        prompt = (
            "You are a senior documentary film director critiquing this rough cut JSON"
            + (" and attached 3x3 contact sheet." if img_b64 else ".")
            + " Return strict JSON with keys: grade ('A+'|'A'|'B'|'C') and notes (list of 3-4 concise editorial notes).\n"
            + json.dumps(summary)
        )
        res = _call_gemini_json(prompt, image_b64=img_b64, model=self.model, api_key=self.api_key)
        if isinstance(res, dict) and res.get("grade") in ("A+", "A", "B", "C") and isinstance(res.get("notes"), list):
            return str(res["grade"]), [str(n) for n in res["notes"]]
        return self._fallback.critique_cut_plan(decisions, metrics)


def trim_awkward_boundary_frames(
    video_path: str,
    in_sec: float,
    out_sec: float,
    max_trim_frames: int = 4,
) -> tuple[float, float, int]:
    """Trim blurry, motion-smeared, or blink-like boundary frames at shot in/out points.

    Returns (clean_in_sec, clean_out_sec, trimmed_frame_count).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return in_sec, out_sec, 0

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f_in = max(0, min(total - 1, int(round(in_sec * fps))))
    f_out = max(f_in + 2, min(total - 1, int(round(out_sec * fps))))

    def _sharpness(fidx: int) -> float:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap.read()
        if not ok:
            return 0.0
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Pick sharpest non-blurry entry frame within first max_trim_frames
    in_scores = [(f, _sharpness(f)) for f in range(f_in, min(f_out - 1, f_in + max_trim_frames + 1))]
    best_in = max(in_scores, key=lambda x: x[1])[0] if in_scores else f_in

    out_scores = [(f, _sharpness(f)) for f in range(max(best_in + 1, f_out - max_trim_frames), f_out + 1)]
    best_out = max(out_scores, key=lambda x: x[1])[0] if out_scores else f_out

    cap.release()
    trimmed = (best_in - f_in) + (f_out - best_out)
    return round(best_in / fps, 4), round(best_out / fps, 4), int(trimmed)
