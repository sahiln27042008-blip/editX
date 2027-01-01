"""Module 6: Restrained Optical Overlay Compositor (`atmosphere.py`).

Composites real black-background optical asset loops (light leaks, subtle dust
motes, gentle haze) via ``screen`` or ``softlight`` with beat-aware opacity
envelopes and automatic frame-rate/resolution matching. Enforces anti-cheese
guardrails so overlays stay subconscious and never overpower the shot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

# Hard anti-cheese caps per overlay category
OPACITY_CAPS = {
    "light_leak": 0.22,
    "dust": 0.28,
    "haze": 0.30,
    "default": 0.25,
}


def _to_f32(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _screen(base: np.ndarray, ov: np.ndarray, opacity: float) -> np.ndarray:
    blended = 1.0 - (1.0 - base) * (1.0 - ov)
    return np.clip(base * (1.0 - opacity) + blended * opacity, 0.0, 1.0).astype(np.float32)


def _softlight(base: np.ndarray, ov: np.ndarray, opacity: float) -> np.ndarray:
    blended = (1.0 - 2.0 * ov) * np.square(base) + 2.0 * ov * base
    return np.clip(base * (1.0 - opacity) + blended * opacity, 0.0, 1.0).astype(np.float32)


def beat_opacity_envelope(
    t_sec: float,
    base_opacity: float,
    beat_times_sec: Optional[Iterable[float]] = None,
    pulse_boost: float = 0.08,
    decay_sec: float = 0.35,
    max_cap: float = 0.25,
) -> float:
    """Compute restrained, beat-aware opacity envelope capped by ``max_cap``."""
    op = float(base_opacity)
    if beat_times_sec:
        for bt in beat_times_sec:
            dt = t_sec - float(bt)
            if 0.0 <= dt <= decay_sec * 3.0:
                op += pulse_boost * float(np.exp(-dt / max(decay_sec, 0.05)))
    return float(np.clip(op, 0.0, max_cap))


def composite_atmosphere_frame(
    base_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    *,
    mode: str = "screen",
    category: str = "default",
    opacity: float = 0.14,
    enforce_guardrail: bool = True,
) -> np.ndarray:
    """Composite a single black-background atmospheric overlay frame.

    Automatically resizes the overlay to match ``base_rgb`` and caps opacity
    using anti-cheese guardrails when ``enforce_guardrail=True``.
    """
    base = _to_f32(base_rgb)
    ov = _to_f32(overlay_rgb)
    h, w = base.shape[:2]
    if ov.shape[:2] != (h, w):
        ov = cv2.resize(ov, (w, h), interpolation=cv2.INTER_LINEAR)

    cap = OPACITY_CAPS.get(category.lower(), OPACITY_CAPS["default"])
    safe_opacity = min(float(opacity), cap) if enforce_guardrail else float(np.clip(opacity, 0.0, 1.0))
    safe_opacity = max(safe_opacity, 0.0)
    if safe_opacity <= 0.0:
        return base

    m = mode.strip().lower()
    if m == "screen":
        return _screen(base, ov, safe_opacity)
    if m == "softlight":
        return _softlight(base, ov, safe_opacity)
    raise ValueError(f"Unsupported blend mode '{mode}'. Use 'screen' or 'softlight'.")


def composite_atmosphere_clip(
    video_path: str | Path,
    overlay_path: str | Path,
    out_path: str | Path,
    *,
    mode: str = "screen",
    category: str = "dust",
    base_opacity: float = 0.14,
    beat_times_sec: Optional[Iterable[float]] = None,
    pulse_boost: float = 0.08,
    crf: int = 18,
) -> dict:
    """Composite a looping black-background optical overlay onto a video clip."""
    from .video_io import probe_video, stream_process_video

    ov_cap = cv2.VideoCapture(str(overlay_path))
    if not ov_cap.isOpened():
        raise FileNotFoundError(f"Could not open overlay asset: {overlay_path}")
    ov_fps = ov_cap.get(cv2.CAP_PROP_FPS) or 30.0
    ov_count = int(ov_cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    ov_duration = ov_count / max(ov_fps, 1e-3)

    meta = probe_video(video_path)
    cap = OPACITY_CAPS.get(category.lower(), OPACITY_CAPS["default"])
    beats = list(beat_times_sec) if beat_times_sec else []

    def _fn(frame_rgb: np.ndarray, idx: int, fps: float) -> np.ndarray:
        t_sec = idx / max(fps, 1e-3)
        # Automatic frame-rate & looping match
        ov_t = t_sec % max(ov_duration, 1e-3)
        ov_frame_idx = int(round(ov_t * ov_fps)) % max(ov_count, 1)
        ov_cap.set(cv2.CAP_PROP_POS_FRAMES, ov_frame_idx)
        ok, ov_bgr = ov_cap.read()
        if not ok or ov_bgr is None:
            return _to_f32(frame_rgb)
        ov_rgb = cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB)
        op = beat_opacity_envelope(
            t_sec,
            base_opacity=base_opacity,
            beat_times_sec=beats,
            pulse_boost=pulse_boost,
            max_cap=cap,
        )
        return composite_atmosphere_frame(
            frame_rgb,
            ov_rgb,
            mode=mode,
            category=category,
            opacity=op,
            enforce_guardrail=True,
        )

    try:
        info = stream_process_video(video_path, out_path, _fn, crf=crf)
    finally:
        ov_cap.release()

    info["overlay"] = str(overlay_path)
    info["mode"] = mode
    info["category"] = category
    info["opacity_cap"] = cap
    info["source_duration"] = meta["duration"]
    return info
