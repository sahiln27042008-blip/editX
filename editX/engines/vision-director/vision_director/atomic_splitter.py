"""Intra-shot atomic action splitter for editX vision-director.

Pipeline:
  1. Hard-cut camera segmentation (OpenCV HSV histogram diff; optional scenedetect)
  2. Overlapping 2.0s temporal filmstrips (stride 1.0s), 4 frames -> 512x512 2x2 JPEG
     stamped with corner indices 1, 2, 3, 4
  3. Batched VLM state tagging (up to 10 grids/request via GEMINI_API_KEY ->
     gemini-2.5-flash, or deterministic CPU optical-flow/motion-energy fallback)
  4. Atomic state-change merger: merge consecutive windows only when action_verb
     is identical and contaminants == ["none"], trim 0.20s safety buffer off both
     ends, discard segments shorter than 1.2s, keep representative strip_path.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class TemporalWindow:
    window_idx: int
    shot_idx: int
    in_sec: float
    out_sec: float
    strip_path: str
    motion_energy: float


@dataclass(frozen=True)
class WindowTag:
    window_idx: int
    action_verb: str
    scene_caption: str
    subject: str
    camera: str
    energy: int
    contaminants: list[str]


@dataclass(frozen=True)
class AtomicSegment:
    clip_id: str
    file_path: str
    file_sha256: str
    in_sec: float
    out_sec: float
    duration_sec: float
    action_verb: str
    scene_caption: str
    subject: str
    camera: str
    energy: int
    contaminants: list[str]
    strip_path: str
    domain: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_camera_cuts(
    video_path: str | Path,
    *,
    hist_thresh: float = 0.52,
    min_shot_sec: float = 0.8,
) -> list[tuple[float, float]]:
    """Split a video into continuous camera shots [(in_sec, out_sec), ...]."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if (fps > 0 and total_frames > 0) else 0.0

    cuts: list[float] = [0.0]
    prev_hist: np.ndarray | None = None
    step = max(1, int(round(fps * 0.1)))  # sample ~10 Hz for fast cut detection
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
            t = idx / fps
            if prev_hist is not None:
                diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                if diff >= hist_thresh and (t - cuts[-1]) >= min_shot_sec:
                    cuts.append(round(t, 3))
            prev_hist = hist
        idx += 1
    cap.release()

    if duration <= 0.0 and fps > 0:
        duration = idx / fps
    if duration <= 0.0:
        return []

    shots: list[tuple[float, float]] = []
    for i, s in enumerate(cuts):
        e = cuts[i + 1] if i + 1 < len(cuts) else duration
        if e - s >= 0.4:
            shots.append((round(s, 3), round(e, 3)))
    return shots or [(0.0, round(duration, 3))]


def _make_2x2_strip(frames_bgr: list[np.ndarray], out_path: Path) -> None:
    """Stitch 4 frames into a single 512x512 2x2 JPEG stamped with 1..4 indices."""
    tiles: list[np.ndarray] = []
    for i, bgr in enumerate(frames_bgr[:4]):
        tile = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
        # Stamp high-contrast corner index badge (1..4)
        cv2.rectangle(tile, (6, 6), (34, 34), (10, 12, 16), -1)
        cv2.putText(
            tile,
            str(i + 1),
            (13, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (245, 248, 252),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    while len(tiles) < 4:
        tiles.append(tiles[-1].copy())
    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top, bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 86])


def _frame_motion_energy(frames_bgr: list[np.ndarray]) -> float:
    """Compute mean normalized frame-to-frame luminance delta across 4 frames."""
    if len(frames_bgr) < 2:
        return 0.0
    grays = [
        cv2.cvtColor(cv2.resize(f, (128, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        for f in frames_bgr
    ]
    diffs = [float(np.mean(np.abs(grays[i] - grays[i - 1]))) for i in range(1, len(grays))]
    return float(np.mean(diffs))


def extract_temporal_windows(
    video_path: str | Path,
    shots: list[tuple[float, float]],
    strips_dir: str | Path,
    *,
    window_sec: float = 2.0,
    stride_sec: float = 1.0,
    file_tag: str | None = None,
) -> list[TemporalWindow]:
    """Slice continuous shots into overlapping 2.0s filmstrip windows."""
    vpath = Path(video_path)
    tag = file_tag or vpath.stem
    sdir = Path(strips_dir)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {vpath}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    offsets = [0.0, 0.65, 1.30, 1.95]
    windows: list[TemporalWindow] = []
    w_idx = 0

    for shot_idx, (s_in, s_out) in enumerate(shots):
        t = s_in
        # Ensure at least one window per shot >= 0.8s
        if s_out - s_in < 0.8:
            continue
        while t < s_out:
            w_end = min(s_out, t + window_sec)
            if w_end - t < 0.8 and t > s_in:
                break
            sample_times = [min(w_end - 1e-3, t + off) for off in offsets]
            frames: list[np.ndarray] = []
            for st in sample_times:
                f_idx = max(0, int(round(st * fps)))
                if total_frames > 0:
                    f_idx = min(total_frames - 1, f_idx)
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, bgr = cap.read()
                if ok:
                    frames.append(bgr)
                elif frames:
                    frames.append(frames[-1].copy())
            if frames:
                strip_path = sdir / f"{tag}_w{w_idx:04d}.jpg"
                _make_2x2_strip(frames, strip_path)
                energy = _frame_motion_energy(frames)
                windows.append(
                    TemporalWindow(
                        window_idx=w_idx,
                        shot_idx=shot_idx,
                        in_sec=round(t, 3),
                        out_sec=round(w_end, 3),
                        strip_path=str(strip_path),
                        motion_energy=round(energy, 4),
                    )
                )
                w_idx += 1
            if w_end >= s_out:
                break
            t += stride_sec

    cap.release()
    return windows


def _offline_tag_window(w: TemporalWindow, domain: str) -> WindowTag:
    """Deterministic CPU optical-flow/motion-energy fallback tagger when offline."""
    e = w.motion_energy
    if e < 0.025:
        verb = "static_waiting"
        energy = 1
        caption = f"low-motion static {domain} scene (motion_energy={e:.3f})"
        cam = "static"
    elif e < 0.08:
        verb = "slow_movement"
        energy = 2
        caption = f"slow controlled {domain} movement (motion_energy={e:.3f})"
        cam = "pan_slow"
    elif e < 0.16:
        verb = "moderate_action"
        energy = 3
        caption = f"moderate-energy {domain} action sequence (motion_energy={e:.3f})"
        cam = "tracking_medium"
    else:
        verb = "high_energy_sprint"
        energy = 5
        caption = f"high-speed dynamic {domain} action (motion_energy={e:.3f})"
        cam = "tracking_fast"

    subject = "footballer" if domain == "football" else ("scene_subject" if domain == "documentary" else "subject")
    return WindowTag(
        window_idx=w.window_idx,
        action_verb=verb,
        scene_caption=caption,
        subject=subject,
        camera=cam,
        energy=energy,
        contaminants=["none"],
    )


def _gemini_tag_batch(
    batch: list[TemporalWindow],
    domain: str,
    api_key: str,
    model: str | None = None,
) -> list[WindowTag] | None:
    """Tag up to 10 temporal 2x2 filmstrips in one Gemini VLM request."""
    model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    parts: list[dict[str, Any]] = [
        {
            "text": (
                f"You are tagging overlapping 2.0s temporal 2x2 video filmstrips (frames numbered 1->2->3->4) "
                f"for domain='{domain}'. Return ONLY a JSON array with one object per image in exact order, "
                "using keys: window_idx (int), action_verb (snake_case physical action), scene_caption (literal "
                "physical description), subject (string), camera (string), energy (int 1-5), "
                "contaminants (array of strings, use [\"none\"] when clean). "
                f"Window indices in order: {[w.window_idx for w in batch]}."
            )
        }
    ]
    for w in batch:
        b64 = base64.b64encode(Path(w.strip_path).read_bytes()).decode("ascii")
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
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
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        rows = json.loads(text)
        if not isinstance(rows, list) or len(rows) != len(batch):
            return None
        out: list[WindowTag] = []
        for w, row in zip(batch, rows):
            contams = row.get("contaminants") or ["none"]
            if not isinstance(contams, list):
                contams = ["none"]
            out.append(
                WindowTag(
                    window_idx=w.window_idx,
                    action_verb=str(row.get("action_verb") or "unknown").strip().lower(),
                    scene_caption=str(row.get("scene_caption") or "").strip(),
                    subject=str(row.get("subject") or "unknown").strip().lower(),
                    camera=str(row.get("camera") or "unknown").strip().lower(),
                    energy=max(1, min(5, int(row.get("energy", 3)))),
                    contaminants=[str(c).strip().lower() for c in contams] or ["none"],
                )
            )
        return out
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None


def tag_windows(
    windows: list[TemporalWindow],
    *,
    domain: str = "general",
    batch_size: int = 10,
    tagger_fn: Callable[[list[TemporalWindow]], list[WindowTag]] | None = None,
) -> list[WindowTag]:
    """Tag temporal windows via custom tagger, Gemini VLM (if keyed), or CPU fallback."""
    if not windows:
        return []
    if tagger_fn is not None:
        return tagger_fn(windows)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    tags: list[WindowTag] = []
    bs = max(1, min(10, int(batch_size)))
    for i in range(0, len(windows), bs):
        batch = windows[i : i + bs]
        res = _gemini_tag_batch(batch, domain, api_key) if api_key else None
        if res is None:
            res = [_offline_tag_window(w, domain) for w in batch]
        tags.extend(res)
    return tags


def merge_atomic_segments(
    video_path: str | Path,
    file_sha256: str,
    windows: list[TemporalWindow],
    tags: list[WindowTag],
    *,
    domain: str = "general",
    safety_buffer_sec: float = 0.20,
    min_duration_sec: float = 1.2,
) -> list[AtomicSegment]:
    """Merge consecutive identical clean action_verb windows into pure atomic segments."""
    if not windows or not tags:
        return []
    tag_by_idx = {t.window_idx: t for t in tags}

    groups: list[tuple[list[TemporalWindow], list[WindowTag]]] = []
    cur_ws: list[TemporalWindow] = []
    cur_ts: list[WindowTag] = []

    def _flush() -> None:
        if cur_ws:
            groups.append((list(cur_ws), list(cur_ts)))
            cur_ws.clear()
            cur_ts.clear()

    for w in windows:
        t = tag_by_idx.get(w.window_idx)
        if t is None:
            _flush()
            continue
        is_clean = (len(t.contaminants) == 1 and t.contaminants[0] == "none") or len(t.contaminants) == 0
        if not is_clean:
            _flush()
            continue
        if (
            cur_ts
            and cur_ws[-1].shot_idx == w.shot_idx
            and cur_ts[-1].action_verb == t.action_verb
        ):
            cur_ws.append(w)
            cur_ts.append(t)
        else:
            _flush()
            cur_ws.append(w)
            cur_ts.append(t)
    _flush()

    segments: list[AtomicSegment] = []
    vpath_str = str(video_path)
    short_hash = file_sha256[:12]

    for seg_idx, (ws, ts) in enumerate(groups):
        raw_in = ws[0].in_sec
        raw_out = ws[-1].out_sec
        trimmed_in = round(raw_in + safety_buffer_sec, 3)
        trimmed_out = round(raw_out - safety_buffer_sec, 3)
        dur = round(trimmed_out - trimmed_in, 3)
        if dur < min_duration_sec:
            continue
        rep_idx = len(ws) // 2
        rep_w = ws[rep_idx]
        rep_t = ts[rep_idx]
        clip_id = f"{short_hash}_{seg_idx:03d}_{rep_t.action_verb[:20]}"
        segments.append(
            AtomicSegment(
                clip_id=clip_id,
                file_path=vpath_str,
                file_sha256=file_sha256,
                in_sec=trimmed_in,
                out_sec=trimmed_out,
                duration_sec=dur,
                action_verb=rep_t.action_verb,
                scene_caption=rep_t.scene_caption,
                subject=rep_t.subject,
                camera=rep_t.camera,
                energy=int(round(sum(x.energy for x in ts) / len(ts))),
                contaminants=["none"],
                strip_path=rep_w.strip_path,
                domain=domain,
            )
        )
    return segments


def split_video_to_atomic_segments(
    video_path: str | Path,
    strips_dir: str | Path,
    *,
    domain: str = "general",
    file_sha256: str | None = None,
    window_sec: float = 2.0,
    stride_sec: float = 1.0,
    safety_buffer_sec: float = 0.20,
    min_duration_sec: float = 1.2,
    tagger_fn: Callable[[list[TemporalWindow]], list[WindowTag]] | None = None,
) -> list[AtomicSegment]:
    """End-to-end atomic split for a single video file."""
    vpath = Path(video_path)
    digest = file_sha256 or sha256_file(vpath)
    shots = detect_camera_cuts(vpath)
    windows = extract_temporal_windows(
        vpath,
        shots,
        strips_dir,
        window_sec=window_sec,
        stride_sec=stride_sec,
        file_tag=digest[:12],
    )
    tags = tag_windows(windows, domain=domain, tagger_fn=tagger_fn)
    return merge_atomic_segments(
        vpath,
        digest,
        windows,
        tags,
        domain=domain,
        safety_buffer_sec=safety_buffer_sec,
        min_duration_sec=min_duration_sec,
    )
