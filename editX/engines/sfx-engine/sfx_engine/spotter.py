"""Tier 3 Vision-Driven Video Spotter: Optical flow + scene cuts -> sfx_timeline.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _intensity_from_score(score: float, lo: float, hi: float) -> int:
    norm = (score - lo) / max(1e-6, hi - lo)
    return max(1, min(5, int(round(1.0 + 4.0 * np.clip(norm, 0.0, 1.0)))))


def spot_video_to_timeline(
    video_path: str | Path,
    out_timeline_path: str | Path | None = None,
    project_id: str | None = None,
    ambience_bed: str = "dark_room",
    acoustic_profile: str = "concrete_hall",
    vlm_events_path: str | Path | None = None,
    seed: int = 42,
    sample_rate: int = 48000,
    max_width: int = 320,
) -> dict[str, Any]:
    """Analyze a video with OpenCV scene-cut & Farneback optical flow to emit sfx_timeline.json."""
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {vp}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None

    frame_metrics: list[dict[str, float]] = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            small = cv2.resize(frame, (max_width, max(32, int(h * scale))))
        else:
            small = frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)

        if prev_gray is not None and prev_hist is not None:
            hist_diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            mad = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
            mean_lum_delta = float(abs(float(np.mean(gray)) - float(np.mean(prev_gray))))

            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 2, 13, 2, 5, 1.1, 0
            )
            vx = flow[..., 0]
            vy = flow[..., 1]
            mag = np.sqrt(vx * vx + vy * vy)
            flow_mag = float(np.mean(mag))
            flow_vx = float(np.mean(vx))

            frame_metrics.append(
                {
                    "frame": float(idx),
                    "time_ms": float(idx * 1000.0 / fps),
                    "hist_diff": hist_diff,
                    "mad": mad,
                    "lum_delta": mean_lum_delta,
                    "flow_mag": flow_mag,
                    "flow_vx": flow_vx,
                }
            )
        prev_gray = gray
        prev_hist = hist
        idx += 1
    cap.release()

    actual_frames = max(idx, frame_count)
    duration_ms = round(max(1000.0, actual_frames * 1000.0 / fps), 2)

    events: list[dict[str, Any]] = []
    ev_idx = 0

    def _next_id(prefix: str) -> str:
        nonlocal ev_idx
        ev_idx += 1
        return f"{prefix}_{ev_idx:03d}"

    last_cut_ms = -9999.0
    last_whip_ms = -9999.0
    last_glitch_ms = -9999.0

    # Adaptive thresholds from video statistics
    if frame_metrics:
        mads = np.array([m["mad"] for m in frame_metrics])
        flows = np.array([m["flow_mag"] for m in frame_metrics])
        hists = np.array([m["hist_diff"] for m in frame_metrics])

        cut_mad_thr = max(24.0, float(np.median(mads) + 2.8 * np.std(mads)))
        cut_hist_thr = max(0.32, float(np.median(hists) + 2.5 * np.std(hists)))
        whip_flow_thr = max(2.2, float(np.median(flows) + 2.0 * np.std(flows)))

        for m in frame_metrics:
            t_ms = round(m["time_ms"], 1)
            is_cut = (m["hist_diff"] >= cut_hist_thr and m["mad"] >= 18.0) or (m["mad"] >= cut_mad_thr)
            is_flash = m["lum_delta"] >= 48.0 and m["mad"] >= 35.0

            if is_cut and (t_ms - last_cut_ms) >= 350.0:
                intensity = _intensity_from_score(m["mad"], 18.0, 95.0)
                if is_flash and (t_ms - last_glitch_ms) >= 400.0:
                    events.append(
                        {
                            "id": _next_id("spot_glitch"),
                            "type": "transition.glitch",
                            "time_ms": t_ms,
                            "intensity": max(3, intensity),
                            "distance": "mid",
                            "query": "digital flash glitch crt pop",
                        }
                    )
                    last_glitch_ms = t_ms
                else:
                    events.append(
                        {
                            "id": _next_id("spot_impact"),
                            "type": "camera.impact",
                            "time_ms": t_ms,
                            "intensity": max(3, intensity),
                            "distance": "mid",
                            "query": "cinematic cut impact boom",
                        }
                    )
                    # Add automatic tension riser leading into major cuts
                    if intensity >= 4 and t_ms >= 900.0:
                        events.append(
                            {
                                "id": _next_id("spot_riser"),
                                "type": "reveal.tension",
                                "time_ms": t_ms,
                                "intensity": intensity,
                                "pre_roll_ms": 850,
                                "distance": "far",
                                "query": "tension swell riser approaching cut",
                            }
                        )
                last_cut_ms = t_ms
                continue

            # Directional whip-pan detection from mean horizontal optical flow
            if (
                m["flow_mag"] >= whip_flow_thr
                and abs(m["flow_vx"]) >= 1.2
                and (t_ms - last_whip_ms) >= 450.0
                and (t_ms - last_cut_ms) >= 180.0
            ):
                direction = "left_to_right" if m["flow_vx"] > 0 else "right_to_left"
                intensity = _intensity_from_score(m["flow_mag"], whip_flow_thr, whip_flow_thr * 3.0)
                events.append(
                    {
                        "id": _next_id("spot_whip"),
                        "type": "transition.whip",
                        "time_ms": t_ms,
                        "intensity": intensity,
                        "direction": direction,
                        "distance": "near",
                        "query": f"fast air whoosh whip pan {direction}",
                    }
                )
                last_whip_ms = t_ms

    # Optional VLM semantic annotations merged cleanly on top of optical flow events
    if vlm_events_path is not None and Path(vlm_events_path).exists():
        with open(vlm_events_path, "r", encoding="utf-8") as f:
            vlm_raw = json.load(f)
        vlm_list = vlm_raw.get("events", vlm_raw) if isinstance(vlm_raw, dict) else vlm_raw
        for v_ev in vlm_list:
            events.append(
                {
                    "id": str(v_ev.get("id") or _next_id("vlm")),
                    "type": str(v_ev.get("type", "camera.impact")),
                    "time_ms": float(v_ev["time_ms"]),
                    "intensity": int(v_ev.get("intensity", 3)),
                    "direction": str(v_ev.get("direction", "center")),
                    "distance": str(v_ev.get("distance", "mid")),
                    "query": str(v_ev.get("query", "")),
                    "tags": list(v_ev.get("tags", ["vlm_spotted"])),
                }
            )

    events.sort(key=lambda e: (e["time_ms"], -e["intensity"], e["id"]))

    timeline: dict[str, Any] = {
        "project_id": project_id or vp.stem,
        "seed": seed,
        "duration_ms": duration_ms,
        "sample_rate": sample_rate,
        "spotter_meta": {
            "source_video": vp.name,
            "fps": round(fps, 3),
            "frames_analyzed": idx,
            "spotted_event_count": len(events),
        },
        "ambience": [
            {
                "start_ms": 0,
                "end_ms": duration_ms,
                "bed": ambience_bed,
                "gain_db": -23.0,
                "crossfade_ms": 1200,
                "acoustic_profile": acoustic_profile,
            }
        ],
        "events": events,
    }

    if out_timeline_path is not None:
        out_p = Path(out_timeline_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2)

    return timeline
