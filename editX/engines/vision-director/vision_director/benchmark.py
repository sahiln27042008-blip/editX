"""Gap 5 (v0.5.0): Real-Footage & Torture-Test Benchmark Harness."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .editorial_director import direct_documentary_timeline
from .layout_solver import solve_overlay_placements
from .neural_backends import HeadPose3DEstimator
from .perception import analyze_video_perception
from .qa_critic import run_visual_qa
from .reframer import compute_reframe_plan
from .schemas import AudioBeatGrid, OverlayRequest, ScriptBeat
from .shot_indexer import build_or_update_clip_index
from .stabilizer import compute_and_stabilize_video, detect_peak_action_time_sec
from .vlm_providers import trim_awkward_boundary_frames


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float = 20.0) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    wtr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        wtr.write(fr)
    wtr.release()
    return str(path)


def _gen_torture_clips(root: Path) -> dict[str, str]:
    """Generate 6 hard cinema/documentary torture-test scenarios."""
    clips: dict[str, str] = {}

    # 1. Low-light backlit interview (dark room, dim skin tone, slight side gaze)
    fr1 = []
    for i in range(40):
        img = np.full((360, 640, 3), (12, 14, 18), dtype=np.uint8)
        cv2.circle(img, (540, 70), 45, (190, 210, 235), -1)  # harsh backlight
        cv2.ellipse(img, (300, 175), (36, 46), 0, 0, 360, (115, 140, 185), -1)
        # Eyes shifted slightly right (looking right)
        cv2.circle(img, (308, 165), 4, (20, 20, 25), -1)
        cv2.circle(img, (324, 165), 4, (20, 20, 25), -1)
        m_h = 8 if i % 2 == 0 else 2
        cv2.ellipse(img, (312, 198), (11, m_h), 0, 0, 360, (35, 25, 40), -1)
        fr1.append(img)
    clips["low_light_interview"] = _write_mp4(root / "01_low_light_interview.mp4", fr1)

    # 2. Chaotic broadcast sports with burned-in top-left scoreboard & moving player
    fr2 = []
    for i in range(40):
        img = np.full((360, 640, 3), (38, 128, 48), dtype=np.uint8)
        # Burned-in scoreboard
        cv2.rectangle(img, (24, 18), (240, 56), (18, 22, 30), -1)
        cv2.putText(img, "MCI 2 - 1 RMA | 89:42", (32, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2)
        px = int(120 + i * 10)
        cv2.rectangle(img, (px - 22, 150), (px + 22, 260), (225, 70, 40), -1)
        cv2.ellipse(img, (px, 125), (18, 22), 0, 0, 360, (145, 175, 225), -1)
        fr2.append(img)
    clips["broadcast_scoreboard"] = _write_mp4(root / "02_broadcast_scoreboard.mp4", fr2)

    # 3. Shaky handheld whip-pan B-roll (tests stabilizer jitter reduction)
    rng = np.random.default_rng(123)
    base = np.full((420, 740, 3), (45, 70, 95), dtype=np.uint8)
    for gx in range(40, 700, 60):
        cv2.line(base, (gx, 0), (gx, 420), (95, 130, 165), 2)
    for gy in range(40, 400, 60):
        cv2.line(base, (0, gy), (740, gy), (95, 130, 165), 2)
    fr3 = []
    for i in range(36):
        jx = int(rng.integers(-14, 15))
        jy = int(rng.integers(-10, 11))
        x0 = max(0, min(100, 50 + jx))
        y0 = max(0, min(60, 30 + jy))
        fr3.append(base[y0 : y0 + 360, x0 : x0 + 640].copy())
    clips["shaky_handheld"] = _write_mp4(root / "03_shaky_handheld.mp4", fr3)

    # 4. Archival 4:3 pillarbox footage
    fr4 = []
    for i in range(30):
        img = np.full((360, 480, 3), (90, 105, 120), dtype=np.uint8)
        cv2.ellipse(img, (240 + (i % 4), 175), (34, 42), 0, 0, 360, (145, 175, 225), -1)
        fr4.append(img)
    clips["archival_4x3"] = _write_mp4(root / "04_archival_4x3.mp4", fr4)

    return clips


def run_benchmark_suite(
    clips_dir: str | None = None,
    out_dir: str = "benchmark_out",
) -> dict[str, Any]:
    """Run quantitative torture-test benchmark across perception, stabilizer, reframer, layout, director & QA."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        if clips_dir and Path(clips_dir).is_dir():
            src_dir = Path(clips_dir)
            videos = sorted(p for p in src_dir.glob("*.mp4"))
            clip_map = {p.stem: str(p) for p in videos}
        else:
            src_dir = work / "torture_clips"
            clip_map = _gen_torture_clips(src_dir)

        # 1. Stabilization benchmark on shaky handheld clip
        shaky_path = clip_map.get("shaky_handheld") or next(iter(clip_map.values()))
        stab_rep = compute_and_stabilize_video(shaky_path, out_video_path=str(work / "stabilized.mp4"))

        # 2. Reframe + Emotional Push-In + 3D Gaze benchmark on low-light interview
        int_path = clip_map.get("low_light_interview") or next(iter(clip_map.values()))
        int_recs, int_meta = analyze_video_perception(int_path)
        rf_push = compute_reframe_plan(
            int_path, target_aspect="9:16", emotional_push_in=True, records=int_recs, meta=int_meta
        )
        gaze_est = HeadPose3DEstimator()
        cap = cv2.VideoCapture(int_path)
        _, fr0 = cap.read()
        cap.release()
        yaw_deg, facing = (
            gaze_est.estimate_yaw_and_facing(fr0, int_recs[0].faces[0])
            if int_recs and int_recs[0].faces
            else (0.0, "center")
        )

        # 3. Burned-in scoreboard + moving player layout benchmark (0% face occlusion)
        sb_path = clip_map.get("broadcast_scoreboard") or next(iter(clip_map.values()))
        pl = solve_overlay_placements(
            sb_path,
            requests=[
                OverlayRequest(id="bench_hud", text="LIVE WIN PROBABILITY: 84%", start_sec=0.0, end_sec=1.8),
            ],
            target_aspect="16:9",
        )
        face_occ = max((p.face_occlusion_ratio for p in pl.placements), default=0.0)
        min_contrast = min((p.contrast_ratio for p in pl.placements), default=0.0)

        # 4. Editorial Director + Music Downbeat Snapping + Blink Boundary Trimming
        idx = build_or_update_clip_index(str(src_dir))
        beats = [
            ScriptBeat(id="b1", start_sec=0.0, end_sec=1.5, text="Wide establishing sports stadium scene.", mood="calm"),
            ScriptBeat(id="b2", start_sec=1.5, end_sec=3.0, text="Speaker talking in low light interview.", mood="emotional"),
            ScriptBeat(id="b3", start_sec=3.0, end_sec=4.5, text="Fast chaotic handheld sports action.", mood="intense"),
        ]
        audio_grid = AudioBeatGrid(
            beats_ms=[0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000],
            downbeats_ms=[0, 1460, 2940, 4480],
            transients_ms=[1460, 2940],
            room_tone_crossfade_sec=0.35,
        )
        dir_plan = direct_documentary_timeline(idx, beats, target_aspect="9:16", audio_grid=audio_grid)
        snapped_cnt = sum(1 for d in dir_plan.decisions if d.snapped_to_downbeat_ms is not None)
        peak_t = detect_peak_action_time_sec(sb_path)
        _, _, trimmed = trim_awkward_boundary_frames(sb_path, 0.0, 1.5)

        # 5. QA Critic benchmark
        qa_rep = run_visual_qa(sb_path, placement_plan=pl, out_dir=str(out_path / "qa_sample"))

        report: dict[str, Any] = {
            "version": "0.5.0-film",
            "clips_tested": len(clip_map),
            "kpis": {
                "stabilization_jitter_reduction_pct": stab_rep.jitter_reduction_pct,
                "reframe_max_edge_clip_ratio": rf_push.max_edge_clip_ratio,
                "emotional_push_in_zoom_delta": round(
                    (rf_push.keyframes[-1].zoom - rf_push.keyframes[0].zoom) if rf_push.keyframes else 0.0, 4
                ),
                "head_pose_yaw_deg": yaw_deg,
                "head_pose_facing_dir": facing,
                "layout_max_face_occlusion_ratio": face_occ,
                "layout_min_wcag_contrast": min_contrast,
                "downbeat_snapped_cuts": snapped_cnt,
                "match_on_action_peak_sec": peak_t,
                "boundary_blur_trimmed_frames": trimmed,
                "director_grade": dir_plan.director_grade,
                "qa_passed_checks": qa_rep.passed_checks,
            },
            "status": "PASS" if face_occ == 0.0 and rf_push.max_edge_clip_ratio <= 0.05 else "WARN",
        }

    (out_path / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
