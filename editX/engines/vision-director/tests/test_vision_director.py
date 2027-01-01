"""Comprehensive test suite for editX vision-director (all 5 required scenarios + CLI)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from vision_director.cli import main as cli_main
from vision_director.clip_matcher import match_clips_to_script
from vision_director.editorial_director import direct_documentary_timeline
from vision_director.layout_solver import solve_overlay_placements
from vision_director.qa_critic import run_visual_qa
from vision_director.reframer import compute_reframe_plan, render_reframed_video
from vision_director.schemas import OverlayRequest, PlacementPlan, ScriptBeat, SlotRect
from vision_director.shot_indexer import build_or_update_clip_index, segment_and_index_video

from tests.conftest import (
    make_aerial_flyover_video,
    make_buggy_overlay_video,
    make_moving_subject_video,
    make_multicut_video,
    make_running_players_video,
    make_two_speaker_interview_video,
    make_two_subject_wide_video,
)


def test_a_moving_subject_16x9_to_9x16_zero_edge_clip(tmp_path: Path | None = None) -> None:
    """(a) Moving off-center subject in 16:9 cleanly tracked in 9:16 with 0% edge clipping."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        vid = make_moving_subject_video(root / "moving_subject.mp4")
        plan_path = root / "reframe_plan.json"
        out_mp4 = root / "reframed.mp4"

        plan = compute_reframe_plan(vid, target_aspect="9:16", out_plan_path=str(plan_path))
        assert plan.strategy == "single_track"
        assert plan.max_edge_clip_ratio == 0.0, f"Expected 0% edge clip, got {plan.max_edge_clip_ratio}"
        assert len(plan.keyframes) >= 20
        # Verify pan actually tracked across X from left to right
        xs = [kf.x for kf in plan.keyframes]
        assert max(xs) - min(xs) > 150.0, f"Camera did not track horizontal motion: range={max(xs) - min(xs)}"
        # Verify UnifiedCameraKeyframe dual-compatibility fields
        kf0 = plan.keyframes[0]
        assert hasattr(kf0, "timeMs") and hasattr(kf0, "txFrac") and hasattr(kf0, "zoom")
        assert plan.ffmpeg_crop.crop_w > 0 and plan.ffmpeg_crop.crop_h > 0

        render_reframed_video(plan, str(out_mp4))
        assert out_mp4.is_file() and out_mp4.stat().st_size > 1000


def test_b_two_far_apart_subjects_triggers_split_screen_and_virtual_cut(tmp_path: Path | None = None) -> None:
    """(b) 2 far-apart subjects trigger automatic split_screen (50/50) and support virtual_cut."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        vid = make_two_subject_wide_video(root / "two_subjects.mp4")

        plan_split = compute_reframe_plan(vid, target_aspect="9:16", multi_subject_mode="auto")
        assert plan_split.strategy == "split_screen", f"Expected split_screen, got {plan_split.strategy}"
        assert plan_split.layout_mode == "split_50_50"
        assert len(plan_split.split_screen_directives) == 1
        d = plan_split.split_screen_directives[0]
        assert d.top_crop.x < d.bottom_crop.x, "Top/bottom crops should frame distinct left/right subjects"

        plan_vcut = compute_reframe_plan(vid, target_aspect="9:16", multi_subject_mode="virtual_cut")
        assert plan_vcut.strategy == "virtual_cut"
        assert any(e.type == "visual.reframe_cut" for e in plan_vcut.visual_events)


def test_c_layout_solver_zero_face_occlusion_and_zero_text_overflow(tmp_path: Path | None = None) -> None:
    """(c) Moving face/subject forces layout_solver into clean negative space with 0% occlusion & zero overflow."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        vid = make_moving_subject_video(root / "moving_face.mp4")
        reqs = [
            OverlayRequest(
                id="hud_title",
                text="CHAMPIONS LEAGUE FINAL: LATE WINNER IN STOPPAGE TIME",
                start_sec=0.0,
                end_sec=1.9,
                min_font_px=16,
                max_font_px=32,
                max_width_frac=0.65,
            ),
            OverlayRequest(
                id="hud_stat",
                text="xG 2.41 | 94th MIN",
                start_sec=0.0,
                end_sec=1.9,
                min_font_px=16,
                max_font_px=28,
            ),
        ]
        plan = solve_overlay_placements(vid, requests=reqs, target_aspect="16:9")
        assert len(plan.placements) == 2
        p1, p2 = plan.placements

        for p in (p1, p2):
            assert p.face_occlusion_ratio == 0.0, f"{p.id} occluded face: {p.face_occlusion_ratio}"
            assert p.text_overflow_guaranteed_zero is True
            assert p.contrast_ratio >= 4.5, f"{p.id} contrast too low: {p.contrast_ratio}"
            assert len(p.wrapped_lines) >= 1
            assert p.x >= 0 and p.y >= 0
            assert p.x + p.width <= plan.canvas_width
            assert p.y + p.height <= plan.canvas_height

        # Ensure the two concurrent overlays do NOT overlap each other
        ix1 = max(p1.x, p2.x)
        iy1 = max(p1.y, p2.y)
        ix2 = min(p1.x + p1.width, p2.x + p2.width)
        iy2 = min(p1.y + p1.height, p2.y + p2.height)
        assert max(0, ix2 - ix1) * max(0, iy2 - iy1) == 0, "Concurrent overlays collided!"


def test_d_shot_indexer_and_clip_matcher_flyover_vs_running_and_needs_clip(tmp_path: Path | None = None) -> None:
    """(d) Indexer + matcher selects aerial_flyover over running_players and flags NEEDS_CLIP on unmatched lines."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        clips_dir = root / "raw_clips"
        clips_dir.mkdir()
        make_aerial_flyover_video(clips_dir / "clip_01.mp4")
        make_running_players_video(clips_dir / "clip_02.mp4")

        index_path = root / "clip_index.json"
        index = build_or_update_clip_index(str(clips_dir), out_path=str(index_path))
        assert len(index.shots) >= 2
        motions = {s.camera_motion for s in index.shots}
        assert "aerial_flyover" in motions, f"Expected aerial_flyover in {motions}"

        # Incremental cache check: re-indexing produces identical shots without changing hashes
        index2 = build_or_update_clip_index(str(clips_dir), out_path=str(index_path))
        assert index2.file_hashes == index.file_hashes

        beats = [
            ScriptBeat(
                id="beat_flyover",
                start_sec=0.0,
                end_sec=1.8,
                text="We open with a sweeping stadium aerial flyover at dusk.",
                mood="calm",
            ),
            ScriptBeat(
                id="beat_unmatched",
                start_sec=1.8,
                end_sec=3.6,
                text="Deep inside a submarine hydrothermal volcanic trench under the ocean.",
                mood="mysterious",
            ),
        ]
        timeline = match_clips_to_script(index, beats, target_aspect="9:16", min_match_score=0.45)
        t_fly, t_sub = timeline.base_tracks
        assert t_fly.status == "MATCHED", f"Expected flyover beat matched, got {t_fly}"
        assert t_fly.shot_type == "aerial_flyover", f"Expected aerial_flyover, got {t_fly.shot_type}"
        assert t_sub.status == "NEEDS_CLIP", f"Expected NEEDS_CLIP for submarine line, got {t_sub}"
        assert len(t_sub.rejected_candidates) >= 2
        assert timeline.needs_clip_count == 1


def test_multicut_shot_segmentation(tmp_path: Path | None = None) -> None:
    """Verify multi-cut video is split into 3 distinct atomic shots."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        vid = make_multicut_video(root / "multicut.mp4")
        shots = segment_and_index_video(vid)
        assert len(shots) == 3, f"Expected 3 atomic shots, got {len(shots)}"


def test_e_qa_critic_catches_overflow_and_occlusion_then_autofixes(tmp_path: Path | None = None) -> None:
    """(e) qa_critic catches injected face occlusion + text overflow and passes after --auto-fix."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        vid = make_buggy_overlay_video(root / "buggy_render.mp4")
        bad_plan = PlacementPlan(
            video_src=vid,
            canvas_width=640,
            canvas_height=360,
            target_aspect="16:9",
            placements=[
                SlotRect(
                    id="bad_hud",
                    x=250,
                    y=185,
                    width=120,
                    height=46,
                    recommended_scrim_opacity=0.2,
                    bg_luma=0.3,
                    contrast_ratio=3.0,
                    start_sec=0.0,
                    end_sec=1.2,
                    wrapped_lines=["BREAKING GOAL UPDATE"],
                )
            ],
        )

        # 1. Without auto-fix: must FAIL / NEEDS_HUMAN_REVIEW and catch both occlusion & overflow
        qa_dir_1 = root / "qa_fail"
        rep1 = run_visual_qa(vid, placement_plan=bad_plan, out_dir=str(qa_dir_1), auto_fix=False)
        assert rep1.status == "NEEDS_HUMAN_REVIEW"
        assert rep1.failed_checks > 0
        failed_names = {c.check_name for c in rep1.checks if c.status == "FAIL"}
        assert "face_overlay_occlusion" in failed_names, f"Missed face occlusion: {failed_names}"
        assert "text_container_overflow" in failed_names, f"Missed text overflow: {failed_names}"
        assert (qa_dir_1 / "qa_contact_sheet.jpg").is_file()
        assert (qa_dir_1 / "qa_report.json").is_file()

        # 2. With --auto-fix: re-solves cleanly into negative space -> AUTO_FIXED
        qa_dir_2 = root / "qa_fixed"
        rep2 = run_visual_qa(vid, placement_plan=bad_plan, out_dir=str(qa_dir_2), auto_fix=True)
        assert rep2.status == "AUTO_FIXED", f"Expected AUTO_FIXED, got {rep2.status}"
        assert rep2.fixed_plan_path and Path(rep2.fixed_plan_path).is_file()
        fixed_plan = PlacementPlan.model_validate_json(Path(rep2.fixed_plan_path).read_text(encoding="utf-8"))
        assert fixed_plan.placements[0].face_occlusion_ratio == 0.0
        assert fixed_plan.placements[0].contrast_ratio >= 4.5


def test_f_cli_run_all_end_to_end(tmp_path: Path | None = None) -> None:
    """End-to-end CLI `run-all` smoke test chaining index -> match -> reframe -> place."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        clips_dir = root / "clips"
        clips_dir.mkdir()
        make_aerial_flyover_video(clips_dir / "stadium.mp4")

        beats_path = root / "beats.json"
        beats_path.write_text(
            json.dumps([{"id": "b1", "start_sec": 0.0, "end_sec": 1.5, "text": "Stadium aerial flyover"}]),
            encoding="utf-8",
        )
        reqs_path = root / "reqs.json"
        reqs_path.write_text(
            json.dumps([{"id": "title_1", "text": "MATCHDAY LIVE", "start_sec": 0.0, "end_sec": 1.5}]),
            encoding="utf-8",
        )
        out_dir = root / "bundle"
        rc = cli_main(
            [
                "run-all",
                "--clips-dir",
                str(clips_dir),
                "--script",
                str(beats_path),
                "--requests",
                str(reqs_path),
                "--aspect",
                "9:16",
                "--out-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        assert (out_dir / "editx_vision_bundle.json").is_file()
        assert (out_dir / "clip_index.json").is_file()
        assert (out_dir / "matched_timeline.json").is_file()


def test_g_tier3_active_speaker_and_leader_line(tmp_path: Path | None = None) -> None:
    """(g) Tier 3: Active-speaker switching cuts between left & right speaker + leader-line callout."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        vid = make_two_speaker_interview_video(root / "interview.mp4")

        plan = compute_reframe_plan(vid, target_aspect="9:16", multi_subject_mode="auto")
        assert plan.strategy == "active_speaker_cut", f"Expected active_speaker_cut, got {plan.strategy}"
        assert plan.look_room_applied is True
        assert plan.smoothing_method == "deadzone_kalman_savgol"
        assert any(e.type == "visual.speaker_cut" for e in plan.visual_events), "Missing visual.speaker_cut event"
        # First half should frame left speaker (low x), second half should frame right speaker (high x)
        early_x = plan.keyframes[5].x
        late_x = plan.keyframes[-5].x
        assert late_x - early_x > 180.0, f"Camera failed to switch speakers: early={early_x}, late={late_x}"

        # Test silhouette-aware layout solver with leader-line callout anchored to track 1
        reqs = [
            OverlayRequest(
                id="callout_spk",
                text="HEAD COACH",
                start_sec=0.0,
                end_sec=1.2,
                anchor_to_track_id=1,
            )
        ]
        pl = solve_overlay_placements(vid, requests=reqs, target_aspect="16:9")
        assert pl.placements[0].leader_line is not None
        assert pl.placements[0].face_occlusion_ratio == 0.0


def test_h_tier4_editorial_director_continuity_and_jl_cuts(tmp_path: Path | None = None) -> None:
    """(h) Tier 4: Documentary director enforces shot-size progression, J/L-cuts, emotional holds & 180-deg continuity."""
    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        clips_dir = root / "doc_clips"
        clips_dir.mkdir()
        make_aerial_flyover_video(clips_dir / "01_stadium_aerial.mp4")
        make_two_speaker_interview_video(clips_dir / "02_coach_interview.mp4")
        make_running_players_video(clips_dir / "03_pitch_action.mp4")

        index = build_or_update_clip_index(str(clips_dir))
        beats = [
            ScriptBeat(id="b1_establish", start_sec=0.0, end_sec=1.6, text="Wide aerial stadium flyover before kickoff.", mood="calm"),
            ScriptBeat(id="b2_interview", start_sec=1.6, end_sec=3.2, text="The speaker explains the pressure of the final minute.", mood="calm"),
            ScriptBeat(id="b3_emotional_hold", start_sec=3.2, end_sec=4.6, text="He pauses quietly, remembering the fans.", mood="emotional"),
            ScriptBeat(id="b4_climax_action", start_sec=4.6, end_sec=6.2, text="Players sprint fast down the football pitch in stoppage time.", mood="intense"),
        ]
        plan = direct_documentary_timeline(index, beats, target_aspect="9:16")
        assert plan.director_grade in ("A+", "A", "B")
        assert plan.needs_clip_count == 0
        assert plan.metrics.axis_violations == 0
        assert plan.metrics.jl_cut_ratio > 0.0, "Expected J-cut or L-cut audio-first transitions"
        assert plan.metrics.emotional_holds_applied >= 1, "Expected emotional hold on reflective beat"
        assert any(d.cut_style == "j_cut" for d in plan.decisions), "Expected at least one J-cut"
        assert any(d.emotional_hold for d in plan.decisions), "Expected emotional hold decision"


def test_i_v05_all_5_film_level_upgrades(tmp_path: Path | None = None) -> None:
    """(i) v0.5.0: Verify all 5 film-level upgrades (model registry, VLM fallback, downbeats, stabilizer/push-in, benchmark)."""
    from vision_director.benchmark import run_benchmark_suite
    from vision_director.neural_backends import download_models
    from vision_director.vlm_providers import GeminiVLMSemanticProvider

    with tempfile.TemporaryDirectory() as td:
        root = tmp_path or Path(td)
        # 1. Model registry dry-run
        manifest = download_models("film", cache_dir=str(root / "models"), dry_run=True)
        assert len(manifest["models"]) == 6
        assert all(m["status"] == "planned" for m in manifest["models"].values())

        # 2. Gemini VLM provider graceful offline fallback
        vlm = GeminiVLMSemanticProvider(api_key=None)
        assert vlm.backend_name == "gemini_2.5_vlm"

        # 3-5. Full torture-test benchmark covering stabilization, push-in, 3D gaze, downbeat snapping, blink trim & QA
        rep = run_benchmark_suite(out_dir=str(root / "bench"))
        kpis = rep["kpis"]
        assert rep["status"] == "PASS", f"Benchmark failed: {rep}"
        assert kpis["stabilization_jitter_reduction_pct"] > 20.0, f"Low jitter reduction: {kpis}"
        assert kpis["emotional_push_in_zoom_delta"] > 0.05, f"Missing emotional push-in: {kpis}"
        assert kpis["layout_max_face_occlusion_ratio"] == 0.0
        assert kpis["downbeat_snapped_cuts"] >= 1, f"Expected downbeat snapping: {kpis}"
        assert kpis["director_grade"] in ("A+", "A", "B")


if __name__ == "__main__":
    tests = [
        test_a_moving_subject_16x9_to_9x16_zero_edge_clip,
        test_b_two_far_apart_subjects_triggers_split_screen_and_virtual_cut,
        test_c_layout_solver_zero_face_occlusion_and_zero_text_overflow,
        test_d_shot_indexer_and_clip_matcher_flyover_vs_running_and_needs_clip,
        test_multicut_shot_segmentation,
        test_e_qa_critic_catches_overflow_and_occlusion_then_autofixes,
        test_f_cli_run_all_end_to_end,
        test_g_tier3_active_speaker_and_leader_line,
        test_h_tier4_editorial_director_continuity_and_jl_cuts,
        test_i_v05_all_5_film_level_upgrades,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed!")
