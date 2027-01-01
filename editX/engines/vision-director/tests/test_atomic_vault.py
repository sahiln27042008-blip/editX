"""Mandatory test suite for Atomic Action Vault (vision-director).

Covers:
  1. Mixed-state split test (9s synthetic 3-state video -> 3 pure segments w/ 0.20s trims)
  2. Slang & negative-filter retrieval ("sky-over pass" -> lofted_aerial_pass #1)
  3. Hard NEEDS_CLIP gate ("goalkeeper penalty save" -> NEEDS_CLIP, never hallucinated run)
  4. Cross-beat deduplication & MeshCompute vault-merge idempotency
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

VD_ROOT = Path(__file__).resolve().parents[1]
if str(VD_ROOT) not in sys.path:
    sys.path.insert(0, str(VD_ROOT))

from vision_director.atomic_splitter import (
    TemporalWindow,
    WindowTag,
    split_video_to_atomic_segments,
)
from vision_director.cli import main as cli_main
from vision_director.query_rewriter import rewrite_script_queries
from vision_director.vault_db import ClipVaultDB
from vision_director.visual_reranker import select_best_candidate


def _make_9s_three_state_video(path: Path, fps: int = 10) -> None:
    """0-3s static, 3-6s high-motion, 6-9s slow."""
    w, h = 160, 120
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    for i in range(9 * fps):
        t = i / fps
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        if t < 3.0:
            # Static waiting state
            cv2.rectangle(frame, (60, 40), (100, 80), (180, 180, 180), -1)
        elif t < 6.0:
            # High-motion sprinting state
            x = int((i * 29) % (w - 40))
            val = 230 if (i % 2 == 0) else 80
            frame[:] = (val // 4, val // 3, val // 2)
            cv2.rectangle(frame, (x, 20), (x + 40, 100), (255, 255, 255), -1)
        else:
            # Slow resting state
            x = 70 + int(np.sin(t * 1.5) * 8)
            cv2.circle(frame, (x, 60), 20, (120, 150, 130), -1)
        writer.write(frame)
    writer.release()


def test_mixed_state_split_with_safety_trims() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        vid = tmp_p / "mixed_9s.mp4"
        strips = tmp_p / "strips"
        _make_9s_three_state_video(vid)

        def mock_tagger(windows: list[TemporalWindow]) -> list[WindowTag]:
            out: list[WindowTag] = []
            for w in windows:
                mid = 0.5 * (w.in_sec + w.out_sec)
                if mid < 3.0:
                    verb, energy = "waiting", 1
                elif mid < 6.0:
                    verb, energy = "sprinting_with_ball", 5
                else:
                    verb, energy = "exhausted_breathing", 2
                out.append(
                    WindowTag(
                        window_idx=w.window_idx,
                        action_verb=verb,
                        scene_caption=f"footballer {verb}",
                        subject="footballer",
                        camera="tracking_medium",
                        energy=energy,
                        contaminants=["none"],
                    )
                )
            return out

        segs = split_video_to_atomic_segments(
            vid,
            strips,
            domain="football",
            safety_buffer_sec=0.20,
            min_duration_sec=1.2,
            tagger_fn=mock_tagger,
        )
        assert len(segs) == 3, f"Expected 3 pure segments, got {len(segs)}: {segs}"
        assert [s.action_verb for s in segs] == [
            "waiting",
            "sprinting_with_ball",
            "exhausted_breathing",
        ]
        # First segment must have 0.20s leading safety buffer applied
        assert segs[0].in_sec >= 0.20
        for s in segs:
            assert s.duration_sec >= 1.2
            assert Path(s.strip_path).is_file()


def _seed_football_vault(db_path: Path) -> ClipVaultDB:
    vault = ClipVaultDB(db_path)
    samples = [
        {
            "clip_id": "c_aerial",
            "file_path": "clips/aerial.mp4",
            "file_sha256": "sha_aerial",
            "in_sec": 0.2,
            "out_sec": 3.4,
            "duration_sec": 3.2,
            "action_verb": "lofted_aerial_pass",
            "scene_caption": "high lofted aerial pass chip ball flying over defenders into space",
            "subject": "footballer",
            "camera": "wide_tracking",
            "energy": 5,
            "contaminants": ["none"],
            "strip_path": "",
            "domain": "football",
        },
        {
            "clip_id": "c_sprint",
            "file_path": "clips/sprint.mp4",
            "file_sha256": "sha_sprint",
            "in_sec": 0.2,
            "out_sec": 3.4,
            "duration_sec": 3.2,
            "action_verb": "sprinting_with_ball",
            "scene_caption": "footballer sprinting fast with ball along sideline",
            "subject": "footballer",
            "camera": "tracking_medium",
            "energy": 5,
            "contaminants": ["none"],
            "strip_path": "",
            "domain": "football",
        },
        {
            "clip_id": "c_gym",
            "file_path": "clips/gym.mp4",
            "file_sha256": "sha_gym",
            "in_sec": 0.2,
            "out_sec": 3.4,
            "duration_sec": 3.2,
            "action_verb": "gym_exercising",
            "scene_caption": "athlete exercising weights inside gym",
            "subject": "footballer",
            "camera": "static",
            "energy": 4,
            "contaminants": ["gym"],
            "strip_path": "",
            "domain": "football",
        },
        {
            "clip_id": "c_wait",
            "file_path": "clips/wait.mp4",
            "file_sha256": "sha_wait",
            "in_sec": 0.2,
            "out_sec": 3.4,
            "duration_sec": 3.2,
            "action_verb": "waiting_exhausted",
            "scene_caption": "tired player waiting exhausted catching breath",
            "subject": "footballer",
            "camera": "closeup",
            "energy": 1,
            "contaminants": ["waiting", "exhausted"],
            "strip_path": "",
            "domain": "football",
        },
    ]
    for s in samples:
        vault.upsert_clip(s)
    return vault


def test_slang_and_negative_filter_retrieval() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        vault = _seed_football_vault(Path(tmp) / "clip_vault.db")
        expanded = rewrite_script_queries(
            [{"beat_id": "b1", "text": "He hits a sky-over past the defense", "duration_sec": 2.5}],
            domain="football",
            use_llm=False,
        )[0]
        assert "lofted" in expanded.visual_query
        cands = vault.search_vault(
            expanded.visual_query,
            top_k=5,
            min_duration_sec=expanded.duration_sec * 0.7,
            target_duration_sec=expanded.duration_sec,
            must_not_contain=["waiting", "exercising"],
            min_energy=expanded.min_energy,
            domain="football",
        )
        assert len(cands) >= 1
        assert cands[0].clip_id == "c_aerial"
        returned_ids = {c.clip_id for c in cands}
        assert "c_gym" not in returned_ids
        assert "c_wait" not in returned_ids
        vault.close()


def test_hard_needs_clip_gate() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        vault = _seed_football_vault(Path(tmp) / "clip_vault.db")
        expanded = rewrite_script_queries(
            [{"beat_id": "b_save", "text": "Unbelievable goalkeeper penalty save!", "duration_sec": 2.5}],
            domain="football",
            use_llm=False,
        )[0]
        cands = vault.search_vault(
            expanded.visual_query,
            top_k=5,
            min_duration_sec=expanded.duration_sec * 0.7,
            target_duration_sec=expanded.duration_sec,
            must_not_contain=expanded.must_not_contain,
            min_energy=expanded.min_energy,
            domain="football",
        )
        decision = select_best_candidate(expanded, cands, min_score=0.52, use_rerank=False)
        assert decision["status"] == "NEEDS_CLIP", f"Should reject mismatch, got: {decision}"
        vault.close()


def test_cross_beat_dedup_and_vault_merge() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        shards = tmp_p / "shards"
        shards.mkdir()
        vault_db = tmp_p / "merged.db"

        shard1 = {
            "segments": [
                {
                    "clip_id": "sh_1",
                    "file_path": "a.mp4",
                    "file_sha256": "sha_a",
                    "in_sec": 0.2,
                    "out_sec": 3.0,
                    "duration_sec": 2.8,
                    "action_verb": "sprinting_with_ball",
                    "scene_caption": "footballer sprinting fast with ball",
                    "subject": "footballer",
                    "camera": "tracking",
                    "energy": 5,
                    "contaminants": ["none"],
                    "strip_path": "",
                    "domain": "football",
                }
            ]
        }
        shard2 = {
            "segments": [
                {
                    "clip_id": "sh_2",
                    "file_path": "b.mp4",
                    "file_sha256": "sha_b",
                    "in_sec": 0.2,
                    "out_sec": 3.0,
                    "duration_sec": 2.8,
                    "action_verb": "sprinting_with_ball",
                    "scene_caption": "footballer sprinting fast with ball wing",
                    "subject": "footballer",
                    "camera": "tracking",
                    "energy": 5,
                    "contaminants": ["none"],
                    "strip_path": "",
                    "domain": "football",
                }
            ]
        }
        (shards / "shard_001.json").write_text(json.dumps(shard1), encoding="utf-8")
        (shards / "shard_002.json").write_text(json.dumps(shard2), encoding="utf-8")

        assert cli_main(["vault-merge", "--shards-dir", str(shards), "--vault", str(vault_db)]) == 0
        # Idempotent re-merge keeps exact count = 2
        assert cli_main(["vault-merge", "--shards-dir", str(shards), "--vault", str(vault_db)]) == 0

        vault = ClipVaultDB(vault_db)
        assert vault.count() == 2
        used: set[str] = set()
        r1 = vault.search_vault("sprinting fast with ball", top_k=2, used_clip_ids=used)
        assert r1
        used.add(r1[0].clip_id)
        r2 = vault.search_vault("sprinting fast with ball", top_k=2, used_clip_ids=used)
        assert r2 and r2[0].clip_id != r1[0].clip_id
        vault.close()
