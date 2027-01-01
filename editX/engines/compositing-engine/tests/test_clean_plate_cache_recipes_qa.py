"""Tests for Module 8 (clean_plate) & Module 9 (cache, orchestrator recipes, QA)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from compositing_engine.cache_and_recipes import ContentHashCache, build_orchestrator_layers
from compositing_engine.clean_plate import build_clean_plate, inpaint_mask
from compositing_engine.qa_audit import run_qa_audit


class TestCleanPlateCacheRecipesQA(unittest.TestCase):
    def test_clean_plate_removes_moving_subject_and_inpaint_removes_logo(self) -> None:
        h, w = 64, 96
        bg = np.full((h, w, 3), (45, 55, 70), dtype=np.uint8)
        frames = []
        for t in range(7):
            fr = bg.copy()
            cv2.circle(fr, (12 + t * 12, 32), 10, (240, 60, 40), -1)
            frames.append(fr)

        plate = build_clean_plate(frames, method="median")
        # Clean plate should recover uniform background everywhere
        self.assertLess(float(np.mean(np.abs(plate.astype(np.float32) - bg.astype(np.float32)))), 2.0)

        # Inpaint a bright logo square
        with_logo = bg.copy()
        with_logo[10:20, 10:20] = (255, 255, 0)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[10:20, 10:20] = 255
        cleaned = inpaint_mask(with_logo, mask, method="telea", radius=4)
        self.assertLess(
            float(np.mean(np.abs(cleaned[10:20, 10:20].astype(np.float32) - bg[10:20, 10:20].astype(np.float32)))),
            8.0,
        )

    def test_cache_hit_reuse_and_orchestrator_layers_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dummy_in = root / "clip.mp4"
            dummy_in.write_bytes(b"deterministic-video-bytes-v1")
            dummy_art = root / "foreground_alpha.webm"
            dummy_art.write_bytes(b"vp9-alpha-payload")

            cache = ContentHashCache(root / ".comp_cache")
            key = cache.compute_key(
                input_file=dummy_in,
                frame_range=(0, 24),
                backend="onnx_cpu",
                params={"stabilize": True, "decontaminate": True},
            )
            self.assertIsNone(cache.get(key))
            self.assertEqual(cache.misses, 1)

            cache.put(key, artifacts={"fg": dummy_art}, metadata={"fps": 24.0})
            out_dir = root / "restored"
            restored = cache.restore_to(key, out_dir)
            self.assertIsNotNone(restored)
            self.assertEqual(cache.hits, 1)
            assert restored is not None
            self.assertEqual(restored["fg"].read_bytes(), b"vp9-alpha-payload")

            # Verify orchestrator_layers.json z-index ordering
            recipe_path = root / "orchestrator_layers.json"
            recipe = build_orchestrator_layers(
                base_video="clip.mp4",
                fog_alpha="fog.webm",
                text_alpha="title_alpha.webm",
                contact_shadow_alpha="contact_shadow_alpha.webm",
                foreground_alpha="foreground_alpha.webm",
                rim_light_alpha="rim_light_alpha.webm",
                depth_map="depth_map.mp4",
                fps=24.0,
                resolution=(1920, 1080),
                out_json=recipe_path,
            )
            self.assertTrue(recipe_path.exists())
            loaded = json.loads(recipe_path.read_text(encoding="utf-8"))
            z_indices = [layer["z_index"] for layer in loaded["layers"]]
            self.assertEqual(z_indices, [0, 15, 20, 25, 30, 35])
            self.assertEqual(loaded["camera_handoff"]["convention"], "255_near_0_far")
            self.assertEqual(recipe["layers"][-1]["blend_mode"], "screen")

    def test_qa_audit_catches_broken_flickering_matte_and_renders_sheet(self) -> None:
        h, w = 64, 64
        rgb = np.full((h, w, 3), (30, 30, 35), dtype=np.uint8)
        cv2.circle(rgb, (32, 32), 18, (180, 120, 100), -1)
        frames = [rgb.copy() for _ in range(4)]

        # Clean matte -> PASS
        clean_m = np.zeros((h, w), dtype=np.float32)
        cv2.circle(clean_m, (32, 32), 18, 1.0, -1)
        clean_mattes = [clean_m.copy() for _ in range(4)]
        depths = [clean_m.copy() * 0.8 + 0.1 for _ in range(4)]

        with tempfile.TemporaryDirectory() as td:
            out_pass = Path(td) / "qa_pass"
            rep_pass = run_qa_audit(frames, clean_mattes, depths=depths, out_dir=out_pass)
            self.assertEqual(rep_pass["status"], "PASS")
            self.assertTrue((out_pass / "comp_qa_report.json").exists())
            self.assertTrue((out_pass / "comp_qa_sheet.jpg").exists())
            sheet = cv2.imread(str(out_pass / "comp_qa_sheet.jpg"))
            self.assertIsNotNone(sheet)
            assert sheet is not None
            self.assertEqual(sheet.shape[:2], (h, w * 4))

            # Intentionally broken flickering matte (> 50% area jump) -> FAIL
            broken_m_small = np.zeros((h, w), dtype=np.float32)
            cv2.circle(broken_m_small, (32, 32), 8, 1.0, -1)
            broken_mattes = [clean_m, broken_m_small, clean_m, broken_m_small]
            rep_fail = run_qa_audit(frames, broken_mattes, depths=depths, out_dir=Path(td) / "qa_fail")
            self.assertEqual(rep_fail["status"], "FAIL")
            self.assertGreater(rep_fail["metrics"]["temporal_area_flicker_pct"], 15.0)
            self.assertTrue(len(rep_fail["fix_hints"]) >= 1)


if __name__ == "__main__":
    unittest.main()
