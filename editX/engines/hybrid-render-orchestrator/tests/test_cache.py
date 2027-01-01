"""Tests for deterministic SHA-256 overlay cache and reuse behavior."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from hybrid_render.cache import OverlayCache, compute_overlay_hash
from hybrid_render.remotion_runner import RemotionRunnerConfig, render_overlay
from hybrid_render.schema import ProjectConfig, RemotionOverlay


class TestOverlayCache(unittest.TestCase):
    def setUp(self) -> None:
        self.project = ProjectConfig(
            width=640,
            height=360,
            fps=24,
            output_path="out.mp4",
            codec="libx264",
        )

    def test_hash_is_deterministic_and_prop_order_invariant(self) -> None:
        ov_a = RemotionOverlay(
            id="ov1",
            entry_point="src/index.ts",
            composition_id="TitleCard",
            props={"b": 2, "a": {"y": 10, "x": 5}},
            start_sec=1.0,
            duration_sec=2.0,
            alpha_format="prores4444",
        )
        ov_b = RemotionOverlay(
            id="ov2_different_id",
            entry_point="src/index.ts",
            composition_id="TitleCard",
            props={"a": {"x": 5, "y": 10}, "b": 2},
            start_sec=5.0,  # timeline placement does not affect rendered clip content
            duration_sec=2.0,
            alpha_format="prores4444",
        )
        self.assertEqual(
            compute_overlay_hash(ov_a, self.project),
            compute_overlay_hash(ov_b, self.project),
        )

    def test_hash_changes_on_prop_or_format_change(self) -> None:
        ov_base = RemotionOverlay(
            id="ov1",
            entry_point="src/index.ts",
            composition_id="TitleCard",
            props={"text": "Hello"},
            start_sec=0.0,
            duration_sec=2.0,
            alpha_format="prores4444",
        )
        ov_props = ov_base.model_copy(update={"props": {"text": "Hello!"}})
        ov_fmt = ov_base.model_copy(update={"alpha_format": "vp9_alpha"})

        h_base = compute_overlay_hash(ov_base, self.project)
        self.assertNotEqual(h_base, compute_overlay_hash(ov_props, self.project))
        self.assertNotEqual(h_base, compute_overlay_hash(ov_fmt, self.project))

    def test_hash_reflects_external_camera_keyframes_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kf = Path(td) / "cam.json"
            kf.write_text(json.dumps({"keyframes": [{"frame": 0, "zoom": 1.0}]}), encoding="utf-8")

            ov = RemotionOverlay(
                id="ov_cam",
                entry_point="src/index.ts",
                composition_id="Tracked",
                props={"camera_keyframes": "cam.json"},
                start_sec=0.0,
                duration_sec=1.0,
            )
            h1 = compute_overlay_hash(ov, self.project, base_dir=Path(td))

            kf.write_text(json.dumps({"keyframes": [{"frame": 0, "zoom": 1.25}]}), encoding="utf-8")
            h2 = compute_overlay_hash(ov, self.project, base_dir=Path(td))
            self.assertNotEqual(h1, h2)

    def test_cache_hit_reuses_artifact_and_clean_removes_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = OverlayCache(Path(td) / ".render_cache")
            ov = RemotionOverlay(
                id="ov_reuse",
                entry_point="src/index.ts",
                composition_id="Badge",
                props={"label": "v1"},
                start_sec=0.0,
                duration_sec=0.5,
                alpha_format="vp9_alpha",
            )
            cfg = RemotionRunnerConfig(mock_remotion=True)

            first = render_overlay(ov, self.project, cache, cfg)
            self.assertFalse(first.cache_hit)
            self.assertTrue(first.output_path.is_file())
            mtime_first = first.output_path.stat().st_mtime_ns

            # Second render must hit cache and not invoke subprocess
            second = render_overlay(ov, self.project, cache, cfg)
            self.assertTrue(second.cache_hit)
            self.assertIsNone(second.command)
            self.assertEqual(second.output_path, first.output_path)
            self.assertEqual(second.output_path.stat().st_mtime_ns, mtime_first)

            cleaned = cache.clean()
            self.assertGreaterEqual(cleaned.removed_files, 2)  # artifact + .meta.json
            self.assertFalse(first.output_path.exists())


if __name__ == "__main__":
    unittest.main()
