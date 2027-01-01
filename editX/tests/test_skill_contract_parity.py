"""Contract parity tests across all 11 editX engines.

Verifies:
  1. Key documented public Python symbols import cleanly with zero ImportError.
  2. compositing_engine.color_math.over(fg, bg) accepts both 4-channel premult RGBA
     and auto-promotes 3-channel linear RGB backgrounds while rejecting invalid shapes.
  3. lookdev_engine.agx_tonemap exports apply_agx_tonemap(linear_rgb, ...).
  4. cinema_bridge.build_orchestrator_timeline accepts & validates Lookdev post_fx.
  5. Every engine SKILL.md exists.
"""

from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

EDITX_ROOT = Path(__file__).resolve().parents[1]
ENGINES_DIR = EDITX_ROOT / "engines"

# Ensure engine source paths are importable during discovery
for _rel in (
    "engines/compositing-engine/src",
    "engines/lookdev-engine",
    "engines/cinema-bridge",
    "engines/sfx-engine",
    "engines/cinematic-audio-engine",
    "engines/hybrid-render-orchestrator/src",
    "engines/vision-director",
    "engines/camera",
    "engines/props-3d-engine",
):
    _p = str(EDITX_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TestSkillContractParity(unittest.TestCase):
    def test_all_eleven_engine_skills_exist(self) -> None:
        expected = [
            ENGINES_DIR / "vision-director" / "SKILL.md",
            ENGINES_DIR / "compositing-engine" / "SKILL.md",
            ENGINES_DIR / "lookdev-engine" / "SKILL.md",
            ENGINES_DIR / "text-engine" / "SKILL.md",
            ENGINES_DIR / "scene-engine" / "SKILL.md",
            ENGINES_DIR / "camera" / "SKILL.md",
            ENGINES_DIR / "sfx-engine" / "SKILL.md",
            ENGINES_DIR / "cinematic-audio-engine" / "SKILL.md",
            ENGINES_DIR / "cinema-bridge" / "SKILL.md",
            ENGINES_DIR / "hybrid-render-orchestrator" / "skills" / "hybrid-render-orchestrator" / "SKILL.md",
            ENGINES_DIR / "props-3d-engine" / "SKILL.md",
        ]
        for skill in expected:
            self.assertTrue(skill.is_file(), f"Missing SKILL.md: {skill}")

    def test_public_symbols_import_cleanly(self) -> None:
        checks = [
            ("compositing_engine.color_math", ["over", "under", "premultiply", "unpremultiply", "to_linear", "to_rec709"]),
            ("compositing_engine.matting", ["guided_filter", "build_trimap"]),
            ("lookdev_engine", ["agx_tonemap", "apply_agx_tonemap", "apply_halation", "apply_black_pro_mist", "apply_optical_vignette", "emit_postfx_hook", "compile_cube_lut"]),
            ("pipeline_bridge", ["adapt_text_events", "adapt_scene_manifest", "adapt_camera_events", "adapt_camera_keyframes_for_orchestrator", "build_orchestrator_timeline"]),
            ("sfx_engine", []),
            ("cinematic_audio", []),
            ("hybrid_render.ffmpeg_builder", ["build_ffmpeg_plan", "execute_ffmpeg_plan"]),
            ("vision_director.layout_solver", ["measure_and_wrap_text", "find_default_font"]),
        ]
        for mod_name, symbols in checks:
            mod = importlib.import_module(mod_name)
            for sym in symbols:
                self.assertTrue(hasattr(mod, sym), f"{mod_name} missing documented symbol '{sym}'")

    def test_over_accepts_rgba_and_rgb_and_rejects_invalid(self) -> None:
        from compositing_engine.color_math import over

        fg_rgba = np.zeros((16, 16, 4), dtype=np.float32)
        fg_rgba[..., 0] = 0.5
        fg_rgba[..., 3] = 0.5
        bg_rgba = np.ones((16, 16, 4), dtype=np.float32) * 0.4
        bg_rgba[..., 3] = 1.0
        bg_rgb = np.ones((16, 16, 3), dtype=np.float32) * 0.4

        out_4 = over(fg_rgba, bg_rgba)
        out_3 = over(fg_rgba, bg_rgb)
        self.assertEqual(out_4.shape, (16, 16, 4))
        self.assertEqual(out_3.shape, (16, 16, 4))
        np.testing.assert_allclose(out_4, out_3, atol=1e-5)

        # Invalid channel count must raise ValueError
        bad = np.zeros((16, 16, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            over(fg_rgba, bad)

    def test_apply_agx_tonemap_wrapper(self) -> None:
        from lookdev_engine import agx_tonemap, apply_agx_tonemap

        rng = np.random.default_rng(42)
        img = rng.uniform(0.0, 2.0, size=(16, 16, 3)).astype(np.float32)
        a = agx_tonemap(img, strength=0.6)
        b = apply_agx_tonemap(img, strength=0.6)
        self.assertEqual(b.shape, img.shape)
        self.assertEqual(b.dtype, np.float32)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_cinema_bridge_wires_lookdev_post_fx(self) -> None:
        from pipeline_bridge import build_orchestrator_timeline

        with tempfile.TemporaryDirectory() as tmp:
            lut = Path(tmp) / "test.cube"
            lut.write_text("# dummy lut\n", encoding="utf-8")
            tl = build_orchestrator_timeline(
                output_path=str(Path(tmp) / "out.mp4"),
                width=1280,
                height=720,
                fps=30,
                base_tracks=[],
                post_fx={
                    "post_fx": {
                        "enabled": True,
                        "lut_path": str(lut),
                        "ffmpeg_vf": f"lut3d=file='{lut.as_posix()}':interp=tetrahedral",
                        "preset": "fern_obsidian",
                    }
                },
            )
            self.assertTrue(tl["post_fx"]["enabled"])
            self.assertIn("lut3d", tl["post_fx"]["ffmpeg_vf"])
            self.assertEqual(tl["post_fx"]["preset"], "fern_obsidian")

            # Missing LUT must fail hard
            with self.assertRaises(FileNotFoundError):
                build_orchestrator_timeline(
                    output_path=str(Path(tmp) / "out.mp4"),
                    width=1280,
                    height=720,
                    fps=30,
                    base_tracks=[],
                    post_fx={
                        "enabled": True,
                        "lut_path": str(Path(tmp) / "does_not_exist.cube"),
                        "ffmpeg_vf": "lut3d=file='x':interp=tetrahedral",
                    },
                )


if __name__ == "__main__":
    unittest.main()
