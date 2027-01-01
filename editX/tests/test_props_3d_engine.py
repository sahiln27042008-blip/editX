from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

EDITX_ROOT = Path(__file__).resolve().parents[1]
ENGINE_ROOT = EDITX_ROOT / "engines" / "props-3d-engine"
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))


class TestProps3DEngine(unittest.TestCase):
    def test_schema_and_contract_files(self) -> None:
        from props_3d_engine.schema import (
            SceneSpec,
            ROOMS,
            SHADERS,
            ACTIONS,
        )

        spec = SceneSpec(
            shot_id="shot_test",
            room="ROOM_interrogation_desk",
            duration_sec=3.0,
            fps=24,
            resolution=[1280, 720],
        )
        self.assertEqual(len(ROOMS), 4)
        self.assertEqual(len(SHADERS), 3)
        self.assertEqual(len(ACTIONS), 10)
        self.assertTrue((ENGINE_ROOT / "SKILL.md").is_file())
        self.assertTrue((ENGINE_ROOT / "tools" / "build_fern_master_kit.py").is_file())

    def test_sanity_gate_heals_wall_and_exposure(self) -> None:
        import numpy as np
        from props_3d_engine.sanity_gate import run_sanity_gate

        dark = np.zeros((180, 320, 3), dtype=np.uint8)
        report = run_sanity_gate(
            dark,
            width=1280,
            height=720,
            key_light_multiplier=0.01,
            wall_intercept=True,
        )
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["wall_intercept_healed"])
        self.assertTrue(report["exposure_healed"])
        self.assertGreater(report["key_light_multiplier"], 0.01)

    def test_blender_guardrails_present(self) -> None:
        kit_script = (ENGINE_ROOT / "tools" / "build_fern_master_kit.py").read_text(encoding="utf-8")
        compiler = (ENGINE_ROOT / "props_3d_engine" / "compiler.py").read_text(encoding="utf-8")
        self.assertIn("AgX - High Contrast", kit_script)
        self.assertIn("scene.ray_cast", compiler)
        self.assertIn("--gpu-backend", (ENGINE_ROOT / "props_3d_engine" / "cli.py").read_text(encoding="utf-8"))
        self.assertIn("OPENIMAGEDENOISE", kit_script + compiler)

    def test_synthetic_fallback_exports_exact_frames(self) -> None:
        from props_3d_engine.cli import _run_synthetic_render
        from props_3d_engine.schema import SceneSpec

        spec = SceneSpec(
            shot_id="shot_fallback",
            room="ROOM_interrogation_desk",
            duration_sec=0.5,
            fps=24,
            resolution=[320, 180],
        )
        with tempfile.TemporaryDirectory() as tmp:
            beauty, totals = _run_synthetic_render(spec, Path(tmp), "cycles_baked_cpu")
            self.assertEqual(beauty["nb_frames"], 12)
            self.assertAlmostEqual(beauty["duration_sec"], 0.5, delta=0.15)
            self.assertTrue((Path(tmp) / "beauty.mp4").is_file())
            self.assertTrue((Path(tmp) / "depth_map.mp4").is_file())
            report = json.loads((Path(tmp) / "sanity_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "PASS")

    def test_require_blender_flag_is_hard_guard(self) -> None:
        from props_3d_engine.cli import build_parser

        build_args = build_parser().parse_args(["build-kit", "--require-blender"])
        render_args = build_parser().parse_args([
            "render", "--spec", "scene.json", "--out-dir", "out",
            "--require-blender",
        ])
        self.assertTrue(build_args.require_blender)
        self.assertTrue(render_args.require_blender)

    def test_eevee_gpu_cli_passes_opengl_guardrail(self) -> None:
        cli_text = (ENGINE_ROOT / "props_3d_engine" / "cli.py").read_text(encoding="utf-8")
        self.assertIn('cmd += ["--gpu-backend", "opengl"]', cli_text)


if __name__ == "__main__":
    unittest.main()
