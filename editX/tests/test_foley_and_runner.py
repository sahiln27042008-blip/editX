"""Unit & contract tests for Foley beds, matting suppression, adaptive scrims, and EditXSpec."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

EDITX_ROOT = Path(__file__).resolve().parents[1]
for _rel in (
    "",
    "engines/sfx-engine",
    "engines/compositing-engine/src",
    "engines/lookdev-engine",
    "engines/cinema-bridge",
):
    _p = str((EDITX_ROOT / _rel).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TestFoleyAndRunner(unittest.TestCase):
    def test_foley_beds_all_procedural_kinds(self) -> None:
        from sfx_engine.foley_beds import render_foley_bus

        kinds = [
            "engine_v12_w16_rumble",
            "highway_passby_doppler",
            "mechanical_ticks",
            "crowd_murmur",
        ]
        for kind in kinds:
            bus = render_foley_bus(
                [
                    {
                        "id": f"bed_{kind}",
                        "kind": kind,
                        "gain_db": -6.0,
                        "start_ms": 0.0,
                        "end_ms": 500.0,
                        "automation": [
                            {"time_ms": 0.0, "gain_db": -6.0, "pitch_semitones": -2.0},
                            {"time_ms": 500.0, "gain_db": 0.0, "pitch_semitones": 3.0},
                        ],
                    }
                ],
                duration_ms=500.0,
                sample_rate=16000,
            )
            self.assertEqual(bus.shape, (8000, 2))
            self.assertGreater(float(np.max(np.abs(bus))), 0.01, f"{kind} produced silence")
            self.assertLessEqual(float(np.max(np.abs(bus))), 0.96)

    def test_adaptive_scrim_darkens_bright_background(self) -> None:
        from editx_runner import _apply_adaptive_scrim

        bright = np.full((200, 200, 3), 245, dtype=np.uint8)
        out, opacity = _apply_adaptive_scrim(bright, (40, 40, 160, 120), (255, 255, 255))
        self.assertGreater(opacity, 0.24)
        self.assertLess(float(np.mean(out[60:100, 60:140])), float(np.mean(bright[60:100, 60:140])))

    def test_grabcut_border_corner_suppression(self) -> None:
        from compositing_engine.matting import create_matting_backend

        img = np.full((128, 128, 3), 230, dtype=np.uint8)
        # Centered subject
        img[36:104, 44:84] = (40, 80, 180)
        # Disconnected dark corner artifact (tree/pole at top-left)
        img[0:18, 0:18] = (15, 20, 15)

        backend = create_matting_backend("trimap_grabcut_fallback")
        alpha = backend.predict_alpha(img)
        self.assertEqual(alpha.shape, (128, 128))
        # Center subject should have strong foreground alpha, top-left corner suppressed
        self.assertGreater(float(alpha[70, 64]), 0.5)
        self.assertLess(float(alpha[2, 2]), 0.25)

    def test_editx_spec_validation(self) -> None:
        from spec_schema import EditXSpec

        spec = EditXSpec(
            target_resolution=(640, 360),
            fps=30.0,
            duration_sec=2.0,
            shots=[{"source": "dummy.mp4", "in_sec": 0.0, "out_sec": 2.0}],
            composites=[{"shot_index": 0, "mode": "text_behind_subject", "title": "TEST"}],
        )
        self.assertEqual(spec.target_resolution, (640, 360))
        with self.assertRaises(ValueError):
            EditXSpec(
                target_resolution=(640, 360),
                fps=30.0,
                duration_sec=2.0,
                shots=[{"source": "dummy.mp4"}],
                composites=[{"shot_index": 3, "mode": "text_behind_subject"}],
            )


if __name__ == "__main__":
    unittest.main()
