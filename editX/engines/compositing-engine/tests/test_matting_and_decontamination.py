"""Tests for Module 2 (matting) and Module 5 (foreground color decontamination)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from compositing_engine.color_math import to_linear
from compositing_engine.decontamination import decontaminate_foreground
from compositing_engine.matting import (
    MatteRefineConfig,
    build_trimap,
    create_matting_backend,
    refine_matte,
)
from compositing_engine.types import TargetPrompt


class TestMattingAndDecontamination(unittest.TestCase):
    def test_grabcut_fallback_and_promptable_bbox(self) -> None:
        h, w = 96, 128
        frame = np.full((h, w, 3), (20, 30, 40), dtype=np.uint8)
        # Left bright subject and right bright subject
        cv2.circle(frame, (36, 48), 18, (230, 80, 60), -1)
        cv2.circle(frame, (96, 48), 18, (60, 210, 230), -1)

        backend = create_matting_backend("trimap_grabcut_fallback")
        prompt = TargetPrompt(bbox=(74, 24, 118, 72), track_id=7)
        alpha = backend.predict_alpha(frame, prompt=prompt)

        self.assertEqual(alpha.shape, (h, w))
        # Right target isolated; left unselected subject suppressed
        self.assertGreater(float(alpha[48, 96]), 0.7)
        self.assertLess(float(alpha[48, 36]), 0.2)

    def test_trimap_and_refine_matte_fills_holes_and_removes_islands(self) -> None:
        h, w = 80, 80
        rgb = np.full((h, w, 3), 20, dtype=np.uint8)
        cv2.rectangle(rgb, (20, 20), (60, 60), (200, 140, 120), -1)

        coarse = np.zeros((h, w), dtype=np.float32)
        coarse[20:60, 20:60] = 1.0
        # Inject an interior hole and a tiny detached island
        coarse[36:42, 36:42] = 0.0
        coarse[3:6, 3:6] = 1.0

        trimap, def_fg, unknown, def_bg = build_trimap(coarse, band_px=4)
        self.assertTrue(np.any(def_fg) and np.any(unknown) and np.any(def_bg))
        self.assertSetEqual(set(np.unique(trimap).tolist()), {0.0, 0.5, 1.0})

        refined = refine_matte(
            rgb,
            coarse,
            MatteRefineConfig(band_px=4, guided_radius=4, fill_holes=True, min_area_frac=0.01),
        )
        # Hole filled, tiny corner island removed
        self.assertGreater(float(refined[39, 39]), 0.9)
        self.assertLess(float(refined[4, 4]), 0.1)

    def test_decontamination_eliminates_bright_background_bleed(self) -> None:
        """A dark red subject composited over pure white has bright white bleed
        on its semi-transparent boundary; decontamination must recover dark red.
        """
        h, w = 64, 64
        fg_true = np.array([0.45, 0.04, 0.04], dtype=np.float32)
        bg_white = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        alpha = np.zeros((h, w), dtype=np.float32)
        cv2.circle(alpha, (32, 32), 18, 1.0, -1)
        alpha = cv2.GaussianBlur(alpha, (7, 7), sigmaX=1.6)

        # Observed contaminated image: alpha * fg + (1 - alpha) * white_bg
        observed = alpha[..., None] * fg_true + (1.0 - alpha[..., None]) * bg_white

        decontam = decontaminate_foreground(observed, alpha, fg_thresh=0.98, bg_thresh=0.02)

        boundary = (alpha > 0.1) & (alpha < 0.8)
        err_before = float(np.mean(np.linalg.norm(observed[boundary] - fg_true, axis=-1)))
        err_after = float(np.mean(np.linalg.norm(decontam[boundary] - fg_true, axis=-1)))

        self.assertGreater(err_before, 0.5)
        self.assertLess(err_after, 0.05)


if __name__ == "__main__":
    unittest.main()
