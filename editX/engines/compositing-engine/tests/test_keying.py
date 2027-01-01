"""Tests for Module 4: Broadcast core+edge chroma keying, luma/diff keying & despill."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from compositing_engine.color_math import to_linear
from compositing_engine.keying import ChromaKeyConfig, chroma_key, despill, difference_key, luma_key


class TestKeying(unittest.TestCase):
    def test_chroma_key_and_luma_preserving_despill(self) -> None:
        h, w = 80, 80
        # Pure green screen with a warm skin-toned circle that has green spill on its edge
        frame = np.full((h, w, 3), (20, 225, 30), dtype=np.uint8)
        alpha_gt = np.zeros((h, w), dtype=np.float32)
        cv2.circle(alpha_gt, (40, 40), 22, 1.0, -1)
        alpha_soft = cv2.GaussianBlur(alpha_gt, (7, 7), sigmaX=1.5)

        skin = np.array([210.0, 155.0, 125.0], dtype=np.float32)
        screen = np.array([20.0, 225.0, 30.0], dtype=np.float32)
        # Add realistic green bounce spill onto subject boundary
        spilled_skin = skin.copy()
        spilled_skin[1] = 210.0  # green spill bounce

        edge_band = ((alpha_soft > 0.2) & (alpha_soft < 0.99)).astype(np.float32)
        subj_rgb = skin * (1.0 - edge_band[..., None]) + spilled_skin * edge_band[..., None]
        comp = alpha_soft[..., None] * subj_rgb + (1.0 - alpha_soft[..., None]) * screen
        frame_u8 = np.rint(np.clip(comp, 0, 255)).astype(np.uint8)

        for method in ("average", "max_other", "blue_red_limit"):
            cfg = ChromaKeyConfig(
                screen_color="green",
                despill_method=method,  # type: ignore[arg-type]
                luma_preserve=1.0,
            )
            despilled_lin, alpha, core, edge = chroma_key(frame_u8, cfg)

            # Background keyed out cleanly; core interior solid 1.0
            self.assertLess(float(alpha[5, 5]), 0.05)
            self.assertGreater(float(core[40, 40]), 0.99)
            self.assertGreater(float(alpha[40, 40]), 0.99)

            # Measure green spill drop on spilled edge pixels
            orig_lin = to_linear(frame_u8)
            spilled_mask = edge_band > 0.5
            orig_green_excess = float(
                np.mean(
                    np.maximum(
                        0.0,
                        orig_lin[spilled_mask, 1]
                        - 0.5 * (orig_lin[spilled_mask, 0] + orig_lin[spilled_mask, 2]),
                    )
                )
            )
            desp_green_excess = float(
                np.mean(
                    np.maximum(
                        0.0,
                        despilled_lin[spilled_mask, 1]
                        - 0.5 * (despilled_lin[spilled_mask, 0] + despilled_lin[spilled_mask, 2]),
                    )
                )
            )
            self.assertLess(desp_green_excess, orig_green_excess * 0.25)

            # Verify Rec.709 luma is preserved within tolerance
            orig_y = (
                0.2126 * orig_lin[spilled_mask, 0]
                + 0.7152 * orig_lin[spilled_mask, 1]
                + 0.0722 * orig_lin[spilled_mask, 2]
            )
            new_y = (
                0.2126 * despilled_lin[spilled_mask, 0]
                + 0.7152 * despilled_lin[spilled_mask, 1]
                + 0.0722 * despilled_lin[spilled_mask, 2]
            )
            self.assertLess(float(np.mean(np.abs(new_y - orig_y))), 1e-3)

    def test_luma_key_and_difference_key(self) -> None:
        h, w = 64, 64
        fire = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.circle(fire, (32, 32), 14, (255, 190, 40), -1)
        a_luma = luma_key(fire, clip_black=0.05, clip_white=0.6)
        self.assertGreater(float(a_luma[32, 32]), 0.9)
        self.assertLess(float(a_luma[4, 4]), 0.05)

        clean = np.full((h, w, 3), (40, 50, 60), dtype=np.uint8)
        with_obj = clean.copy()
        cv2.rectangle(with_obj, (20, 20), (44, 44), (210, 60, 50), -1)
        a_diff = difference_key(with_obj, clean, threshold=0.1, softness=0.1)
        self.assertGreater(float(a_diff[32, 32]), 0.95)
        self.assertLess(float(a_diff[5, 5]), 0.05)


if __name__ == "__main__":
    unittest.main()
