"""Tests for Module 3: Bidirectional optical-flow anti-flicker temporal stabilizer."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from compositing_engine.temporal_stabilizer import stabilize_sequence


class TestTemporalStabilizer(unittest.TestCase):
    def test_reduces_flicker_without_smearing_moving_object(self) -> None:
        h, w = 80, 120
        rng = np.random.default_rng(123)

        # Static textured background + moving bright circle across 8 frames
        bg = rng.integers(30, 70, size=(h, w, 3), dtype=np.uint8)
        frames: list[np.ndarray] = []
        raw_mattes: list[np.ndarray] = []
        gt_centers: list[int] = []

        for t in range(8):
            cx = 28 + t * 8
            gt_centers.append(cx)
            fr = bg.copy()
            cv2.circle(fr, (cx, 40), 16, (235, 190, 90), -1)
            frames.append(fr)

            gt = np.zeros((h, w), dtype=np.float32)
            cv2.circle(gt, (cx, 40), 16, 1.0, -1)
            # Inject alternating edge chatter / noise on the static-ish boundary
            noise = rng.normal(0.0, 0.22, size=(h, w)).astype(np.float32)
            edge_zone = (cv2.dilate(gt, np.ones((5, 5), np.uint8)) - cv2.erode(gt, np.ones((5, 5), np.uint8))) > 0
            noisy = gt.copy()
            noisy[edge_zone] = np.clip(gt[edge_zone] + noise[edge_zone], 0.0, 1.0)
            # Add global random speckle flicker in background
            noisy = np.clip(noisy + rng.uniform(0.0, 0.18, size=(h, w)).astype(np.float32) * (t % 2), 0.0, 1.0)
            raw_mattes.append(noisy)

        stab_mattes = stabilize_sequence(frames, raw_mattes)

        # Measure frame-to-frame temporal difference in background & overall
        raw_diff = float(np.mean([np.mean(np.abs(raw_mattes[i] - raw_mattes[i - 1])) for i in range(1, len(raw_mattes))]))
        stab_diff = float(np.mean([np.mean(np.abs(stab_mattes[i] - stab_mattes[i - 1])) for i in range(1, len(stab_mattes))]))
        self.assertLess(stab_diff, raw_diff * 0.75)

        # Verify moving object is NOT smeared behind its current position on last frame
        last_cx = gt_centers[-1]
        self.assertGreater(float(stab_mattes[-1][40, last_cx]), 0.85)
        # Old position from frame 0 should be clean background, not ghosted
        self.assertLess(float(stab_mattes[-1][40, gt_centers[0]]), 0.25)


if __name__ == "__main__":
    unittest.main()
