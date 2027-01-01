"""Tests for Module 6: Shot-normalized depth engine, Z-slicing & surface normals."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from compositing_engine.depth_engine import (
    depth_to_normals,
    estimate_shot_depth,
    guided_depth_upsample,
    slice_depth_band,
)
from compositing_engine.qa_audit import compute_depth_pump_score


class _SyntheticDepthBackend:
    """Deterministic test backend with controlled depth and optional outlier spike."""

    name = "synthetic_test"

    def __init__(self) -> None:
        self._idx = 0

    def predict_depth(self, frame_rgb: np.ndarray) -> np.ndarray:
        h, w = frame_rgb.shape[:2]
        # Background = 0.2, Foreground circle = 0.85
        d = np.full((h, w), 0.2, dtype=np.float32)
        cv2.circle(d, (w // 2, h // 2), min(h, w) // 4, 0.85, -1)
        # Inject tiny extreme outlier on frame 2 that would break per-frame min/max
        if self._idx == 2:
            d[0, 0] = 5.0
        self._idx += 1
        return d


class TestDepthEngine(unittest.TestCase):
    def test_shot_normalized_depth_prevents_pumping(self) -> None:
        h, w = 64, 64
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (32, 32), 16, (220, 180, 140), -1)
        frames = [frame.copy() for _ in range(5)]

        depths, cal = estimate_shot_depth(
            frames,
            backend=_SyntheticDepthBackend(),
            guided_upsample=True,
            temporal_stabilize=True,
        )
        self.assertEqual(cal.convention, "255_near_0_far")
        # Foreground center must be nearer (higher value) than background corner
        for d in depths:
            self.assertGreater(float(d[32, 32]), 0.85)
            self.assertLess(float(d[2, 2]), 0.15)

        pump = compute_depth_pump_score(depths)
        self.assertLess(pump, 0.03)

    def test_guided_upsample_and_z_slice_and_normals(self) -> None:
        h, w = 64, 64
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, 32:] = 240
        coarse = np.zeros((16, 16), dtype=np.float32)
        coarse[:, 8:] = 1.0

        up = guided_depth_upsample(rgb, coarse, radius=4, eps=1e-3)
        self.assertEqual(up.shape, (h, w))
        self.assertLess(float(up[32, 10]), 0.1)
        self.assertGreater(float(up[32, 54]), 0.9)

        # Z-slice gradient from 0.0 (left) to 1.0 (right)
        grad = np.broadcast_to(np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :], (h, w))
        band = slice_depth_band(grad, z_min=0.4, z_max=0.7, falloff=0.05)
        self.assertLess(float(band[0, 5]), 0.01)      # far below z_min
        self.assertGreater(float(band[0, 35]), 0.99)  # inside [0.4, 0.7]
        self.assertLess(float(band[0, 60]), 0.01)     # above z_max

        # Surface normals on a dome depth map
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dome = np.clip(1.0 - ((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (24.0 ** 2), 0.0, 1.0)
        normals = depth_to_normals(dome, strength=6.0)
        self.assertEqual(normals.shape, (h, w, 3))
        # Normals are unit length
        lengths = np.linalg.norm(normals, axis=-1)
        np.testing.assert_allclose(lengths, 1.0, atol=1e-4)
        # Right slope points +X, left slope points -X
        self.assertGreater(float(normals[32, 44, 0]), 0.1)
        self.assertLess(float(normals[32, 20, 0]), -0.1)


if __name__ == "__main__":
    unittest.main()
