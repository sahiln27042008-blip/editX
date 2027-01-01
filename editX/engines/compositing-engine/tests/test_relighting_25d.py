"""Tests for Module 7: Light wrap, depth-normal rim light, and contact shadow."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from compositing_engine.relighting_25d import (
    apply_light_wrap,
    generate_contact_shadow,
    generate_rim_light,
)


class TestRelighting25D(unittest.TestCase):
    def test_light_wrap_brightens_inner_edge_over_bright_bg(self) -> None:
        h, w = 80, 80
        fg_alpha = np.zeros((h, w), dtype=np.float32)
        cv2.circle(fg_alpha, (40, 40), 20, 1.0, -1)

        fg_dark = np.full((h, w, 3), 0.05, dtype=np.float32)
        bg_bright = np.full((h, w, 3), 1.0, dtype=np.float32)

        wrapped_fg, wrap_pass = apply_light_wrap(fg_dark, fg_alpha, bg_bright, wrap_px=6, strength=0.6)
        # Inner edge pixel (just inside r=20, at x=58, y=40) should be noticeably brighter than center (40, 40)
        edge_val = float(wrapped_fg[40, 58].mean())
        center_val = float(wrapped_fg[40, 40].mean())
        self.assertGreater(edge_val, center_val + 0.12)
        self.assertGreater(float(wrap_pass[40, 58, 3]), 0.1)

    def test_depth_normal_directional_rim_light(self) -> None:
        h, w = 96, 96
        fg_alpha = np.zeros((h, w), dtype=np.float32)
        cv2.circle(fg_alpha, (48, 48), 24, 1.0, -1)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        depth = np.clip(1.0 - ((xx - 48.0) ** 2 + (yy - 48.0) ** 2) / (26.0 ** 2), 0.0, 1.0)

        # Light from 0 degrees (+X right side)
        rim = generate_rim_light(
            fg_alpha,
            depth=depth,
            light_angle_deg=0.0,
            elevation_deg=20.0,
            rim_color_rgb=(245, 197, 66),
            rim_strength=1.0,
            rim_width_px=6,
        )
        right_edge_energy = float(rim[44:52, 68:73, 3].mean())
        left_edge_energy = float(rim[44:52, 23:28, 3].mean())
        self.assertGreater(right_edge_energy, left_edge_energy * 2.5)
        self.assertGreater(right_edge_energy, 0.15)

    def test_contact_shadow_projects_below_subject_feet(self) -> None:
        h, w = 96, 96
        fg_alpha = np.zeros((h, w), dtype=np.float32)
        cv2.rectangle(fg_alpha, (36, 20), (60, 68), 1.0, -1)

        shadow = generate_contact_shadow(
            fg_alpha,
            light_angle_deg=45.0,
            shadow_length_px=18,
            shadow_opacity=0.75,
            softness_px=8,
        )
        # Shadow alpha just below the feet (y=70..75, x=36..60) must be positive
        below_feet = float(shadow[70:76, 36:60, 3].mean())
        far_above = float(shadow[0:10, 0:20, 3].mean())
        self.assertGreater(below_feet, 0.15)
        self.assertLess(far_above, 0.01)


if __name__ == "__main__":
    unittest.main()
