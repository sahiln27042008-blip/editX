"""Tests for Module 1: Linear-light premultiplied compositing core."""

from __future__ import annotations

import unittest

import numpy as np

from compositing_engine.color_math import (
    BLEND_OPS,
    composite,
    over,
    premultiply,
    to_linear,
    to_rec709,
    to_srgb,
    unpremultiply,
)


class TestColorMath(unittest.TestCase):
    def test_srgb_and_rec709_roundtrip(self) -> None:
        vals = np.linspace(0.0, 1.0, 256, dtype=np.float32).reshape(16, 16, 1)
        rgb = np.repeat(vals, 3, axis=-1)

        srgb_rt = to_srgb(to_linear(rgb, space="srgb"))
        self.assertLess(float(np.max(np.abs(srgb_rt - rgb))), 1e-5)

        rec_rt = to_rec709(to_linear(rgb, space="rec709"))
        self.assertLess(float(np.max(np.abs(rec_rt - rgb))), 1e-5)

    def test_premultiply_unpremultiply_safe_zero_alpha(self) -> None:
        rgb = np.full((8, 8, 3), 0.75, dtype=np.float32)
        alpha = np.zeros((8, 8), dtype=np.float32)
        alpha[:4, :] = 0.5
        alpha[4:6, :] = 1.0

        pm = premultiply(rgb, alpha)
        self.assertEqual(pm.shape, (8, 8, 4))
        recovered = unpremultiply(pm[..., :3], pm[..., 3], eps=1e-5)
        self.assertFalse(np.any(np.isnan(recovered)))
        np.testing.assert_allclose(recovered[:6], 0.75, atol=1e-5)
        np.testing.assert_allclose(recovered[6:], 0.0, atol=1e-6)

    def test_linear_over_prevents_srgb_dark_ring(self) -> None:
        """Compositing linear white (1.0) at 50% alpha over black (0.0) yields
        linear 0.5 -> sRGB ~0.735, avoiding the dark 0.5 sRGB ring artifact.
        """
        fg_rgb_lin = np.ones((4, 4, 3), dtype=np.float32)
        bg_rgb_lin = np.zeros((4, 4, 3), dtype=np.float32)
        alpha = np.full((4, 4), 0.5, dtype=np.float32)
        ones = np.ones((4, 4), dtype=np.float32)

        comp_lin = over(premultiply(fg_rgb_lin, alpha), premultiply(bg_rgb_lin, ones))
        comp_srgb = to_srgb(comp_lin[..., :3])
        naive_srgb = 0.5 * 1.0 + 0.5 * 0.0  # 0.50 -> physically too dark!

        self.assertAlmostEqual(float(comp_lin[0, 0, 0]), 0.5, places=5)
        self.assertGreater(float(comp_srgb[0, 0, 0]), naive_srgb + 0.2)
        self.assertAlmostEqual(float(comp_srgb[0, 0, 0]), 0.7353569, places=4)

    def test_all_porter_duff_and_blend_operators_alpha_conservation(self) -> None:
        rng = np.random.default_rng(42)
        fg_rgb = rng.uniform(0.0, 1.0, size=(16, 16, 3)).astype(np.float32)
        bg_rgb = rng.uniform(0.0, 1.0, size=(16, 16, 3)).astype(np.float32)
        fg_a = rng.uniform(0.0, 1.0, size=(16, 16)).astype(np.float32)
        bg_a = rng.uniform(0.0, 1.0, size=(16, 16)).astype(np.float32)

        fg_pm = premultiply(fg_rgb, fg_a)
        bg_pm = premultiply(bg_rgb, bg_a)

        expected_union_a = fg_a + bg_a * (1.0 - fg_a)
        for mode in ("over", "under", "screen", "add", "multiply", "softlight"):
            out = composite(fg_pm, bg_pm, mode=mode)  # type: ignore[arg-type]
            np.testing.assert_allclose(out[..., 3], expected_union_a, atol=1e-5, err_msg=mode)

        out_in = composite(fg_pm, bg_pm, mode="in")
        np.testing.assert_allclose(out_in[..., 3], fg_a * bg_a, atol=1e-5)

        out_out = composite(fg_pm, bg_pm, mode="out")
        np.testing.assert_allclose(out_out[..., 3], fg_a * (1.0 - bg_a), atol=1e-5)
        self.assertEqual(len(BLEND_OPS), 8)


if __name__ == "__main__":
    unittest.main()
