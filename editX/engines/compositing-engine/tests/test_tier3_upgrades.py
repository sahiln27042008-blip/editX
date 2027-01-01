"""Unit tests for Tier 3 upgrades: DIS/RAFT flow, additive keyer, optical matching, ProRes 4444 & 16-bit PNG."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from compositing_engine.color_math import premultiply, to_linear
from compositing_engine.keying import additive_key
from compositing_engine.model_registry import TIER3_MODEL_REGISTRY, resolve_cached_model
from compositing_engine.optical_match import (
    estimate_scene_lighting,
    match_edge_defocus,
    match_motion_blur,
    match_plate_grain,
)
from compositing_engine.temporal_stabilizer import (
    TemporalStabilizerConfig,
    create_flow_backend,
    stabilize_sequence,
)
from compositing_engine.types import probe_video, write_rgba_png16_sequence, write_rgba_video


class TestTier3Upgrades(unittest.TestCase):
    def test_dis_and_raft_flow_backends(self) -> None:
        h, w = 64, 80
        g1 = np.zeros((h, w), dtype=np.uint8)
        g2 = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(g1, (32, 32), 12, 220, -1)
        cv2.circle(g2, (38, 32), 12, 220, -1)

        for name in ("dis_cpu", "farneback_cpu", "raft_onnx", "raft_torch"):
            eng = create_flow_backend(name)  # type: ignore[arg-type]
            flow = eng.compute(g1, g2)
            self.assertEqual(flow.shape, (h, w, 2))
            # Positive horizontal displacement near moving circle
            self.assertGreater(float(flow[32, 32, 0]), 1.0)

        # Stabilize sequence with DIS default
        frames = [np.repeat(g1[..., None], 3, axis=-1), np.repeat(g2[..., None], 3, axis=-1)]
        mattes = [(g1 > 128).astype(np.float32), (g2 > 128).astype(np.float32)]
        out = stabilize_sequence(frames, mattes, TemporalStabilizerConfig(flow_backend="dis_cpu"))
        self.assertEqual(len(out), 2)
        self.assertGreater(float(out[1][32, 38]), 0.8)

    def test_additive_keyer_preserves_translucent_highlight(self) -> None:
        h, w = 48, 48
        clean_screen = np.full((h, w, 3), (20, 220, 25), dtype=np.uint8)
        # Add fine bright blonde hair/smoke wisp over green screen
        shot = clean_screen.copy()
        shot[20:28, 10:38] = (140, 235, 130)
        new_bg = np.full((h, w, 3), (30, 35, 45), dtype=np.uint8)

        comp_lin = additive_key(shot, clean_screen, new_bg, screen_color="green")
        bg_lin = to_linear(new_bg)
        # Translucent wisp region must brighten new_bg, while pure screen stays unchanged
        self.assertGreater(float(comp_lin[24, 24].mean()), float(bg_lin[24, 24].mean()) + 0.05)
        self.assertLess(float(np.abs(comp_lin[4, 4] - bg_lin[4, 4]).max()), 0.02)

    def test_optical_plate_matching_and_auto_lighting(self) -> None:
        h, w = 80, 96
        # Warm golden sunset light in top-right quadrant
        bg = np.full((h, w, 3), 0.04, dtype=np.float32)
        cv2.circle(bg, (78, 14), 12, (1.0, 0.72, 0.25), -1)
        est = estimate_scene_lighting(bg)
        # Top-right is azimuth in [0, 90] degrees, warm color (R > B)
        self.assertGreaterEqual(est.azimuth_deg, 0.0)
        self.assertLessEqual(est.azimuth_deg, 90.0)
        self.assertGreater(est.color_rgb[0], est.color_rgb[2])

        # Edge defocus softens out-of-focus foreground relative to sharp focus
        fg_rgb = np.zeros((h, w, 3), dtype=np.float32)
        fg_a = np.zeros((h, w), dtype=np.float32)
        fg_rgb[24:56, 32:64] = 0.8
        fg_a[24:56, 32:64] = 1.0
        pm = premultiply(fg_rgb, fg_a)
        far_depth = np.full((h, w), 0.1, dtype=np.float32)
        defocused = match_edge_defocus(pm, far_depth, focus_z=0.9, max_blur_px=4.0)
        # Edge gradient should be softer after defocus
        grad_before = float(np.abs(np.diff(pm[40, :, 3])).max())
        grad_after = float(np.abs(np.diff(defocused[40, :, 3])).max())
        self.assertLess(grad_after, grad_before * 0.7)

        # Directional motion blur along +X smears vertical edge horizontally
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[..., 0] = 14.0
        mblurred = match_motion_blur(pm, flow, shutter_angle_deg=180.0, samples=7)
        grad_mb = float(np.abs(np.diff(mblurred[40, :, 3])).max())
        self.assertLess(grad_mb, grad_before * 0.5)

        # Plate grain matching injects measurable grain on semi-transparent edge band
        rng = np.random.default_rng(7)
        noisy_plate = np.clip(0.3 + rng.normal(0.0, 0.02, size=(h, w, 3)).astype(np.float32), 0.0, 1.0)
        soft_a = cv2.GaussianBlur(fg_a, (7, 7), sigmaX=1.5)
        grained = match_plate_grain(fg_rgb, soft_a, noisy_plate, strength=1.0, seed=42)
        edge_mask = (soft_a > 0.2) & (soft_a < 0.8)
        self.assertGreater(float(np.std(grained[edge_mask] - fg_rgb[edge_mask])), 1e-4)

    def test_prores4444_and_16bit_png_and_model_registry(self) -> None:
        self.assertIn("matanyone", TIER3_MODEL_REGISTRY)
        self.assertIn("video_depth_anything", TIER3_MODEL_REGISTRY)
        self.assertIsNone(resolve_cached_model("nonexistent_model"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rgba_u8 = [np.full((32, 32, 4), (120, 180, 220, 200), dtype=np.uint8) for _ in range(3)]
            mov = write_rgba_video(rgba_u8, root / "master.mov", fps=24.0, codec="prores4444")
            meta = probe_video(mov)
            self.assertTrue(meta.has_alpha)
            self.assertTrue(meta.pix_fmt.startswith("yuva444p"))

            rgba_f = [np.full((16, 16, 4), 0.5, dtype=np.float32)]
            pngs = write_rgba_png16_sequence(rgba_f, root / "png16")
            self.assertEqual(len(pngs), 1)
            img16 = cv2.imread(str(pngs[0]), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(img16)
            assert img16 is not None
            self.assertEqual(img16.dtype, np.uint16)
            self.assertEqual(img16.shape, (16, 16, 4))


if __name__ == "__main__":
    unittest.main()
