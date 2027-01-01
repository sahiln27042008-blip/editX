"""Unit tests for Tier 4 Cinema VFX modules: ACEScg, Deep Compositing, PBR Relighting & IBK."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from compositing_engine.aces_and_optics import (
    aces_filmic_tonemap,
    acescg_to_linear_srgb,
    apply_lens_distortion,
    linear_srgb_to_acescg,
    load_float32_plate,
    save_float32_plate,
)
from compositing_engine.color_math import premultiply
from compositing_engine.deep_comp import DeepSampleLayer, deep_flatten, deep_holdout
from compositing_engine.keying import ibk_key
from compositing_engine.pbr_relight import (
    estimate_sh_lighting,
    project_planar_shadow,
    relight_pbr_25d,
)


class TestTier4CinemaVFX(unittest.TestCase):
    def test_acescg_roundtrip_filmic_tonemap_lens_and_float32_io(self) -> None:
        rgb = np.array([[[0.5, 0.25, 0.1], [2.5, 1.8, 0.4]]], dtype=np.float32)
        ap1 = linear_srgb_to_acescg(rgb)
        rt = acescg_to_linear_srgb(ap1)
        np.testing.assert_allclose(rt, rgb, atol=1e-4)

        # Filmic tone map compresses HDR (>2.0) smoothly into [0, 1] without NaN or hard clip
        tm = aces_filmic_tonemap(ap1, input_is_acescg=True)
        self.assertTrue(np.all((tm >= 0.0) & (tm <= 1.0)))
        self.assertGreater(float(tm[0, 1, 0]), float(tm[0, 0, 0]))
        self.assertLess(float(tm[0, 1, 0]), 0.999)

        # Lens distortion + lateral CA
        plate = np.zeros((64, 64, 3), dtype=np.float32)
        cv2.rectangle(plate, (16, 16), (48, 48), (0.8, 0.8, 0.8), 2)
        dist = apply_lens_distortion(plate, k1=-0.12, chromatic_aberration_px=1.5)
        self.assertEqual(dist.shape, plate.shape)
        self.assertGreater(float(np.abs(dist[..., 0] - dist[..., 2]).max()), 0.05)

        # 32-bit float HDR plate save/load (EXR or NPZ fallback)
        with tempfile.TemporaryDirectory() as td:
            saved = save_float32_plate(rgb, Path(td) / "hdr_plate.exr")
            self.assertTrue(saved.exists())
            loaded = load_float32_plate(saved)
            np.testing.assert_allclose(loaded, rgb, atol=1e-4)

    def test_deep_volumetric_compositing_and_holdout(self) -> None:
        h, w = 32, 32
        # Volumetric fog slab spanning z=[0.2, 0.8] with opacity 0.75
        fog_rgba = premultiply(np.full((h, w, 3), (0.8, 0.5, 0.2), dtype=np.float32), np.full((h, w), 0.75, dtype=np.float32))
        fog_layer = DeepSampleLayer(
            name="vol_fog",
            rgba_premult=fog_rgba,
            z_front=np.full((h, w), 0.2, dtype=np.float32),
            z_back=np.full((h, w), 0.8, dtype=np.float32),
        )
        # Subject hard surface at z=0.5 (right in the middle of the fog!) on left half,
        # and far behind fog at z=0.95 on right half.
        subj_rgba = premultiply(np.full((h, w, 3), (0.05, 0.05, 0.9), dtype=np.float32), np.ones((h, w), dtype=np.float32))
        z_subj = np.full((h, w), 0.5, dtype=np.float32)
        z_subj[:, 16:] = 0.95
        subj_layer = DeepSampleLayer(name="subject", rgba_premult=subj_rgba, z_front=z_subj, z_back=z_subj)

        flat = deep_flatten([fog_layer, subj_layer])
        self.assertEqual(flat.shape, (h, w, 4))
        # Left half (z=0.5) has only HALF the fog in front of the blue subject;
        # Right half (z=0.95) has the ENTIRE fog slab in front -> much warmer/less blue!
        blue_left = float(flat[16, 8, 2])
        blue_right = float(flat[16, 24, 2])
        self.assertGreater(blue_left, blue_right * 1.4)

        # Deep holdout at z=0.5 clips fog to [0.2, 0.5], reducing its alpha cleanly
        clipped = deep_holdout(fog_layer, np.full((h, w), 0.5, dtype=np.float32))
        self.assertAlmostEqual(float(clipped.rgba_premult[0, 0, 3]), 0.5, places=2)

    def test_pbr_sh_ggx_sss_relighting_and_planar_shadow(self) -> None:
        h, w = 80, 80
        env = np.full((h, w, 3), 0.05, dtype=np.float32)
        cv2.circle(env, (66, 14), 10, (2.2, 1.4, 0.4), -1)  # HDR warm sun top-right

        lighting = estimate_sh_lighting(env)
        self.assertEqual(lighting.coeffs.shape, (9, 3))
        self.assertGreater(lighting.key_dir[0], 0.2)

        # Dome subject with depth
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        alpha = np.zeros((h, w), dtype=np.float32)
        cv2.circle(alpha, (40, 40), 22, 1.0, -1)
        alpha = cv2.GaussianBlur(alpha, (5, 5), sigmaX=1.2)
        depth = np.clip(1.0 - ((xx - 40.0) ** 2 + (yy - 40.0) ** 2) / (24.0 ** 2), 0.0, 1.0)
        albedo = np.full((h, w, 3), (0.18, 0.14, 0.12), dtype=np.float32)

        relit, spec_sss = relight_pbr_25d(albedo, alpha, depth, lighting, roughness=0.35, sss_strength=0.4)
        # Sun-facing upper-right dome pixels must be noticeably brighter than lower-left
        self.assertGreater(float(relit[28, 52].mean()), float(relit[52, 28].mean()) * 1.15)
        self.assertGreater(float(spec_sss[28, 52, :3].max()), 0.01)

        # 3D perspective planar shadow projects onto ground plane below subject
        box_a = np.zeros((h, w), dtype=np.float32)
        box_a[16:56, 30:50] = 1.0
        shadow = project_planar_shadow(box_a, light_dir_3d=(0.6, 0.7, 0.4), camera_pitch_deg=18.0)
        # Shadow cast below y=56 and shifted left (-X, opposite +X light)
        self.assertGreater(float(shadow[58:66, 18:40, 3].mean()), 0.1)
        self.assertLess(float(shadow[0:10, 0:10, 3].mean()), 0.01)

    def test_ibk_keyer_handles_uneven_vignetted_green_screen(self) -> None:
        h, w = 64, 64
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Heavily uneven green screen (dark on left, bright on right)
        grad = 0.25 + 0.65 * (xx / float(w))
        screen = np.stack([0.04 * grad, grad, 0.05 * grad], axis=-1).astype(np.float32)
        shot = screen.copy()
        # Reddish foreground subject in center
        cv2.circle(shot, (32, 32), 14, (0.65, 0.18, 0.14), -1)

        despilled, alpha, c_screen = ibk_key(shot, screen_color="green", is_linear=True)
        self.assertEqual(c_screen.shape, shot.shape)
        # Both dark-left and bright-right green screen keyed out cleanly; subject solid
        self.assertLess(float(alpha[32, 4]), 0.1)
        self.assertLess(float(alpha[32, 60]), 0.1)
        self.assertGreater(float(alpha[32, 32]), 0.95)
        self.assertLess(float(despilled[32, 32, 1]), 0.4)


if __name__ == "__main__":
    unittest.main()
