"""Unit tests for all 6 Film-Level VFX modules (Gaps 1 through 6)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from compositing_engine.camera_3d import (
    project_mesh_shadow,
    project_world_anchor,
    solve_camera_trajectory,
)
from compositing_engine.hdri_env import estimate_360_hdri, hdri_to_sh_lighting
from compositing_engine.intrinsic_delight import decompose_intrinsic, delight_subject
from compositing_engine.neural_runtime import (
    MatAnyoneRunner,
    ProPainterRunner,
    VideoDepthAnythingRunner,
    detect_runtime_capabilities,
)
from compositing_engine.ocio_and_exr import (
    build_cryptomatte_layer,
    camera_log_to_acescg,
    camera_log_to_linear,
    extract_cryptomatte_mask,
    write_multichannel_aov,
)
from compositing_engine.optical_motion_blur import (
    apply_calibrated_lens_flare,
    vector_motion_blur_separated,
)


class TestFilmLevelAll6(unittest.TestCase):
    def test_gap1_neural_runners_and_temporal_propainter(self) -> None:
        caps = detect_runtime_capabilities()
        self.assertIn(caps.device, ("cpu", "cuda"))

        h, w = 64, 96
        # Striped background so temporal propagation proves real texture recovery
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        for x in range(0, w, 8):
            bg[:, x : x + 4] = (80, 110, 150)
            bg[:, x + 4 : x + 8] = (35, 45, 60)

        frames, masks = [], []
        for t in range(5):
            fr = bg.copy()
            cx = 20 + t * 14
            cv2.circle(fr, (cx, 32), 10, (240, 50, 40), -1)
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(m, (cx, 32), 11, 255, -1)
            frames.append(fr)
            masks.append(m)

        # ProPainter temporal inpainter removes moving red ball using neighbor frames
        inp = ProPainterRunner(neighbor_radius=2)
        cleaned = inp.inpaint_sequence(frames, masks)
        self.assertEqual(len(cleaned), 5)
        err = float(np.mean(np.abs(cleaned[2].astype(np.float32) - bg.astype(np.float32))))
        self.assertLess(err, 6.0)

        # MatAnyoneRunner propagates first-frame mask cleanly
        mat_runner = MatAnyoneRunner()
        m_seq = mat_runner.run_sequence(frames[:3], first_frame_mask=(masks[0] > 127).astype(np.float32))
        self.assertEqual(len(m_seq), 3)

        # VideoDepthAnythingRunner produces shot-calibrated depth
        d_runner = VideoDepthAnythingRunner()
        depths, meta = d_runner.run_sequence(frames[:3])
        self.assertEqual(len(depths), 3)
        self.assertEqual(meta["convention"], "255_near_0_far")

    def test_gap2_camera_3d_solve_and_nonplanar_mesh_shadow(self) -> None:
        h, w = 80, 100
        rng = np.random.default_rng(99)
        base = rng.integers(0, 255, size=(h, w + 20, 3), dtype=np.uint8)
        # Simulated camera pan across textured scene
        frames = [base[:, t * 3 : t * 3 + w, :].copy() for t in range(4)]

        poses = solve_camera_trajectory(frames, fov_x_deg=54.0)
        self.assertEqual(len(poses), 4)
        u, v, z = project_world_anchor((0.0, 0.0, 5.0), poses[0])
        self.assertAlmostEqual(u, w * 0.5, places=1)
        self.assertAlmostEqual(v, h * 0.5, places=1)
        self.assertAlmostEqual(z, 5.0, places=3)

        # Non-planar stepped terrain depth + foreground pillar casting ray-marched shadow
        scene_depth = np.full((h, w), 0.35, dtype=np.float32)
        scene_depth[55:, :] = 0.55  # elevated foreground curb/step
        fg_alpha = np.zeros((h, w), dtype=np.float32)
        fg_alpha[20:60, 48:62] = 1.0
        scene_depth[20:60, 48:62] = 0.78

        shadow = project_mesh_shadow(
            fg_alpha,
            scene_depth,
            light_dir_3d=(0.7, -0.4, 0.25),
            max_steps=28,
            step_px=2.0,
        )
        # Shadow cast to the left/down (-X, +Y) of the pillar onto the terrain
        self.assertGreater(float(shadow[45:65, 22:45, 3].mean()), 0.08)
        self.assertLess(float(shadow[0:10, 75:95, 3].mean()), 0.01)

    def test_gap3_intrinsic_delighting_flattens_baked_studio_gradient(self) -> None:
        h, w = 64, 64
        # Uniform terracotta albedo lit by a harsh left-to-right studio lighting gradient
        albedo_true = np.full((h, w, 3), (0.45, 0.22, 0.14), dtype=np.float32)
        grad = np.linspace(0.30, 1.35, w, dtype=np.float32)[None, :, None]
        baked = albedo_true * grad
        alpha = np.ones((h, w), dtype=np.float32)

        decomp = decompose_intrinsic(baked)
        delighted, _ = delight_subject(baked, alpha, delight_strength=0.9)

        # Left-to-right intensity ratio should drop dramatically after delighting
        ratio_before = float(baked[:, -8:].mean() / baked[:, :8].mean())
        ratio_after = float(delighted[:, -8:].mean() / delighted[:, :8].mean())
        self.assertGreater(ratio_before, 3.0)
        self.assertLess(ratio_after, ratio_before * 0.55)
        self.assertEqual(decomp.shading.shape, (h, w))

    def test_gap4_360_hdri_estimation_and_sh_integration(self) -> None:
        h, w = 64, 96
        plate = np.full((h, w, 3), (0.04, 0.06, 0.12), dtype=np.float32)
        plate[32:, :] = (0.08, 0.06, 0.04)
        cv2.circle(plate, (76, 16), 10, (1.8, 1.1, 0.35), -1)

        hdri = estimate_360_hdri(plate, env_width=128, env_height=64)
        self.assertEqual(hdri.shape, (64, 128, 3))
        # Both rear hemisphere (center u=64) and front hemisphere (edges u=0/127) carry positive energy
        self.assertGreater(float(hdri[:, 50:78].mean()), 0.03)
        self.assertGreater(float(hdri[:, :16].mean()), 0.01)

        sh = hdri_to_sh_lighting(hdri)
        self.assertEqual(sh.coeffs.shape, (9, 3))
        self.assertGreater(sh.key_dir[2], 0.0)

    def test_gap5_camera_log_cryptomatte_and_multichannel_aov(self) -> None:
        log_vals = np.linspace(0.1, 0.85, 32, dtype=np.float32).reshape(4, 8, 1)
        log_rgb = np.repeat(log_vals, 3, axis=-1)

        for space in ("arri_logc3", "arri_logc4", "sony_slog3", "apple_log", "red_log3g10"):
            lin = camera_log_to_linear(log_rgb, log_space=space)  # type: ignore[arg-type]
            ap1 = camera_log_to_acescg(log_rgb, log_space=space)  # type: ignore[arg-type]
            self.assertTrue(np.all(np.isfinite(lin)))
            self.assertTrue(np.all(np.isfinite(ap1)))
            # Strictly increasing with log code value
            self.assertGreater(float(lin[-1, -1, 0]), float(lin[0, 0, 0]))

        # Cryptomatte exact ID roundtrip with overlapping anti-aliased edges
        h, w = 48, 48
        m_speaker = np.zeros((h, w), dtype=np.float32)
        m_title = np.zeros((h, w), dtype=np.float32)
        m_speaker[10:38, 10:30] = 0.8
        m_title[10:38, 22:42] = 0.4

        crypto, manifest = build_cryptomatte_layer({"speaker": m_speaker, "title": m_title})
        self.assertIn("speaker", manifest)
        self.assertIn("title", manifest)
        rec_speaker = extract_cryptomatte_mask(crypto, "speaker")
        rec_title = extract_cryptomatte_mask(crypto, "title")
        np.testing.assert_allclose(rec_speaker, m_speaker, atol=1e-5)
        np.testing.assert_allclose(rec_title, m_title, atol=1e-5)

        with tempfile.TemporaryDirectory() as td:
            mpath = write_multichannel_aov(
                td,
                beauty_rgba=np.ones((h, w, 4), dtype=np.float32),
                depth_z=np.full((h, w), 0.5, dtype=np.float32),
                velocity_xy=np.zeros((h, w, 2), dtype=np.float32),
                normals_xyz=np.zeros((h, w, 3), dtype=np.float32),
                cryptomatte_aov=crypto,
                cryptomatte_manifest=manifest,
            )
            data = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertEqual(data["color_space"], "ACEScg")
            self.assertIn("crypto_object00", data["channels"])

    def test_gap6_separated_vector_motion_blur_and_calibrated_flare(self) -> None:
        h, w = 64, 96
        # Static checkered background + fast-moving red square foreground
        bg = np.full((h, w, 3), 0.05, dtype=np.float32)
        bg[:, 72:76] = 0.95  # crisp vertical white bar far from FG

        fg = np.full((h, w, 3), (0.8, 0.1, 0.1), dtype=np.float32)
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[20:44, 24:44] = 1.0

        flow_fg = np.zeros((h, w, 2), dtype=np.float32)
        flow_fg[..., 0] = 20.0  # fast horizontal FG motion
        flow_bg = np.zeros((h, w, 2), dtype=np.float32)  # static BG

        comp, fg_blur = vector_motion_blur_separated(
            fg, alpha, bg, flow_fg, flow_bg, shutter_angle_deg=180.0, samples=9
        )
        # FG edge is motion-blurred (gradual alpha falloff)
        self.assertGreater(float(fg_blur[32, 46, 3]), 0.05)
        self.assertLess(float(fg_blur[32, 46, 3]), 0.95)
        # Static BG white bar at x=72..76 remains razor-sharp (zero blur bleed from FG!)
        np.testing.assert_allclose(comp[32, 73], bg[32, 73], atol=1e-4)

        # Calibrated optical lens flare creates a conjugate ghost opposite a bright HDR sun
        hdr = np.zeros((h, w, 3), dtype=np.float32)
        cv2.circle(hdr, (78, 14), 6, (3.0, 2.2, 1.0), -1)  # top-right sun
        flared = apply_calibrated_lens_flare(hdr, threshold=0.9, ghost_strength=0.3)
        # Conjugate ghost must appear in bottom-left quadrant (around x=18, y=50)
        self.assertGreater(float(flared[44:56, 12:24].mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
