"""Comprehensive test suite for editX lookdev-engine.

Compatible with both `pytest` and `python3 -m unittest`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from lookdev_engine import (
    GLSLShaderBackend,
    apply_color_transform,
    apply_cube_lut,
    apply_film_grain,
    apply_halation,
    audit_frames,
    audit_video,
    build_above_lut_filtergraph,
    build_skin_matte,
    compile_cube_lut,
    composite_atmosphere_frame,
    emit_postfx_hook,
    get_preset,
    list_presets,
    load_cube_lut,
    match_frame_to_ref,
    normalize_frame,
    protect_skin_tones,
    soft_shoulder_rolloff,
    write_postfx_bundle,
)
from lookdev_engine.__main__ import main as cli_main


def _make_synthetic_video(path: Path, frames: int = 8, w: int = 160, h: int = 90, fps: int = 24) -> None:
    """Create a synthetic H.264/mp4v clip with sky, skin patch, and specular highlight."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    for i in range(frames):
        rgb = np.full((h, w, 3), [70, 95, 130], dtype=np.uint8)
        # Midtone skin patch (RGB ~ (215, 165, 130))
        rgb[25:65, 40:80] = [215, 165, 130]
        # Bright specular highlight
        rgb[10:25, 110:135] = [250, 250, 248]
        # Gentle motion bar so frames differ slightly
        x0 = (i * 5) % (w - 10)
        rgb[72:82, x0:x0 + 10] = [180, 140, 80]
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()


class TestLookdevEngine(unittest.TestCase):
    def test_presets_registered(self) -> None:
        expected = {
            "amber_trailer",
            "clean_rec709",
            "fern_obsidian",
            "forensic_cold",
            "kodak_2383_doc",
        }
        self.assertEqual(set(list_presets()), expected)

    def test_cube_lut_format_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.cube"
            p2 = Path(tmp) / "b.cube"
            compile_cube_lut("fern_obsidian", p1, size=17)
            compile_cube_lut("fern_obsidian", p2, size=17)

            t1 = p1.read_text(encoding="utf-8")
            t2 = p2.read_text(encoding="utf-8")
            self.assertEqual(t1, t2)
            self.assertIn("LUT_3D_SIZE 17", t1)
            self.assertIn("DOMAIN_MIN 0.0 0.0 0.0", t1)
            self.assertIn("DOMAIN_MAX 1.0 1.0 1.0", t1)

            lut, size = load_cube_lut(p1)
            self.assertEqual(size, 17)
            self.assertEqual(lut.shape, (17, 17, 17, 3))
            # Verify trilinear application works and stays in [0, 1]
            rng = np.random.default_rng(42)
            sample = rng.uniform(0.0, 1.0, (32, 32, 3)).astype(np.float32)
            out = apply_cube_lut(sample, lut)
            self.assertEqual(out.shape, sample.shape)
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)

    def test_normalize_highlight_rolloff(self) -> None:
        # Values above 0.85 should compress smoothly below 1.0 without clipping
        high = np.full((16, 16, 3), 0.99, dtype=np.float32)
        rolled = soft_shoulder_rolloff(high, knee=0.85, strength=0.8)
        self.assertLess(float(rolled.mean()), 0.96)
        self.assertGreater(float(rolled.mean()), 0.85)

        dark_rgb = np.full((32, 32, 3), [25, 35, 50], dtype=np.uint8)
        norm = normalize_frame(dark_rgb, auto_exp=True, white_balance=True)
        self.assertEqual(norm.dtype, np.float32)
        self.assertGreater(float(norm.mean()), float(dark_rgb.mean() / 255.0))

    def test_shot_matcher_reduces_delta_e(self) -> None:
        rng = np.random.default_rng(7)
        # Reference frame: warm balanced midtones with natural variance
        ref = np.clip(
            rng.normal(loc=[0.62, 0.50, 0.38], scale=[0.14, 0.12, 0.10], size=(64, 64, 3)),
            0.0,
            1.0,
        ).astype(np.float32)
        # Mismatched source clip: cold dark blue cast
        src = np.clip(
            rng.normal(loc=[0.22, 0.32, 0.56], scale=[0.08, 0.09, 0.12], size=(64, 64, 3)),
            0.0,
            1.0,
        ).astype(np.float32)

        def _mean_delta_e(a: np.ndarray, b: np.ndarray) -> float:
            la = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(axis=0)
            lb = cv2.cvtColor(b, cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(axis=0)
            return float(np.linalg.norm(la - lb))

        before_de = _mean_delta_e(src, ref)
        matched = match_frame_to_ref(src, ref, strength=0.85)
        after_de = _mean_delta_e(matched, ref)
        self.assertLess(after_de, before_de * 0.35)

    def test_skin_guard_preserves_hue_under_aggressive_grade(self) -> None:
        # Frame with a large natural skin-tone patch + blue-teal background
        norm = np.full((80, 80, 3), [0.15, 0.25, 0.35], dtype=np.float32)
        skin_rgb = np.array([0.82, 0.62, 0.48], dtype=np.float32)
        norm[15:65, 15:65] = skin_rgb

        matte = build_skin_matte(norm)
        self.assertGreater(float(matte[40, 40]), 0.6)
        self.assertLess(float(matte[5, 5]), 0.1)

        # Simulate an aggressive hostile green/orange grade
        unprotected = norm.copy()
        unprotected[15:65, 15:65] = [0.40, 0.78, 0.35]  # radioactive green face

        protected, _ = protect_skin_tones(norm, unprotected, skin_protection=0.80, matte=matte)

        def _hue_diff(a: np.ndarray, b: np.ndarray) -> float:
            ha = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)[40, 40, 0]
            hb = cv2.cvtColor(b, cv2.COLOR_RGB2HSV)[40, 40, 0]
            d = abs(float(ha) - float(hb))
            return min(d, 360.0 - d)

        diff_unprot = _hue_diff(norm, unprotected)
        diff_prot = _hue_diff(norm, protected)
        self.assertLess(diff_prot, diff_unprot * 0.30)

    def test_subtractive_film_density_darkens_saturated_chroma(self) -> None:
        preset_zero = get_preset("kodak_2383_doc")
        from dataclasses import replace

        p_no_density = replace(preset_zero, color_density=0.0)
        p_dense = replace(preset_zero, color_density=0.9)
        vivid = np.full((16, 16, 3), [0.95, 0.20, 0.15], dtype=np.float32)
        out_flat = apply_color_transform(vivid, p_no_density)
        out_dense = apply_color_transform(vivid, p_dense)
        self.assertLess(float(out_dense.mean()), float(out_flat.mean()))

    def test_grain_attenuated_in_blacks_and_whites(self) -> None:
        black = np.zeros((128, 128, 3), dtype=np.float32)
        mid = np.full((128, 128, 3), 0.5, dtype=np.float32)
        white = np.ones((128, 128, 3), dtype=np.float32)

        g_black = apply_film_grain(black, strength=0.5, frame_idx=1, seed=99)
        g_mid = apply_film_grain(mid, strength=0.5, frame_idx=1, seed=99)
        g_white = apply_film_grain(white, strength=0.5, frame_idx=1, seed=99)

        std_black = float(np.std(g_black - black))
        std_mid = float(np.std(g_mid - mid))
        std_white = float(np.std(g_white - white))

        self.assertLess(std_black, std_mid * 0.05)
        self.assertLess(std_white, std_mid * 0.05)
        self.assertGreater(std_mid, 0.005)

    def test_halation_red_orange_channel_dominance(self) -> None:
        img = np.zeros((64, 64, 3), dtype=np.float32)
        img[24:40, 24:40] = 1.0  # pure white highlight square
        out = apply_halation(img, strength=0.5, threshold=0.75, sigma_tight=3.5, sigma_wide=10.0)
        # Inspect ring outside square where original image was pure black
        halo_px = out[20, 32]
        r, g, b = float(halo_px[0]), float(halo_px[1]), float(halo_px[2])
        self.assertGreater(r, g)
        self.assertGreater(g, b)
        self.assertGreater(r, 0.02)

    def test_atmosphere_opacity_guardrail(self) -> None:
        base = np.full((32, 32, 3), 0.2, dtype=np.float32)
        ov = np.ones((32, 32, 3), dtype=np.float32)
        capped = composite_atmosphere_frame(base, ov, category="light_leak", opacity=0.95, enforce_guardrail=True)
        uncapped = composite_atmosphere_frame(base, ov, category="light_leak", opacity=0.95, enforce_guardrail=False)
        self.assertLess(float(capped.mean()), float(uncapped.mean()) * 0.5)

    def test_gpu_shader_fallback_runs_cleanly(self) -> None:
        backend = GLSLShaderBackend(lut_rgb=None, force_cpu=True)
        self.assertEqual(backend.active_backend, "cpu")
        frame = np.full((32, 32, 3), 0.5, dtype=np.float32)
        out = backend.process_frame(frame, grain=0.1, vignette=0.2)
        self.assertEqual(out.shape, frame.shape)
        backend.close()

    def test_postfx_hook_and_ffmpeg_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle = write_postfx_bundle("amber_trailer", tmp_path / "postfx", size=17)
            self.assertIn("ffmpeg_vf", bundle["post_fx"])
            self.assertTrue(bundle["post_fx"]["enabled"])
            self.assertTrue(Path(bundle["lut_path"]).exists())
            self.assertTrue(Path(bundle["post_fx_json"]).exists())

            fg = build_above_lut_filtergraph(bundle["lut_path"], micro_grain=0.02)
            self.assertIn("[graded][1:v]overlay", fg)

            if shutil.which("ffmpeg"):
                src = tmp_path / "src.mp4"
                dst = tmp_path / "dst.mp4"
                _make_synthetic_video(src, frames=4)
                vf = bundle["post_fx"]["ffmpeg_vf"]
                cmd = [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(src), "-vf", vf,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dst),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertTrue(dst.exists())
                self.assertGreater(dst.stat().st_size, 0)

    def test_scopes_qa_and_cli_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw = tmp_path / "raw.mp4"
            graded = tmp_path / "graded.mp4"
            qa_dir = tmp_path / "qa"
            _make_synthetic_video(raw, frames=6)

            rc = cli_main([
                "grade", "--video", str(raw), "--preset", "kodak_2383_doc",
                "--skin-protect", "0.7", "--halation", "0.2", "--grain", "0.15",
                "--out", str(graded),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(graded.exists())

            result = audit_video(graded, qa_dir, before_video_path=raw, num_samples=4)
            self.assertIn(result["status"], {"PASS", "WARN", "FAIL"})
            self.assertTrue(Path(result["report_path"]).exists())
            self.assertTrue(Path(result["preview_path"]).exists())

            data = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
            self.assertIn("summary", data)
            self.assertIn("skin_hue_drift_deg", data["summary"])
            self.assertIn("max_cut_delta_e", data["summary"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
