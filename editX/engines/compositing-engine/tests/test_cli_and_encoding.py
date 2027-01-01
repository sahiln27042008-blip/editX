"""End-to-end CLI & FFmpeg VP9 yuva420p alpha stream verification tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from compositing_engine.cli import main as cli_main
from compositing_engine.types import probe_video, read_video_frames, write_rgb_video


class TestCLIAndVP9Encoding(unittest.TestCase):
    def test_end_to_end_cli_pipeline_and_vp9_alpha_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            h, w, n_frames, fps = 64, 80, 4, 24.0

            # 1. Create synthetic RGB clip (moving subject over dark bg)
            frames = []
            for t in range(n_frames):
                fr = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
                cv2.circle(fr, (36 + t * 2, 32), 14, (220, 140, 80), -1)
                frames.append(fr)
            clip_mp4 = write_rgb_video(frames, root / "clip.mp4", fps=fps)

            # 2. Run `cutout` with cache, stabilize, decontaminate
            comp_out = root / "comp_out"
            cache_dir = root / ".comp_cache"
            rc = cli_main(
                [
                    "cutout",
                    "--video",
                    str(clip_mp4),
                    "--backend",
                    "onnx_cpu",
                    "--stabilize",
                    "--decontaminate",
                    "--cache-dir",
                    str(cache_dir),
                    "--out-dir",
                    str(comp_out),
                ]
            )
            self.assertEqual(rc, 0)
            fg_webm = comp_out / "foreground_alpha.webm"
            self.assertTrue(fg_webm.exists())
            self.assertTrue((comp_out / "matte_mask.mp4").exists())

            # Verify VP9 yuva420p alpha stream via ffprobe
            meta = probe_video(fg_webm)
            self.assertEqual(meta.pix_fmt, "yuva420p")
            self.assertTrue(meta.has_alpha)
            self.assertEqual(meta.frame_count, n_frames)

            # Verify RGBA readback preserves non-trivial alpha channel
            rgba_frames, _ = read_video_frames(fg_webm, as_rgba=True)
            self.assertEqual(len(rgba_frames), n_frames)
            self.assertEqual(rgba_frames[0].shape, (h, w, 4))
            self.assertGreater(int(rgba_frames[0][..., 3].max()), 200)
            self.assertLess(int(rgba_frames[0][..., 3].min()), 30)

            # Re-run `cutout` to verify cache hit
            rc_hit = cli_main(
                [
                    "cutout",
                    "--video",
                    str(clip_mp4),
                    "--backend",
                    "onnx_cpu",
                    "--stabilize",
                    "--decontaminate",
                    "--cache-dir",
                    str(cache_dir),
                    "--out-dir",
                    str(root / "comp_out_2"),
                ]
            )
            self.assertEqual(rc_hit, 0)
            self.assertTrue((root / "comp_out_2" / "foreground_alpha.webm").exists())

            # 3. Run `depth` and `z-slice`
            depth_mp4 = root / "depth_map.mp4"
            self.assertEqual(
                cli_main(
                    [
                        "depth",
                        "--video",
                        str(clip_mp4),
                        "--backend",
                        "depth_anything_v2_onnx",
                        "--guided-upsample",
                        "--out",
                        str(depth_mp4),
                    ]
                ),
                0,
            )
            self.assertTrue(depth_mp4.exists())

            slice_mp4 = root / "slice_matte.mp4"
            self.assertEqual(
                cli_main(
                    [
                        "z-slice",
                        "--depth",
                        str(depth_mp4),
                        "--z-min",
                        "0.45",
                        "--z-max",
                        "1.0",
                        "--falloff",
                        "0.08",
                        "--out",
                        str(slice_mp4),
                    ]
                ),
                0,
            )
            self.assertTrue(slice_mp4.exists())

            # 4. Run `relight`
            relight_out = root / "relight_out"
            self.assertEqual(
                cli_main(
                    [
                        "relight",
                        "--fg",
                        str(fg_webm),
                        "--bg",
                        str(clip_mp4),
                        "--depth",
                        str(depth_mp4),
                        "--wrap-px",
                        "6",
                        "--rim-angle",
                        "45",
                        "--rim-color",
                        "#F5C542",
                        "--out-dir",
                        str(relight_out),
                    ]
                ),
                0,
            )
            rim_webm = relight_out / "rim_light_alpha.webm"
            shadow_webm = relight_out / "contact_shadow_alpha.webm"
            self.assertTrue(rim_webm.exists())
            self.assertTrue(shadow_webm.exists())
            self.assertEqual(probe_video(rim_webm).pix_fmt, "yuva420p")

            # 5. Run `clean-plate`
            plate_png = root / "clean_plate.png"
            self.assertEqual(cli_main(["clean-plate", "--video", str(clip_mp4), "--out", str(plate_png)]), 0)
            self.assertTrue(plate_png.exists())

            # 6. Run `recipe-text-behind`
            recipe_json = root / "orchestrator_layers.json"
            self.assertEqual(
                cli_main(
                    [
                        "recipe-text-behind",
                        "--base",
                        str(clip_mp4),
                        "--fg",
                        str(fg_webm),
                        "--text",
                        "title_alpha.webm",
                        "--rim",
                        str(rim_webm),
                        "--shadow",
                        str(shadow_webm),
                        "--depth",
                        str(depth_mp4),
                        "--out",
                        str(recipe_json),
                    ]
                ),
                0,
            )
            recipe_data = json.loads(recipe_json.read_text(encoding="utf-8"))
            self.assertEqual([l["z_index"] for l in recipe_data["layers"]], [0, 20, 25, 30, 35])

            # 7. Run `qa`
            qa_out = root / "qa_out"
            self.assertEqual(
                cli_main(
                    [
                        "qa",
                        "--rgb",
                        str(clip_mp4),
                        "--matte",
                        str(fg_webm),
                        "--depth",
                        str(depth_mp4),
                        "--out-dir",
                        str(qa_out),
                    ]
                ),
                0,
            )
            self.assertTrue((qa_out / "comp_qa_report.json").exists())
            self.assertTrue((qa_out / "comp_qa_sheet.jpg").exists())

            # 8. Run `chroma-key` on synthetic green-screen clip
            gs_frames = []
            for _ in range(n_frames):
                gs = np.full((h, w, 3), (20, 225, 30), dtype=np.uint8)
                cv2.circle(gs, (40, 32), 14, (205, 145, 115), -1)
                gs_frames.append(gs)
            gs_mp4 = write_rgb_video(gs_frames, root / "green.mp4", fps=fps)
            gs_out = root / "gs_alpha.webm"
            self.assertEqual(
                cli_main(
                    [
                        "chroma-key",
                        "--video",
                        str(gs_mp4),
                        "--color",
                        "green",
                        "--despill",
                        "average",
                        "--out",
                        str(gs_out),
                    ]
                ),
                0,
            )
            self.assertEqual(probe_video(gs_out).pix_fmt, "yuva420p")


if __name__ == "__main__":
    unittest.main()
