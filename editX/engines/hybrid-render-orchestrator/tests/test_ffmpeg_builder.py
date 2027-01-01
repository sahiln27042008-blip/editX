"""Tests for FFmpeg filter_complex builder: z-index, blend modes, audio, Rec.709, post_fx, dry-run."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from hybrid_render.cli import main as cli_main
from hybrid_render.ffmpeg_builder import build_ffmpeg_plan, resolve_video_codec
from hybrid_render.schema import TimelineManifest


class TestFFmpegBuilder(unittest.TestCase):
    def test_z_index_strict_ordering_across_pips_and_remotion(self) -> None:
        manifest = TimelineManifest.model_validate(
            {
                "project": {
                    "width": 1280,
                    "height": 720,
                    "fps": 30,
                    "output_path": "out.mp4",
                },
                "base_tracks": [
                    {"id": "b1", "src": "base.mp4", "in_sec": 0, "out_sec": 6}
                ],
                "pip_tracks": [
                    {
                        "id": "pip_top",
                        "src": "p1.mp4",
                        "rect": {"x": 10, "y": 10, "w": 200, "h": 100},
                        "start_sec": 0.5,
                        "end_sec": 4.0,
                        "z_index": 30,
                        "blend_mode": "normal",
                    },
                    {
                        "id": "pip_low",
                        "src": "p2.mp4",
                        "rect": {"x": 20, "y": 20, "w": 200, "h": 100},
                        "start_sec": 1.0,
                        "end_sec": 5.0,
                        "z_index": 5,
                        "blend_mode": "normal",
                    },
                ],
                "remotion_overlays": [
                    {
                        "id": "rem_mid",
                        "entry_point": "src/index.ts",
                        "composition_id": "Mid",
                        "start_sec": 1.0,
                        "duration_sec": 2.0,
                        "z_index": 15,
                        "alpha_format": "prores4444",
                    },
                    {
                        "id": "rem_highest",
                        "entry_point": "src/index.ts",
                        "composition_id": "Top",
                        "start_sec": 2.0,
                        "duration_sec": 2.0,
                        "z_index": 40,
                        "alpha_format": "vp9_alpha",
                    },
                ],
            }
        )

        plan = build_ffmpeg_plan(
            manifest=manifest,
            overlay_paths={
                "rem_mid": Path("/tmp/rem_mid.mov"),
                "rem_highest": Path("/tmp/rem_highest.webm"),
            },
            probe_nvenc=False,
        )

        self.assertEqual(
            plan.layer_order,
            [
                (5, "pip", "pip_low"),
                (15, "remotion", "rem_mid"),
                (30, "pip", "pip_top"),
                (40, "remotion", "rem_highest"),
            ],
        )
        # VP9 alpha input must carry explicit libvpx-vp9 decoder before -i
        cmd_str = " ".join(plan.command).replace("\\", "/")
        self.assertIn("-c:v libvpx-vp9 -i /tmp/rem_highest.webm", cmd_str)
        # Remotion overlays must use eof_action=pass
        self.assertIn("eof_action=pass", plan.filter_complex)

    def test_all_blend_modes_generate_expected_filters(self) -> None:
        for mode in ("normal", "screen", "multiply", "overlay"):
            manifest = TimelineManifest.model_validate(
                {
                    "project": {
                        "width": 640,
                        "height": 360,
                        "fps": 24,
                        "output_path": "out.mp4",
                    },
                    "base_tracks": [
                        {"id": "b1", "src": "base.mp4", "in_sec": 0, "out_sec": 3}
                    ],
                    "pip_tracks": [
                        {
                            "id": f"pip_{mode}",
                            "src": "pip.mp4",
                            "rect": {"x": 40, "y": 40, "w": 160, "h": 90},
                            "start_sec": 0.5,
                            "end_sec": 2.5,
                            "z_index": 10,
                            "blend_mode": mode,
                        }
                    ],
                }
            )
            plan = build_ffmpeg_plan(manifest, overlay_paths={}, probe_nvenc=False)
            if mode == "normal":
                self.assertNotIn("blend=all_mode=", plan.filter_complex)
                self.assertIn("overlay=x=40:y=40:eof_action=pass", plan.filter_complex)
            else:
                self.assertIn(f"blend=all_mode={mode}", plan.filter_complex)
                self.assertIn("crop=160:90:40:40", plan.filter_complex)

    def test_audio_master_vs_buses_and_jl_cut_offsets(self) -> None:
        # Master audio skips loudnorm by default and applies negative J/L offset via atrim
        m_master = TimelineManifest.model_validate(
            {
                "project": {"width": 640, "height": 360, "fps": 24, "output_path": "out.mp4"},
                "base_tracks": [{"id": "b1", "src": "b.mp4", "in_sec": 0, "out_sec": 4}],
                "audio": {"master_audio": "master.wav", "audio_offset_sec": -0.5},
            }
        )
        plan_master = build_ffmpeg_plan(m_master, {}, probe_nvenc=False)
        self.assertIn("atrim=start=0.5,asetpts=PTS-STARTPTS", plan_master.filter_complex)
        self.assertNotIn("loudnorm=", plan_master.filter_complex)

        # Buses mix with amix, apply positive offset via adelay, and run loudnorm
        m_buses = TimelineManifest.model_validate(
            {
                "project": {"width": 640, "height": 360, "fps": 24, "output_path": "out.mp4"},
                "base_tracks": [{"id": "b1", "src": "b.mp4", "in_sec": 0, "out_sec": 4}],
                "audio": {
                    "buses": {"voice": "v.wav", "sfx": "s.wav", "ambience": "a.wav"},
                    "audio_offset_sec": 0.25,
                },
            }
        )
        plan_buses = build_ffmpeg_plan(m_buses, {}, probe_nvenc=False)
        self.assertIn("amix=inputs=3", plan_buses.filter_complex)
        self.assertIn("adelay=250:all=1", plan_buses.filter_complex)
        self.assertIn("loudnorm=I=-14:TP=-1.0:LRA=11", plan_buses.filter_complex)

    def test_rec709_faststart_aspect_bars_and_post_fx_hook(self) -> None:
        m = TimelineManifest.model_validate(
            {
                "project": {
                    "width": 1280,
                    "height": 720,
                    "fps": 30,
                    "aspect_bars": {"ratio": 2.39, "color": "black"},
                    "output_path": "out.mp4",
                },
                "base_tracks": [{"id": "b1", "src": "b.mp4", "in_sec": 0, "out_sec": 2}],
                "post_fx": {"enabled": True, "ffmpeg_vf": "eq=contrast=1.05"},
            }
        )
        plan = build_ffmpeg_plan(m, {}, probe_nvenc=False)
        self.assertIn("drawbox=x=0:y=0:w=1280", plan.filter_complex)
        self.assertIn("eq=contrast=1.05[v_postfx]", plan.filter_complex)

        cmd = plan.command
        self.assertIn("-colorspace", cmd)
        self.assertEqual(cmd[cmd.index("-colorspace") + 1], "bt709")
        self.assertEqual(cmd[cmd.index("-color_primaries") + 1], "bt709")
        self.assertEqual(cmd[cmd.index("-color_trc") + 1], "bt709")
        self.assertEqual(cmd[cmd.index("-pix_fmt") + 1], "yuv420p")
        self.assertEqual(cmd[cmd.index("-movflags") + 1], "+faststart")

    def test_nvenc_graceful_fallback_without_gpu(self) -> None:
        codec, warning = resolve_video_codec("h264_nvenc", probe_nvenc=True)
        self.assertIn(codec, ("h264_nvenc", "libx264"))
        if codec == "libx264":
            self.assertIsNotNone(warning)

    def test_cli_dry_run_outputs_command_and_filtergraph(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path = Path(td) / "timeline.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "project": {
                            "width": 640,
                            "height": 360,
                            "fps": 24,
                            "output_path": "out.mp4",
                            "codec": "libx264",
                        },
                        "base_tracks": [
                            {"id": "b1", "src": "clip.mp4", "in_sec": 0, "out_sec": 2}
                        ],
                        "remotion_overlays": [
                            {
                                "id": "ov1",
                                "entry_point": "src/index.ts",
                                "composition_id": "Title",
                                "start_sec": 0.2,
                                "duration_sec": 1.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    ["render", str(manifest_path), "--dry-run", "--cache-dir", f"{td}/.cache"]
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("DRY RUN: FFmpeg Command", out)
            self.assertIn("DRY RUN: filter_complex", out)
            self.assertIn("-colorspace bt709", out)
            self.assertFalse((Path(td) / "out.mp4").exists())


if __name__ == "__main__":
    unittest.main()
