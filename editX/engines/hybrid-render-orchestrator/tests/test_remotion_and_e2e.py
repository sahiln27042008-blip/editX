"""Tests for --mock-remotion alpha overlay rendering, batch mode, frame locks, and E2E FFmpeg smoke render."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from hybrid_render.cache import OverlayCache
from hybrid_render.cli import main as cli_main
from hybrid_render.ffmpeg_builder import snap_to_frame
from hybrid_render.remotion_runner import (
    BATCH_SCRIPT_PATH,
    RemotionRunnerConfig,
    build_remotion_command,
    prepare_remotion_props,
    render_all_overlays,
    render_overlay,
)
from hybrid_render.schema import ProjectConfig, RemotionOverlay


def _ffprobe_json(media_path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(media_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def _generate_synthetic_video(path: Path, color: str, width: int, height: int, fps: int, dur: float) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:r={fps}:d={dur}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def _generate_synthetic_wav(path: Path, freq: int, dur: float, sample_rate: int = 48000) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate={sample_rate}:duration={dur}",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )


class TestRemotionAndEndToEnd(unittest.TestCase):
    def test_build_remotion_command_flags_and_injected_props(self) -> None:
        project = ProjectConfig(width=1920, height=1080, fps=30, output_path="out.mp4")
        ov = RemotionOverlay(
            id="callout",
            entry_point="remotion/src/index.ts",
            composition_id="Callout",
            props={"title": "It's locked"},
            start_sec=1.5,
            duration_sec=2.0,
            alpha_format="prores4444",
        )
        props = prepare_remotion_props(ov, project)
        self.assertEqual(props["durationInFrames"], 60)
        self.assertEqual(props["fps"], 30)
        self.assertEqual(props["title"], "It's locked")

        cmd = build_remotion_command(
            overlay=ov,
            project=project,
            props_file=Path("/tmp/props.json"),
            output_path=Path("/tmp/out.mov"),
            concurrency=4,
        )
        cmd_norm = [c.replace("\\", "/") for c in cmd]
        self.assertEqual(cmd_norm[:5], ["npx", "remotion", "render", "remotion/src/index.ts", "Callout"])
        self.assertIn("--props=/tmp/props.json", cmd_norm)
        self.assertIn("--frames=0-59", cmd)
        self.assertIn("--codec=prores", cmd)
        self.assertIn("--prores-profile=4444", cmd)
        self.assertIn("--pixel-format=yuva444p10le", cmd)
        self.assertIn("--image-format=png", cmd)
        self.assertIn("--concurrency=4", cmd)
        self.assertIn("--muted", cmd)

    def test_frame_snapping_prevents_subframe_drift(self) -> None:
        # At 24fps, 0.2s is 4.8 frames -> snaps to 5/24 = 0.208333...
        self.assertAlmostEqual(snap_to_frame(0.2, 24), 5 / 24, places=6)
        self.assertAlmostEqual(snap_to_frame(1.0, 30), 1.0, places=6)

    def test_batch_remotion_runs_single_node_invocation_for_multiple_misses(self) -> None:
        self.assertTrue(BATCH_SCRIPT_PATH.is_file())
        project = ProjectConfig(width=640, height=360, fps=30, output_path="out.mp4")
        overlays = [
            RemotionOverlay(
                id="ov_1",
                entry_point="remotion/src/index.ts",
                composition_id="Title",
                props={"text": "One"},
                start_sec=0.0,
                duration_sec=1.0,
                alpha_format="prores4444",
            ),
            RemotionOverlay(
                id="ov_2",
                entry_point="remotion/src/index.ts",
                composition_id="Badge",
                props={"text": "Two"},
                start_sec=1.0,
                duration_sec=1.5,
                alpha_format="vp9_alpha",
            ),
        ]

        captured_payloads: list[dict] = []

        def fake_subprocess_run(cmd, **kwargs):
            # Inspect the generated batch jobs JSON and create fake output files
            manifest_file = Path(cmd[2])
            payload = json.loads(manifest_file.read_text(encoding="utf-8"))
            captured_payloads.append(payload)
            for job in payload["jobs"]:
                Path(job["output_path"]).write_bytes(b"fake-alpha-video")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            cache = OverlayCache(Path(td) / ".render_cache")
            cfg = RemotionRunnerConfig(batch_remotion=True, concurrency=2)

            with patch("hybrid_render.remotion_runner.subprocess.run", side_effect=fake_subprocess_run) as mock_run:
                res1 = render_all_overlays(overlays, project, cache, cfg)
                # Only 1 Node subprocess call for both overlays!
                self.assertEqual(mock_run.call_count, 1)
                self.assertEqual(len(captured_payloads), 1)
                jobs = captured_payloads[0]["jobs"]
                self.assertEqual(len(jobs), 2)
                self.assertEqual(captured_payloads[0]["concurrency"], 2)
                self.assertEqual(jobs[0]["duration_in_frames"], 30)
                self.assertEqual(jobs[0]["props"]["durationInFrames"], 30)
                self.assertEqual(jobs[1]["duration_in_frames"], 45)
                self.assertEqual(jobs[1]["props"]["fps"], 30)
                self.assertFalse(res1["ov_1"].cache_hit)
                self.assertFalse(res1["ov_2"].cache_hit)
                self.assertTrue(res1["ov_1"].output_path.is_file())
                self.assertTrue(res1["ov_2"].output_path.is_file())

                # Second batch call must hit cache with 0 Node subprocess calls
                res2 = render_all_overlays(overlays, project, cache, cfg)
                self.assertEqual(mock_run.call_count, 1)
                self.assertTrue(res2["ov_1"].cache_hit)
                self.assertTrue(res2["ov_2"].cache_hit)

    def test_mock_remotion_generates_prores4444_and_vp9_alpha(self) -> None:
        project = ProjectConfig(width=320, height=180, fps=24, output_path="out.mp4")
        cfg = RemotionRunnerConfig(mock_remotion=True)

        with tempfile.TemporaryDirectory() as td:
            cache = OverlayCache(Path(td) / ".render_cache")

            ov_prores = RemotionOverlay(
                id="ov_prores",
                entry_point="src/index.ts",
                composition_id="AlphaProRes",
                start_sec=0.0,
                duration_sec=0.5,
                alpha_format="prores4444",
            )
            res_prores = render_overlay(ov_prores, project, cache, cfg)
            self.assertEqual(res_prores.output_path.suffix, ".mov")
            probe_prores = _ffprobe_json(res_prores.output_path)
            v_stream = next(s for s in probe_prores["streams"] if s["codec_type"] == "video")
            self.assertEqual(v_stream["codec_name"], "prores")
            self.assertIn(v_stream["pix_fmt"], ("yuva444p10le", "yuva444p12le"))
            self.assertEqual(int(v_stream["width"]), 320)
            self.assertEqual(int(v_stream["height"]), 180)
            self.assertEqual(int(v_stream["nb_frames"]), 12)

            ov_vp9 = RemotionOverlay(
                id="ov_vp9",
                entry_point="src/index.ts",
                composition_id="AlphaVP9",
                start_sec=0.0,
                duration_sec=0.5,
                alpha_format="vp9_alpha",
            )
            res_vp9 = render_overlay(ov_vp9, project, cache, cfg)
            self.assertEqual(res_vp9.output_path.suffix, ".webm")
            probe_vp9 = _ffprobe_json(res_vp9.output_path)
            v_vp9 = next(s for s in probe_vp9["streams"] if s["codec_type"] == "video")
            self.assertEqual(v_vp9["codec_name"], "vp9")
            self.assertEqual(int(v_vp9["width"]), 320)
            self.assertEqual(int(v_vp9["height"]), 180)

    def test_end_to_end_smoke_render_verified_with_ffprobe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_clip = root / "base.mp4"
            pip_clip = root / "pip.mp4"
            master_wav = root / "master.wav"
            out_mp4 = root / "output" / "final_smoke.mp4"
            cache_dir = root / ".render_cache"
            manifest_path = root / "timeline.json"

            _generate_synthetic_video(base_clip, color="navy", width=320, height=180, fps=24, dur=2.0)
            _generate_synthetic_video(pip_clip, color="orange", width=160, height=90, fps=24, dur=1.5)
            _generate_synthetic_wav(master_wav, freq=440, dur=2.0)

            manifest = {
                "project": {
                    "width": 640,
                    "height": 360,
                    "fps": 24,
                    "aspect_bars": {"ratio": 2.39, "color": "black"},
                    "output_path": str(out_mp4),
                    "codec": "libx264",
                    "preset": "ultrafast",
                },
                "base_tracks": [
                    {
                        "id": "scene_01",
                        "src": str(base_clip),
                        "in_sec": 0.0,
                        "out_sec": 2.0,
                        "timeline_start_sec": 0.0,
                        "camera_keyframes": {
                            "fps": 24,
                            "keyframes": [{"frame": 0, "x": 0.0, "y": 0.0, "zoom": 1.0}],
                        },
                    }
                ],
                "pip_tracks": [
                    {
                        "id": "pip_01",
                        "src": str(pip_clip),
                        "rect": {"x": 440, "y": 30, "w": 160, "h": 90},
                        "start_sec": 0.25,
                        "end_sec": 1.5,
                        "z_index": 10,
                        "blend_mode": "screen",
                    }
                ],
                "remotion_overlays": [
                    {
                        "id": "ov_prores",
                        "entry_point": "remotion/src/index.ts",
                        "composition_id": "TrackedBadge",
                        "props": {
                            "text": "Smoke Test",
                            "camera_keyframes": {
                                "fps": 24,
                                "keyframes": [{"frame": 0, "x": 0.0, "y": 0.0, "zoom": 1.0}],
                            },
                        },
                        "start_sec": 0.2,
                        "duration_sec": 1.0,
                        "z_index": 20,
                        "alpha_format": "prores4444",
                    },
                    {
                        "id": "ov_vp9",
                        "entry_point": "remotion/src/index.ts",
                        "composition_id": "LowerThird",
                        "props": {"label": "VP9 Alpha"},
                        "start_sec": 0.8,
                        "duration_sec": 1.0,
                        "z_index": 30,
                        "alpha_format": "vp9_alpha",
                    },
                ],
                "audio": {
                    "master_audio": str(master_wav),
                    "audio_offset_sec": 0.0,
                },
                "post_fx": {
                    "enabled": False,
                    "ffmpeg_vf": None,
                },
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            # 1. CLI validate
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli_main(["validate", str(manifest_path)]), 0)
            self.assertIn("VALID:", buf.getvalue())

            # 2. CLI plan before render -> 2 MISSES
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(
                    cli_main(["plan", str(manifest_path), "--cache-dir", str(cache_dir), "--json"]),
                    0,
                )
            plan_before = json.loads(buf.getvalue())
            self.assertEqual(plan_before["remotion_work"]["cache_hits"], 0)
            self.assertEqual(plan_before["remotion_work"]["cache_misses"], 2)

            # 3. CLI render --mock-remotion
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "render",
                        str(manifest_path),
                        "--cache-dir",
                        str(cache_dir),
                        "--mock-remotion",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_mp4.is_file())

            # 4. Verify rendered MP4 with ffprobe
            probe = _ffprobe_json(out_mp4)
            video_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
            audio_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
            self.assertEqual(len(video_streams), 1)
            self.assertEqual(len(audio_streams), 1)

            v = video_streams[0]
            self.assertEqual(int(v["width"]), 640)
            self.assertEqual(int(v["height"]), 360)
            self.assertEqual(v["r_frame_rate"], "24/1")
            self.assertEqual(v["pix_fmt"], "yuv420p")
            self.assertEqual(v["color_space"], "bt709")
            self.assertEqual(v["color_primaries"], "bt709")
            self.assertEqual(v["color_transfer"], "bt709")

            a = audio_streams[0]
            self.assertEqual(a["codec_name"], "aac")
            self.assertEqual(int(a["sample_rate"]), 48000)

            # 5. CLI plan after render -> 2 CACHE HITS
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(
                    cli_main(["plan", str(manifest_path), "--cache-dir", str(cache_dir), "--json"]),
                    0,
                )
            plan_after = json.loads(buf.getvalue())
            self.assertEqual(plan_after["remotion_work"]["cache_hits"], 2)
            self.assertEqual(plan_after["remotion_work"]["cache_misses"], 0)

            # 6. CLI clean-cache
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli_main(["clean-cache", "--cache-dir", str(cache_dir)]), 0)
            self.assertIn("removed", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
