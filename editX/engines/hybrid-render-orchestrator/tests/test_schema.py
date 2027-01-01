"""Tests for Pydantic v2 timeline.json schema validation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from hybrid_render.schema import (
    TimelineManifest,
    load_manifest,
    resolve_camera_keyframes_verbatim,
)


def _minimal_manifest() -> dict:
    return {
        "project": {
            "width": 1280,
            "height": 720,
            "fps": 30,
            "output_path": "out.mp4",
            "codec": "libx264",
        },
        "base_tracks": [
            {
                "id": "base_1",
                "src": "clip1.mp4",
                "in_sec": 0.0,
                "out_sec": 5.0,
                "timeline_start_sec": 0.0,
            }
        ],
    }


class TestSchemaValidation(unittest.TestCase):
    def test_minimal_valid_manifest(self) -> None:
        m = TimelineManifest.model_validate(_minimal_manifest())
        self.assertEqual(m.total_duration_sec, 5.0)
        self.assertFalse(m.post_fx.enabled)
        self.assertIsNone(m.post_fx.ffmpeg_vf)

    def test_example_manifest_validates(self) -> None:
        example = Path(__file__).resolve().parents[1] / "examples" / "timeline.json"
        m = load_manifest(example)
        self.assertEqual(m.project.width, 1920)
        self.assertEqual(m.project.height, 1080)
        self.assertEqual(len(m.base_tracks), 2)
        self.assertEqual(len(m.pip_tracks), 1)
        self.assertEqual(len(m.remotion_overlays), 2)
        self.assertFalse(m.audio.should_normalize)

    def test_odd_dimensions_rejected(self) -> None:
        data = _minimal_manifest()
        data["project"]["width"] = 1281
        with self.assertRaises(ValidationError):
            TimelineManifest.model_validate(data)

    def test_base_track_out_le_in_rejected(self) -> None:
        data = _minimal_manifest()
        data["base_tracks"][0]["in_sec"] = 5.0
        data["base_tracks"][0]["out_sec"] = 5.0
        with self.assertRaises(ValidationError):
            TimelineManifest.model_validate(data)

    def test_audio_master_and_buses_mutually_exclusive(self) -> None:
        data = _minimal_manifest()
        data["audio"] = {
            "master_audio": "master.wav",
            "buses": {"voice": "voice.wav"},
        }
        with self.assertRaises(ValidationError):
            TimelineManifest.model_validate(data)

    def test_audio_buses_default_loudnorm_enabled(self) -> None:
        data = _minimal_manifest()
        data["audio"] = {
            "buses": {"voice": "voice.wav", "sfx": "sfx.wav"},
            "audio_offset_sec": 0.2,
        }
        m = TimelineManifest.model_validate(data)
        self.assertTrue(m.audio.should_normalize)

    def test_invalid_blend_mode_rejected(self) -> None:
        data = _minimal_manifest()
        data["pip_tracks"] = [
            {
                "id": "pip_1",
                "src": "pip.mp4",
                "rect": {"x": 0, "y": 0, "w": 320, "h": 180},
                "start_sec": 0.0,
                "end_sec": 2.0,
                "z_index": 5,
                "blend_mode": "color_dodge",
            }
        ]
        with self.assertRaises(ValidationError):
            TimelineManifest.model_validate(data)

    def test_duplicate_ids_across_tracks_rejected(self) -> None:
        data = _minimal_manifest()
        data["pip_tracks"] = [
            {
                "id": "base_1",
                "src": "pip.mp4",
                "rect": {"x": 0, "y": 0, "w": 320, "h": 180},
                "start_sec": 0.0,
                "end_sec": 2.0,
            }
        ]
        with self.assertRaises(ValidationError):
            TimelineManifest.model_validate(data)

    def test_post_fx_enabled_requires_ffmpeg_vf(self) -> None:
        data = _minimal_manifest()
        data["post_fx"] = {"enabled": True, "ffmpeg_vf": None}
        with self.assertRaises(ValidationError):
            TimelineManifest.model_validate(data)

    def test_camera_keyframes_verbatim_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kf_path = Path(td) / "cam.json"
            payload = {"fps": 30, "keyframes": [{"frame": 0, "x": 1.0, "y": 2.0, "zoom": 1.1}]}
            kf_path.write_text(json.dumps(payload), encoding="utf-8")

            resolved = resolve_camera_keyframes_verbatim("cam.json", base_dir=Path(td))
            self.assertEqual(resolved, payload)
            self.assertEqual(resolve_camera_keyframes_verbatim(payload), payload)


if __name__ == "__main__":
    unittest.main()
