"""Automated verification suite for sfx_engine Tier 5 (v5.0): CLI + MCP + QC Critic + Split Stems."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from sfx_engine.critic import audit_render_dir
from sfx_engine.ingest import merge_engine_events
from sfx_engine.mcp_server import handle_rpc_message
from sfx_engine.pipeline import render_sfx_timeline
from sfx_engine.spotter import spot_video_to_timeline


class TestSfxEngineTier5(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parent.parent
        self.tier4_timeline = self.root / "examples" / "sample_tier4_timeline.json"
        self.sample_vad = self.root / "examples" / "sample_voice_vad.json"
        self.ambience_dir = self.root / "assets" / "ambience"
        self.sample_video = self.root / "examples" / "sample_cut.mp4"

    def test_multi_engine_merge_scene_camera_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            scene_p = tdir / "scene.json"
            cam_p = tdir / "camera.json"
            txt_p = tdir / "text.json"
            out_p = tdir / "merged_timeline.json"

            scene_p.write_text(json.dumps({"duration_ms": 6000, "events": [
                {"id": "ev_1", "type": "transition.whip", "time_ms": 1500, "direction": "left_to_right", "intensity": 3},
            ]}), encoding="utf-8")
            cam_p.write_text(json.dumps({"events": [
                {"id": "ev_1", "type": "camera.impact", "at_ms": 1500, "intensity": 5},
            ]}), encoding="utf-8")
            txt_p.write_text(json.dumps([
                {"id": "t_1", "type": "text.reveal", "time_ms": 2200, "intensity": 2},
            ]), encoding="utf-8")

            tl = merge_engine_events(
                out_timeline_path=out_p,
                project_id="multi_engine_demo",
                scene_events_path=scene_p,
                camera_events_path=cam_p,
                text_events_path=txt_p,
                ambience_bed="lyria_dark_drone",
                acoustic_profile="concrete_hall",
            )
            self.assertTrue(out_p.exists())
            self.assertEqual(len(tl["events"]), 3)
            # Duplicate id `ev_1` across scene & camera must be deduplicated cleanly
            ids = {e["id"] for e in tl["events"]}
            self.assertEqual(len(ids), 3)
            self.assertEqual(tl["duration_ms"], 6000.0)

    def test_split_stems_broadcast_qc_and_auto_heal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "t5_broadcast"
            cs = render_sfx_timeline(
                self.tier4_timeline,
                out,
                ambience_wav_dir=self.ambience_dir,
                voice_vad_path=self.sample_vad,
                export_5_1=True,
                export_split_stems=True,
                delivery_profile="broadcast_film",
                auto_heal=True,
            )
            for fname in ("sfx_bus.wav", "ambience_bus.wav", "sfx_bus_5_1.wav", "fx_stem.wav", "foley_stem.wav", "bg_stem.wav", "qc_report.json"):
                self.assertTrue((out / fname).exists(), f"Missing {fname}")

            qc = json.loads((out / "qc_report.json").read_text(encoding="utf-8"))
            self.assertEqual(qc["delivery_profile"], "broadcast_film")
            self.assertTrue(qc["passed"])
            # Broadcast ceiling <= -2.0 dBFS enforced automatically
            self.assertLessEqual(cs.sfx_peak_dbfs, -1.95)
            self.assertGreaterEqual(cs.sub_mono_correlation, 0.98)

    def test_mcp_jsonrpc_server_end_to_end(self) -> None:
        init = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init["result"]["serverInfo"]["name"], "sfx-engine-mcp")

        tools = handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {"sfx_merge_events", "sfx_spot_video", "sfx_render", "sfx_audit", "sfx_search", "sfx_index"},
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = str(Path(tmp) / "mcp_out")
            call_resp = handle_rpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "sfx_render",
                        "arguments": {
                            "timeline": str(self.tier4_timeline),
                            "out_dir": out_dir,
                            "ambience_dir": str(self.ambience_dir),
                            "export_split_stems": True,
                            "delivery_profile": "youtube_stereo",
                        },
                    },
                }
            )
            self.assertFalse(call_resp["result"]["isError"])
            payload = json.loads(call_resp["result"]["content"][0]["text"])
            self.assertEqual(payload["version"], "5.1.0")

            audit_resp = handle_rpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "sfx_audit", "arguments": {"out_dir": out_dir}},
                }
            )
            self.assertFalse(audit_resp["result"]["isError"])
            audit_payload = json.loads(audit_resp["result"]["content"][0]["text"])
            self.assertTrue(audit_payload["passed"])

    def test_video_spotter_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tl = spot_video_to_timeline(self.sample_video, Path(tmp) / "sp.json")
            self.assertIn(2000, {round(e["time_ms"]) for e in tl["events"]})
            self.assertIn(4500, {round(e["time_ms"]) for e in tl["events"]})


if __name__ == "__main__":
    unittest.main()
