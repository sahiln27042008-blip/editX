import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_bridge import (
    adapt_camera_events,
    adapt_camera_keyframes_for_orchestrator,
    adapt_scene_manifest,
    adapt_text_events,
    build_orchestrator_timeline,
)


def test_adapt_text_events_fixes_time_intensity_and_camera_split():
    raw = [
        {"timeMs": 1250, "frame": 38, "target": "sfx", "type": "pop", "intensity": 0.75, "nodeId": "h1"},
        {"timeMs": 1250, "frame": 38, "target": "camera", "type": "micro-shake", "intensity": 0.35, "nodeId": "h1"},
        {"timeMs": 2000, "frame": 60, "target": "sfx", "type": "tick", "intensity": 0.3, "nodeId": "h1"},
    ]
    res = adapt_text_events(raw)
    sfx = res["sfx_payload"]["events"]
    cam = res["camera_events"]
    assert len(sfx) == 2 and len(cam) == 1
    assert sfx[0]["time_ms"] == 1250.0
    assert sfx[0]["type"] == "text.reveal"
    assert sfx[0]["intensity"] == 4
    assert sfx[1]["type"] == "text.tick"
    assert sfx[1]["intensity"] == 2
    assert cam[0]["type"] == "micro-shake"


def test_adapt_scene_manifest_converts_cues_frames_and_tags():
    manifest = {
        "totalDurationInFrames": 300,
        "cues": [
            {"frame": 0, "kind": "scene_enter", "sceneId": "s1", "sourceId": "full_bleed"},
            {"frame": 45, "kind": "primitive_in", "sceneId": "s1", "sourceId": "highlighter_wipe", "tag": "highlighter"},
            {"frame": 90, "kind": "primitive_land", "sceneId": "s1", "sourceId": "redaction_bar"},
            {"frame": 120, "kind": "audio_pre_roll", "sceneId": "s2", "sourceId": "j_l_cut"},
            {"frame": 150, "kind": "transition_peak", "sceneId": "s2", "sourceId": "glitch_smash", "tag": "glitch"},
        ],
    }
    out = adapt_scene_manifest(manifest, fps=30.0)
    assert out["duration_ms"] == 10000.0
    assert len(out["events"]) == 4  # audio_pre_roll skipped
    assert out["events"][1]["time_ms"] == 1500.0
    assert out["events"][1]["type"] == "graphic.highlighter"
    assert out["events"][2]["type"] == "graphic.redaction"
    assert out["events"][3]["type"] == "transition.glitch"


def test_adapt_camera_keyframes_dual_compatible():
    kfs = [{"timeMs": 2000, "txFrac": 0.05, "tyFrac": -0.02, "scale": 1.12, "rollDeg": -0.5}]
    out = adapt_camera_keyframes_for_orchestrator(kfs, width=1920, height=1080, fps=30.0)
    kf = out["keyframes"][0]
    assert kf["frame"] == 60
    assert kf["txFrac"] == 0.05 and kf["x"] == 96.0
    assert kf["scale"] == 1.12 and kf["zoom"] == 1.12
    assert kf["rollDeg"] == -0.5 and kf["rotation"] == -0.5


def test_build_orchestrator_timeline_mutually_exclusive_audio():
    tl = build_orchestrator_timeline(
        output_path="out.mp4",
        width=1280,
        height=720,
        fps=30,
        base_tracks=[{"id": "b1", "src": "clip.mp4", "in_sec": 0.0, "out_sec": 5.0, "timeline_start_sec": 0.0}],
        buses={"voice": "v.wav", "sfx": "s.wav", "ambience": "a.wav"},
    )
    assert tl["audio"]["normalize"] is True
    assert "master_audio" not in tl["audio"]
