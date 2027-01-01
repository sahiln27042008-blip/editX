"""Command-line interface & MCP entrypoint for sfx_engine (Tier 5 / v5.0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .critic import audit_render_dir
from .ingest import merge_engine_events
from .library import SfxLibrary, index_wav_directory
from .mcp_server import serve_stdio
from .pipeline import render_sfx_timeline
from .semantic import SemanticIndex
from .spotter import spot_video_to_timeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sfx-engine",
        description="Tier 5 AI-callable SFX engine (CLI + stdio MCP) for scene-engine/, camera/, text-engine/, and cinematic_audio_engine/.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="Render stereo/5.1/split stems, spatial objects, cue sheet & QC report.")
    p_render.add_argument("--timeline", required=True)
    p_render.add_argument("--out-dir", required=True)
    p_render.add_argument("--library", default=None)
    p_render.add_argument("--registry", default=None)
    p_render.add_argument("--ambience-dir", default=None)
    p_render.add_argument("--ir-dir", default=None)
    p_render.add_argument("--voice", default=None)
    p_render.add_argument("--voice-vad", default=None)
    p_render.add_argument("--carve-mode", choices=["spectral", "bell", "off"], default="spectral")
    p_render.add_argument("--spatial-mode", choices=["binaural_3d", "stereo_2d"], default="binaural_3d")
    p_render.add_argument("--export-5-1", action="store_true")
    p_render.add_argument("--export-split-stems", action="store_true", help="Emit fx_stem.wav, foley_stem.wav, bg_stem.wav")
    p_render.add_argument("--delivery-profile", choices=["youtube_stereo", "broadcast_film"], default="youtube_stereo")
    p_render.add_argument("--normalize-lufs", action="store_true", help="Optionally normalize sfx_bus.wav toward profile LUFS/LKFS target")
    p_render.add_argument("--critic-cmd", default=None, help="Optional Audio-LLM critic CLI template ({sfx_wav}, {amb_wav}, {cue_sheet})")
    p_render.add_argument("--no-auto-heal", action="store_true")
    p_render.add_argument("--no-reverb", action="store_true")
    p_render.add_argument("--no-air-pockets", action="store_true")
    p_render.add_argument("--neural-cmd", default=None)
    p_render.add_argument("--neural-cache-dir", default=None)
    p_render.add_argument("--ceiling-db", type=float, default=None)

    p_merge = sub.add_parser("merge", help="Merge scene-engine/, camera/, and text-engine/ JSON events into sfx_timeline.json.")
    p_merge.add_argument("--out", required=True)
    p_merge.add_argument("--project-id", default="merged_project")
    p_merge.add_argument("--duration-ms", type=float, default=None)
    p_merge.add_argument("--scene-events", default=None)
    p_merge.add_argument("--camera-events", default=None)
    p_merge.add_argument("--text-events", default=None)
    p_merge.add_argument("--ambience-bed", default="dark_room")
    p_merge.add_argument("--acoustic-profile", default="concrete_hall")

    p_audit = sub.add_parser("audit", help="Run AI Mix Critic QC check and emit qc_report.json.")
    p_audit.add_argument("--out-dir", required=True)
    p_audit.add_argument("--delivery-profile", choices=["youtube_stereo", "broadcast_film"], default="youtube_stereo")
    p_audit.add_argument("--critic-cmd", default=None)

    p_spot = sub.add_parser("spot", help="Analyze video via optical flow & scene-cuts -> sfx_timeline.json.")
    p_spot.add_argument("--video", required=True)
    p_spot.add_argument("--out", required=True)
    p_spot.add_argument("--ambience-bed", default="dark_room")
    p_spot.add_argument("--acoustic-profile", default="concrete_hall")
    p_spot.add_argument("--vlm-events", default=None)
    p_spot.add_argument("--seed", type=int, default=42)

    p_search = sub.add_parser("search", help="Semantically search indexed SFX assets.")
    p_search.add_argument("--library", required=True)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--intensity", type=int, default=3)
    p_search.add_argument("--top-k", type=int, default=5)

    p_index = sub.add_parser("index", help="Scan WAVs and auto-generate assets/index.json.")
    p_index.add_argument("--wav-dir", required=True)
    p_index.add_argument("--out", required=True)

    sub.add_parser("mcp", help="Run zero-dependency JSON-RPC 2.0 stdio MCP server for AI agents.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "mcp":
        return serve_stdio()

    if args.command == "merge":
        tl = merge_engine_events(
            out_timeline_path=args.out,
            project_id=args.project_id,
            duration_ms=args.duration_ms,
            scene_events_path=args.scene_events,
            camera_events_path=args.camera_events,
            text_events_path=args.text_events,
            ambience_bed=args.ambience_bed,
            acoustic_profile=args.acoustic_profile,
        )
        print(json.dumps({"status": "ok", "version": "5.1.0", "out": str(Path(args.out).resolve()), "event_count": len(tl["events"]), "duration_ms": tl["duration_ms"]}, indent=2))
        return 0

    if args.command == "audit":
        from .critic import CommandAudioCriticBackend
        cb = CommandAudioCriticBackend(args.critic_cmd) if args.critic_cmd else None
        rep = audit_render_dir(args.out_dir, delivery_profile=args.delivery_profile, critic_backend=cb)
        rep.write_json(Path(args.out_dir) / "qc_report.json")
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.passed else 2

    if args.command == "render":
        cs = render_sfx_timeline(
            timeline_path=args.timeline,
            out_dir=args.out_dir,
            library_index_path=args.library,
            registry_path=args.registry,
            ambience_wav_dir=args.ambience_dir,
            ir_dir=args.ir_dir,
            voice_wav_path=args.voice,
            voice_vad_path=args.voice_vad,
            carve_mode=args.carve_mode,
            spatial_mode=args.spatial_mode,
            export_5_1=args.export_5_1,
            export_split_stems=args.export_split_stems,
            delivery_profile=args.delivery_profile,
            normalize_lufs=args.normalize_lufs,
            auto_heal=not args.no_auto_heal,
            critic_cmd=args.critic_cmd,
            enable_reverb=not args.no_reverb,
            enable_air_pockets=not args.no_air_pockets,
            neural_cmd=args.neural_cmd,
            neural_cache_dir=args.neural_cache_dir,
            ceiling_db=args.ceiling_db,
        )
        qc = json.loads((Path(args.out_dir) / "qc_report.json").read_text(encoding="utf-8"))
        print(json.dumps({"status": "ok", "version": "5.1.0", "out_dir": str(Path(args.out_dir).resolve()), "qc_passed": qc["passed"], "placed_cues": len(cs.placed_cues), "sfx_peak_dbfs": round(cs.sfx_peak_dbfs, 2), "sub_mono_correlation": cs.sub_mono_correlation, "split_stems_exported": args.export_split_stems, "surround_5_1_exported": args.export_5_1}, indent=2))
        return 0

    if args.command == "spot":
        tl = spot_video_to_timeline(args.video, out_timeline_path=args.out, ambience_bed=args.ambience_bed, acoustic_profile=args.acoustic_profile, vlm_events_path=args.vlm_events, seed=args.seed)
        print(json.dumps({"status": "ok", "version": "5.1.0", "out": str(Path(args.out).resolve()), "spotter_meta": tl["spotter_meta"]}, indent=2))
        return 0

    if args.command == "search":
        lib = SfxLibrary(args.library)
        idx = SemanticIndex([a for g in lib.by_category.values() for a in g])
        matches = idx.search(args.query, target_intensity=args.intensity, top_k=args.top_k)
        print(json.dumps([{"id": m.asset.id, "category": m.asset.category, "score": m.score, "backend": m.backend} for m in matches], indent=2))
        return 0

    if args.command == "index":
        entries = index_wav_directory(args.wav_dir, args.out)
        print(json.dumps({"status": "ok", "indexed_count": len(entries), "index_path": str(Path(args.out).resolve())}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
