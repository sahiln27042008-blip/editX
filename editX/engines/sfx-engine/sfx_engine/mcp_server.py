"""Tier 5 Zero-Dependency Stdio MCP Server (JSON-RPC 2.0) for AI agents & orchestrators.

Run via: `python -m sfx_engine mcp`
"""

from __future__ import annotations

import json
import sys
from typing import Any

from .critic import audit_render_dir
from .ingest import merge_engine_events
from .library import SfxLibrary, index_wav_directory
from .pipeline import render_sfx_timeline
from .semantic import SemanticIndex
from .spotter import spot_video_to_timeline

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "sfx_merge_events",
        "description": "Merge decoupled scene-engine/, camera/, and text-engine/ JSON event files into one sfx_timeline.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "out_timeline": {"type": "string"},
                "project_id": {"type": "string"},
                "duration_ms": {"type": "number"},
                "scene_events": {"type": "string"},
                "camera_events": {"type": "string"},
                "text_events": {"type": "string"},
                "ambience_bed": {"type": "string"},
                "acoustic_profile": {"type": "string"},
            },
            "required": ["out_timeline"],
        },
    },
    {
        "name": "sfx_spot_video",
        "description": "Analyze a rendered video (.mp4/.mov) via optical flow & scene cuts and emit sfx_timeline.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "video": {"type": "string"},
                "out_timeline": {"type": "string"},
                "ambience_bed": {"type": "string"},
                "acoustic_profile": {"type": "string"},
                "vlm_events": {"type": "string"},
                "seed": {"type": "integer"},
            },
            "required": ["video", "out_timeline"],
        },
    },
    {
        "name": "sfx_render",
        "description": "Render sfx_bus.wav, ambience_bus.wav, optional 5.1 & split FX/Foley/BG stems, cue sheet, and QC report.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeline": {"type": "string"},
                "out_dir": {"type": "string"},
                "library": {"type": "string"},
                "ambience_dir": {"type": "string"},
                "ir_dir": {"type": "string"},
                "voice": {"type": "string"},
                "voice_vad": {"type": "string"},
                "carve_mode": {"type": "string", "enum": ["spectral", "bell", "off"]},
                "spatial_mode": {"type": "string", "enum": ["binaural_3d", "stereo_2d"]},
                "export_5_1": {"type": "boolean"},
                "export_split_stems": {"type": "boolean"},
                "delivery_profile": {"type": "string", "enum": ["youtube_stereo", "broadcast_film"]},
                "auto_heal": {"type": "boolean"},
            },
            "required": ["timeline", "out_dir"],
        },
    },
    {
        "name": "sfx_audit",
        "description": "Run the AI Mix Critic QC audit on a rendered output directory and emit actionable JSON patches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "out_dir": {"type": "string"},
                "delivery_profile": {"type": "string", "enum": ["youtube_stereo", "broadcast_film"]},
            },
            "required": ["out_dir"],
        },
    },
    {
        "name": "sfx_search",
        "description": "Semantically search indexed SFX assets in assets/index.json by natural-language description.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "library": {"type": "string"},
                "query": {"type": "string"},
                "intensity": {"type": "integer"},
                "top_k": {"type": "integer"},
            },
            "required": ["library", "query"],
        },
    },
    {
        "name": "sfx_index",
        "description": "Scan <category>/*.wav files and auto-generate assets/index.json with peak offsets & frequency bands.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "wav_dir": {"type": "string"},
                "out": {"type": "string"},
            },
            "required": ["wav_dir", "out"],
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "sfx_merge_events":
        tl = merge_engine_events(
            out_timeline_path=args["out_timeline"],
            project_id=args.get("project_id", "merged_project"),
            duration_ms=args.get("duration_ms"),
            scene_events_path=args.get("scene_events"),
            camera_events_path=args.get("camera_events"),
            text_events_path=args.get("text_events"),
            ambience_bed=args.get("ambience_bed", "dark_room"),
            acoustic_profile=args.get("acoustic_profile", "concrete_hall"),
        )
        return {"status": "ok", "out_timeline": args["out_timeline"], "event_count": len(tl["events"])}

    if name == "sfx_spot_video":
        tl = spot_video_to_timeline(
            video_path=args["video"],
            out_timeline_path=args["out_timeline"],
            ambience_bed=args.get("ambience_bed", "dark_room"),
            acoustic_profile=args.get("acoustic_profile", "concrete_hall"),
            vlm_events_path=args.get("vlm_events"),
            seed=int(args.get("seed", 42)),
        )
        return {"status": "ok", "out_timeline": args["out_timeline"], "spotter_meta": tl["spotter_meta"]}

    if name == "sfx_render":
        cs = render_sfx_timeline(
            timeline_path=args["timeline"],
            out_dir=args["out_dir"],
            library_index_path=args.get("library"),
            ambience_wav_dir=args.get("ambience_dir"),
            ir_dir=args.get("ir_dir"),
            voice_wav_path=args.get("voice"),
            voice_vad_path=args.get("voice_vad"),
            carve_mode=args.get("carve_mode", "spectral"),
            spatial_mode=args.get("spatial_mode", "binaural_3d"),
            export_5_1=bool(args.get("export_5_1", False)),
            export_split_stems=bool(args.get("export_split_stems", False)),
            delivery_profile=args.get("delivery_profile", "youtube_stereo"),
            auto_heal=bool(args.get("auto_heal", True)),
        )
        return cs.to_dict()

    if name == "sfx_audit":
        rep = audit_render_dir(args["out_dir"], delivery_profile=args.get("delivery_profile", "youtube_stereo"))
        return rep.to_dict()

    if name == "sfx_search":
        lib = SfxLibrary(args["library"])
        idx = SemanticIndex([a for g in lib.by_category.values() for a in g])
        matches = idx.search(
            args["query"],
            target_intensity=int(args.get("intensity", 3)),
            top_k=int(args.get("top_k", 5)),
        )
        return {
            "matches": [
                {"id": m.asset.id, "category": m.asset.category, "score": m.score, "backend": m.backend}
                for m in matches
            ]
        }

    if name == "sfx_index":
        entries = index_wav_directory(args["wav_dir"], args["out"])
        return {"status": "ok", "indexed_count": len(entries), "index_path": args["out"]}

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_rpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Pure JSON-RPC 2.0 request handler (unit-testable without stdio pipes)."""
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "sfx-engine-mcp", "version": "5.1.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        arguments = dict(params.get("arguments") or {})
        try:
            payload = _dispatch_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    """Run blocking line-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0
