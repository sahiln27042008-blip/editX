# sfx_engine (Tier 5 / v5.0 — AI-Native CLI + MCP)

Zero-DAW, AI-callable, peak-aligned SFX & ambience engine designed to plug directly into `scene-engine/`, `camera/`, `text-engine/`, and `cinematic_audio_engine/`—via CLI or stdio MCP.

## Tier 5 (v5.0) Capabilities

- **Zero-Dependency Stdio MCP Server** (`sfx_engine/mcp_server.py`, `python -m sfx_engine mcp`): Exposes 6 JSON-RPC 2.0 tools straight to AI agents/IDEs (`sfx_merge_events`, `sfx_spot_video`, `sfx_render`, `sfx_audit`, `sfx_search`, `sfx_index`). Drop `examples/mcp_config.json` into your agent host config.
- **Multi-Engine Event Merger** (`sfx_engine/ingest.py`, `sfx-engine merge`): Ingests independent JSON outputs from `--scene-events`, `--camera-events`, and `--text-events`, deduplicates IDs, normalizes `time_ms`/`at_ms`, sorts chronologically, and emits one canonical `sfx_timeline.json`.
- **Split Film Stems & Dual Delivery Specs** (`sfx_engine/stems.py`, `--export-split-stems`): Segregates `fx_stem.wav` (hard effects), `foley_stem.wav` (tactile UI/paper/stamp/heartbeat), and `bg_stem.wav` (ambience) with QC profiles for `youtube_stereo` (`-14 LUFS`, `-1.0 dBFS` ceiling) and `broadcast_film` (`-27 LKFS`, `-2.0 dBFS` ceiling).
- **Closed-Loop AI Mix Critic + Auto-Heal** (`sfx_engine/critic.py`, `sfx-engine audit`): Audits peaks, `< 90 Hz` sub mono-correlation, crest factor, asset repetition, and dead-tail silence, emitting `qc_report.json` with actionable JSON patches. `render` automatically runs one self-healing pass when needed.
- **All Tier 1–4 Capabilities Retained**: 3D `(azimuth, elevation, distance)` binaural + Doppler, 6-ch 5.1 `sfx_bus_5_1.wav` export, zero-phase `< 90 Hz` mono-sub bus, narrative arc restraint & motifs, OpenCV optical-flow spotter, semantic search + neural Foley auto-cache hook, per-scene convolution reverb worldizing, 32-band STFT spectral voice carving, pre-impact air pockets, and `lyria_dark_drone.wav`.

## Quick Start (CLI & MCP)

```bash
# 1. Merge decoupled upstream engine events -> sfx_timeline.json
python3 -m sfx_engine merge \
  --scene-events scene_events.json \
  --camera-events camera_events.json \
  --text-events text_events.json \
  --ambience-bed lyria_dark_drone \
  --out sfx_timeline.json

# 2. Render full Tier 5 package with split stems + 5.1 + QC auto-heal
python3 -m sfx_engine render \
  --timeline examples/sample_tier4_timeline.json \
  --ambience-dir assets/ambience \
  --voice-vad examples/sample_voice_vad.json \
  --export-split-stems \
  --export-5-1 \
  --delivery-profile broadcast_film \
  --out-dir out/tier5_demo

# 3. Start stdio MCP server for AI agent control
python3 -m sfx_engine mcp
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
