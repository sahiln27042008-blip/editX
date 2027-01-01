# AGENTS.md — sfx_engine Repository Guide

Read `SKILL.md` first for CLI commands, MCP tools, event enums, and JSON contracts. You rarely need to read individual Python files unless modifying internals.

## Quick Verification
```bash
python3 -m unittest discover -s tests -v
```

## Module Map (Open Only If Editing That Layer)
- `sfx_engine/schema.py` — Typed dataclasses (`SfxTimeline`, `TimelineEvent`, `AmbienceZone`, `SilenceWindow`, `CueSheet`).
- `sfx_engine/registry.py` — Event-type → category, cooldowns, polyphony caps, and compound-impact rules.
- `sfx_engine/library.py` — WAV metadata auto-indexer (`peak_offset_ms`, `freq_band`, `tail_ms`).
- `sfx_engine/selector.py` — Deterministic round-robin anti-repetition + micro-variation (`±1.5 st`, `±1.5 dB`, `±10%` filter).
- `sfx_engine/scheduler.py` — Peak alignment, riser pre-roll, distance EQ, Doppler/binaural, narrative restraint, air pockets.
- `sfx_engine/reverb.py` — Per-scene convolution reverb IRs (`tight_booth`, `office`, `concrete_hall`, `metallic_tunnel`, `outdoor_open`).
- `sfx_engine/spatial.py` — 3D `(az, el, dist)` trajectories, Doppler pitch shift, ITD/ILD binaural, 5.1 export.
- `sfx_engine/conductor.py` — Narrative act tension curves, clutter suppression, motif tracking.
- `sfx_engine/dsp.py` — 32-band STFT spectral voice carver, air pockets, zero-phase `< 90 Hz` mono-sub crossover, limiter.
- `sfx_engine/ambience.py` — Seamless room-tone loop beds + equal-power scene crossfades.
- `sfx_engine/spotter.py` — OpenCV scene-cut & Farneback optical-flow video spotter (`sfx-engine spot`).
- `sfx_engine/semantic.py` — TF-IDF + acoustic-descriptor search with CLAP embedding hook (`sfx-engine search`).
- `sfx_engine/cascade.py` — 3-tier resolution (indexed WAV → neural Foley cache → procedural DSP).
- `sfx_engine/stems.py` — FX/Foley/BG stem classifier + `youtube_stereo`/`broadcast_film` specs.
- `sfx_engine/critic.py` — BS.1770-4 K-weighted LUFS/LRA/True Peak meter + Audio-LLM critic hook.
- `sfx_engine/ingest.py` — Multi-engine JSON merger (`scene-engine/`, `camera/`, `text-engine/`).
- `sfx_engine/mcp_server.py` — Zero-dependency JSON-RPC 2.0 stdio MCP server (`sfx-engine mcp`).
- `sfx_engine/generators/` — Pure `numpy`/`scipy` fallback synths (sub, mid, high, whoosh, marker, riser, UI, glitch, heartbeat).
- `sfx_engine/pipeline.py` & `cli.py` — Orchestrator, auto-heal retry loop, and CLI entrypoint.

## Invariants (Do Not Break)
- Never apply `-14 LUFS` normalization by default; keep `--normalize-lufs` opt-in so `cinematic_audio_engine/` owns final mastering.
- Never let `sub_mono_correlation` drop below `0.95` on rendered buses.
- Keep all randomness derived from `seed` + `event_id` so reruns stay bit-identical.
