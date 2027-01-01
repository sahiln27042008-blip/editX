---
name: sfx-engine
description: Deterministic, peak-aligned SFX and ambience bus renderer (v5.1.0) with 3D binaural/Doppler spatialization, 5.1 export, per-scene convolution reverb, 32-band spectral voice carving, OpenCV video spotting, semantic asset search, BS.1770-4 LUFS/dBTP QC auto-heal, split FX/Foley/BG stems, and a zero-dependency stdio MCP server. Use whenever adding sound design to videos or merging events from scene-engine/, camera/, or text-engine/.
---

# SFX Engine — Agent Skill & Runbook (v5.1.0)

You do **not** need to read the Python source files to use this engine. Follow the contracts and commands below directly.

## 1. Strict Pipeline Boundaries
- **Upstream (inputs only):** `scene-engine/`, `camera/`, `text-engine/` emit abstract JSON events (`type`, `time_ms`, `intensity`, `direction`, `distance`, optional `spatial_start`/`spatial_end`, `query`, `motif`). They never specify WAV filenames or dB math.
- **This Engine (`sfx_engine/`):** Resolves events, aligns peaks (`start_ms = event_ms - peak_offset_ms / pitch_ratio`), adds room IR reverb + distance EQ, applies 32-band spectral voice carving, enforces `< 90 Hz` mono-sub safety, carves pre-impact air pockets, applies narrative arc restraint, renders optional 5.1 + split stems, and runs BS.1770-4 QC auto-heal.
- **Downstream (`cinematic_audio_engine/`):** Consumes `sfx_bus.wav`, `ambience_bus.wav` (or `fx_stem.wav`, `foley_stem.wav`, `bg_stem.wav`), and `sfx_cue_sheet.json` for final dialogue/music balancing and mastering. **Leave `--normalize-lufs` off** unless you want standalone mastered stems.

## 2. Primary CLI Commands

```bash
# A. Merge decoupled upstream engine JSONs -> canonical sfx_timeline.json
python3 -m sfx_engine merge \
  --scene-events scene.json \
  --camera-events camera.json \
  --text-events text.json \
  --ambience-bed lyria_dark_drone \
  --acoustic-profile concrete_hall \
  --out sfx_timeline.json

# B. Auto-spot a raw video (.mp4/.mov) with OpenCV optical flow + scene cuts -> sfx_timeline.json
python3 -m sfx_engine spot \
  --video cut.mp4 \
  --ambience-bed dark_room \
  --acoustic-profile concrete_hall \
  --vlm-events optional_vlm_notes.json \
  --out spotted_timeline.json

# C. Render stems + spatial objects + cue sheet + BS.1770-4 QC report (with auto-heal)
python3 -m sfx_engine render \
  --timeline sfx_timeline.json \
  --out-dir out/sfx \
  --ambience-dir assets/ambience \
  --library assets/index.json \
  --voice path/to/voice.wav \
  --carve-mode spectral \
  --spatial-mode binaural_3d \
  --export-split-stems \
  --export-5-1 \
  --delivery-profile youtube_stereo

# D. Standalone QC audit (returns exit code 0 if pass, 2 if errors)
python3 -m sfx_engine audit --out-dir out/sfx --delivery-profile broadcast_film

# E. Index real WAV Foley assets (auto-computes duration_ms, peak_offset_ms, freq_band, tail_ms)
python3 -m sfx_engine index --wav-dir assets/wav --out assets/index.json

# F. Semantic search over indexed WAVs
python3 -m sfx_engine search --library assets/index.json --query "heavy ink stamp redact" --intensity 4

# G. Start zero-dependency stdio MCP server (see examples/mcp_config.json)
python3 -m sfx_engine mcp
```

## 3. MCP Tools (JSON-RPC 2.0 via `python3 -m sfx_engine mcp`)
1. `sfx_merge_events` — Merge `scene_events`, `camera_events`, `text_events` JSON into `out_timeline`.
2. `sfx_spot_video` — Optical-flow + scene-cut video spotting into `out_timeline`.
3. `sfx_render` — Full render (`timeline`, `out_dir`, optional `library`, `ambience_dir`, `ir_dir`, `voice`, `voice_vad`, `carve_mode`, `spatial_mode`, `export_5_1`, `export_split_stems`, `delivery_profile`, `auto_heal`).
4. `sfx_audit` — Run BS.1770-4 QC audit on `out_dir` and return `qc_report.json` with `issues[]` and `patches[]`.
5. `sfx_search` — Semantic retrieval over `assets/index.json`.
6. `sfx_index` — Auto-index `<category>/*.wav` into `assets/index.json`.

## 4. Exact Enum & Registry Cheat Sheet
- **Built-in `event.type` values:** `transition.whip`, `transition.glitch`, `text.reveal`, `text.tick`, `graphic.highlighter`, `graphic.redaction`, `camera.impact`, `camera.zoom_hit`, `reveal.tension`, `reveal.heartbeat`, `ui.blip`. (Unlisted events fall back cleanly by prefix or to `ui_click`.)
- **Compound impacts:** `camera.impact` and `camera.zoom_hit` with `intensity >= 4` automatically expand into `sub_drop` + `mid_punch` + `high_tail` counted as 1 logical impact in the polyphony cap.
- **`direction`:** `center` | `left` | `right` | `left_to_right` | `right_to_left`.
- **`distance`:** `near` (`-20 dB` send) | `mid` (`-12 dB` send) | `far` (`-5.5 dB` send + stronger HF rolloff).
- **`acoustic_profile`:** `tight_booth` | `office` | `concrete_hall` | `metallic_tunnel` | `outdoor_open` (or custom `<name>.wav` inside `--ir-dir`).
- **`ambience.bed`:** `dark_room` | `office_hum` | `rain` | `server_room` | `wind` (or custom `<name>.wav` inside `--ambience-dir`, e.g. `lyria_dark_drone`).
- **`delivery_profile`:** `youtube_stereo` (`-14.0 LUFS`, `-1.0 dBTP`) | `broadcast_film` (`-27.0 LKFS`, `-2.0 dBTP`).
- **`carve_mode`:** `spectral` (32-band STFT, default) | `bell` (2.2 kHz dip) | `off`.
- **`spatial_mode`:** `binaural_3d` (ITD/ILD + elevation + Doppler, default) | `stereo_2d`.

## 5. Minimal Valid `sfx_timeline.json`
```json
{
  "project_id": "ep01",
  "seed": 42,
  "duration_ms": 12000,
  "sample_rate": 48000,
  "narrative_arcs": [
    { "start_ms": 0, "end_ms": 4000, "act": "dialogue_intimate", "tension": 0.2 },
    { "start_ms": 4000, "end_ms": 12000, "act": "climax", "tension": 1.0 }
  ],
  "ambience": [
    { "start_ms": 0, "end_ms": 12000, "bed": "dark_room", "gain_db": -24.0, "crossfade_ms": 1800, "acoustic_profile": "concrete_hall" }
  ],
  "silence_windows": [
    { "start_ms": 7900, "end_ms": 8000, "depth_db": -36.0, "fade_ms": 12.0, "reason": "dramatic_pause" }
  ],
  "events": [
    { "id": "ev_01", "type": "reveal.tension", "time_ms": 8000, "intensity": 5, "pre_roll_ms": 950, "distance": "far" },
    { "id": "ev_02", "type": "camera.impact", "time_ms": 8000, "intensity": 5, "distance": "mid", "motif": "main_theme" },
    { "id": "ev_03", "type": "transition.whip", "time_ms": 5000, "intensity": 4, "direction": "left_to_right",
      "spatial_start": { "azimuth_deg": -75, "elevation_deg": 20, "distance_m": 6.0 },
      "spatial_end": { "azimuth_deg": 75, "elevation_deg": -10, "distance_m": 1.5 } }
  ]
}
```

## 6. Output Files Produced
- `sfx_bus.wav` (48 kHz / 24-bit stereo)
- `ambience_bus.wav` (48 kHz / 24-bit stereo)
- `sfx_bus_5_1.wav` (only with `--export-5-1`: 6-ch `L, R, C, LFE, Ls, Rs`)
- `fx_stem.wav`, `foley_stem.wav`, `bg_stem.wav` (only with `--export-split-stems`)
- `spatial_objects.json` (3D keyframe trajectories + Doppler ratios)
- `sfx_cue_sheet.json` (placed cues, suppressed events, motifs, peak/sub-correlation telemetry)
- `qc_report.json` (BS.1770-4 LUFS/LRA/dBTP, pass/fail, `issues[]`, `patches[]`, `applied_patches[]`, `llm_critic`)

## 7. Optional External Hooks
- **Local GPU Neural Foley:** `--neural-cmd "mmaudio --prompt '{prompt}' --dur {duration_s} --out '{out}'"` + `--neural-cache-dir assets/wav/cached` (automatically peak-indexed into `assets/index.json`).
- **Audio-LLM Mix Critic:** `--critic-cmd "python3 my_critic.py '{sfx_wav}' '{amb_wav}' '{cue_sheet}'"` (must print JSON `{verdict, summary, patches: [{action, target, value, reason}]}`).

## 8. Golden Rules for AI Callers
1. Always pass `seed` for deterministic bit-identical reruns.
2. Prefer semantic `query` + abstract `type` over referencing WAV paths.
3. Let `auto_heal` stay enabled; inspect `qc_report.json["passed"]` before handing stems to `cinematic_audio_engine/`.
4. Keep sub-bass mono-safe (enforced automatically `< 90 Hz`); never add manual stereo wideners on `sub_drop`.
5. Run `python3 -m unittest discover -s tests -v` after any modification.
