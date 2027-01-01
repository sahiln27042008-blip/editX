## name: cinematic-audio-engine
description: Operating manual for `cinematic_audio_engine/` (`python -m cinematic_audio`). Use when cleaning/aligning dialogue narration, mixing multistem documentary music + room tone + micro-foley + sub-bass drones, applying dynamic vocal-band EQ carving and mid/side staging, or mastering broadcast-compliant `-14.0 LUFS` / `-1.0 dBTP` audio for `hybrid_render_orchestrator`.

# Cinematic Audio Engine (`cinematic_audio_engine/`) — Agent Operating Manual

Read this file first. **Do not read the full Python source files** unless editing DSP internals.

## 1. Scope & Pipeline Boundaries

* **Owns:** Dialogue intake & cleanup (HPF, soft-knee RMS compression, de-essing, pause insertion), `faster-whisper` forced word alignment, AudioHarness Layer 1 QA ingestion, Voice Director sidecar, multistem music automation (`drone`, `pulse`, `sub_bass`, `motif`, `air_texture`) with reveal `music_dropout`, dynamic EQ vocal carving (`1.5–4.5 kHz`), Mid/Side stereo staging, and EBU R128 broadcast mastering (`-14.0 LUFS`, `-1.0 dBTP`).

* **Does NOT own:** Peak-aligned event SFX synthesis/spatialization (`sfx_engine/`), video cuts/FFmpeg compositing (`hybrid_render_orchestrator/`), camera moves (`camera/`), or text/layouts (`text-engine/`, `scene-engine/`).

* **Downstream handoff:** Exports mastered `master.wav` / `master.mp3` (plus optional stems and `.report.json`) ready for `hybrid_render_orchestrator`'s `audio.master_audio` (with `normalize: false` so it is not double-normalized).

## 2. Primary CLI Commands

Run from `cinematic_audio_engine/` (or with `PYTHONPATH=cinematic_audio_engine`):

```
# 1. Validate timeline JSON/YAML and referenced assets
python3 -m cinematic_audio validate project.json [--skip-assets]

# 2. Render mastered WAV, MP3, stems, and EBU R128 QA report
python3 -m cinematic_audio render project.json -o outputs/master.wav [--stems-dir outputs/stems]

# 3. Analyze any WAV/MP3 for LUFS, true peak, stereo correlation, clipping
python3 -m cinematic_audio analyze outputs/master.wav

# 4. Forced word-level alignment (faster-whisper)
python3 -m cinematic_audio align --dialogue narration.wav --out words.json [--transcript script.txt]

# 5. Non-destructive AudioHarness QA + timestamp ingestion -> augmented project JSON
python3 -m cinematic_audio ingest-qa \
  --dialogue narration.wav \
  [--qa harness_qa.json] \
  [--timestamps words.json] \
  [--project project.json] \
  --out project.intake.json \
  --report intake_report.json

# 6. End-to-end live pipeline (harness + alignment + intake + master render)
python3 -m cinematic_audio live-run \
  --dialogue narration.wav \
  --harness path/to/harness.py \
  --project project.json \
  --out-dir outputs/live

```

## 3. Timeline JSON/YAML Schema (`docs/TIMELINE_SCHEMA.md`)

| Section | Required | Key Fields | 
| ----- | ----- | ----- | 
| `project` | Yes | `name`, `sample_rate` (`48000`), `channels` (`1|2`), `duration`, `seed`, `export_stems`, `export_mp3`, `mp3_bitrate` | 
| `dialogue` | Yes | `asset` (WAV/MP3 path), `gain_db`, `highpass_hz`, `compression`, `deesser`, `pauses[]`, `sentences[]` | 
| `scenes` | Yes | `[{ id, start, end, ambience, music: { drone, pulse, ... } }]` | 
| `music_stems` | No | Per-stem `asset` or `procedural`, `stereo_width`, `fade_in_ms`, `fade_out_ms`, `transition` | 
| `events` | No | `foley`, `music_dropout`, `sub_bass`, `stem_automation` (times in **seconds**, float) | 
| `dynamic_eq` | No | `enabled`, `freq_low_hz` (`1500`), `freq_high_hz` (`4500`), `max_attenuation_db` (`3.5`), `apply_to_ambience` | 
| `mid_side` | No | `enabled`, `dialogue_width` (`0.0`), `sub_bass_width` (`0.0`), `ambience_width` (`1.25`), `music_width` (`1.20`), `master_width` (`1.0`) | 
| `mastering` | No | `enabled`, `target_lufs` (`-14.0`), `max_true_peak_dbtp` (`-1.0`), `preserve_dynamics` | 

### Built-in Procedural Types

* **Room tones (`scenes[].ambience`):** `server_room`, `rooftop_wind`, `office_ventilation`, `distant_traffic`, `industrial_ambience`, `indoor_room_tone`, `electrical_hum`.

* **Micro-foley (`events[].procedural`):** `relay_click`, `paper_slide`, `switch_toggle`, `keys_jingle`, `soft_impact`, `mechanical_move`, `distant_siren`, `wind_sweep`.

## 4. Python API Quickstart

```
from cinematic_audio.engine import render_project
from cinematic_audio.dsp import analyze_audio_file
from cinematic_audio.alignment import run_forced_alignment
from cinematic_audio.intake_adapter import run_dialogue_intake
from cinematic_audio.live_pipeline import run_live_pipeline

report = render_project("examples/mumbai_vault/project_full.json", output_path="outputs/master.wav")
metrics = analyze_audio_file("outputs/master.wav")

```

## 5. Integration Rules & Gotchas

1. **Time units are SECONDS (`float`), not ms or frames:** `scenes[].start/end` and `events[].time/duration` use seconds (`11.4`), whereas `sfx_engine` uses `time_ms` and `scene-engine` uses `frame`.

2. **Pairing with `sfx_engine/`:** When `sfx_engine` renders `sfx_bus.wav` and `ambience_bus.wav`, either (a) pass `cinematic_audio_engine`'s dialogue+music stem + `sfx_bus.wav` + `ambience_bus.wav` into `hybrid_render_orchestrator`'s `audio.buses`, or (b) disable internal `scenes[].ambience` / `foley` here to avoid doubling room tone.

3. **Never double-normalize:** Mastered output already hits `-14.0 LUFS` / `-1.0 dBTP` (`0` clipped samples). Pass it to `hybrid_render_orchestrator` as `audio.master_audio` (which skips `loudnorm` by default).

4. **Source dialogue immutability:** `ingest-qa` and `render` never modify the input narration WAV in place; all outputs write to explicit `--out` / `--out-dir` paths.

5. **Dependencies:** Requires Python 3.10+, `ffmpeg`/`ffprobe`, `numpy`, `scipy`, `soundfile`, `PyYAML`, `jsonschema`; `align` / `live-run` additionally require `faster-whisper` (and `librosa` / `praat-parselmouth` for full QA).