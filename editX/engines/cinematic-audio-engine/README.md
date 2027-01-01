# Cinematic Documentary Audio Engine (`cinematic_audio`)

An independent, deterministic, timeline-driven multitrack audio production engine built in Python + NumPy/SciPy + FFmpeg for restrained, investigative documentary audio.

## Architecture & Subsystems
1. **Dialogue Processing (`dsp.py`)** — Accepts any externally generated narration WAV/MP3; applies optional high-pass filtering, gentle soft-knee RMS compression, split-band sibilance de-essing, per-sentence gain automation, and sample-accurate asymmetric pause insertion.
2. **Per-Scene Room Tone (`generators.py`, `engine.py`)** — Assigns distinct acoustic environments per scene (`server_room`, `rooftop_wind`, `office_ventilation`, `distant_traffic`, `industrial_ambience`, `indoor_room_tone`, `electrical_hum`) with 50 Hz Indian mains hum only where electrically appropriate, hard-cut (4 ms anti-click) or fade transitions, and fixed random seeds.
3. **Micro-Foley (`generators.py`, `engine.py`)** — Event-level tactile sounds (`relay_click`, `paper_slide`, `switch_toggle`, `keys_jingle`, `soft_impact`, `mechanical_move`, `distant_siren`, `wind_sweep`) with per-event EQ/LPF, attack/release envelope, optional transient shaping, and constant-power stereo panning.
4. **Sub-Bass & Pressure Drones (`generators.py`)** — Centered mono-compatible 40–55 Hz pressure drones with slow LFO movement and optional 2nd/3rd harmonics so tension remains audible on laptops and phone speakers.
5. **Multistem Music Engine (`engine.py`)** — Independently automates `drone`, `pulse`, `sub_bass`, `motif`, and `air_texture` stems at scene, sentence, and event level, supporting strategic complete `music_dropout` windows before reveals while optionally preserving room tone.
6. **Dynamic EQ Carving (`dsp.py`)** — Voice-activity envelope follower that smoothly attenuates competing music and ambience strictly in the configurable vocal presence band (`1.5–4.5 kHz`, default max `3.5 dB`) without volume pumping.
7. **Mid/Side Staging (`dsp.py`)** — Centers narration and sub-bass (`width=0.0`), widens ambience and music pads (`width=1.2–1.35`), and validates phase correlation, L/R balance, and mono-sum energy retention.
8. **Broadcast Mastering & EBU R128 QA (`dsp.py`)** — Two-pass linear loudness alignment (`-14.0 LUFS` target) + gentle lookahead true-peak ceiling (`-1.0 dBTP`) preserving macro-dynamics, exporting 24-bit WAV, deterministic MP3, independent stems, and a `.report.json` audit.

## Setup
Requires Python 3.10+ and `ffmpeg`/`ffprobe` on `PATH`.
```bash
pip install -r requirements.txt
```

## CLI Usage
Run from inside `cinematic_audio_engine/`:
```bash
# Validate timeline schema and referenced assets
python3 -m cinematic_audio validate examples/mumbai_vault/project_full.json

# Render mastered WAV, MP3, independent stems, and JSON loudness report
python3 -m cinematic_audio -v render examples/mumbai_vault/project_full.json -o outputs/demo_30s_full.wav

# Analyze any WAV/MP3 for EBU R128 loudness, true peak, clipping, and mono compatibility
python3 -m cinematic_audio analyze outputs/demo_30s_full.wav
```

## Automated Testing
```bash
python3 -m unittest discover -s tests -v
```
Runs 14 automated unit & integration tests covering schema validation, scene boundaries, foley timing, stem automation, pause/dropout behaviour, click-free transitions, dynamic EQ band isolation, Mid/Side width, mono compatibility, EBU R128 loudness/true-peak compliance, clipping detection, corrupt/missing assets, and bit-exact SHA-256 repeat-render determinism.
