# Timeline Schema & DSP Parameter Reference

Timelines can be authored in JSON (`.json`) or YAML (`.yaml`/`.yml`).

## Top-Level Structure
| Section | Required | Purpose |
| --- | --- | --- |
| `project` | Yes | `name`, `sample_rate` (default `48000`), `channels` (`1` or `2`), `duration`, `seed`, `export_stems`, `export_mp3`, `mp3_bitrate` |
| `dialogue` | Yes | External `asset` path, `gain_db`, `highpass_hz`, `compression`, `deesser`, `pauses[]`, `sentences[]` |
| `scenes` | Yes | Chronological scene blocks with `id`, `start`, `end`, `ambience`, and per-stem `music` dB map |
| `music_stems` | No | Per-stem external `asset` or `procedural` type, `stereo_width`, `fade_in_ms`, `fade_out_ms`, `transition` |
| `events` | No | Time-positioned `foley`, `music_dropout`, `sub_bass`, and `stem_automation` events |
| `dynamic_eq` | No | `enabled`, `freq_low_hz` (`1500`), `freq_high_hz` (`4500`), `max_attenuation_db` (`3.5`), `attack_ms`, `release_ms`, `threshold_db`, `apply_to_ambience` |
| `mid_side` | No | `enabled`, `dialogue_width` (`0.0`), `sub_bass_width` (`0.0`), `ambience_width` (`1.25`), `music_width` (`1.20`), `master_width` (`1.0`) |
| `mastering` | No | `enabled`, `target_lufs` (`-14.0`), `max_true_peak_dbtp` (`-1.0`), `preserve_dynamics` |

## Key Event Types
- **`foley`**: `{ "type": "foley", "procedural": "relay_click" | "asset": "...", "time": 11.4, "gain_db": -16, "lowpass_hz": 8500, "pan": 0.3, "transient_boost": 0.4 }`
- **`music_dropout`**: `{ "type": "music_dropout", "time": 21.15, "duration": 2.35, "fade_ms": 40, "keep_ambience": true }`
- **`sub_bass`**: `{ "type": "sub_bass", "time": 21.9, "duration": 5.8, "frequency": 45.0, "gain_db": -14.5, "upper_harmonics": true }`
- **`stem_automation`**: `{ "type": "stem_automation", "stem": "motif", "time": 14.0, "duration": 3.0, "target_gain_db": null }`
