# `editX` Central CLI Quick Reference (`CLI_QUICKREF.md`)

Use **only** the central CLI below so you never waste context reading 11 engine directories.

## PowerShell Setup
```powershell
$env:PYTHONPATH = "c:\Users\dell\Desktop\editx\editX"
```

## Core Commands
| Task | Command |
|---|---|
| Probe hardware & deps | `python -m editx_runner capabilities` |
| Validate `spec.json` (no render) | `python -m editx_runner validate spec.json` |
| Render + atomic mux + QA gate | `python -m editx_runner run spec.json --out final.mp4` |
| Log a production scar | `python -m editx_runner scar --stage <stage> --issue "<what broke>" --fix "<fix>"` |
| Run root contract & unit tests | `python -m unittest discover -s editX\tests -v` |
| Build 3D master kit | `python -m props_3d_engine build-kit --out assets/fern_master_kit.blend` |
| Render declarative 3D shot | `python -m props_3d_engine render --spec scene_spec.json --backend auto --out-dir out/` |

## Minimal `spec.json` Schema (`spec_schema.py`)
```json
{
  "target_resolution": [1080, 1920],
  "fps": 30.0,
  "duration_sec": 15.0,
  "shots": [{ "source": "clip.mp4", "in_sec": 0.0, "out_sec": 5.0, "speed": 1.0, "camera_rig": "push_in", "subject_bbox": [240, 520, 840, 1520] }],
  "composites": [{ "shot_index": 0, "mode": "text_behind_subject", "eyebrow": "BUGATTI", "title": "TOURBILLON", "rim_color_rgb": [245, 197, 66], "light_wrap_strength": 0.30 }],
  "huds": [{ "start_sec": 1.0, "end_sec": 4.0, "label": "TOP SPEED", "value": "445 KM/H", "preferred_region": "bottom_left", "fade_sec": 0.15 }],
  "lookdev": { "preset": "fern_obsidian", "halation": 0.18, "promist": 0.12, "vignette": 0.22, "proxy_scale": 0.5, "lut_strength": 0.85, "fade_out_tail_sec": 0.35 },
  "audio": {
    "vo_path": "vo.wav",
    "foley_beds": [{ "id": "eng", "kind": "engine_v12_w16_rumble", "gain_db": -10.0, "start_ms": 0, "end_ms": 15000, "automation": [{ "time_ms": 0, "gain_db": -6, "pitch_semitones": -2 }, { "time_ms": 8000, "gain_db": 0, "pitch_semitones": 4 }] }],
    "target_lufs": -14.0
  },
  "max_workers": 4
}
```

## Available Built-In Values
- **`camera_rig`:** `static`, `push_in`, `pull_out`, `pan_left`, `pan_right`, `subtle_drift`
- **`foley_beds[].kind`:** `engine_v12_w16_rumble`, `highway_passby_doppler`, `mechanical_ticks`, `crowd_murmur`, `wav_loop`
- **`lookdev.preset`:** `fern_obsidian`, `amber_trailer`, `kodak_2383_doc` (and any preset in `lookdev_engine.PRESETS`)
- **`huds[].preferred_region`:** `top_left`, `top_right`, `bottom_left`, `bottom_right`, `center_top`

## Mandatory Outputs Written by `run`
- `final.mp4` (atomically renamed **only** after `ffprobe` verifies exact duration, exact frame count, and audio stream)
- `<out>_qa/qa_bundle.json` (pass/fail gates for `ffprobe`, `compositing`, `lookdev`, `vision`)
- `<out>_qa/qa_contact_sheet.jpg`, `before_after_preview.jpg`, `comp_qa_sheet.jpg`

## Exact Verified Direct Python Signatures (If Calling Engines Individually)
- `sfx_engine.generators.sub_impact`: `generate_sub_drop(intensity, duration_ms, sr, rng)` / `generate_impact(intensity, duration_ms, sr, rng)`
- `sfx_engine.generators.whoosh`: `generate_whoosh(intensity, duration_ms, sr, rng)`
- `sfx_engine.generators.riser`: `generate_riser(intensity, duration_ms, sr, rng)`
- `camera`: `from camera import apply_2d_camera` → `apply_2d_camera(img, out_w, out_h, scale=1.0, tx_frac=0.0, ty_frac=0.0, angle_deg=0.0)`
- `lookdev_engine.scopes_qa`: `audit_video(graded_video_path, out_dir, *, before_video_path=None, num_samples=12, preview_mode="split")`
- `lookdev_engine.color_science`: `lut, size = load_cube_lut(path)` (returns a `(lut, size)` tuple!)
- `hybrid_render.schema.TimelineManifest`: `base_tracks[]` requires `in_sec`, `out_sec`, `timeline_start_sec` (not `source_start_sec`/`source_end_sec`)

## Remotion Transparent Alpha Overlays (`editX/remotion/`)
```powershell
cd c:\Users\dell\Desktop\editx\editX\remotion
npm run typecheck
npm run compositions
npm run render:hero   # outputs out/hero.webm (VP9 yuva420p alpha, muted)
npm run render:hud    # outputs out/hud.webm (VP9 yuva420p alpha, muted)
```
