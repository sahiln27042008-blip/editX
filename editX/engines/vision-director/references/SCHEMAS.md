# `vision-director` JSON Schema Contracts (`v0.5.0`)

Every upstream input consumed and downstream artifact emitted by `engines/vision-director/`.

---

## Upstream Inputs

### 1. `words.json` (from `cinematic-audio-engine`)
```json
[
  {"start": 0.00, "end": 0.38, "word": "Wide"},
  {"start": 0.39, "end": 0.82, "word": "stadium"},
  {"start": 0.83, "end": 1.35, "word": "flyover."}
]
```

### 2. `beats.json` (Script Beats)
```json
[
  {
    "id": "b1_establish",
    "start_sec": 0.0,
    "end_sec": 2.4,
    "text": "Wide sweeping aerial flyover of the stadium at dusk.",
    "required_shot_type": "aerial_flyover",
    "required_shot_size": "extreme_wide",
    "mood": "calm",
    "keywords": ["stadium", "aerial", "flyover"]
  }
]
```
- Optional fields: `required_shot_type`, `required_shot_size` (`extreme_wide | wide | medium | closeup | extreme_closeup`), `mood` (`calm | emotional | reflective | intense | hype | dramatic`), `keywords`.

### 3. `overlay_requests.json` (Overlay / HUD / Callout Requests)
```json
[
  {
    "id": "hud_score",
    "text": "90+4' STOPPAGE TIME WINNER",
    "start_sec": 0.2,
    "end_sec": 2.8,
    "kind": "hud",
    "min_font_px": 18,
    "max_font_px": 40,
    "max_width_frac": 0.70,
    "padding_px": 16,
    "zIndex": 10,
    "preferred_anchor": "auto",
    "anchor_to_track_id": 1,
    "allow_behind_subject": false
  }
]
```

### 4. `AudioBeatGrid` (Python / Optional Audio-First Cutting Input)
```json
{
  "beats_ms": [0, 500, 1000, 1500, 2000],
  "downbeats_ms": [0, 1460, 2940, 4480],
  "transients_ms": [1460, 2940],
  "room_tone_crossfade_sec": 0.35
}
```

---

## Downstream Outputs

### 5. `clip_index.json` (from `index`)
```json
{
  "version": "2.0-tier3",
  "clips_dir": "/abs/path/raw_clips",
  "file_hashes": {"/abs/path/raw_clips/clip1.mp4": "<sha256>"},
  "shots": [
    {
      "shot_id": "clip1_shot_000",
      "src": "/abs/path/raw_clips/clip1.mp4",
      "in_sec": 0.0,
      "out_sec": 3.2,
      "duration": 3.2,
      "width": 1920,
      "height": 1080,
      "fps": 30.0,
      "aspect_ratio": 1.7778,
      "camera_motion": "aerial_flyover",
      "shot_size": "extreme_wide",
      "lighting_mood": "balanced",
      "dominant_motion_dir": "up",
      "motion_energy": 0.31,
      "dominant_palette": ["#34822a", "#dce6dc", "#225a1e"],
      "subject_counts": {"face": 0, "person": 0, "vehicle": 0, "sports_ball": 0, "burned_text": 0},
      "shot_type": "aerial_flyover",
      "scene_setting": "stadium_exterior_aerial",
      "action_tags": ["aerial_flyover", "extreme_wide", "aerial", "flyover", "stadium"],
      "semantic_caption": "...",
      "embedding_backend": "dense_concept_128",
      "embedding": [0.12, -0.04]
    }
  ]
}
```

### 6. `matched_timeline.json` (to `hybrid-render-orchestrator` `base_tracks[]`)
```json
{
  "target_aspect": "9:16",
  "min_match_score": 0.45,
  "needs_clip_count": 1,
  "base_tracks": [
    {
      "id": "track_001",
      "beat_id": "b1",
      "status": "MATCHED",
      "src": "/abs/path/stadium.mp4",
      "shot_id": "stadium_shot_000",
      "in_sec": 0.0,
      "out_sec": 2.4,
      "timeline_start_sec": 0.0,
      "timeline_end_sec": 2.4,
      "match_score": 0.84,
      "shot_type": "aerial_flyover",
      "shot_size": "extreme_wide"
    },
    {
      "id": "track_002",
      "beat_id": "b2",
      "status": "NEEDS_CLIP",
      "timeline_start_sec": 2.4,
      "timeline_end_sec": 4.2,
      "match_score": 0.21,
      "rejected_candidates": [
        {"shot_id": "stadium_shot_000", "src": "...", "total_score": 0.21, "semantic_similarity": 0.0, "reason": "Below threshold"}
      ],
      "reason": "Refusing to force mismatched footage."
    }
  ],
  "pip_tracks": []
}
```

### 7. `reframe_plan.json` (to `camera` & `hybrid-render-orchestrator`)
```json
{
  "video_src": "/abs/path/interview.mp4",
  "source_width": 1920,
  "source_height": 1080,
  "target_width": 606,
  "target_height": 1080,
  "target_aspect": "9:16",
  "fps": 30.0,
  "strategy": "active_speaker_cut",
  "layout_mode": "full_bleed",
  "look_room_applied": true,
  "smoothing_method": "deadzone_kalman_savgol",
  "max_edge_clip_ratio": 0.0,
  "keyframes": [
    {"timeMs": 0, "t_sec": 0.0, "frame": 0, "txFrac": -0.22, "tyFrac": 0.0, "scale": 3.1683, "rollDeg": 0.0, "x": 180.0, "y": 0.0, "zoom": 3.1683, "rotation": 0.0}
  ],
  "ffmpeg_crop": {
    "crop_w": 606,
    "crop_h": 1080,
    "crop_x_expr": "if(between(t,0.000,1.500),...)",
    "crop_y_expr": "0",
    "filter_complex": "crop=606:1080:'...':'0'"
  },
  "split_screen_directives": [],
  "visual_events": [
    {"id": "evt_spk_001", "type": "visual.speaker_cut", "time_ms": 1500, "intensity": 4, "direction": "right"}
  ]
}
```

### 8. `placement_plan.json` (to `scene-engine` & `text-engine`)
```json
{
  "video_src": "/abs/path/clip.mp4",
  "canvas_width": 1920,
  "canvas_height": 1080,
  "target_aspect": "16:9",
  "layout_mode_overrides": [],
  "placements": [
    {
      "id": "hud_score",
      "x": 96,
      "y": 54,
      "width": 448,
      "height": 74,
      "zIndex": 10,
      "safe_margin_px": 54,
      "anchor": "top_left",
      "recommended_scrim_opacity": 0.45,
      "bg_luma": 0.21,
      "contrast_ratio": 8.4,
      "text_color": "chalk_white",
      "font_size_px": 32,
      "wrapped_lines": ["90+4' STOPPAGE TIME WINNER"],
      "start_sec": 0.2,
      "end_sec": 2.8,
      "face_occlusion_ratio": 0.0,
      "depth_layer": "foreground",
      "leader_line": {"from_x": 544, "from_y": 91, "to_x": 820, "to_y": 410, "target_track_id": 1},
      "text_overflow_guaranteed_zero": true
    }
  ]
}
```

### 9. `director_cut_plan.json` (Tier-4 Documentary Director Output)
```json
{
  "version": "4.0-documentary",
  "target_aspect": "9:16",
  "director_grade": "A",
  "metrics": {
    "narrative_flow_score": 0.92,
    "continuity_score": 1.0,
    "color_harmony_score": 0.86,
    "pacing_rhythm_score": 0.94,
    "mean_color_delta_e": 18.4,
    "axis_violations": 0,
    "jl_cut_ratio": 0.667,
    "emotional_holds_applied": 1
  },
  "decisions": [
    {
      "id": "cut_002",
      "beat_id": "b2_interview",
      "status": "MATCHED",
      "shot_id": "interview_shot_000",
      "shot_size": "closeup",
      "cut_style": "j_cut",
      "audio_in_offset_sec": -0.55,
      "audio_out_offset_sec": 0.0,
      "room_tone_crossfade_sec": 0.0,
      "snapped_to_downbeat_ms": 1460,
      "emotional_hold": false,
      "director_note": "J-Cut: audio leads incoming closeup by 0.55s | Clean 1-step progression"
    }
  ],
  "director_notes": ["180-degree screen-direction axis preserved cleanly across all cuts."]
}
```

### 10. `qa_report.json` (to Human-in-the-Loop UI / CI)
```json
{
  "video_src": "/abs/path/final_render.mp4",
  "status": "AUTO_FIXED",
  "audited_frames": 9,
  "passed_checks": 36,
  "failed_checks": 2,
  "warn_checks": 0,
  "contact_sheet_path": "/abs/path/qa_out/qa_contact_sheet.jpg",
  "fixed_plan_path": "/abs/path/qa_out/fixed_placement_plan.json",
  "override_patches": [
    {"placement_id": "bad_hud", "action": "relocate_overlay", "reason": "face_overlay_occlusion", "face_pad_px": 24}
  ]
}
```
