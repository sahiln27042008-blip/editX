# `vision-director` Orchestration Workflows (`v0.5.0`)

Copy-pasteable end-to-end recipes for AI agents orchestrating `editX`.

---

## Workflow 1: Fast 16:9 → 9:16 Active-Speaker Short (YouTube Shorts / Reels)

```bash
# 1. Index raw footage (SHA-256 cached)
python3 -m vision_director index --clips-dir raw_clips/ --out work/clip_index.json

# 2. Match voiceover alignment to shots (rejects mismatches with NEEDS_CLIP)
python3 -m vision_director match \
  --words audio/words.json \
  --script audio/beats.json \
  --index work/clip_index.json \
  --aspect 9:16 \
  --out work/matched_timeline.json

# 3. Auto-reframe matched interview/action clip with active-speaker switching + look-room
python3 -m vision_director reframe \
  --video raw_clips/interview.mp4 \
  --target-aspect 9:16 \
  --multi-subject-mode auto \
  --words audio/words.json \
  --out-plan work/reframe_plan.json \
  --render-out work/reframed_9x16.mp4

# 4. Solve collision-free HUD/caption placements for 9:16 safe zones
python3 -m vision_director place \
  --video work/reframed_9x16.mp4 \
  --requests overlays/requests.json \
  --aspect 9:16 \
  --out work/placement_plan.json
```

---

## Workflow 2: Tier-4 Documentary Cut (J/L-Cuts, Downbeats, Stabilization & Emotional Push-In)

```python
from pathlib import Path
from vision_director.shot_indexer import build_or_update_clip_index
from vision_director.editorial_director import direct_documentary_timeline
from vision_director.stabilizer import compute_and_stabilize_video
from vision_director.reframer import compute_reframe_plan
from vision_director.vlm_providers import GeminiVLMSemanticProvider, GeminiVLMDirectorCritic, trim_awkward_boundary_frames
from vision_director.schemas import AudioBeatGrid, ScriptBeat

# 1. Index with Gemini VLM subtext/emotion provider (auto-falls back to CPU if GEMINI_API_KEY unset)
index = build_or_update_clip_index(
    "raw_clips/",
    out_path="work/clip_index.json",
    semantic_provider=GeminiVLMSemanticProvider(),
)

# 2. Assemble documentary cut with J/L-cuts, 180-deg continuity, LAB color harmony & music downbeats
beats = [
    ScriptBeat(id="b1", start_sec=0.0, end_sec=2.5, text="Wide aerial stadium flyover at dusk.", mood="calm"),
    ScriptBeat(id="b2", start_sec=2.5, end_sec=5.0, text="Coach reflects on the final minute.", mood="emotional"),
    ScriptBeat(id="b3", start_sec=5.0, end_sec=7.5, text="Players sprint into stoppage time.", mood="intense"),
]
audio_grid = AudioBeatGrid(
    downbeats_ms=[0, 2480, 4960, 7480],
    transients_ms=[2480, 4960],
    room_tone_crossfade_sec=0.35,
)
director_plan = direct_documentary_timeline(
    clip_index=index,
    beats=beats,
    target_aspect="9:16",
    audio_grid=audio_grid,
    critic=GeminiVLMDirectorCritic(),
    out_path="work/director_cut_plan.json",
)

# 3. Pre-stabilize shaky shots, trim blurry boundary frames, and apply emotional dolly push-ins on holds
for cut in director_plan.decisions:
    if cut.status != "MATCHED" or not cut.src:
        continue
    clean_in, clean_out, _ = trim_awkward_boundary_frames(cut.src, cut.in_sec, cut.out_sec)
    src_for_reframe = cut.src
    if cut.shot_type == "action_tracking":
        src_for_reframe = f"work/stab_{cut.id}.mp4"
        compute_and_stabilize_video(cut.src, out_video_path=src_for_reframe)
    compute_reframe_plan(
        src_for_reframe,
        target_aspect="9:16",
        emotional_push_in=cut.emotional_hold,
        out_plan_path=f"work/reframe_{cut.id}.json",
    )
```

---

## Workflow 3: Post-Render CI / Telegram Mini App QA & Auto-Repair Gate

```bash
# Run QA after hybrid-render-orchestrator outputs final_render.mp4
python3 -m vision_director qa \
  --video build/final_render.mp4 \
  --plan work/placement_plan.json \
  --out-dir build/qa_out/ \
  --auto-fix

# Check exit code:
#   0 -> PASS, WARN, or AUTO_FIXED (if AUTO_FIXED, re-render using build/qa_out/fixed_placement_plan.json)
#   2 -> NEEDS_HUMAN_REVIEW (send build/qa_out/qa_contact_sheet.jpg + qa_report.json to Telegram/Discord)
```

---

## Workflow 4: Real-Footage Stress Benchmark

```bash
# Benchmark on built-in 6-scenario torture suite
python3 -m vision_director benchmark --out-dir bench_out/

# Or benchmark on your own real documentary/sports clips folder
python3 -m vision_director benchmark --clips-dir /path/to/real_footage/ --out-dir bench_out/
```
