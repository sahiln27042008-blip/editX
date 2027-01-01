# `editX` — Agent Entry Point (`AGENTS.md`)

Start by reading [`CLI_QUICKREF.md`](CLI_QUICKREF.md) (one-page central CLI reference) and [`PRODUCTION_SCARS.md`](PRODUCTION_SCARS.md) before touching any engine. Read [`SKILL.md`](SKILL.md) only when you need the full architecture details.
**Execution Rule:** Always run `python -m editx_runner run spec.json --out final.mp4` with a validated `spec.json` (`spec_schema.py`) or verified CLI subcommands; never hand-code cross-engine Python glue.

## Engine Skill Index (Read Only What You Need — 11/11 Built & Frozen)
- Spatial Perception, Clip Matching, 16:9→9:16 Reframing, Collision-Free Placement & Visual QA → [`engines/vision-director/SKILL.md`](engines/vision-director/SKILL.md)
- VFX Matting, Keying, Shot-Normalized Depth, Z-Slicing, 3D Shadows & HDRI Relighting → [`engines/compositing-engine/SKILL.md`](engines/compositing-engine/SKILL.md)
- Film Color Science, DWG/ACES/AgX, Shot Matching, Skin Protection, `.cube` LUTs & Optics → [`engines/lookdev-engine/SKILL.md`](engines/lookdev-engine/SKILL.md)
- Typography & Kinetic Text → [`engines/text-engine/SKILL.md`](engines/text-engine/SKILL.md)
- Layouts, Transitions, Primitives & Pacing → [`engines/scene-engine/SKILL.md`](engines/scene-engine/SKILL.md)
- Camera Moves, Speed Ramps, Optical FX & Trackers → [`engines/camera/SKILL.md`](engines/camera/SKILL.md)
- Peak-Aligned SFX, Reverb & Ambience → [`engines/sfx-engine/SKILL.md`](engines/sfx-engine/SKILL.md)
- Dialogue Cleanup, Alignment, Music & Mastering → [`engines/cinematic-audio-engine/SKILL.md`](engines/cinematic-audio-engine/SKILL.md)
- Cross-Engine JSON Adapters → [`engines/cinema-bridge/SKILL.md`](engines/cinema-bridge/SKILL.md)
- Final FFmpeg + Remotion Hybrid Render → [`engines/hybrid-render-orchestrator/skills/hybrid-render-orchestrator/SKILL.md`](engines/hybrid-render-orchestrator/skills/hybrid-render-orchestrator/SKILL.md)
- Declarative Blender 3D Stages + `.glb` Props → [`engines/props-3d-engine/SKILL.md`](engines/props-3d-engine/SKILL.md)
