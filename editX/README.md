# editX — Modular Cinema Video Engine

`editX` is an AI-operable, deterministic cinema production monorepo combining Computer Vision spatial direction, Tier 1–4 VFX matting/depth compositing, Blender 3D stages, film-grade color science, Python/OpenCV camera physics, broadcast audio/SFX DSP, Remotion transparent overlays, and FFmpeg assembly under strict separation of concerns.

## Repository Layout (11/11 Built & Frozen)
```text
editX/
├── SKILL.md                                  # Master AI operating manual & engine skill index
├── AGENTS.md                                 # Fast agent router
├── README.md                                 # This file
└── engines/
    ├── vision-director/                      # Spatial perception, clip matching, 16:9->9:16 reframe, placement & QA (+ SKILL.md)
    ├── compositing-engine/                   # Linear/ACEScg matting, keying, depth, Z-slicing, HDRI relighting & QA (+ SKILL.md)
    ├── lookdev-engine/                       # DWG/ACES/AgX, Kodak 2383, shot matching, skin guard, LUTs, grain, GLSL (+ SKILL.md)
    ├── text-engine/                          # Kinetic typography, shaders, QA linter (+ SKILL.md)
    ├── scene-engine/                         # Layouts, primitives, 5-tier transitions, pacing (+ SKILL.md)
    ├── camera/                               # 16 moves, speed ramps, film FX, trackers (+ SKILL.md)
    ├── sfx-engine/                           # Peak-aligned SFX, 3D spatialization, ambience (+ SKILL.md)
    ├── cinematic-audio-engine/               # Dialogue DSP, alignment, music, -14 LUFS master (+ SKILL.md)
    ├── cinema-bridge/                        # Cross-engine JSON schema adapters (+ SKILL.md)
    └── hybrid-render-orchestrator/           # FFmpeg spine + cached Remotion alpha overlays (+ SKILL.md)
    └── props-3d-engine/                      # Declarative Blender stages, .glb props, beauty/depth export (+ SKILL.md)
```

See [`SKILL.md`](SKILL.md) for the complete 7-step workflow and the 1 optional parked module (`props-3d-engine`).
