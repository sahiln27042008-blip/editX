import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EDITX = ROOT / "editX"
for rel in (
    "",
    "engines/compositing-engine/src",
    "engines/lookdev-engine",
    "engines/cinema-bridge",
    "engines/sfx-engine",
    "engines/cinematic-audio-engine",
    "engines/hybrid-render-orchestrator/src",
    "engines/vision-director",
    "engines/camera",
    "engines/props-3d-engine",
):
    path = str((EDITX / rel).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)
