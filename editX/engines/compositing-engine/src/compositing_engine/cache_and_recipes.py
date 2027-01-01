"""Module 9a: Deterministic Content-Hash Cache & editX Orchestrator Recipe Wiring.

Provides:
- ContentHashCache (.comp_cache/) keyed by SHA-256 of (input_file_hash, frame_range,
  backend, params) so matting/depth passes are never recomputed on timeline tweaks.
- build_orchestrator_layers() emitting exact orchestrator_layers.json for
  engines/hybrid-render-orchestrator/ and depth handoff metadata for engines/camera/.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute deterministic SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ContentHashCache:
    """Deterministic content-hashed disk cache under `.comp_cache/`."""

    def __init__(self, cache_root: str | Path = ".comp_cache") -> None:
        self.root = Path(cache_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def compute_key(
        self,
        *,
        input_file: str | Path,
        frame_range: tuple[int, int] | None,
        backend: str,
        params: dict[str, Any],
    ) -> str:
        """Compute SHA-256 key from (input_file_hash, frame_range, backend, params)."""
        file_hash = sha256_file(input_file)
        payload = {
            "input_file_hash": file_hash,
            "frame_range": list(frame_range) if frame_range is not None else "all",
            "backend": backend,
            "params": params,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def entry_dir(self, key: str) -> Path:
        return self.root / key

    def manifest_path(self, key: str) -> Path:
        return self.entry_dir(key) / "manifest.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached manifest dict if present and all listed files exist."""
        mp = self.manifest_path(key)
        if not mp.exists():
            self.misses += 1
            return None
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        entry = self.entry_dir(key)
        for rel in manifest.get("artifacts", {}).values():
            if not (entry / rel).exists():
                self.misses += 1
                return None
        self.hits += 1
        return manifest

    def put(
        self,
        key: str,
        artifacts: dict[str, str | Path],
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Copy artifacts into cache entry atomically and write manifest.json."""
        entry = self.entry_dir(key)
        entry.mkdir(parents=True, exist_ok=True)
        stored: dict[str, str] = {}
        for name, src in artifacts.items():
            src_p = Path(src)
            if src_p.exists():
                dst = entry / src_p.name
                if src_p.resolve() != dst.resolve():
                    shutil.copy2(src_p, dst)
                stored[name] = dst.name
        manifest = {
            "key": key,
            "artifacts": stored,
            "metadata": metadata or {},
        }
        tmp = entry / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.manifest_path(key))
        return manifest

    def restore_to(self, key: str, out_dir: str | Path) -> dict[str, Path] | None:
        """Restore cached artifacts into out_dir; returns mapping or None on cache miss."""
        manifest = self.get(key)
        if manifest is None:
            return None
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        entry = self.entry_dir(key)
        restored: dict[str, Path] = {}
        for name, fname in manifest.get("artifacts", {}).items():
            src = entry / fname
            dst = dest / fname
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            restored[name] = dst
        return restored


def build_orchestrator_layers(
    *,
    base_video: str | Path,
    foreground_alpha: str | Path,
    text_alpha: str | Path | None = None,
    fog_alpha: str | Path | None = None,
    contact_shadow_alpha: str | Path | None = None,
    rim_light_alpha: str | Path | None = None,
    depth_map: str | Path | None = None,
    fps: float = 24.0,
    resolution: tuple[int, int] | None = None,
    depth_calibration: dict[str, Any] | None = None,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Build exact orchestrator_layers.json for engines/hybrid-render-orchestrator/.

    Z-order sandwich contract:
      z=0  : base clip (normal)
      z=15 : depth-sliced fog (screen)
      z=20 : text-engine title behind subject (normal)
      z=25 : contact_shadow_alpha.webm (multiply)
      z=30 : decontaminated foreground_alpha.webm (normal)
      z=35 : light-wrap / rim_light_alpha.webm (screen)
    """
    layers: list[dict[str, Any]] = [
        {
            "id": "base_plate",
            "z_index": 0,
            "role": "base_video",
            "source": str(base_video),
            "blend_mode": "normal",
            "opacity": 1.0,
            "premultiplied": False,
        }
    ]

    if fog_alpha is not None:
        layers.append(
            {
                "id": "depth_sliced_fog",
                "z_index": 15,
                "role": "atmosphere_fog",
                "source": str(fog_alpha),
                "blend_mode": "screen",
                "opacity": 0.85,
                "premultiplied": True,
            }
        )

    if text_alpha is not None:
        layers.append(
            {
                "id": "text_behind_subject",
                "z_index": 20,
                "role": "text_engine_title",
                "source": str(text_alpha),
                "blend_mode": "normal",
                "opacity": 1.0,
                "premultiplied": True,
            }
        )

    if contact_shadow_alpha is not None:
        layers.append(
            {
                "id": "ground_contact_shadow",
                "z_index": 25,
                "role": "contact_shadow",
                "source": str(contact_shadow_alpha),
                "blend_mode": "multiply",
                "opacity": 1.0,
                "premultiplied": True,
            }
        )

    layers.append(
        {
            "id": "foreground_subject",
            "z_index": 30,
            "role": "decontaminated_foreground",
            "source": str(foreground_alpha),
            "blend_mode": "normal",
            "opacity": 1.0,
            "premultiplied": True,
        }
    )

    if rim_light_alpha is not None:
        layers.append(
            {
                "id": "relight_rim_and_wrap",
                "z_index": 35,
                "role": "rim_light_wrap",
                "source": str(rim_light_alpha),
                "blend_mode": "screen",
                "opacity": 1.0,
                "premultiplied": True,
            }
        )

    layers.sort(key=lambda item: int(item["z_index"]))

    recipe: dict[str, Any] = {
        "schema_version": "editx.compositing.orchestrator_layers.v1",
        "color_space": "linear_premultiplied",
        "fps": float(fps),
        "resolution": {"width": resolution[0], "height": resolution[1]} if resolution else None,
        "layers": layers,
        "camera_handoff": (
            {
                "depth_map": str(depth_map),
                "convention": "255_near_0_far",
                "bit_depth": 8,
                "calibration": depth_calibration or {},
                "compatible_ops": [
                    "parallax_dolly",
                    "parallax_arc",
                    "rack_focus",
                    "apply_volumetric_scattering",
                ],
            }
            if depth_map is not None
            else None
        ),
    }

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    return recipe
