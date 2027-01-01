"""Deterministic SHA-256 content-hash cache for rendered Remotion alpha overlays."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import AlphaFormat, ProjectConfig, RemotionOverlay

DEFAULT_CACHE_DIR = ".render_cache"

ALPHA_FORMAT_EXTENSIONS: dict[AlphaFormat, str] = {
    "prores4444": ".mov",
    "vp9_alpha": ".webm",
}


@dataclass(frozen=True)
class CacheLookupResult:
    """Result of checking the render cache for a single Remotion overlay."""

    overlay_id: str
    cache_key: str
    artifact_path: Path
    hit: bool


@dataclass(frozen=True)
class CleanResult:
    """Summary of cache cleanup operation."""

    removed_files: int
    freed_bytes: int


def canonicalize_json(value: Any) -> str:
    """Serialize any JSON-compatible value into a deterministic canonical string."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def resolve_overlay_props(
    overlay: RemotionOverlay,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve overlay props, loading camera_keyframes JSON verbatim if referenced by path."""
    props = dict(overlay.props)
    kf = props.get("camera_keyframes")
    if isinstance(kf, str):
        kf_path = Path(kf)
        if not kf_path.is_absolute() and base_dir is not None:
            kf_path = base_dir / kf_path
        if kf_path.is_file():
            props["camera_keyframes"] = json.loads(kf_path.read_text(encoding="utf-8"))
    return props


def compute_overlay_hash(
    overlay: RemotionOverlay,
    project: ProjectConfig,
    base_dir: Path | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest for a Remotion overlay render."""
    resolved_props = resolve_overlay_props(overlay, base_dir=base_dir)
    payload = {
        "entry_point": overlay.entry_point,
        "composition_id": overlay.composition_id,
        "props": resolved_props,
        "duration_sec": round(float(overlay.duration_sec), 6),
        "fps": round(float(project.fps), 6),
        "width": int(overlay.rect.w if overlay.rect is not None else project.width),
        "height": int(overlay.rect.h if overlay.rect is not None else project.height),
        "alpha_format": overlay.alpha_format,
    }
    canonical = canonicalize_json(payload).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class OverlayCache:
    """Content-addressed disk cache stored under `.render_cache/`."""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)

    def ensure_dir(self) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir

    def artifact_path(self, cache_key: str, alpha_format: AlphaFormat) -> Path:
        ext = ALPHA_FORMAT_EXTENSIONS[alpha_format]
        return self.cache_dir / f"{cache_key}{ext}"

    def metadata_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.meta.json"

    def lookup(
        self,
        overlay: RemotionOverlay,
        project: ProjectConfig,
        base_dir: Path | None = None,
    ) -> CacheLookupResult:
        key = compute_overlay_hash(overlay, project, base_dir=base_dir)
        path = self.artifact_path(key, overlay.alpha_format)
        hit = path.is_file() and path.stat().st_size > 0
        return CacheLookupResult(
            overlay_id=overlay.id,
            cache_key=key,
            artifact_path=path,
            hit=hit,
        )

    def write_metadata(
        self,
        cache_key: str,
        overlay: RemotionOverlay,
        project: ProjectConfig,
        mocked: bool = False,
    ) -> Path:
        self.ensure_dir()
        meta = {
            "cache_key": cache_key,
            "overlay_id": overlay.id,
            "entry_point": overlay.entry_point,
            "composition_id": overlay.composition_id,
            "duration_sec": overlay.duration_sec,
            "fps": project.fps,
            "width": overlay.rect.w if overlay.rect is not None else project.width,
            "height": overlay.rect.h if overlay.rect is not None else project.height,
            "alpha_format": overlay.alpha_format,
            "mocked": mocked,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path = self.metadata_path(cache_key)
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        return meta_path

    def clean(self) -> CleanResult:
        if not self.cache_dir.exists():
            return CleanResult(removed_files=0, freed_bytes=0)

        removed = 0
        freed = 0
        for item in self.cache_dir.iterdir():
            if item.is_file():
                freed += item.stat().st_size
                item.unlink()
                removed += 1
        return CleanResult(removed_files=removed, freed_bytes=freed)
