"""MeshCompute v2 worker plugin: atomic action vault shard ingestion.

Downloads a shard of video paths or presigned URLs, runs `atomic_splitter` +
`bge-small-en-v1.5` (384-dim CPU ONNX / deterministic fallback) embeddings,
and writes a compact `shard_index.json` ready for `vision_director vault-merge`.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

_VD_ROOT = Path(__file__).resolve().parents[1]
if str(_VD_ROOT) not in sys.path:
    sys.path.insert(0, str(_VD_ROOT))

from vision_director.atomic_splitter import split_video_to_atomic_segments
from vision_director.vault_db import BgeOnnxEmbedder, build_indexed_text


def _fetch_if_url(src: str, download_dir: Path, idx: int) -> Path:
    if src.startswith("http://") or src.startswith("https://"):
        download_dir.mkdir(parents=True, exist_ok=True)
        dest = download_dir / f"shard_video_{idx:04d}.mp4"
        urllib.request.urlretrieve(src, str(dest))
        return dest
    return Path(src)


def process_shard(
    sources: list[str],
    out_json: str | Path,
    *,
    strips_dir: str | Path,
    domain: str = "general",
    download_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Process one shard of video files/URLs and emit `shard_index.json`."""
    embedder = BgeOnnxEmbedder()
    dl_dir = Path(download_dir) if download_dir else (Path(out_json).parent / "downloads")
    segments_out: list[dict[str, Any]] = []

    for idx, src in enumerate(sources):
        vpath = _fetch_if_url(src, dl_dir, idx)
        if not vpath.is_file():
            continue
        segs = split_video_to_atomic_segments(vpath, strips_dir, domain=domain)
        for s in segs:
            d = s.to_dict()
            doc = build_indexed_text(
                action_verb=s.action_verb,
                scene_caption=s.scene_caption,
                subject=s.subject,
                camera=s.camera,
                energy=s.energy,
            )
            d["embedding"] = embedder.embed(doc).tolist()
            d["source_ref"] = src
            d["original_name"] = vpath.name
            d["drive_file_id"] = src if (not src.startswith("http") and not Path(src).exists()) else None
            segments_out.append(d)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "domain": domain,
        "embedder_backend": embedder.backend_name,
        "sources_count": len(sources),
        "segments_count": len(segments_out),
        "segments": segments_out,
    }
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MeshCompute v2 clip_vault_shard plugin.")
    p.add_argument("--sources-json", required=True, help="JSON list of local paths or presigned URLs.")
    p.add_argument("--out", required=True, help="Output shard_index.json path.")
    p.add_argument("--strips-dir", required=True, help="Directory to store 2x2 JPEG contact strips.")
    p.add_argument("--domain", default="general", choices=["football", "documentary", "general"])
    args = p.parse_args(argv)

    sources = json.loads(Path(args.sources_json).read_text(encoding="utf-8"))
    res = process_shard(sources, args.out, strips_dir=args.strips_dir, domain=args.domain)
    print(json.dumps({"segments_count": res["segments_count"], "embedder": res["embedder_backend"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
