"""Module 7: CLI entrypoint for editX vision-director (`python3 -m vision_director ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .clip_matcher import beats_from_words, match_clips_to_script
from .benchmark import run_benchmark_suite
from .editorial_director import direct_documentary_timeline
from .neural_backends import download_models
from .stabilizer import compute_and_stabilize_video
from .layout_solver import solve_overlay_placements
from .qa_critic import run_visual_qa
from .reframer import compute_reframe_plan, render_reframed_video
from .schemas import ClipIndex, OverlayRequest, PlacementPlan, ScriptBeat, WordAlignment
from .shot_indexer import build_or_update_clip_index


def _load_json(path: str) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cmd_index(args: argparse.Namespace) -> int:
    index = build_or_update_clip_index(clips_dir=args.clips_dir, out_path=args.out)
    print(f"Indexed {len(index.shots)} atomic shots from {len(index.file_hashes)} files -> {args.out}")
    return 0


def _cmd_match(args: argparse.Namespace) -> int:
    clip_index = ClipIndex.model_validate(_load_json(args.index))
    beats: list[ScriptBeat] = []
    if args.script:
        raw_beats = _load_json(args.script)
        assert isinstance(raw_beats, list)
        beats = [ScriptBeat.model_validate(b) for b in raw_beats]
    elif args.words:
        raw_words = _load_json(args.words)
        assert isinstance(raw_words, list)
        words = [WordAlignment.model_validate(w) for w in raw_words]
        beats = beats_from_words(words)
    else:
        raise SystemExit("Either --script or --words must be provided to 'match'.")

    timeline = match_clips_to_script(
        clip_index=clip_index,
        beats=beats,
        target_aspect=args.aspect,
        min_match_score=args.min_score,
        allow_split_screen=not args.no_split_screen,
        out_path=args.out,
    )
    matched = sum(1 for t in timeline.base_tracks if t.status == "MATCHED")
    print(
        f"Matched {matched}/{len(timeline.base_tracks)} beats "
        f"(NEEDS_CLIP={timeline.needs_clip_count}) -> {args.out}"
    )
    return 0


def _cmd_reframe(args: argparse.Namespace) -> int:
    words = None
    if getattr(args, "words", None):
        raw_w = _load_json(args.words)
        assert isinstance(raw_w, list)
        words = [WordAlignment.model_validate(w) for w in raw_w]
    plan = compute_reframe_plan(
        video_path=args.video,
        target_aspect=args.target_aspect,
        multi_subject_mode=args.multi_subject_mode,
        out_plan_path=args.out_plan,
        words=words,
    )
    if args.render_out:
        render_reframed_video(plan, args.render_out)
    print(
        f"Reframe plan ({plan.strategy}, layout={plan.layout_mode}, "
        f"max_edge_clip={plan.max_edge_clip_ratio:.3f}) -> {args.out_plan}"
    )
    return 0


def _cmd_place(args: argparse.Namespace) -> int:
    raw_reqs = _load_json(args.requests)
    assert isinstance(raw_reqs, list)
    reqs = [OverlayRequest.model_validate(r) for r in raw_reqs]
    plan = solve_overlay_placements(
        video_path=args.video,
        requests=reqs,
        target_aspect=args.aspect,
        letterbox_239=args.letterbox_239,
        out_path=args.out,
    )
    print(f"Solved {len(plan.placements)} collision-free placements -> {args.out}")
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    plan = PlacementPlan.model_validate(_load_json(args.plan)) if args.plan else None
    report = run_visual_qa(
        video_path=args.video,
        placement_plan=plan,
        out_dir=args.out_dir,
        auto_fix=args.auto_fix,
    )
    print(
        f"QA status={report.status} (pass={report.passed_checks}, "
        f"fail={report.failed_checks}, warn={report.warn_checks}) -> {args.out_dir}"
    )
    return 0 if report.status in ("PASS", "WARN", "AUTO_FIXED") else 2


def _cmd_direct(args: argparse.Namespace) -> int:
    clip_index = ClipIndex.model_validate(_load_json(args.index))
    words = None
    if args.words:
        raw_w = _load_json(args.words)
        assert isinstance(raw_w, list)
        words = [WordAlignment.model_validate(w) for w in raw_w]
    if args.script:
        raw_b = _load_json(args.script)
        assert isinstance(raw_b, list)
        beats = [ScriptBeat.model_validate(b) for b in raw_b]
    elif words:
        beats = beats_from_words(words)
    else:
        raise SystemExit("Either --script or --words must be provided to 'direct'.")
    plan = direct_documentary_timeline(
        clip_index=clip_index,
        beats=beats,
        target_aspect=args.aspect,
        words=words,
        min_match_score=args.min_score,
        out_path=args.out,
    )
    print(
        f"Tier-4 Director Cut (grade={plan.director_grade}, "
        f"jl_cuts={int(plan.metrics.jl_cut_ratio * 100)}%, "
        f"axis_violations={plan.metrics.axis_violations}, "
        f"holds={plan.metrics.emotional_holds_applied}) -> {args.out}"
    )
    return 0


def _cmd_download_models(args: argparse.Namespace) -> int:
    res = download_models(preset_or_names=args.preset, cache_dir=args.cache_dir, dry_run=args.dry_run)
    print(f"Model manifest ({args.preset}, dry_run={args.dry_run}) -> {res['cache_dir']}")
    return 0


def _cmd_stabilize(args: argparse.Namespace) -> int:
    rep = compute_and_stabilize_video(args.video, out_video_path=args.out)
    print(f"Stabilized {rep.frames_processed} frames (jitter reduction={rep.jitter_reduction_pct:.1f}%) -> {args.out}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    rep = run_benchmark_suite(clips_dir=args.clips_dir, out_dir=args.out_dir)
    print(f"Benchmark status={rep['status']} | KPIs={json.dumps(rep['kpis'])}")
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Index
    index_path = str(out_dir / "clip_index.json")
    index = build_or_update_clip_index(clips_dir=args.clips_dir, out_path=index_path)

    # 2. Match
    beats: list[ScriptBeat] = []
    if args.script:
        raw_beats = _load_json(args.script)
        assert isinstance(raw_beats, list)
        beats = [ScriptBeat.model_validate(b) for b in raw_beats]
    elif args.words:
        raw_words = _load_json(args.words)
        assert isinstance(raw_words, list)
        beats = beats_from_words([WordAlignment.model_validate(w) for w in raw_words])
    else:
        raise SystemExit("run-all requires --script or --words.")

    timeline_path = str(out_dir / "matched_timeline.json")
    timeline = match_clips_to_script(
        clip_index=index,
        beats=beats,
        target_aspect=args.aspect,
        min_match_score=args.min_score,
        out_path=timeline_path,
    )

    # 3. Reframe & 4. Place for each matched track
    reframe_plans: list[dict] = []
    placement_plans: list[dict] = []
    overlay_reqs: list[OverlayRequest] = []
    if args.requests:
        raw_reqs = _load_json(args.requests)
        assert isinstance(raw_reqs, list)
        overlay_reqs = [OverlayRequest.model_validate(r) for r in raw_reqs]

    for track in timeline.base_tracks:
        if track.status != "MATCHED" or not track.src:
            continue
        rf_path = str(out_dir / f"reframe_{track.id}.json")
        rf = compute_reframe_plan(
            video_path=track.src,
            target_aspect=args.aspect,
            out_plan_path=rf_path,
        )
        reframe_plans.append({"track_id": track.id, "plan_path": rf_path, "strategy": rf.strategy})

        if overlay_reqs:
            pl_path = str(out_dir / f"placement_{track.id}.json")
            layout_overrides = (
                [{"layout_mode": rf.layout_mode, "directives": [d.model_dump() for d in rf.split_screen_directives]}]
                if rf.split_screen_directives
                else []
            )
            pl = solve_overlay_placements(
                video_path=track.src,
                requests=overlay_reqs,
                target_aspect=args.aspect,
                out_path=pl_path,
                layout_mode_overrides=layout_overrides,
            )
            placement_plans.append({"track_id": track.id, "plan_path": pl_path, "count": len(pl.placements)})

    bundle = {
        "clip_index": index_path,
        "matched_timeline": timeline_path,
        "reframe_plans": reframe_plans,
        "placement_plans": placement_plans,
        "needs_clip_count": timeline.needs_clip_count,
    }
    bundle_path = out_dir / "editx_vision_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"editX vision-director bundle written -> {bundle_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision-director",
        description="editX vision-director: spatial perception, semantic clip matching, auto-reframing & visual QA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Segment raw clips into atomic shots and build clip_index.json.")
    p_idx.add_argument("--clips-dir", required=True)
    p_idx.add_argument("--out", required=True)
    p_idx.set_defaults(func=_cmd_index)

    p_mat = sub.add_parser("match", help="Semantically align indexed shots to script beats.")
    p_mat.add_argument("--words", default=None)
    p_mat.add_argument("--script", default=None)
    p_mat.add_argument("--index", required=True)
    p_mat.add_argument("--aspect", default="9:16")
    p_mat.add_argument("--min-score", type=float, default=0.45)
    p_mat.add_argument("--no-split-screen", action="store_true")
    p_mat.add_argument("--out", required=True)
    p_mat.set_defaults(func=_cmd_match)

    p_ref = sub.add_parser("reframe", help="Smart 16:9 -> 9:16 (or custom aspect) auto-reframer.")
    p_ref.add_argument("--video", required=True)
    p_ref.add_argument("--target-aspect", default="9:16")
    p_ref.add_argument(
        "--multi-subject-mode",
        choices=["auto", "active_speaker_cut", "split_screen", "virtual_cut", "zoom_out_pillarbox"],
        default="auto",
    )
    p_ref.add_argument("--out-plan", required=True)
    p_ref.add_argument("--render-out", default=None)
    p_ref.add_argument("--words", default=None)
    p_ref.set_defaults(func=_cmd_reframe)

    p_plc = sub.add_parser("place", help="Temporal negative-space collision-free overlay placer.")
    p_plc.add_argument("--video", required=True)
    p_plc.add_argument("--requests", required=True)
    p_plc.add_argument("--aspect", default="16:9")
    p_plc.add_argument("--letterbox-239", action="store_true")
    p_plc.add_argument("--out", required=True)
    p_plc.set_defaults(func=_cmd_place)

    p_qa = sub.add_parser("qa", help="Post-render Visual QA Critic & optional auto-repair.")
    p_qa.add_argument("--video", required=True)
    p_qa.add_argument("--plan", default=None)
    p_qa.add_argument("--out-dir", required=True)
    p_qa.add_argument("--auto-fix", action="store_true")
    p_qa.set_defaults(func=_cmd_qa)

    p_dir = sub.add_parser("direct", help="Tier-4 Documentary Editorial Director (J/L-cuts, 180-deg continuity, color harmony, emotional holds).")
    p_dir.add_argument("--words", default=None)
    p_dir.add_argument("--script", default=None)
    p_dir.add_argument("--index", required=True)
    p_dir.add_argument("--aspect", default="9:16")
    p_dir.add_argument("--min-score", type=float, default=0.42)
    p_dir.add_argument("--out", required=True)
    p_dir.set_defaults(func=_cmd_direct)

    p_dl = sub.add_parser("download-models", help="Download or verify Tier-4 ONNX/PyTorch neural weights (YOLO, SCRFD, SAM2, Light-ASD, L2CS, Depth).")
    p_dl.add_argument("--preset", choices=["core", "editorial", "film"], default="film")
    p_dl.add_argument("--cache-dir", default=None)
    p_dl.add_argument("--dry-run", action="store_true")
    p_dl.set_defaults(func=_cmd_download_models)

    p_st = sub.add_parser("stabilize", help="Pre-reframe optical-flow affine stabilization for shaky handheld footage.")
    p_st.add_argument("--video", required=True)
    p_st.add_argument("--out", required=True)
    p_st.set_defaults(func=_cmd_stabilize)

    p_bm = sub.add_parser("benchmark", help="Run torture-test benchmark suite across perception, stabilization, reframing, layout & director.")
    p_bm.add_argument("--clips-dir", default=None)
    p_bm.add_argument("--out-dir", default="benchmark_out")
    p_bm.set_defaults(func=_cmd_benchmark)

    p_all = sub.add_parser("run-all", help="Chain index -> match -> reframe -> place into an editX bundle.")
    p_all.add_argument("--clips-dir", required=True)
    p_all.add_argument("--words", default=None)
    p_all.add_argument("--script", default=None)
    p_all.add_argument("--requests", default=None)
    p_all.add_argument("--aspect", default="9:16")
    p_all.add_argument("--min-score", type=float, default=0.45)
    p_all.add_argument("--out-dir", required=True)
    p_all.set_defaults(func=_cmd_run_all)

    p_vi = sub.add_parser("vault-ingest", help="Split clips into atomic action segments and index into SQLite+FTS5 clip_vault.db.")
    p_vi.add_argument("--clips-dir", required=True)
    p_vi.add_argument("--vault", required=True)
    p_vi.add_argument("--domain", default="general", choices=["football", "documentary", "general"])
    p_vi.add_argument("--strips-dir", default=None)
    p_vi.add_argument("--workers", type=int, default=4)
    p_vi.add_argument("--force", action="store_true")
    p_vi.set_defaults(func=_cmd_vault_ingest)

    p_vm = sub.add_parser("vault-match", help="Rewrite script beats -> hybrid SQLite/FTS5 search -> Top-5 VLM rerank -> NEEDS_CLIP gate.")
    p_vm.add_argument("--vault", required=True)
    p_vm.add_argument("--script", required=True)
    p_vm.add_argument("--domain", default="general", choices=["football", "documentary", "general"])
    p_vm.add_argument("--min-score", type=float, default=0.52)
    p_vm.add_argument("--no-rerank", action="store_true")
    p_vm.add_argument("--render-spec", default=None)
    p_vm.add_argument("--cache-dir", default=None)
    p_vm.add_argument("--out", required=True)
    p_vm.set_defaults(func=_cmd_vault_match)

    p_vr = sub.add_parser("vault-reembed", help="Re-embed all clips.embedding rows locally with bge-small-en-v1.5 ONNX.")
    p_vr.add_argument("--vault", required=True)
    p_vr.add_argument("--model", default="bge-small-en-v1.5")
    p_vr.add_argument("--batch-size", type=int, default=64)
    p_vr.set_defaults(func=_cmd_vault_reembed)

    p_vl = sub.add_parser("vault-link-sources", help="Populate source_files (file_sha256 -> drive_file_id / local_cache_path).")
    p_vl.add_argument("--vault", required=True)
    p_vl.add_argument("--manifest", default=None)
    p_vl.add_argument("--drive-folder", default=None)
    p_vl.add_argument("--local-dir", default=None)
    p_vl.set_defaults(func=_cmd_vault_link_sources)

    p_vg = sub.add_parser("vault-merge", help="Merge parallel MeshCompute shard_index.json files into one clip_vault.db.")
    p_vg.add_argument("--shards-dir", required=True)
    p_vg.add_argument("--vault", required=True)
    p_vg.set_defaults(func=_cmd_vault_merge)

    return parser


from .atomic_splitter import sha256_file as _vault_sha256, split_video_to_atomic_segments
from .query_rewriter import rewrite_script_queries
from .vault_db import BgeSmallOnnxEmbedder, ClipVaultDB, resolve_and_fetch_clips
from .visual_reranker import select_best_candidate


def _cmd_vault_ingest(args: argparse.Namespace) -> int:
    import concurrent.futures

    clips_dir = Path(args.clips_dir)
    if not clips_dir.is_dir():
        raise SystemExit(f"clips-dir does not exist: {clips_dir}")
    exts = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
    videos = sorted(p for p in clips_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    strips_dir = Path(args.strips_dir) if args.strips_dir else (Path(args.vault).parent / "vault_strips")
    strips_dir.mkdir(parents=True, exist_ok=True)

    vault = ClipVaultDB(args.vault)
    to_process: list[tuple[Path, str]] = []
    skipped = 0
    for v in videos:
        digest = _vault_sha256(v)
        if (not args.force) and vault.has_file_sha256(digest):
            skipped += 1
            continue
        if args.force:
            vault.delete_file_sha256(digest)
        to_process.append((v, digest))

    def _worker(item: tuple[Path, str]) -> list[dict[str, object]]:
        vp, dig = item
        segs = split_video_to_atomic_segments(
            vp,
            strips_dir,
            domain=args.domain,
            file_sha256=dig,
        )
        return [s.to_dict() for s in segs]

    inserted = 0
    workers = max(1, int(args.workers))
    if workers == 1 or len(to_process) <= 1:
        for item in to_process:
            for seg in _worker(item):
                vault.upsert_clip(seg)
                inserted += 1
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for segs in ex.map(_worker, to_process):
                for seg in segs:
                    vault.upsert_clip(seg)
                    inserted += 1

    embedder_name = vault.embedder.backend_name
    total = vault.count()
    vault.close()
    print(
        json.dumps(
            {
                "vault": str(args.vault),
                "embedder": embedder_name,
                "videos_seen": len(videos),
                "videos_skipped": skipped,
                "segments_inserted": inserted,
                "vault_total": total,
            },
            indent=2,
        )
    )
    return 0


def _cmd_vault_match(args: argparse.Namespace) -> int:
    raw_beats = _load_json(args.script)
    assert isinstance(raw_beats, list)
    expanded = rewrite_script_queries(raw_beats, domain=args.domain)
    vault = ClipVaultDB(args.vault)
    used_ids: set[str] = set()
    base_tracks: list[dict[str, object]] = []
    needs_clip = 0
    timeline_cursor = 0.0

    for eq in expanded:
        cands = vault.search_vault(
            eq.visual_query,
            top_k=5,
            used_clip_ids=used_ids,
            min_duration_sec=eq.duration_sec * 0.70,
            target_duration_sec=eq.duration_sec,
            must_not_contain=eq.must_not_contain,
            min_energy=eq.min_energy,
            domain=args.domain,
        )
        decision = select_best_candidate(
            eq,
            cands,
            min_score=args.min_score,
            use_rerank=not args.no_rerank,
        )
        if decision["status"] == "MATCHED":
            used_ids.add(str(decision["clip_id"]))
            decision["timeline_start_sec"] = round(timeline_cursor, 3)
            decision["timeline_end_sec"] = round(timeline_cursor + eq.duration_sec, 3)
        else:
            needs_clip += 1
        base_tracks.append(decision)
        timeline_cursor += eq.duration_sec

    vault.close()
    payload = {
        "domain": args.domain,
        "min_score": args.min_score,
        "needs_clip_count": needs_clip,
        "base_tracks": base_tracks,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if getattr(args, "render_spec", None):
        cache_dir = Path(args.cache_dir) if getattr(args, "cache_dir", None) else (Path(args.out).parent / "clip_cache")
        spec = resolve_and_fetch_clips(payload, args.vault, cache_dir)
        Path(args.render_spec).write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"Vault matched {len(base_tracks) - needs_clip}/{len(base_tracks)} beats (NEEDS_CLIP={needs_clip}) -> {args.out}")
    return 0


def _cmd_vault_reembed(args: argparse.Namespace) -> int:
    import time

    t0 = time.perf_counter()
    embedder = BgeSmallOnnxEmbedder(auto_download=True)
    vault = ClipVaultDB(args.vault, embedder=embedder)
    updated = vault.reembed_all(batch_size=args.batch_size)
    vault.close()
    print(
        json.dumps(
            {
                "vault": str(args.vault),
                "embedder_model": embedder.backend_name,
                "rows_updated": updated,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        )
    )
    return 0


def _cmd_vault_link_sources(args: argparse.Namespace) -> int:
    vault = ClipVaultDB(args.vault)
    linked = 0
    if args.manifest:
        raw = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig"))
        items = raw.get("files", raw) if isinstance(raw, dict) else raw
        for item in items:
            if not isinstance(item, dict) or not item.get("file_sha256"):
                continue
            vault.upsert_source_file(
                str(item["file_sha256"]),
                drive_file_id=item.get("drive_file_id") or item.get("id"),
                drive_folder_id=item.get("drive_folder_id") or args.drive_folder,
                original_name=item.get("original_name") or item.get("name"),
                local_cache_path=item.get("local_cache_path") or item.get("local_path"),
                size_bytes=int(item["size_bytes"]) if item.get("size_bytes") is not None else None,
            )
            linked += 1
    if args.local_dir:
        ldir = Path(args.local_dir)
        for p in sorted(ldir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
                sha = _vault_sha256(p)
                vault.upsert_source_file(
                    sha,
                    drive_folder_id=args.drive_folder,
                    original_name=p.name,
                    local_cache_path=str(p.resolve()),
                    size_bytes=p.stat().st_size,
                )
                linked += 1
    vault.close()
    print(json.dumps({"vault": str(args.vault), "sources_linked": linked}, indent=2))
    return 0


def _cmd_vault_merge(args: argparse.Namespace) -> int:
    import numpy as np

    shards_dir = Path(args.shards_dir)
    if not shards_dir.is_dir():
        raise SystemExit(f"shards-dir does not exist: {shards_dir}")
    shard_files = sorted(shards_dir.rglob("*.json"))
    vault = ClipVaultDB(args.vault)
    merged = 0
    for sf in shard_files:
        data = json.loads(sf.read_text(encoding="utf-8"))
        items = data.get("segments", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for seg in items:
            if not isinstance(seg, dict) or "clip_id" not in seg:
                continue
            emb_raw = seg.get("embedding")
            emb = np.asarray(emb_raw, dtype=np.float32) if emb_raw is not None else None
            vault.upsert_clip(seg, embedding=emb)
            merged += 1
    total = vault.count()
    vault.close()
    print(json.dumps({"shards_read": len(shard_files), "segments_merged": merged, "vault_total": total}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
