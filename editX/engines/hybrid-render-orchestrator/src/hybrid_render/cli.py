"""CLI entrypoint for the Hybrid Render Orchestrator (`validate`, `plan`, `render`, `clean-cache`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from .cache import DEFAULT_CACHE_DIR, OverlayCache
from .ffmpeg_builder import (
    FFmpegRenderError,
    build_ffmpeg_plan,
    execute_ffmpeg_plan,
    resolve_path,
    resolve_video_codec,
)
from .remotion_runner import (
    RemotionRenderError,
    RemotionRunnerConfig,
    render_all_overlays,
)
from .schema import TimelineManifest, load_manifest


def _check_input_files(manifest: TimelineManifest, base_dir: Path) -> list[str]:
    missing: list[str] = []
    for track in manifest.base_tracks:
        p = resolve_path(track.src, base_dir)
        if not p.is_file():
            missing.append(f"base_tracks[{track.id}].src -> {p}")
        if isinstance(track.camera_keyframes, str):
            kf_p = resolve_path(track.camera_keyframes, base_dir)
            if not kf_p.is_file():
                missing.append(f"base_tracks[{track.id}].camera_keyframes -> {kf_p}")
    for pip in manifest.pip_tracks:
        p = resolve_path(pip.src, base_dir)
        if not p.is_file():
            missing.append(f"pip_tracks[{pip.id}].src -> {p}")
    if manifest.audio.master_audio is not None:
        p = resolve_path(manifest.audio.master_audio, base_dir)
        if not p.is_file():
            missing.append(f"audio.master_audio -> {p}")
    if manifest.audio.buses is not None:
        for bus_name, bus_src in manifest.audio.buses.active_paths():
            p = resolve_path(bus_src, base_dir)
            if not p.is_file():
                missing.append(f"audio.buses.{bus_name} -> {p}")
    return missing


def cmd_validate(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    try:
        manifest = load_manifest(manifest_path)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"INVALID manifest: {exc}", file=sys.stderr)
        return 1

    if not args.skip_file_check:
        missing = _check_input_files(manifest, manifest_path.parent)
        if missing:
            print("Manifest schema is valid, but referenced files are missing:", file=sys.stderr)
            for item in missing:
                print(f"  - {item}", file=sys.stderr)
            return 1

    print(
        f"VALID: {manifest_path.name} "
        f"({manifest.project.width}x{manifest.project.height} @ {manifest.project.fps:g}fps, "
        f"duration={manifest.total_duration_sec:.2f}s, "
        f"base={len(manifest.base_tracks)}, "
        f"pip={len(manifest.pip_tracks)}, "
        f"remotion={len(manifest.remotion_overlays)})"
    )
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    try:
        manifest = load_manifest(manifest_path)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"INVALID manifest: {exc}", file=sys.stderr)
        return 1

    cache = OverlayCache(args.cache_dir)
    resolved_codec, codec_warning = resolve_video_codec(manifest.project.codec)

    overlay_entries = []
    hits = 0
    misses = 0
    for ov in manifest.remotion_overlays:
        lookup = cache.lookup(ov, manifest.project, base_dir=manifest_path.parent)
        if lookup.hit:
            hits += 1
        else:
            misses += 1
        overlay_entries.append(
            {
                "id": ov.id,
                "composition_id": ov.composition_id,
                "entry_point": ov.entry_point,
                "start_sec": ov.start_sec,
                "duration_sec": ov.duration_sec,
                "duration_in_frames": max(1, round(ov.duration_sec * manifest.project.fps)),
                "z_index": ov.z_index,
                "alpha_format": ov.alpha_format,
                "cache_key": lookup.cache_key,
                "cache_status": "HIT" if lookup.hit else "MISS",
                "artifact_path": str(lookup.artifact_path),
            }
        )

    audio_mode = (
        "master_audio"
        if manifest.audio.master_audio is not None
        else ("buses" if manifest.audio.buses is not None else "silent")
    )

    plan_data = {
        "project": {
            "resolution": f"{manifest.project.width}x{manifest.project.height}",
            "fps": manifest.project.fps,
            "duration_sec": manifest.total_duration_sec,
            "requested_codec": manifest.project.codec,
            "resolved_codec": resolved_codec,
            "codec_warning": codec_warning,
            "output_path": str(resolve_path(manifest.project.output_path, manifest_path.parent)),
        },
        "ffmpeg_work": {
            "base_tracks": len(manifest.base_tracks),
            "pip_tracks": len(manifest.pip_tracks),
            "audio_mode": audio_mode,
            "audio_offset_sec": manifest.audio.audio_offset_sec,
            "audio_loudnorm": manifest.audio.should_normalize,
            "aspect_bars": manifest.project.aspect_bars is not None,
            "post_fx_enabled": manifest.post_fx.enabled,
        },
        "remotion_work": {
            "total_overlays": len(manifest.remotion_overlays),
            "cache_hits": hits,
            "cache_misses": misses,
            "overlays": overlay_entries,
        },
    }

    if args.json:
        print(json.dumps(plan_data, indent=2))
        return 0

    print("=== Hybrid Render Plan ===")
    print(
        f"Output: {plan_data['project']['output_path']} "
        f"({plan_data['project']['resolution']} @ {manifest.project.fps:g}fps, "
        f"{manifest.total_duration_sec:.2f}s)"
    )
    print(f"Video Codec: {resolved_codec} (requested: {manifest.project.codec})")
    if codec_warning:
        print(f"  [warn] {codec_warning}")

    print("\n[FFmpeg Pipeline]")
    print(f"  Base tracks : {len(manifest.base_tracks)}")
    print(f"  PiP tracks  : {len(manifest.pip_tracks)}")
    print(
        f"  Audio       : {audio_mode} "
        f"(offset={manifest.audio.audio_offset_sec:+.3f}s, "
        f"loudnorm={'on' if manifest.audio.should_normalize else 'off'})"
    )
    print(f"  Aspect bars : {'enabled' if manifest.project.aspect_bars else 'none'}")
    print(f"  Post-FX hook: {'enabled' if manifest.post_fx.enabled else 'disabled (no-op)'}")

    print(
        f"\n[Remotion Overlays] total={len(overlay_entries)}, "
        f"cache_hits={hits}, cache_misses={misses}"
    )
    for item in overlay_entries:
        print(
            f"  - {item['id']} ({item['composition_id']}) "
            f"[{item['start_sec']:.2f}s..{item['start_sec'] + item['duration_sec']:.2f}s, "
            f"{item['duration_in_frames']}f, z={item['z_index']}, {item['alpha_format']}] "
            f"-> {item['cache_status']} ({item['cache_key'][:12]})"
        )
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    try:
        manifest = load_manifest(manifest_path)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"INVALID manifest: {exc}", file=sys.stderr)
        return 1

    cache = OverlayCache(args.cache_dir)
    overlay_paths: dict[str, Path] = {}

    if args.dry_run:
        for ov in manifest.remotion_overlays:
            lookup = cache.lookup(ov, manifest.project, base_dir=manifest_path.parent)
            overlay_paths[ov.id] = lookup.artifact_path
        plan = build_ffmpeg_plan(
            manifest=manifest,
            overlay_paths=overlay_paths,
            base_dir=manifest_path.parent,
            probe_nvenc=not args.no_probe_nvenc,
        )
        if plan.codec_warning:
            print(f"[warn] {plan.codec_warning}", file=sys.stderr)
        print("=== DRY RUN: FFmpeg Command ===")
        print(plan.format_shell_command())
        print("\n=== DRY RUN: filter_complex ===")
        print(plan.filter_complex)
        return 0

    runner_cfg = RemotionRunnerConfig(
        concurrency=args.concurrency,
        timeout_sec=args.timeout,
        max_retries=args.retries,
        mock_remotion=args.mock_remotion,
        batch_remotion=args.batch_remotion,
    )

    try:
        remotion_results = render_all_overlays(
            overlays=manifest.remotion_overlays,
            project=manifest.project,
            cache=cache,
            config=runner_cfg,
            base_dir=manifest_path.parent,
        )
    except RemotionRenderError as exc:
        print(f"Remotion render failed: {exc}", file=sys.stderr)
        return 1

    for ov_id, res in remotion_results.items():
        status = "CACHE HIT" if res.cache_hit else ("MOCKED" if res.mocked else "RENDERED")
        print(f"[remotion] {ov_id}: {status} -> {res.output_path}")
        overlay_paths[ov_id] = res.output_path

    plan = build_ffmpeg_plan(
        manifest=manifest,
        overlay_paths=overlay_paths,
        base_dir=manifest_path.parent,
        probe_nvenc=not args.no_probe_nvenc,
    )
    if plan.codec_warning:
        print(f"[warn] {plan.codec_warning}", file=sys.stderr)

    try:
        out_path = execute_ffmpeg_plan(plan)
    except FFmpegRenderError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"[ffmpeg] Render complete -> {out_path}")
    return 0


def cmd_clean_cache(args: argparse.Namespace) -> int:
    cache = OverlayCache(args.cache_dir)
    result = cache.clean()
    print(
        f"Cleaned cache '{cache.cache_dir}': "
        f"removed {result.removed_files} file(s), freed {result.freed_bytes} bytes."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-render",
        description="Hybrid FFmpeg + Remotion Render Orchestrator CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a timeline.json manifest.")
    p_val.add_argument("manifest", help="Path to timeline.json")
    p_val.add_argument(
        "--skip-file-check",
        action="store_true",
        help="Validate schema only without checking that referenced media files exist on disk.",
    )
    p_val.set_defaults(func=cmd_validate)

    p_plan = sub.add_parser("plan", help="Show FFmpeg vs Remotion breakdown and cache hits/misses.")
    p_plan.add_argument("manifest", help="Path to timeline.json")
    p_plan.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Overlay cache directory")
    p_plan.add_argument("--json", action="store_true", help="Output plan as JSON")
    p_plan.set_defaults(func=cmd_plan)

    p_render = sub.add_parser("render", help="Render final MP4 from timeline.json.")
    p_render.add_argument("manifest", help="Path to timeline.json")
    p_render.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Overlay cache directory")
    p_render.add_argument("--concurrency", type=int, default=None, help="Remotion --concurrency")
    p_render.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact FFmpeg command and filter_complex without executing.",
    )
    p_render.add_argument(
        "--mock-remotion",
        action="store_true",
        help="Generate transparent alpha test clips with FFmpeg instead of invoking Chromium.",
    )
    p_render.add_argument(
        "--batch-remotion",
        action="store_true",
        help=(
            "Use the bundled Node batch renderer (bundle() once + renderMedia() loop) "
            "to avoid repeated Chromium startup across many cache-missed overlays."
        ),
    )
    p_render.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Per-overlay Remotion render timeout in seconds.",
    )
    p_render.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Number of retries on failed Remotion overlay renders.",
    )
    p_render.add_argument(
        "--no-probe-nvenc",
        action="store_true",
        help="Skip live NVENC probe when planning/dry-running h264_nvenc.",
    )
    p_render.set_defaults(func=cmd_render)

    p_clean = sub.add_parser("clean-cache", help="Remove cached Remotion overlays.")
    p_clean.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Overlay cache directory")
    p_clean.set_defaults(func=cmd_clean_cache)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
