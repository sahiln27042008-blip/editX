"""Subprocess wrapper for `npx remotion render` and single-bundle batch rendering."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cache import ALPHA_FORMAT_EXTENSIONS, OverlayCache, resolve_overlay_props
from .schema import ProjectConfig, RemotionOverlay

BATCH_SCRIPT_PATH = Path(__file__).resolve().parent / "scripts" / "batch_render.mjs"


class RemotionRenderError(RuntimeError):
    """Raised when a Remotion overlay fails to render after all retry attempts."""


@dataclass(frozen=True)
class RemotionRunnerConfig:
    """Execution settings for Remotion overlay rendering."""

    concurrency: int | None = None
    timeout_sec: float = 300.0
    max_retries: int = 2
    retry_backoff_sec: float = 1.0
    mock_remotion: bool = False
    batch_remotion: bool = False
    npx_binary: str = "npx"
    node_binary: str = "node"
    ffmpeg_binary: str = "ffmpeg"


@dataclass(frozen=True)
class RemotionRenderResult:
    """Outcome of resolving/rendering a single Remotion overlay."""

    overlay_id: str
    cache_key: str
    output_path: Path
    cache_hit: bool
    mocked: bool
    command: list[str] | None = None


def compute_duration_in_frames(duration_sec: float, fps: float) -> int:
    """Lock integer frame count across Python, Remotion, and FFmpeg."""
    return max(1, round(duration_sec * fps))


def prepare_remotion_props(
    overlay: RemotionOverlay,
    project: ProjectConfig,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Return resolved props with locked integer `durationInFrames` and `fps` injected."""
    props = resolve_overlay_props(overlay, base_dir=base_dir)
    props["durationInFrames"] = compute_duration_in_frames(overlay.duration_sec, project.fps)
    props["fps"] = project.fps
    return props


def build_remotion_command(
    overlay: RemotionOverlay,
    project: ProjectConfig,
    props_file: Path,
    output_path: Path,
    concurrency: int | None = None,
    npx_binary: str = "npx",
) -> list[str]:
    """Construct the exact `npx remotion render` CLI command for an overlay's active duration."""
    frame_count = compute_duration_in_frames(overlay.duration_sec, project.fps)
    last_frame = frame_count - 1

    cmd: list[str] = [
        npx_binary,
        "remotion",
        "render",
        overlay.entry_point,
        overlay.composition_id,
        str(output_path),
        f"--props={props_file}",
        f"--frames=0-{last_frame}",
        "--image-format=png",
        "--muted",
    ]

    if overlay.alpha_format == "prores4444":
        cmd.extend(
            [
                "--codec=prores",
                "--prores-profile=4444",
                "--pixel-format=yuva444p10le",
            ]
        )
    elif overlay.alpha_format == "vp9_alpha":
        cmd.extend(
            [
                "--codec=vp9",
                "--pixel-format=yuva420p",
            ]
        )
    else:
        raise ValueError(f"Unsupported alpha_format: {overlay.alpha_format}")

    if concurrency is not None:
        cmd.append(f"--concurrency={concurrency}")

    return cmd


def build_mock_remotion_command(
    overlay: RemotionOverlay,
    project: ProjectConfig,
    output_path: Path,
    ffmpeg_binary: str = "ffmpeg",
) -> list[str]:
    """Construct an FFmpeg command that synthesizes a transparent alpha test clip without Chromium."""
    width = overlay.rect.w if overlay.rect is not None else project.width
    height = overlay.rect.h if overlay.rect is not None else project.height
    frame_count = compute_duration_in_frames(overlay.duration_sec, project.fps)
    snapped_dur = frame_count / project.fps

    box_w = max(16, min(width // 3, 240))
    box_h = max(16, min(height // 6, 80))
    box_x = max(0, (width - box_w) // 2)
    box_y = max(0, height - box_h - max(8, height // 12))

    lavfi_src = f"color=c=black@0.0:s={width}x{height}:r={project.fps}:d={snapped_dur:.6f}"

    if overlay.alpha_format == "prores4444":
        return [
            ffmpeg_binary,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            lavfi_src,
            "-vf",
            (
                f"format=yuva444p10le,"
                f"drawbox=x={box_x}:y={box_y}:w={box_w}:h={box_h}:color=0x00D4FF@0.85:t=fill"
            ),
            "-frames:v",
            str(frame_count),
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-pix_fmt",
            "yuva444p10le",
            "-an",
            str(output_path),
        ]

    if overlay.alpha_format == "vp9_alpha":
        return [
            ffmpeg_binary,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            lavfi_src,
            "-vf",
            (
                f"format=yuva420p,"
                f"drawbox=x={box_x}:y={box_y}:w={box_w}:h={box_h}:color=0x00FF88@0.85:t=fill"
            ),
            "-frames:v",
            str(frame_count),
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-auto-alt-ref",
            "0",
            "-an",
            str(output_path),
        ]

    raise ValueError(f"Unsupported alpha_format: {overlay.alpha_format}")


def _run_with_retries(
    cmd: list[str],
    timeout_sec: float,
    max_retries: int,
    retry_backoff_sec: float,
    cwd: Path | None = None,
) -> None:
    last_error: Exception | None = None
    attempts = max(1, max_retries + 1)

    for attempt in range(1, attempts + 1):
        try:
            subprocess.run(
                cmd,
                cwd=str(cwd) if cwd is not None else None,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(retry_backoff_sec * attempt)

    detail = ""
    if isinstance(last_error, subprocess.CalledProcessError) and last_error.stderr:
        detail = f"\nstderr:\n{last_error.stderr.strip()}"
    raise RemotionRenderError(
        f"Overlay render command failed after {attempts} attempt(s): {' '.join(cmd)}\n"
        f"Error: {last_error}{detail}"
    ) from last_error


def render_overlay(
    overlay: RemotionOverlay,
    project: ProjectConfig,
    cache: OverlayCache,
    config: RemotionRunnerConfig,
    base_dir: Path | None = None,
) -> RemotionRenderResult:
    """Resolve an overlay from cache or render it into `.render_cache/` atomically."""
    lookup = cache.lookup(overlay, project, base_dir=base_dir)
    if lookup.hit:
        return RemotionRenderResult(
            overlay_id=overlay.id,
            cache_key=lookup.cache_key,
            output_path=lookup.artifact_path,
            cache_hit=True,
            mocked=config.mock_remotion,
            command=None,
        )

    cache.ensure_dir()
    ext = ALPHA_FORMAT_EXTENSIONS[overlay.alpha_format]
    tmp_output = cache.cache_dir / f".{lookup.cache_key}.{os.getpid()}.tmp{ext}"

    props_tmp_path: Path | None = None
    try:
        if config.mock_remotion:
            cmd = build_mock_remotion_command(
                overlay=overlay,
                project=project,
                output_path=tmp_output,
                ffmpeg_binary=config.ffmpeg_binary,
            )
            _run_with_retries(
                cmd=cmd,
                timeout_sec=config.timeout_sec,
                max_retries=config.max_retries,
                retry_backoff_sec=config.retry_backoff_sec,
            )
        else:
            resolved_props = prepare_remotion_props(overlay, project, base_dir=base_dir)
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                prefix=f"remotion_props_{overlay.id}_",
                encoding="utf-8",
                delete=False,
            ) as tmp_props:
                json.dump(resolved_props, tmp_props, sort_keys=True, ensure_ascii=False)
                props_tmp_path = Path(tmp_props.name)

            cmd = build_remotion_command(
                overlay=overlay,
                project=project,
                props_file=props_tmp_path,
                output_path=tmp_output,
                concurrency=config.concurrency,
                npx_binary=config.npx_binary,
            )
            _run_with_retries(
                cmd=cmd,
                timeout_sec=config.timeout_sec,
                max_retries=config.max_retries,
                retry_backoff_sec=config.retry_backoff_sec,
                cwd=base_dir,
            )

        if not tmp_output.is_file() or tmp_output.stat().st_size == 0:
            raise RemotionRenderError(
                f"Overlay '{overlay.id}' produced no output file at '{tmp_output}'."
            )

        os.replace(tmp_output, lookup.artifact_path)
        cache.write_metadata(
            cache_key=lookup.cache_key,
            overlay=overlay,
            project=project,
            mocked=config.mock_remotion,
        )

        return RemotionRenderResult(
            overlay_id=overlay.id,
            cache_key=lookup.cache_key,
            output_path=lookup.artifact_path,
            cache_hit=False,
            mocked=config.mock_remotion,
            command=cmd,
        )
    finally:
        if props_tmp_path is not None and props_tmp_path.exists():
            props_tmp_path.unlink(missing_ok=True)
        if tmp_output.exists():
            tmp_output.unlink(missing_ok=True)


def render_all_overlays_batch(
    overlays: list[RemotionOverlay],
    project: ProjectConfig,
    cache: OverlayCache,
    config: RemotionRunnerConfig,
    base_dir: Path | None = None,
) -> dict[str, RemotionRenderResult]:
    """Render all cache-missed overlays via a single Node bundle() + renderMedia() invocation."""
    results: dict[str, RemotionRenderResult] = {}
    pending: list[tuple[RemotionOverlay, str, Path, Path]] = []

    for overlay in overlays:
        lookup = cache.lookup(overlay, project, base_dir=base_dir)
        if lookup.hit:
            results[overlay.id] = RemotionRenderResult(
                overlay_id=overlay.id,
                cache_key=lookup.cache_key,
                output_path=lookup.artifact_path,
                cache_hit=True,
                mocked=False,
                command=None,
            )
            continue

        cache.ensure_dir()
        ext = ALPHA_FORMAT_EXTENSIONS[overlay.alpha_format]
        tmp_output = cache.cache_dir / f".{lookup.cache_key}.{os.getpid()}.tmp{ext}"
        pending.append((overlay, lookup.cache_key, tmp_output, lookup.artifact_path))

    if not pending:
        return results

    jobs_payload = {
        "concurrency": config.concurrency,
        "jobs": [
            {
                "id": ov.id,
                "entry_point": (
                    str((base_dir / ov.entry_point).resolve())
                    if base_dir is not None and not Path(ov.entry_point).is_absolute()
                    else ov.entry_point
                ),
                "composition_id": ov.composition_id,
                "props": prepare_remotion_props(ov, project, base_dir=base_dir),
                "width": ov.rect.w if ov.rect is not None else project.width,
                "height": ov.rect.h if ov.rect is not None else project.height,
                "fps": project.fps,
                "duration_in_frames": compute_duration_in_frames(ov.duration_sec, project.fps),
                "alpha_format": ov.alpha_format,
                "output_path": str(tmp_out),
            }
            for ov, _, tmp_out, _ in pending
        ],
    }

    batch_manifest_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix="remotion_batch_jobs_",
            encoding="utf-8",
            delete=False,
        ) as tmp_manifest:
            json.dump(jobs_payload, tmp_manifest, sort_keys=True, ensure_ascii=False)
            batch_manifest_path = Path(tmp_manifest.name)

        cmd = [config.node_binary, str(BATCH_SCRIPT_PATH), str(batch_manifest_path)]
        _run_with_retries(
            cmd=cmd,
            timeout_sec=config.timeout_sec * max(1, len(pending)),
            max_retries=config.max_retries,
            retry_backoff_sec=config.retry_backoff_sec,
            cwd=base_dir,
        )

        for ov, cache_key, tmp_out, final_path in pending:
            if not tmp_out.is_file() or tmp_out.stat().st_size == 0:
                raise RemotionRenderError(
                    f"Batch render completed without producing output for overlay '{ov.id}'."
                )
            os.replace(tmp_out, final_path)
            cache.write_metadata(
                cache_key=cache_key,
                overlay=ov,
                project=project,
                mocked=False,
            )
            results[ov.id] = RemotionRenderResult(
                overlay_id=ov.id,
                cache_key=cache_key,
                output_path=final_path,
                cache_hit=False,
                mocked=False,
                command=cmd,
            )
        return results
    finally:
        if batch_manifest_path is not None and batch_manifest_path.exists():
            batch_manifest_path.unlink(missing_ok=True)
        for _, _, tmp_out, _ in pending:
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)


def render_all_overlays(
    overlays: list[RemotionOverlay],
    project: ProjectConfig,
    cache: OverlayCache,
    config: RemotionRunnerConfig,
    base_dir: Path | None = None,
) -> dict[str, RemotionRenderResult]:
    """Render (or load from cache) every Remotion overlay declared in the timeline."""
    if config.batch_remotion and not config.mock_remotion:
        return render_all_overlays_batch(
            overlays=overlays,
            project=project,
            cache=cache,
            config=config,
            base_dir=base_dir,
        )

    results: dict[str, RemotionRenderResult] = {}
    for overlay in overlays:
        results[overlay.id] = render_overlay(
            overlay=overlay,
            project=project,
            cache=cache,
            config=config,
            base_dir=base_dir,
        )
    return results
