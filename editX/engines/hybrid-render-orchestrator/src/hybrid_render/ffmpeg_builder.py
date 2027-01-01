"""FFmpeg filter_complex graph builder and executor for final MP4 assembly."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .schema import (
    AspectBarsConfig,
    PipTrack,
    RemotionOverlay,
    TimelineManifest,
    VideoCodec,
)


class FFmpegRenderError(RuntimeError):
    """Raised when FFmpeg fails during final video/audio assembly."""


@dataclass(frozen=True)
class CompositeLayer:
    """Unified sortable overlay layer representing either a PiP clip or Remotion alpha clip."""

    z_index: int
    order: int
    kind: Literal["pip", "remotion"]
    id: str
    pip: PipTrack | None = None
    remotion: RemotionOverlay | None = None


@dataclass(frozen=True)
class FFmpegPlan:
    """Complete FFmpeg invocation plan and human-inspectable filtergraph."""

    command: list[str]
    filter_complex: str
    resolved_codec: VideoCodec
    codec_warning: str | None
    output_path: Path
    layer_order: list[tuple[int, str, str]]

    def format_shell_command(self) -> str:
        return " ".join(shlex.quote(arg) for arg in self.command)


def resolve_path(raw_path: str, base_dir: Path | None) -> Path:
    """Resolve a manifest path relative to the manifest directory if not absolute."""
    path = Path(raw_path)
    if not path.is_absolute() and base_dir is not None:
        return (base_dir / path).resolve()
    return path


def snap_to_frame(seconds: float, fps: float) -> float:
    """Snap a timestamp or duration to the nearest exact integer frame boundary."""
    return round(seconds * fps) / fps


def resolve_video_codec(
    requested_codec: VideoCodec,
    ffmpeg_binary: str = "ffmpeg",
    probe_nvenc: bool = True,
) -> tuple[VideoCodec, str | None]:
    """Return usable video codec, gracefully falling back from h264_nvenc to libx264."""
    if requested_codec == "libx264":
        return "libx264", None

    if not probe_nvenc:
        return requested_codec, None

    try:
        proc = subprocess.run(
            [
                ffmpeg_binary,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.04",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return "h264_nvenc", None
    except (OSError, subprocess.TimeoutExpired):
        pass

    return (
        "libx264",
        "Requested codec 'h264_nvenc' is unavailable on this host; falling back to 'libx264'.",
    )


def _compute_aspect_bar_boxes(
    bars: AspectBarsConfig,
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    """Return list of (x, y, w, h) rectangles for letterbox/pillarbox bars."""
    boxes: list[tuple[int, int, int, int]] = []
    if bars.ratio is not None:
        current_ratio = width / height
        if bars.ratio > current_ratio:
            active_h = int(round(width / bars.ratio))
            bar_h = max(0, (height - active_h) // 2)
            if bar_h > 0:
                boxes.append((0, 0, width, bar_h))
                boxes.append((0, height - bar_h, width, bar_h))
        elif bars.ratio < current_ratio:
            active_w = int(round(height * bars.ratio))
            bar_w = max(0, (width - active_w) // 2)
            if bar_w > 0:
                boxes.append((0, 0, bar_w, height))
                boxes.append((width - bar_w, 0, bar_w, height))

    if bars.top > 0:
        boxes.append((0, 0, width, bars.top))
    if bars.bottom > 0:
        boxes.append((0, max(0, height - bars.bottom), width, bars.bottom))
    if bars.left > 0:
        boxes.append((0, 0, bars.left, height))
    if bars.right > 0:
        boxes.append((max(0, width - bars.right), 0, bars.right, height))

    return boxes


def _fmt_sec(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def build_ffmpeg_plan(
    manifest: TimelineManifest,
    overlay_paths: dict[str, Path],
    base_dir: Path | None = None,
    ffmpeg_binary: str = "ffmpeg",
    probe_nvenc: bool = True,
) -> FFmpegPlan:
    """Build the complete FFmpeg CLI command and filter_complex graph from a validated manifest."""
    project = manifest.project
    width = project.width
    height = project.height
    fps = project.fps
    fps_str = _fmt_sec(fps)
    total_dur = snap_to_frame(manifest.total_duration_sec, fps)
    total_dur_str = _fmt_sec(total_dur)

    resolved_codec, codec_warning = resolve_video_codec(
        project.codec,
        ffmpeg_binary=ffmpeg_binary,
        probe_nvenc=probe_nvenc,
    )

    input_args: list[str] = []
    next_input_idx = 0

    def add_input(path: Path, pre_args: list[str] | None = None) -> int:
        nonlocal next_input_idx
        if pre_args:
            input_args.extend(pre_args)
        input_args.extend(["-i", str(path)])
        idx = next_input_idx
        next_input_idx += 1
        return idx

    # 1. Register base track inputs (sorted by timeline_start_sec)
    sorted_base = sorted(manifest.base_tracks, key=lambda t: t.timeline_start_sec)
    base_input_indices: dict[str, int] = {}
    for track in sorted_base:
        base_input_indices[track.id] = add_input(resolve_path(track.src, base_dir))

    # 2. Build unified z_index-sorted overlay list (PiPs + Remotion overlays)
    layers: list[CompositeLayer] = []
    order_counter = 0
    for pip in manifest.pip_tracks:
        layers.append(
            CompositeLayer(
                z_index=pip.z_index,
                order=order_counter,
                kind="pip",
                id=pip.id,
                pip=pip,
            )
        )
        order_counter += 1

    for overlay in manifest.remotion_overlays:
        layers.append(
            CompositeLayer(
                z_index=overlay.z_index,
                order=order_counter,
                kind="remotion",
                id=overlay.id,
                remotion=overlay,
            )
        )
        order_counter += 1

    layers.sort(key=lambda layer: (layer.z_index, layer.order))

    layer_input_indices: dict[str, int] = {}
    for layer in layers:
        if layer.kind == "pip" and layer.pip is not None:
            layer_input_indices[layer.id] = add_input(resolve_path(layer.pip.src, base_dir))
        elif layer.kind == "remotion" and layer.remotion is not None:
            if layer.id not in overlay_paths:
                raise KeyError(
                    f"Missing rendered overlay artifact path for Remotion overlay '{layer.id}'."
                )
            ov_path = overlay_paths[layer.id]
            # VP9 alpha requires explicit libvpx-vp9 decoder before -i to preserve alpha channel.
            pre = ["-c:v", "libvpx-vp9"] if layer.remotion.alpha_format == "vp9_alpha" else None
            layer_input_indices[layer.id] = add_input(ov_path, pre_args=pre)

    # 3. Register audio inputs
    audio_cfg = manifest.audio
    master_audio_idx: int | None = None
    bus_input_indices: list[tuple[str, int]] = []
    if audio_cfg.master_audio is not None:
        master_audio_idx = add_input(resolve_path(audio_cfg.master_audio, base_dir))
    elif audio_cfg.buses is not None:
        for bus_name, bus_path in audio_cfg.buses.active_paths():
            bus_input_indices.append((bus_name, add_input(resolve_path(bus_path, base_dir))))

    # 4. Construct filter_complex
    filters: list[str] = []

    # 4a. Base canvas & base tracks (frame-locked boundaries)
    filters.append(
        f"color=c=black:s={width}x{height}:r={fps_str}:d={total_dur_str},format=yuv420p[canvas_0]"
    )
    current_video = "canvas_0"

    for i, track in enumerate(sorted_base):
        inp_idx = base_input_indices[track.id]
        base_lbl = f"base_{i}"
        next_canvas = f"canvas_{i + 1}"

        tl_start = snap_to_frame(track.timeline_start_sec, fps)
        tl_end = snap_to_frame(track.timeline_end_sec, fps)

        chain = (
            f"[{inp_idx}:v]"
            f"trim=start={_fmt_sec(track.in_sec)}:end={_fmt_sec(track.out_sec)},"
            f"setpts=PTS-STARTPTS,"
            f"fps={fps_str},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1"
        )
        if track.transition_in is not None and track.transition_in.duration_sec > 0:
            fade_dur = _fmt_sec(snap_to_frame(track.transition_in.duration_sec, fps))
            chain += f",format=yuva420p,fade=t=in:st=0:d={fade_dur}:alpha=1"
        if tl_start > 0:
            chain += f",setpts=PTS-STARTPTS+{_fmt_sec(tl_start)}/TB"
        chain += f"[{base_lbl}]"
        filters.append(chain)

        start_s = _fmt_sec(tl_start)
        end_s = _fmt_sec(tl_end)
        filters.append(
            f"[{current_video}][{base_lbl}]"
            f"overlay=x=0:y=0:eof_action=pass:enable='between(t,{start_s},{end_s})'"
            f"[{next_canvas}]"
        )
        current_video = next_canvas

    # 4b. Composite PiP tracks & Remotion overlays strictly by z_index (frame-locked timing)
    layer_order: list[tuple[int, str, str]] = []
    for k, layer in enumerate(layers):
        layer_order.append((layer.z_index, layer.kind, layer.id))
        inp_idx = layer_input_indices[layer.id]
        next_video = f"comp_{k}"

        if layer.kind == "pip" and layer.pip is not None:
            pip = layer.pip
            snapped_start = snap_to_frame(pip.start_sec, fps)
            snapped_end = snap_to_frame(pip.end_sec, fps)
            snapped_dur = max(1 / fps, snapped_end - snapped_start)
            start_s = _fmt_sec(snapped_start)
            end_s = _fmt_sec(snapped_end)
            dur_s = _fmt_sec(snapped_dur)
            pip_lbl = f"pip_{k}"

            pip_chain = (
                f"[{inp_idx}:v]"
                f"trim=start={_fmt_sec(pip.in_sec)}:duration={dur_s},"
                f"setpts=PTS-STARTPTS+{start_s}/TB,"
                f"fps={fps_str},"
                f"scale={pip.rect.w}:{pip.rect.h},"
                f"setsar=1[{pip_lbl}]"
            )
            filters.append(pip_chain)

            if pip.blend_mode == "normal":
                filters.append(
                    f"[{current_video}][{pip_lbl}]"
                    f"overlay=x={pip.rect.x}:y={pip.rect.y}:eof_action=pass:"
                    f"enable='between(t,{start_s},{end_s})'"
                    f"[{next_video}]"
                )
            else:
                keep_lbl = f"{current_video}_keep_{k}"
                roi_src_lbl = f"{current_video}_roisrc_{k}"
                roi_lbl = f"{current_video}_roi_{k}"
                pip_fmt_lbl = f"{pip_lbl}_fmt"
                blended_lbl = f"{pip_lbl}_blend"

                filters.append(f"[{current_video}]split=2[{keep_lbl}][{roi_src_lbl}]")
                filters.append(
                    f"[{roi_src_lbl}]crop={pip.rect.w}:{pip.rect.h}:{pip.rect.x}:{pip.rect.y},"
                    f"format=gbrp[{roi_lbl}]"
                )
                filters.append(f"[{pip_lbl}]format=gbrp[{pip_fmt_lbl}]")
                filters.append(
                    f"[{roi_lbl}][{pip_fmt_lbl}]"
                    f"blend=all_mode={pip.blend_mode}:shortest=0,format=yuva420p[{blended_lbl}]"
                )
                filters.append(
                    f"[{keep_lbl}][{blended_lbl}]"
                    f"overlay=x={pip.rect.x}:y={pip.rect.y}:eof_action=pass:"
                    f"enable='between(t,{start_s},{end_s})'"
                    f"[{next_video}]"
                )

            current_video = next_video

        elif layer.kind == "remotion" and layer.remotion is not None:
            ov = layer.remotion
            snapped_start = snap_to_frame(ov.start_sec, fps)
            frame_count = max(1, round(ov.duration_sec * fps))
            snapped_end = snapped_start + (frame_count / fps)
            start_s = _fmt_sec(snapped_start)
            end_s = _fmt_sec(snapped_end)
            rem_lbl = f"rem_{k}"

            rem_chain = (
                f"[{inp_idx}:v]"
                f"setpts=PTS-STARTPTS+{start_s}/TB,"
                f"fps={fps_str}"
            )
            if ov.rect is not None:
                rem_chain += f",scale={ov.rect.w}:{ov.rect.h},setsar=1"
                x_pos, y_pos = ov.rect.x, ov.rect.y
            else:
                x_pos, y_pos = 0, 0
            rem_chain += f",format=yuva420p[{rem_lbl}]"
            filters.append(rem_chain)

            filters.append(
                f"[{current_video}][{rem_lbl}]"
                f"overlay=x={x_pos}:y={y_pos}:format=auto:eof_action=pass:"
                f"enable='between(t,{start_s},{end_s})'"
                f"[{next_video}]"
            )
            current_video = next_video

    # 4c. Optional letterbox / aspect bars
    if project.aspect_bars is not None:
        boxes = _compute_aspect_bar_boxes(project.aspect_bars, width=width, height=height)
        if boxes:
            draw_chain = ",".join(
                f"drawbox=x={bx}:y={by}:w={bw}:h={bh}:color={project.aspect_bars.color}:t=fill"
                for bx, by, bw, bh in boxes
            )
            filters.append(f"[{current_video}]{draw_chain}[v_bars]")
            current_video = "v_bars"

    # 4d. Reserved post_fx hook (no-op when disabled)
    if manifest.post_fx.enabled and manifest.post_fx.ffmpeg_vf:
        filters.append(f"[{current_video}]{manifest.post_fx.ffmpeg_vf.strip()}[v_postfx]")
        current_video = "v_postfx"

    # 4e. Final pixel format for Rec.709 H.264 output
    filters.append(f"[{current_video}]format=yuv420p[vout]")

    # 4f. Audio chain (master_audio OR amix buses + J/L-cut offset + conditional loudnorm)
    has_audio = master_audio_idx is not None or len(bus_input_indices) > 0
    if has_audio:
        audio_post_filters: list[str] = []
        offset = audio_cfg.audio_offset_sec
        if offset > 0:
            delay_ms = int(round(offset * 1000))
            audio_post_filters.append(f"adelay={delay_ms}:all=1")
        elif offset < 0:
            audio_post_filters.append(f"atrim=start={_fmt_sec(abs(offset))},asetpts=PTS-STARTPTS")

        if audio_cfg.should_normalize:
            audio_post_filters.append("loudnorm=I=-14:TP=-1.0:LRA=11")

        if master_audio_idx is not None:
            if audio_post_filters:
                filters.append(f"[{master_audio_idx}:a]{','.join(audio_post_filters)}[aout]")
            else:
                filters.append(f"[{master_audio_idx}:a]anull[aout]")
        else:
            if len(bus_input_indices) == 1:
                only_idx = bus_input_indices[0][1]
                chain_body = ",".join(audio_post_filters) if audio_post_filters else "anull"
                filters.append(f"[{only_idx}:a]{chain_body}[aout]")
            else:
                bus_labels = "".join(f"[{idx}:a]" for _, idx in bus_input_indices)
                mix_expr = (
                    f"{bus_labels}amix=inputs={len(bus_input_indices)}:"
                    f"duration=longest:dropout_transition=0:normalize=0"
                )
                if audio_post_filters:
                    mix_expr += "," + ",".join(audio_post_filters)
                filters.append(f"{mix_expr}[aout]")

    filter_complex = ";\n".join(filters)
    output_path = resolve_path(project.output_path, base_dir)

    cmd: list[str] = [
        ffmpeg_binary,
        "-y",
        "-hide_banner",
        *input_args,
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
    ]

    if has_audio:
        cmd.extend(
            [
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-b:a",
                project.audio_bitrate,
                "-ar",
                str(project.audio_sample_rate),
            ]
        )
    else:
        cmd.append("-an")

    cmd.extend(["-c:v", resolved_codec])
    if resolved_codec == "libx264":
        cmd.extend([
            "-preset", project.preset,
            "-crf", str(project.crf),
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
        ])
    else:
        cmd.extend(["-preset", "p4", "-cq", str(project.crf)])

    cmd.extend(
        [
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-t",
            total_dur_str,
            str(output_path),
        ]
    )

    return FFmpegPlan(
        command=cmd,
        filter_complex=filter_complex,
        resolved_codec=resolved_codec,
        codec_warning=codec_warning,
        output_path=output_path,
        layer_order=layer_order,
    )


def execute_ffmpeg_plan(plan: FFmpegPlan) -> Path:
    """Execute a built FFmpegPlan and verify that the output MP4 exists."""
    plan.output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            plan.command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise FFmpegRenderError(
            f"FFmpeg render failed (exit {exc.returncode}).\n"
            f"Command: {plan.format_shell_command()}\n"
            f"stderr:\n{exc.stderr.strip()}"
        ) from exc

    if not plan.output_path.is_file() or plan.output_path.stat().st_size == 0:
        raise FFmpegRenderError(f"FFmpeg exited 0 but output file is missing: {plan.output_path}")
    return plan.output_path
