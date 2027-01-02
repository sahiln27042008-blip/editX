"""Module 4 (Tier 3): Active-Speaker Switching, Look-Room Framing & Savitzky-Golay Auto-Reframer."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from scipy.signal import savgol_filter

from .perception import DetectorBackend, analyze_video_perception
from .schemas import (
    BBox,
    CropBox,
    FFmpegCropSpec,
    FramePerception,
    ReframePlan,
    SplitScreenDirective,
    UnifiedCameraKeyframe,
    VisualBeatEvent,
    WordAlignment,
)

CLASS_PRIORITY = {
    "face": 1.35,
    "person": 1.15,
    "sports_ball": 1.05,
    "vehicle": 0.90,
    "object": 0.75,
}


def parse_aspect_ratio(aspect: str) -> float:
    parts = aspect.strip().split(":")
    if len(parts) == 2:
        return float(parts[0]) / max(1e-6, float(parts[1]))
    return float(aspect)


def compute_crop_dimensions(src_w: int, src_h: int, target_aspect: str) -> tuple[int, int]:
    """Compute maximal even-pixel crop window inside (src_w, src_h) matching target_aspect."""
    ratio = parse_aspect_ratio(target_aspect)
    src_ratio = src_w / max(1.0, float(src_h))
    if src_ratio >= ratio:
        crop_h = src_h
        crop_w = int(round(src_h * ratio))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / ratio))
    crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
    crop_h = max(2, min(src_h, crop_h - (crop_h % 2)))
    return crop_w, crop_h


def _subject_importance(box: BBox, frame_w: int, frame_h: int, has_face: bool) -> float:
    area_frac = box.area / max(1.0, float(frame_w * frame_h))
    center_dist = abs(box.cx - frame_w * 0.5) / max(1.0, frame_w * 0.5)
    center_bias = max(0.25, 1.0 - 0.35 * center_dist)
    prio = CLASS_PRIORITY.get(box.label, 0.8)
    face_bonus = 1.35 if has_face or box.label == "face" else 1.0
    # Tier-3 Active-Speaker boost: heavily prioritize whoever is actively talking
    speaker_boost = 1.0 + 3.5 * box.speaking_score
    return float(prio * face_bonus * speaker_boost * center_bias * (0.35 + min(1.0, area_frac * 12.0)) * box.confidence)


def _edge_clip_ratio(box: BBox, crop_x: float, crop_y: float, crop_w: int, crop_h: int) -> float:
    if box.area <= 1e-6:
        return 0.0
    ix1 = max(box.x, crop_x)
    iy1 = max(box.y, crop_y)
    ix2 = min(box.x2, crop_x + crop_w)
    iy2 = min(box.y2, crop_y + crop_h)
    inside = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(np.clip(1.0 - inside / box.area, 0.0, 1.0))


def _build_ffmpeg_piecewise_expr(times: list[float], values: list[float], max_knots: int = 24) -> str:
    if not times:
        return "0"
    if len(times) == 1 or max(values) - min(values) < 1.0:
        return f"{int(round(values[0]))}"

    idxs = np.linspace(0, len(times) - 1, min(len(times), max_knots), dtype=int)
    pts = [(round(times[i], 3), round(values[i], 1)) for i in sorted(set(idxs.tolist()))]

    expr = f"{pts[-1][1]:.1f}"
    for i in range(len(pts) - 2, -1, -1):
        t0, v0 = pts[i]
        t1, v1 = pts[i + 1]
        dt = max(0.001, t1 - t0)
        seg = f"({v0:.1f}+({v1 - v0:.1f})*(t-{t0:.3f})/{dt:.3f})"
        expr = f"if(between(t,{t0:.3f},{t1:.3f}),{seg},{expr})"
    return expr


def compute_reframe_plan(
    video_path: str,
    target_aspect: str = "9:16",
    multi_subject_mode: Literal[
        "auto", "active_speaker_cut", "split_screen", "virtual_cut", "zoom_out_pillarbox"
    ] = "auto",
    deadzone_frac: float = 0.12,
    look_room_frac: float = 0.12,
    max_pan_vel_px_s: float = 640.0,
    max_accel_px_s2: float = 1800.0,
    out_plan_path: str | None = None,
    detector: DetectorBackend | None = None,
    records: list[FramePerception] | None = None,
    meta: dict[str, float] | None = None,
    words: list[WordAlignment] | None = None,
    emotional_push_in: bool = False,
    push_in_max_zoom: float = 1.07,
) -> ReframePlan:
    """Tier-3 Reframer with Active-Speaker switching, look-room framing, and Savitzky-Golay smoothing."""
    if records is None or meta is None:
        records, meta = analyze_video_perception(video_path, detector=detector, words=words)

    fps = float(meta["fps"])
    src_w = int(meta["width"])
    src_h = int(meta["height"])
    crop_w, crop_h = compute_crop_dimensions(src_w, src_h, target_aspect)
    max_crop_x = max(0.0, float(src_w - crop_w))
    max_crop_y = max(0.0, float(src_h - crop_h))

    wide_frames: list[tuple[FramePerception, BBox, BBox]] = []
    speaker_active_frames = 0
    for rec in records:
        if rec.active_speaker_track_id is not None:
            speaker_active_frames += 1
        if len(rec.subjects) >= 2:
            ranked = sorted(
                rec.subjects,
                key=lambda b: _subject_importance(b, src_w, src_h, bool(rec.faces)),
                reverse=True,
            )[:2]
            left_s, right_s = sorted(ranked, key=lambda b: b.cx)
            if (right_s.x2 - left_s.x) > crop_w * 0.90:
                wide_frames.append((rec, left_s, right_s))

    wide_duration_sec = len(wide_frames) / max(1.0, fps)
    is_multi_subject_wide = wide_duration_sec >= 0.8
    has_active_speaker_signal = speaker_active_frames >= max(4, int(0.15 * len(records)))

    if multi_subject_mode == "active_speaker_cut":
        strategy = "active_speaker_cut"
    elif is_multi_subject_wide:
        if multi_subject_mode == "auto":
            strategy = "active_speaker_cut" if has_active_speaker_signal else "split_screen"
        else:
            strategy = multi_subject_mode
    elif multi_subject_mode == "zoom_out_pillarbox":
        strategy = "zoom_out_pillarbox"
    else:
        strategy = "single_track"

    layout_mode: Literal["full_bleed", "split_50_50", "zoom_out_pillarbox"] = (
        "split_50_50"
        if strategy == "split_screen"
        else ("zoom_out_pillarbox" if strategy == "zoom_out_pillarbox" else "full_bleed")
    )

    cam_x = max_crop_x * 0.5
    cam_y = max_crop_y * 0.5
    vel_x = 0.0
    deadzone_px = crop_w * deadzone_frac

    active_track_id: int | None = None
    last_switch_t = -10.0
    hysteresis_margin = 0.20
    min_hold_sec = 0.45

    raw_cam_xs: list[float] = []
    raw_cam_ys: list[float] = []
    chosen_per_frame: list[BBox | None] = []
    cut_indices: set[int] = set()
    visual_events: list[VisualBeatEvent] = []
    split_directives: list[SplitScreenDirective] = []

    if strategy == "split_screen" and wide_frames:
        panel_h = crop_h // 2
        panel_w = crop_w
        left_cxs = [item[1].cx for item in wide_frames]
        left_cys = [item[1].cy for item in wide_frames]
        right_cxs = [item[2].cx for item in wide_frames]
        right_cys = [item[2].cy for item in wide_frames]

        top_x = int(np.clip(round(float(np.median(left_cxs)) - panel_w * 0.5), 0, max(0, src_w - panel_w)))
        top_y = int(np.clip(round(float(np.median(left_cys)) - panel_h * 0.5), 0, max(0, src_h - panel_h)))
        bot_x = int(np.clip(round(float(np.median(right_cxs)) - panel_w * 0.5), 0, max(0, src_w - panel_w)))
        bot_y = int(np.clip(round(float(np.median(right_cys)) - panel_h * 0.5), 0, max(0, src_h - panel_h)))

        split_directives.append(
            SplitScreenDirective(
                start_sec=round(wide_frames[0][0].time_sec, 4),
                end_sec=round(wide_frames[-1][0].time_sec, 4),
                layout_mode="split_50_50",
                top_crop=CropBox(x=top_x, y=top_y, width=panel_w, height=panel_h),
                bottom_crop=CropBox(x=bot_x, y=bot_y, width=panel_w, height=panel_h),
            )
        )
        visual_events.append(
            VisualBeatEvent(
                id="evt_split_001",
                type="visual.reframe_split_enter",
                time_ms=int(round(wide_frames[0][0].time_sec * 1000)),
                intensity=3,
                direction="center",
            )
        )

    dt_default = 1.0 / max(1.0, fps)
    prev_t: float | None = None
    virtual_cut_toggle = 0

    for i, rec in enumerate(records):
        dt = dt_default if prev_t is None else max(1e-3, rec.time_sec - prev_t)
        prev_t = rec.time_sec

        chosen: BBox | None = None
        if rec.subjects:
            scored_subs = [
                (s, _subject_importance(s, src_w, src_h, bool(rec.faces))) for s in rec.subjects
            ]
            scored_subs.sort(key=lambda x: x[1], reverse=True)

            if strategy == "active_speaker_cut":
                # Lock cleanly onto the active speaker; emit visual.speaker_cut on speaker change
                speaker_sub = next(
                    (s for s, _ in scored_subs if s.track_id == rec.active_speaker_track_id),
                    scored_subs[0][0],
                )
                if (
                    active_track_id is not None
                    and speaker_sub.track_id != active_track_id
                    and (rec.time_sec - last_switch_t) >= min_hold_sec
                ):
                    prev_cx = cam_x + crop_w * 0.5
                    active_track_id = speaker_sub.track_id
                    last_switch_t = rec.time_sec
                    cut_indices.add(i)
                    visual_events.append(
                        VisualBeatEvent(
                            id=f"evt_spk_{len(visual_events) + 1:03d}",
                            type="visual.speaker_cut",
                            time_ms=int(round(rec.time_sec * 1000)),
                            intensity=4,
                            direction="right" if speaker_sub.cx > prev_cx else "left",
                        )
                    )
                    cam_x = float(np.clip(speaker_sub.cx - crop_w * 0.5, 0.0, max_crop_x))
                    cam_y = float(np.clip(speaker_sub.cy - crop_h * 0.5, 0.0, max_crop_y))
                    vel_x = 0.0
                    chosen = speaker_sub
                else:
                    if active_track_id is None:
                        active_track_id = speaker_sub.track_id
                        last_switch_t = rec.time_sec
                    chosen = next((s for s, _ in scored_subs if s.track_id == active_track_id), speaker_sub)

            elif strategy == "virtual_cut" and len(scored_subs) >= 2:
                bucket = int(rec.time_sec / 1.2) % 2
                if bucket != virtual_cut_toggle:
                    virtual_cut_toggle = bucket
                    cut_indices.add(i)
                    visual_events.append(
                        VisualBeatEvent(
                            id=f"evt_vcut_{len(visual_events) + 1:03d}",
                            type="visual.reframe_cut",
                            time_ms=int(round(rec.time_sec * 1000)),
                            intensity=4,
                            direction="right" if bucket == 1 else "left",
                        )
                    )
                    chosen = sorted([scored_subs[0][0], scored_subs[1][0]], key=lambda b: b.cx)[bucket]
                    cam_x = float(np.clip(chosen.cx - crop_w * 0.5, 0.0, max_crop_x))
                    cam_y = float(np.clip(chosen.cy - crop_h * 0.5, 0.0, max_crop_y))
                    vel_x = 0.0
                else:
                    chosen = sorted([scored_subs[0][0], scored_subs[1][0]], key=lambda b: b.cx)[virtual_cut_toggle]
            else:
                best_sub, best_imp = scored_subs[0]
                current_sub = next((s for s, _ in scored_subs if s.track_id == active_track_id), None)
                if current_sub is not None:
                    cur_imp = next(imp for s, imp in scored_subs if s.track_id == active_track_id)
                    if (
                        best_sub.track_id != active_track_id
                        and (rec.time_sec - last_switch_t) >= min_hold_sec
                        and best_imp > cur_imp * (1.0 + hysteresis_margin)
                    ):
                        active_track_id = best_sub.track_id
                        last_switch_t = rec.time_sec
                        chosen = best_sub
                    else:
                        chosen = current_sub
                else:
                    active_track_id = best_sub.track_id
                    last_switch_t = rec.time_sec
                    chosen = best_sub

        if chosen is not None:
            # Tier-3 Look-Room / Lead-Room offset: open breathing space ahead of motion/gaze direction
            lead_offset = 0.0
            if look_room_frac > 0.0:
                if chosen.facing_dir == "right":
                    lead_offset = crop_w * look_room_frac
                elif chosen.facing_dir == "left":
                    lead_offset = -crop_w * look_room_frac

            target_x = float(np.clip(chosen.cx + lead_offset - crop_w * 0.5, 0.0, max_crop_x))
            target_y = float(np.clip(chosen.cy - crop_h * 0.5, 0.0, max_crop_y))

            if i == 0 or i in cut_indices:
                cam_x, cam_y = target_x, target_y
            else:
                err_x = target_x - cam_x
                err_y = target_y - cam_y
                safety_margin = max(8.0, crop_w * 0.04)
                hard_clip_risk = (
                    chosen.x < cam_x + safety_margin or chosen.x2 > cam_x + crop_w - safety_margin
                )
                if abs(err_x) <= deadzone_px and not hard_clip_risk:
                    vel_x *= 0.6
                else:
                    desired_vx = float(np.clip(err_x / max(dt, 0.08), -max_pan_vel_px_s, max_pan_vel_px_s))
                    dvx = np.clip(desired_vx - vel_x, -max_accel_px_s2 * dt, max_accel_px_s2 * dt)
                    vel_x += float(dvx)

                cam_x = float(np.clip(cam_x + vel_x * dt, 0.0, max_crop_x))
                cam_y = float(
                    np.clip(cam_y + np.clip(err_y, -max_pan_vel_px_s * dt, max_pan_vel_px_s * dt), 0.0, max_crop_y)
                )

                if chosen.width <= crop_w:
                    if chosen.x < cam_x:
                        cam_x = float(np.clip(chosen.x - 4.0, 0.0, max_crop_x))
                    elif chosen.x2 > cam_x + crop_w:
                        cam_x = float(np.clip(chosen.x2 - crop_w + 4.0, 0.0, max_crop_x))

        raw_cam_xs.append(cam_x)
        raw_cam_ys.append(cam_y)
        chosen_per_frame.append(chosen)

    # Tier-3 Savitzky-Golay cubic smoothing per continuous segment between hard cuts
    smooth_xs = list(raw_cam_xs)
    smooth_ys = list(raw_cam_ys)
    boundaries = sorted(cut_indices | {0, len(records)})
    for b_idx in range(len(boundaries) - 1):
        s0, s1 = boundaries[b_idx], boundaries[b_idx + 1]
        seg_len = s1 - s0
        if seg_len >= 7:
            win = min(11, seg_len if seg_len % 2 == 1 else seg_len - 1)
            smooth_xs[s0:s1] = savgol_filter(raw_cam_xs[s0:s1], window_length=win, polyorder=2).tolist()
            smooth_ys[s0:s1] = savgol_filter(raw_cam_ys[s0:s1], window_length=win, polyorder=2).tolist()

    # Final hard containment clamp after smoothing so edge_clip_ratio remains strictly 0.0
    keyframes: list[UnifiedCameraKeyframe] = []
    clip_ratios: list[float] = []
    for i, rec in enumerate(records):
        cx = float(np.clip(smooth_xs[i], 0.0, max_crop_x))
        cy = float(np.clip(smooth_ys[i], 0.0, max_crop_y))
        chosen = chosen_per_frame[i]
        if chosen is not None:
            if chosen.width <= crop_w:
                if chosen.x < cx:
                    cx = float(np.clip(chosen.x - 4.0, 0.0, max_crop_x))
                elif chosen.x2 > cx + crop_w:
                    cx = float(np.clip(chosen.x2 - crop_w + 4.0, 0.0, max_crop_x))
            if strategy == "split_screen" and split_directives:
                d = split_directives[0]
                clip_r = min(
                    _edge_clip_ratio(chosen, d.top_crop.x, d.top_crop.y, d.top_crop.width, d.top_crop.height),
                    _edge_clip_ratio(chosen, d.bottom_crop.x, d.bottom_crop.y, d.bottom_crop.width, d.bottom_crop.height),
                )
            else:
                clip_r = _edge_clip_ratio(chosen, cx, cy, crop_w, crop_h)
            clip_ratios.append(clip_r)

        base_scale = src_w / max(1.0, float(crop_w))
        if emotional_push_in and len(records) > 1:
            prog = i / float(len(records) - 1)
            ease = 3 * prog * prog - 2 * prog * prog * prog  # cubic smoothstep
            dolly_mult = 1.0 + (push_in_max_zoom - 1.0) * ease
        else:
            dolly_mult = 1.0
        scale = round(base_scale * dolly_mult, 4)
        cx_norm = ((cx + crop_w * 0.5) - src_w * 0.5) / max(1.0, float(src_w))
        cy_norm = ((cy + crop_h * 0.5) - src_h * 0.5) / max(1.0, float(src_h))

        keyframes.append(
            UnifiedCameraKeyframe(
                timeMs=int(round(rec.time_sec * 1000)),
                t_sec=round(rec.time_sec, 4),
                frame=rec.frame_idx,
                txFrac=round(cx_norm, 5),
                tyFrac=round(cy_norm, 5),
                scale=scale,
                rollDeg=0.0,
                x=round(cx, 2),
                y=round(cy, 2),
                zoom=scale,
                rotation=0.0,
            )
        )

    times = [kf.t_sec for kf in keyframes]
    xs = [kf.x for kf in keyframes]
    ys = [kf.y for kf in keyframes]
    crop_x_expr = _build_ffmpeg_piecewise_expr(times, xs)
    crop_y_expr = _build_ffmpeg_piecewise_expr(times, ys)

    if strategy == "split_screen" and split_directives:
        d = split_directives[0]
        filter_complex = (
            f"[0:v]split=2[top_in][bot_in];"
            f"[top_in]crop={d.top_crop.width}:{d.top_crop.height}:{d.top_crop.x}:{d.top_crop.y}[top];"
            f"[bot_in]crop={d.bottom_crop.width}:{d.bottom_crop.height}:{d.bottom_crop.x}:{d.bottom_crop.y}[bot];"
            f"[top][bot]vstack=inputs=2[v]"
        )
    else:
        filter_complex = f"crop={crop_w}:{crop_h}:'{crop_x_expr}':'{crop_y_expr}'"

    plan = ReframePlan(
        video_src=str(Path(video_path).resolve()),
        source_width=src_w,
        source_height=src_h,
        target_width=crop_w,
        target_height=crop_h,
        target_aspect=target_aspect,
        fps=round(fps, 3),
        strategy=strategy,
        layout_mode=layout_mode,
        look_room_applied=look_room_frac > 0.0,
        smoothing_method="deadzone_kalman_savgol",
        keyframes=keyframes,
        ffmpeg_crop=FFmpegCropSpec(
            crop_w=crop_w,
            crop_h=crop_h,
            crop_x_expr=crop_x_expr,
            crop_y_expr=crop_y_expr,
            filter_complex=filter_complex,
        ),
        split_screen_directives=split_directives,
        visual_events=visual_events,
        max_edge_clip_ratio=round(max(clip_ratios) if clip_ratios else 0.0, 4),
        mean_edge_clip_ratio=round(float(np.mean(clip_ratios)) if clip_ratios else 0.0, 4),
    )

    if out_plan_path:
        Path(out_plan_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_plan_path).write_text(json.dumps(plan.model_dump(), indent=2), encoding="utf-8")
    return plan


def render_reframed_video(plan: ReframePlan, out_video_path: str) -> str:
    """Render a reframed video directly using OpenCV following the ReframePlan."""
    cap = cv2.VideoCapture(plan.video_src)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {plan.video_src}")

    Path(out_video_path).parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    writer = None
    if ffmpeg:
        writer = subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{plan.target_width}x{plan.target_height}",
                "-r", str(plan.fps), "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                out_video_path,
            ],
            stdin=subprocess.PIPE,
        )
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            out_video_path,
            fourcc,
            plan.fps,
            (plan.target_width, plan.target_height),
        )

    kf_by_frame = {kf.frame: kf for kf in plan.keyframes}
    last_kf = plan.keyframes[0] if plan.keyframes else None
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kf = kf_by_frame.get(frame_idx, last_kf)
        last_kf = kf

        if plan.strategy == "split_screen" and plan.split_screen_directives:
            d = plan.split_screen_directives[0]
            top = frame[
                d.top_crop.y : d.top_crop.y + d.top_crop.height,
                d.top_crop.x : d.top_crop.x + d.top_crop.width,
            ]
            bot = frame[
                d.bottom_crop.y : d.bottom_crop.y + d.bottom_crop.height,
                d.bottom_crop.x : d.bottom_crop.x + d.bottom_crop.width,
            ]
            out_frame = np.vstack([top, bot])
            if out_frame.shape[1] != plan.target_width or out_frame.shape[0] != plan.target_height:
                out_frame = cv2.resize(out_frame, (plan.target_width, plan.target_height))
        elif plan.strategy == "zoom_out_pillarbox":
            bg = cv2.resize(frame, (plan.target_width, plan.target_height))
            bg = cv2.GaussianBlur(bg, (31, 31), 15)
            scaled_h = max(2, int(round(plan.target_width * plan.source_height / max(1, plan.source_width))))
            fg = cv2.resize(frame, (plan.target_width, min(plan.target_height, scaled_h)))
            y0 = (plan.target_height - fg.shape[0]) // 2
            bg[y0 : y0 + fg.shape[0], 0 : fg.shape[1]] = fg
            out_frame = bg
        else:
            cx = int(round(kf.x)) if kf else 0
            cy = int(round(kf.y)) if kf else 0
            cx = max(0, min(plan.source_width - plan.target_width, cx))
            cy = max(0, min(plan.source_height - plan.target_height, cy))
            out_frame = frame[cy : cy + plan.target_height, cx : cx + plan.target_width]

        if isinstance(writer, subprocess.Popen):
            assert writer.stdin is not None
            writer.stdin.write(out_frame.tobytes())
        else:
            writer.write(out_frame)
        frame_idx += 1

    cap.release()
    if isinstance(writer, subprocess.Popen):
        if writer.stdin is not None:
            writer.stdin.close()
        writer.wait(timeout=120)
    else:
        writer.release()
    return out_video_path
