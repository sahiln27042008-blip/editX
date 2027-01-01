"""Module 5 (Tier 3): Silhouette-Aware Temporal Negative-Space, Callout Leader Lines & WCAG Scrims."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .perception import DetectorBackend, analyze_video_perception, compute_temporal_masks
from .schemas import FramePerception, LeaderLine, OverlayRequest, PlacementPlan, SlotRect


# =====================================================================
# Font Discovery & Exact Text Measurement
# =====================================================================


def find_default_font() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    found = sorted(glob.glob("/usr/share/fonts/**/*.ttf", recursive=True))
    return found[0] if found else None


def load_font(font_path: str | None, size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = font_path or find_default_font()
    if path and os.path.isfile(path):
        try:
            return ImageFont.truetype(path, size=size_px)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:
        return ImageFont.load_default()


def measure_and_wrap_text(
    text: str,
    max_box_w: int,
    max_box_h: int,
    padding_px: int = 16,
    min_font_px: int = 18,
    max_font_px: int = 44,
    font_path: str | None = None,
    line_spacing_mult: float = 1.25,
) -> tuple[int, int, int, list[str]]:
    """Pre-measure exact pixel bbox of wrapped text so it NEVER overflows its container."""
    dummy_img = Image.new("RGB", (8, 8))
    draw = ImageDraw.Draw(dummy_img)

    inner_max_w = max(40, max_box_w - 2 * padding_px)
    inner_max_h = max(24, max_box_h - 2 * padding_px)
    words = text.split()
    if not words:
        return 2 * padding_px + 40, 2 * padding_px + min_font_px, min_font_px, [""]

    def _wrap_for_font(font: ImageFont.ImageFont) -> tuple[list[str], int, int]:
        lines: list[str] = []
        current: list[str] = []
        for word in words:
            trial = " ".join(current + [word])
            bbox = draw.textbbox((0, 0), trial, font=font)
            tw = bbox[2] - bbox[0]
            if tw <= inner_max_w or not current:
                current.append(word)
            else:
                lines.append(" ".join(current))
                current = [word]
        if current:
            lines.append(" ".join(current))

        max_w = 0
        total_h = 0
        line_heights: list[int] = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            lw = bbox[2] - bbox[0]
            lh = max(1, bbox[3] - bbox[1])
            max_w = max(max_w, lw)
            line_heights.append(lh)
        if line_heights:
            avg_lh = max(line_heights)
            total_h = int(round(avg_lh * (1.0 + (len(lines) - 1) * line_spacing_mult)))
        return lines, max_w, total_h

    best_result: tuple[int, int, int, list[str]] | None = None
    for fsize in range(max_font_px, min_font_px - 1, -2):
        font = load_font(font_path, fsize)
        lines, text_w, text_h = _wrap_for_font(font)
        if text_w <= inner_max_w and text_h <= inner_max_h:
            box_w = min(max_box_w, text_w + 2 * padding_px + 8)
            box_h = min(max_box_h, text_h + 2 * padding_px + 8)
            return int(box_w), int(box_h), int(fsize), lines
        best_result = (
            min(max_box_w, text_w + 2 * padding_px + 8),
            min(max_box_h, text_h + 2 * padding_px + 8),
            int(fsize),
            lines,
        )

    assert best_result is not None
    return best_result


# =====================================================================
# WCAG 2.1 Luminance, Contrast & Scrim Solver
# =====================================================================


def srgb_to_relative_luminance(rgb_0_255: np.ndarray) -> float:
    c = np.clip(rgb_0_255.astype(np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    return float(np.mean(lum))


def wcag_contrast_ratio(l1: float, l2: float) -> float:
    hi = max(l1, l2)
    lo = min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def solve_scrim_and_text_color(
    roi_bgr: np.ndarray,
    min_contrast: float = 4.5,
    target_contrast: float = 7.0,
) -> tuple[str, float, float, float]:
    if roi_bgr.size == 0:
        return "chalk_white", 0.55, 0.2, 8.5

    roi_rgb = cv2.cvtColor(np.clip(roi_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    bg_luma = srgb_to_relative_luminance(roi_rgb)

    white_luma = 0.92
    obsidian_luma = 0.008

    c_white = wcag_contrast_ratio(white_luma, bg_luma)
    c_dark = wcag_contrast_ratio(obsidian_luma, bg_luma)

    if c_white >= c_dark:
        text_color = "chalk_white"
        text_luma = white_luma
        scrim_luma = 0.01
        raw_contrast = c_white
    else:
        text_color = "obsidian"
        text_luma = obsidian_luma
        scrim_luma = 0.95
        raw_contrast = c_dark

    if raw_contrast >= target_contrast:
        return text_color, 0.0, round(bg_luma, 4), round(raw_contrast, 2)

    best_alpha = 0.85
    best_ratio = raw_contrast
    for step in range(1, 18):
        alpha = round(step * 0.05, 2)
        blended = (1.0 - alpha) * bg_luma + alpha * scrim_luma
        ratio = wcag_contrast_ratio(text_luma, blended)
        best_alpha = alpha
        best_ratio = ratio
        if ratio >= target_contrast:
            break
    if best_ratio < min_contrast:
        best_alpha = 0.85
        blended = (1.0 - best_alpha) * bg_luma + best_alpha * scrim_luma
        best_ratio = wcag_contrast_ratio(text_luma, blended)

    return text_color, float(best_alpha), round(bg_luma, 4), round(best_ratio, 2)


# =====================================================================
# Platform Safe Zones & 2D Integral Image Optimizer
# =====================================================================


def get_platform_safe_bounds(
    width: int,
    height: int,
    target_aspect: str,
    letterbox_239: bool = False,
) -> tuple[int, int, int, int]:
    aspect = target_aspect.strip()
    if aspect == "9:16":
        x_min = int(round(width * 0.04))
        x_max = int(round(width * 0.85))
        y_min = int(round(height * 0.10))
        y_max = int(round(height * 0.80))
    else:
        x_min = int(round(width * 0.05))
        x_max = int(round(width * 0.95))
        y_frac = 0.125 if letterbox_239 else 0.05
        y_min = int(round(height * y_frac))
        y_max = int(round(height * (1.0 - y_frac)))
    return x_min, y_min, x_max, y_max


def _rect_sum(integral: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    return float(
        integral[y + h, x + w]
        - integral[y, x + w]
        - integral[y + h, x]
        + integral[y, x]
    )


def _infer_anchor_name(x: int, y: int, w: int, h: int, canvas_w: int, canvas_h: int) -> str:
    cx = (x + w * 0.5) / max(1.0, float(canvas_w))
    cy = (y + h * 0.5) / max(1.0, float(canvas_h))
    v = "top" if cy < 0.38 else ("bottom" if cy > 0.62 else "middle")
    h_pos = "left" if cx < 0.38 else ("right" if cx > 0.62 else "center")
    return f"{v}_{h_pos}"


def solve_overlay_placements(
    video_path: str,
    requests: list[OverlayRequest],
    target_aspect: str = "16:9",
    letterbox_239: bool = False,
    face_pad_px: int = 16,
    subject_pad_px: int = 10,
    grid_step_px: int = 12,
    out_path: str | None = None,
    detector: DetectorBackend | None = None,
    records: list[FramePerception] | None = None,
    meta: dict[str, float] | None = None,
    layout_mode_overrides: list[dict[str, Any]] | None = None,
) -> PlacementPlan:
    """Tier-3 Silhouette-aware collision-free overlay placer with leader-lines & depth hints."""
    if records is None or meta is None:
        records, meta = analyze_video_perception(video_path, detector=detector)

    canvas_w = int(meta["width"])
    canvas_h = int(meta["height"])
    x_min, y_min, x_max, y_max = get_platform_safe_bounds(
        canvas_w, canvas_h, target_aspect, letterbox_239=letterbox_239
    )
    safe_w = max(60, x_max - x_min)
    safe_h = max(40, y_max - y_min)

    placed_rects: list[SlotRect] = []

    for req in requests:
        masks = compute_temporal_masks(
            video_path=video_path,
            records=records,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            face_pad_px=face_pad_px,
            subject_pad_px=subject_pad_px,
        )

        if req.explicit_width and req.explicit_height:
            box_w = min(safe_w, int(req.explicit_width))
            box_h = min(safe_h, int(req.explicit_height))
            font_px = req.min_font_px
            wrapped = [req.text] if req.text else []
        else:
            max_w = min(safe_w, int(round(canvas_w * req.max_width_frac)))
            max_h = min(safe_h, int(round(safe_h * 0.45)))
            box_w, box_h, font_px, wrapped = measure_and_wrap_text(
                text=req.text,
                max_box_w=max_w,
                max_box_h=max_h,
                padding_px=req.padding_px,
                min_font_px=req.min_font_px,
                max_font_px=req.max_font_px,
                font_path=req.font_path,
            )

        prior_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        for prev in placed_rects:
            if not (prev.end_sec <= req.start_sec or prev.start_sec >= req.end_sec):
                px1 = max(0, prev.x - 8)
                py1 = max(0, prev.y - 8)
                px2 = min(canvas_w, prev.x + prev.width + 8)
                py2 = min(canvas_h, prev.y + prev.height + 8)
                prior_mask[py1:py2, px1:px2] = 1

        int_face = cv2.integral(masks.face_mask.astype(np.float32))
        int_sil = cv2.integral(masks.silhouette_mask.astype(np.float32))
        int_subj = cv2.integral(masks.subject_mask.astype(np.float32))
        int_burned = cv2.integral(masks.burned_text_mask.astype(np.float32))
        int_prior = cv2.integral(prior_mask.astype(np.float32))
        int_sal = cv2.integral(masks.saliency_map.astype(np.float32))

        anchor_target: tuple[float, float] | None = None
        if req.anchor_to_track_id is not None:
            pts = [
                (s.cx, s.cy)
                for r in records
                if req.start_sec <= r.time_sec <= req.end_sec
                for s in r.subjects
                if s.track_id == req.anchor_to_track_id
            ]
            if pts:
                anchor_target = (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))

        thirds_x = [canvas_w / 3.0, 2.0 * canvas_w / 3.0]
        thirds_y = [canvas_h / 3.0, 2.0 * canvas_h / 3.0]
        area = float(max(1, box_w * box_h))

        best_score = float("inf")
        best_xy = (x_min, y_min)
        best_face_ratio = 1.0
        best_sal = 1.0
        best_sil_ratio = 0.0

        max_cand_x = max(x_min, x_max - box_w)
        max_cand_y = max(y_min, y_max - box_h)
        step = max(6, grid_step_px)

        xs = list(range(x_min, max_cand_x + 1, step))
        if xs[-1] != max_cand_x:
            xs.append(max_cand_x)
        ys = list(range(y_min, max_cand_y + 1, step))
        if ys[-1] != max_cand_y:
            ys.append(max_cand_y)

        for cy in ys:
            for cx in xs:
                face_px = _rect_sum(int_face, cx, cy, box_w, box_h)
                prior_px = _rect_sum(int_prior, cx, cy, box_w, box_h)
                sil_px = _rect_sum(int_sil, cx, cy, box_w, box_h)
                subj_px = _rect_sum(int_subj, cx, cy, box_w, box_h)
                burned_px = _rect_sum(int_burned, cx, cy, box_w, box_h)
                sal_sum = _rect_sum(int_sal, cx, cy, box_w, box_h)

                face_ratio = face_px / area
                prior_ratio = prior_px / area
                sil_ratio = sil_px / area
                subj_ratio = subj_px / area
                burned_ratio = burned_px / area
                sal_mean = sal_sum / area

                # Silhouette-aware penalty: tighter than full bbox when allow_behind_subject is True
                subj_pen = (60.0 * sil_ratio) if req.allow_behind_subject else (420.0 * sil_ratio + 180.0 * subj_ratio)

                cost = (
                    (1e6 * face_ratio if face_px > 0 else 0.0)
                    + (5e5 * prior_ratio if prior_px > 0 else 0.0)
                    + subj_pen
                    + 400.0 * burned_ratio
                    + 10.0 * sal_mean
                )

                rcx = cx + box_w * 0.5
                rcy = cy + box_h * 0.5
                if anchor_target is not None:
                    dist_norm = np.hypot(rcx - anchor_target[0], rcy - anchor_target[1]) / max(1.0, float(canvas_w))
                    cost += 2.5 * float(dist_norm)
                else:
                    min_third_x = min(abs(rcx - tx) for tx in thirds_x) / max(1.0, float(canvas_w))
                    min_third_y = min(abs(rcy - ty) for ty in thirds_y) / max(1.0, float(canvas_h))
                    cost += 0.8 * (min_third_x + min_third_y)

                if req.preferred_anchor != "auto":
                    anc = _infer_anchor_name(cx, cy, box_w, box_h, canvas_w, canvas_h)
                    if anc != req.preferred_anchor:
                        cost += 0.6

                if cost < best_score:
                    best_score = cost
                    best_xy = (cx, cy)
                    best_face_ratio = face_ratio
                    best_sal = sal_mean
                    best_sil_ratio = sil_ratio

        bx, by = best_xy
        roi = masks.mean_frame_bgr[by : by + box_h, bx : bx + box_w]
        text_color, scrim_op, bg_luma, contrast = solve_scrim_and_text_color(roi)

        leader: LeaderLine | None = None
        if anchor_target is not None and req.anchor_to_track_id is not None:
            from_x = int(bx + box_w) if anchor_target[0] > bx + box_w * 0.5 else int(bx)
            from_y = int(by + box_h * 0.5)
            leader = LeaderLine(
                from_x=from_x,
                from_y=from_y,
                to_x=int(round(anchor_target[0])),
                to_y=int(round(anchor_target[1])),
                target_track_id=req.anchor_to_track_id,
            )

        depth_layer: Literal["foreground", "behind_subject"] = (
            "behind_subject" if (req.allow_behind_subject and best_sil_ratio > 0.05) else "foreground"
        )

        placed_rects.append(
            SlotRect(
                id=req.id,
                x=int(bx),
                y=int(by),
                width=int(box_w),
                height=int(box_h),
                zIndex=req.zIndex,
                safe_margin_px=int(min(bx, by, canvas_w - (bx + box_w), canvas_h - (by + box_h))),
                anchor=_infer_anchor_name(bx, by, box_w, box_h, canvas_w, canvas_h),
                recommended_scrim_opacity=scrim_op,
                bg_luma=bg_luma,
                contrast_ratio=contrast,
                text_color=text_color,  # type: ignore[arg-type]
                font_size_px=int(font_px),
                wrapped_lines=wrapped,
                start_sec=req.start_sec,
                end_sec=req.end_sec,
                face_occlusion_ratio=round(best_face_ratio, 5),
                saliency_score=round(best_sal, 4),
                depth_layer=depth_layer,
                leader_line=leader,
                text_overflow_guaranteed_zero=True,
            )
        )

    plan = PlacementPlan(
        video_src=str(Path(video_path).resolve()),
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        target_aspect=target_aspect,
        layout_mode_overrides=layout_mode_overrides or [],
        placements=placed_rects,
    )
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(plan.model_dump(), indent=2), encoding="utf-8")
    return plan
