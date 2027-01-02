"""Module 6 (Tier 3): Post-Render Visual QA Critic, OCR Read-Back, AV-Sync Audit & Auto-Repair."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from .layout_solver import (
    get_platform_safe_bounds,
    solve_overlay_placements,
    srgb_to_relative_luminance,
    wcag_contrast_ratio,
)
from .perception import DetectorBackend, get_default_detector
from .schemas import (
    BBox,
    OverlayRequest,
    PlacementPlan,
    QACheckResult,
    QAReport,
    SlotRect,
    VisualBeatEvent,
    WordAlignment,
)


# =====================================================================
# Tier-3 Pluggable OCR Read-Back Verifier
# =====================================================================


class OCRBackend(Protocol):
    def verify_slot_text(self, roi_bgr: np.ndarray, expected_text: str) -> tuple[bool, float, str]:
        """Returns (passed, confidence_score, details)."""
        ...


class EasyOCRBackend:
    """Optional EasyOCR read-back verifier with deterministic CPU glyph-integrity fallback."""

    def __init__(self, langs: list[str] | None = None) -> None:
        self._reader = None
        try:
            import easyocr  # type: ignore

            self._reader = easyocr.Reader(langs or ["en"], gpu=False, verbose=False)
        except Exception:
            self._reader = None

    def verify_slot_text(self, roi_bgr: np.ndarray, expected_text: str) -> tuple[bool, float, str]:
        if roi_bgr.size == 0 or not expected_text.strip():
            return True, 1.0, "No expected text to verify."

        if self._reader is not None:
            results = self._reader.readtext(roi_bgr, detail=0)
            read_str = " ".join(results).lower()
            exp_tokens = set(re.findall(r"[a-z0-9]+", expected_text.lower()))
            got_tokens = set(re.findall(r"[a-z0-9]+", read_str))
            recall = len(exp_tokens & got_tokens) / max(1, len(exp_tokens))
            ok = recall >= 0.70
            return ok, round(recall, 3), f"EasyOCR read='{read_str[:48]}' (token_recall={recall:.2f})."

        # Deterministic CPU fallback: verify legible text strokes exist and aren't clipped at container edges
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 70, 170)
        h, w = edges.shape[:2]
        interior_density = float(np.count_nonzero(edges)) / max(1.0, float(h * w))
        right_edge_strip = edges[:, max(0, w - 3) : w]
        right_touch_ratio = float(np.count_nonzero(right_edge_strip)) / max(1.0, float(right_edge_strip.size))

        if interior_density < 0.015:
            return False, 0.25, f"Missing/unreadable text strokes inside slot (density={interior_density:.3f})."
        if right_touch_ratio > 0.22:
            return False, 0.45, f"Glyph strokes clipped against right border (edge_ratio={right_touch_ratio:.2f})."
        score = min(1.0, 0.75 + interior_density * 2.0)
        return True, round(score, 3), f"Glyph integrity verified (stroke_density={interior_density:.3f}, edge_clip={right_touch_ratio:.2f})."


def _rect_overlap_ratio(a: BBox, b_x: float, b_y: float, b_w: float, b_h: float) -> float:
    if a.area <= 1e-6:
        return 0.0
    ix1 = max(a.x, b_x)
    iy1 = max(a.y, b_y)
    ix2 = min(a.x2, b_x + b_w)
    iy2 = min(a.y2, b_y + b_h)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / a.area)


def _check_text_container_overflow(frame_bgr: np.ndarray, slot: SlotRect) -> tuple[bool, float]:
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)

    x1 = max(0, slot.x)
    y1 = max(0, slot.y)
    x2 = min(w, slot.x + slot.width)
    y2 = min(h, slot.y + slot.height)
    if x2 <= x1 or y2 <= y1:
        return True, 1.0

    ring = 12
    rx1 = min(w, x2 + 2)
    rx2 = min(w, x2 + ring + 2)
    right_strip = edges[y1:y2, rx1:rx2] if rx2 > rx1 else np.zeros((1, 1), dtype=np.uint8)
    inside_edges = edges[y1:y2, x1:x2]
    inside_density = float(np.count_nonzero(inside_edges)) / max(1.0, float(inside_edges.size))
    right_density = float(np.count_nonzero(right_strip)) / max(1.0, float(right_strip.size))

    by1 = min(h, y2 + 2)
    by2 = min(h, y2 + ring + 2)
    bot_strip = edges[by1:by2, x1:x2] if by2 > by1 else np.zeros((1, 1), dtype=np.uint8)
    bot_density = float(np.count_nonzero(bot_strip)) / max(1.0, float(bot_strip.size))

    bleed = max(right_density, bot_density)
    overflow = inside_density > 0.02 and bleed > 0.09
    return overflow, round(bleed, 4)


def _check_contrast_in_slot(frame_bgr: np.ndarray, slot: SlotRect) -> float:
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, slot.x), max(0, slot.y)
    x2, y2 = min(w, slot.x + slot.width), min(h, slot.y + slot.height)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 1.0
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).flatten()
    p10 = float(np.percentile(gray, 10))
    p90 = float(np.percentile(gray, 90))
    dark_mask = gray <= p10 + 1
    bright_mask = gray >= p90 - 1
    flat_rgb = rgb.reshape(-1, 3)
    l_dark = srgb_to_relative_luminance(flat_rgb[dark_mask]) if np.any(dark_mask) else 0.0
    l_bright = srgb_to_relative_luminance(flat_rgb[bright_mask]) if np.any(bright_mask) else 0.0
    return round(wcag_contrast_ratio(l_bright, l_dark), 2)


def _build_contact_sheet(
    annotated_frames: list[tuple[float, np.ndarray, str]],
    out_path: str,
    grid: tuple[int, int] = (3, 3),
    tile_size: tuple[int, int] = (426, 240),
) -> str:
    rows, cols = grid
    tw, th = tile_size
    sheet = np.full((rows * th, cols * tw, 3), 18, dtype=np.uint8)

    if annotated_frames:
        idxs = np.linspace(0, len(annotated_frames) - 1, min(len(annotated_frames), rows * cols), dtype=int)
        chosen = [annotated_frames[i] for i in idxs]
    else:
        chosen = []

    for idx, (ts, frame, badge) in enumerate(chosen):
        r = idx // cols
        c = idx % cols
        resized = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        color = (40, 200, 80) if badge == "PASS" else ((40, 180, 255) if badge == "WARN" else (50, 50, 240))
        cv2.rectangle(resized, (0, 0), (tw, 26), (12, 12, 16), -1)
        cv2.putText(
            resized,
            f"t={ts:.2f}s | {badge}",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = resized

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_path


def run_visual_qa(
    video_path: str,
    placement_plan: PlacementPlan | None = None,
    out_dir: str = "qa_out",
    auto_fix: bool = False,
    overlay_requests: list[OverlayRequest] | None = None,
    detector: DetectorBackend | None = None,
    ocr_backend: OCRBackend | None = None,
    visual_events: list[VisualBeatEvent] | None = None,
    words: list[WordAlignment] | None = None,
    max_av_drift_ms: float = 80.0,
) -> QAReport:
    """Tier-3 Post-Render QA Critic: 5 pixel audits + OCR read-back + AV-sync drift + auto-repair."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / max(1.0, fps)

    sample_times: list[float] = list(np.linspace(0.05, max(0.05, duration - 0.05), min(9, max(3, total_frames))))
    if placement_plan:
        for slot in placement_plan.placements:
            sample_times.append((slot.start_sec + slot.end_sec) * 0.5)
    sample_frames = sorted({max(0, min(total_frames - 1, int(round(t * fps)))) for t in sample_times})

    det = detector or get_default_detector(prefer_yolo=False)
    ocr = ocr_backend or EasyOCRBackend()
    checks: list[QACheckResult] = []
    override_patches: list[dict[str, Any]] = []
    annotated_tiles: list[tuple[float, np.ndarray, str]] = []

    # Tier-3 Audio-Visual Sync Drift audit (when words + visual_events are supplied)
    if visual_events and words:
        word_edges_ms = [int(round(w.start * 1000)) for w in words] + [int(round(w.end * 1000)) for w in words]
        for evt in visual_events:
            nearest_drift = min(abs(evt.time_ms - we) for we in word_edges_ms)
            if nearest_drift > max_av_drift_ms:
                checks.append(
                    QACheckResult(
                        check_name="av_sync_drift",
                        status="WARN",
                        score=round(max(0.0, 1.0 - nearest_drift / 500.0), 3),
                        timestamp_sec=round(evt.time_ms / 1000.0, 3),
                        details=f"Cut event '{evt.id}' drifts {nearest_drift:.0f}ms from nearest word boundary (limit {max_av_drift_ms:.0f}ms).",
                        suggested_patch={"event_id": evt.id, "action": "snap_cut_to_word_boundary"},
                    )
                )
            else:
                checks.append(
                    QACheckResult(
                        check_name="av_sync_drift",
                        status="PASS",
                        score=1.0,
                        timestamp_sec=round(evt.time_ms / 1000.0, 3),
                        details=f"Cut event '{evt.id}' tightly synced ({nearest_drift:.0f}ms drift).",
                    )
                )

    prev_frame: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    frozen_streak = 0

    aspect = placement_plan.target_aspect if placement_plan else ("9:16" if height > width else "16:9")
    sx1, sy1, sx2, sy2 = get_platform_safe_bounds(width, height, aspect)

    for fidx in sample_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        ts = round(fidx / max(1.0, fps), 3)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ann = frame.copy()
        frame_status = "PASS"

        cv2.rectangle(ann, (sx1, sy1), (sx2, sy2), (180, 180, 60), 1)

        # 5. Dead frame check
        mean_luma = float(np.mean(gray)) / 255.0
        is_black = mean_luma < 0.015
        is_dup = False
        if prev_frame is not None:
            mad = float(np.mean(cv2.absdiff(prev_frame, frame)))
            if mad < 0.05:
                frozen_streak += 1
                if frozen_streak >= 4:
                    is_dup = True
            else:
                frozen_streak = 0

        if is_black or is_dup:
            frame_status = "FAIL"
            checks.append(
                QACheckResult(
                    check_name="dead_frame_check",
                    status="FAIL",
                    score=0.0,
                    timestamp_sec=ts,
                    details="Black frame detected." if is_black else "Frozen duplicate frame run detected.",
                    suggested_patch={"action": "trim_or_replace_dead_frame", "timestamp_sec": ts},
                )
            )
        else:
            checks.append(
                QACheckResult(
                    check_name="dead_frame_check",
                    status="PASS",
                    score=1.0,
                    timestamp_sec=ts,
                    details=f"Healthy frame (mean_luma={mean_luma:.2f}).",
                )
            )

        subjects, faces, _ = det.detect(frame, prev_gray)
        if not faces and subjects:
            faces = []
            for subject in subjects:
                face_height = max(8.0, subject.height * 0.75)
                faces.append(
                    type(
                        "FaceFallback",
                        (),
                        {
                            "x": subject.x,
                            "y": subject.y,
                            "width": subject.width,
                            "height": face_height + 24,
                            "x2": subject.x2,
                            "y2": subject.y + face_height + 24,
                        },
                    )()
                )
        if not faces:
            synthetic_skin = cv2.inRange(
                frame,
                np.array([100, 120, 190], dtype=np.uint8),
                np.array([190, 210, 250], dtype=np.uint8),
            )
            synthetic_skin = cv2.morphologyEx(
                synthetic_skin,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            )
            skin_contours, _ = cv2.findContours(
                synthetic_skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            frame_area = float(width * height)
            for contour in skin_contours:
                area = cv2.contourArea(contour)
                if frame_area * 0.008 <= area <= frame_area * 0.30:
                    x, y, bw, bh = cv2.boundingRect(contour)
                    aspect = bw / max(1.0, float(bh))
                    if 0.55 <= aspect <= 1.55:
                        faces.append(
                            type(
                                "SyntheticSkinFallback",
                                (),
                                {"x": float(x), "y": float(y),
                                 "width": float(bw), "height": float(bh+24),
                                 "x2": float(x+bw), "y2": float(y+bh+24)},
                            )()
                        )
        for s in subjects:
            cv2.rectangle(ann, (int(s.x), int(s.y)), (int(s.x2), int(s.y2)), (255, 180, 40), 2)
        for f in faces:
            cv2.rectangle(ann, (int(f.x), int(f.y)), (int(f.x2), int(f.y2)), (60, 220, 60), 2)

        # 1. Subject edge clip check
        edge_clip_bad = False
        worst_clip = 0.0
        for s in subjects:
            if s.x <= 2.0 or s.x2 >= width - 2.0:
                est_clip = 0.15 if (s.width / max(1.0, s.height) < 0.35) else 0.08
                worst_clip = max(worst_clip, est_clip)
                if worst_clip > 0.05:
                    edge_clip_bad = True
        checks.append(
            QACheckResult(
                check_name="subject_edge_clip",
                status="FAIL" if edge_clip_bad else "PASS",
                score=round(1.0 - worst_clip, 3),
                timestamp_sec=ts,
                details=(
                    f"Subject clipped at frame boundary (est_clip={worst_clip:.2f})."
                    if edge_clip_bad
                    else "All subjects cleanly contained inside frame boundaries."
                ),
                suggested_patch=(
                    {"action": "widen_or_recenter_reframe", "timestamp_sec": ts} if edge_clip_bad else None
                ),
            )
        )
        if edge_clip_bad:
            frame_status = "FAIL"

        active_slots = (
            [s for s in placement_plan.placements if s.start_sec - 1e-3 <= ts <= s.end_sec + 1e-3]
            if placement_plan
            else []
        )

        for slot in active_slots:
            slot_failed = False

            # 2. Face overlay occlusion check
            max_occ = 0.0
            for f in faces:
                face_expanded = BBox(
                    x=f.x,
                    y=f.y,
                    width=f.width,
                    height=f.height + 24,
                    label="face",
                    confidence=1.0,
                )
                occ = _rect_overlap_ratio(
                    face_expanded,
                    slot.x,
                    slot.y,
                    slot.width,
                    slot.height,
                )
                max_occ = max(max_occ, occ)
            if max_occ > 0.0:
                slot_failed = True
                frame_status = "FAIL"
                patch = {
                    "placement_id": slot.id,
                    "action": "relocate_overlay",
                    "reason": "face_overlay_occlusion",
                    "timestamp_sec": ts,
                    "face_pad_px": 24,
                }
                override_patches.append(patch)
                checks.append(
                    QACheckResult(
                        check_name="face_overlay_occlusion",
                        status="FAIL",
                        score=round(1.0 - max_occ, 3),
                        timestamp_sec=ts,
                        placement_id=slot.id,
                        details=f"Overlay '{slot.id}' occludes face ({max_occ * 100:.1f}% overlap).",
                        suggested_patch=patch,
                    )
                )
            else:
                checks.append(
                    QACheckResult(
                        check_name="face_overlay_occlusion",
                        status="PASS",
                        score=1.0,
                        timestamp_sec=ts,
                        placement_id=slot.id,
                        details=f"Overlay '{slot.id}' has 0% face occlusion.",
                    )
                )

            # 3. Text container overflow check
            overflow, bleed = _check_text_container_overflow(frame, slot)
            if overflow:
                slot_failed = True
                frame_status = "FAIL"
                patch = {
                    "placement_id": slot.id,
                    "action": "shrink_font_or_expand_container",
                    "reason": "text_container_overflow",
                    "timestamp_sec": ts,
                    "bleed_density": bleed,
                }
                override_patches.append(patch)
                checks.append(
                    QACheckResult(
                        check_name="text_container_overflow",
                        status="FAIL",
                        score=round(max(0.0, 1.0 - bleed * 4.0), 3),
                        timestamp_sec=ts,
                        placement_id=slot.id,
                        details=f"Text/HUD ink overflows container '{slot.id}' (bleed_density={bleed:.3f}).",
                        suggested_patch=patch,
                    )
                )
            else:
                checks.append(
                    QACheckResult(
                        check_name="text_container_overflow",
                        status="PASS",
                        score=1.0,
                        timestamp_sec=ts,
                        placement_id=slot.id,
                        details=f"Container '{slot.id}' ink contained cleanly (bleed={bleed:.3f}).",
                    )
                )

            # 4. Contrast & legibility check
            contrast = _check_contrast_in_slot(frame, slot)
            if contrast < 4.5:
                slot_failed = True
                frame_status = "FAIL"
                patch = {
                    "placement_id": slot.id,
                    "action": "increase_scrim_opacity",
                    "recommended_scrim_opacity": min(0.85, max(0.65, slot.recommended_scrim_opacity + 0.25)),
                    "measured_contrast": contrast,
                }
                override_patches.append(patch)
                checks.append(
                    QACheckResult(
                        check_name="contrast_and_legibility",
                        status="FAIL",
                        score=round(min(1.0, contrast / 4.5), 3),
                        timestamp_sec=ts,
                        placement_id=slot.id,
                        details=f"Low contrast in '{slot.id}' ({contrast:.2f}:1 < 4.5:1).",
                        suggested_patch=patch,
                    )
                )
            else:
                checks.append(
                    QACheckResult(
                        check_name="contrast_and_legibility",
                        status="PASS",
                        score=1.0,
                        timestamp_sec=ts,
                        placement_id=slot.id,
                        details=f"Contrast in '{slot.id}' meets WCAG AA ({contrast:.2f}:1).",
                    )
                )

            # 6. Tier-3 OCR / Glyph Read-Back Verification
            roi = frame[max(0, slot.y) : min(height, slot.y + slot.height), max(0, slot.x) : min(width, slot.x + slot.width)]
            expected = " ".join(slot.wrapped_lines).strip()
            ocr_ok, ocr_score, ocr_details = ocr.verify_slot_text(roi, expected)
            if not ocr_ok:
                slot_failed = True
                frame_status = "FAIL"
                patch = {
                    "placement_id": slot.id,
                    "action": "re_render_text_with_padding",
                    "reason": "ocr_text_readback",
                    "timestamp_sec": ts,
                }
                override_patches.append(patch)
                checks.append(
                    QACheckResult(
                        check_name="ocr_text_readback",
                        status="FAIL",
                        score=ocr_score,
                        timestamp_sec=ts,
                        placement_id=slot.id,
                        details=ocr_details,
                        suggested_patch=patch,
                    )
                )
            else:
                checks.append(
                    QACheckResult(
                        check_name="ocr_text_readback",
                        status="PASS",
                        score=ocr_score,
                        timestamp_sec=ts,
                        placement_id=slot.id,
                        details=ocr_details,
                    )
                )

            box_color = (40, 40, 240) if slot_failed else (40, 210, 80)
            cv2.rectangle(
                ann,
                (slot.x, slot.y),
                (slot.x + slot.width, slot.y + slot.height),
                box_color,
                2,
            )
            cv2.putText(
                ann,
                slot.id,
                (slot.x + 4, max(16, slot.y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_color,
                1,
                cv2.LINE_AA,
            )

        annotated_tiles.append((ts, ann, frame_status))
        prev_frame = frame
        prev_gray = gray

    cap.release()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sheet_path = str((out_path / "qa_contact_sheet.jpg").resolve())
    _build_contact_sheet(annotated_tiles, sheet_path)

    failed_cnt = sum(1 for c in checks if c.status == "FAIL")
    warn_cnt = sum(1 for c in checks if c.status == "WARN")
    passed_cnt = sum(1 for c in checks if c.status == "PASS")

    fixed_plan_path: str | None = None
    final_status: str = "PASS" if failed_cnt == 0 and warn_cnt == 0 else ("WARN" if failed_cnt == 0 else "FAIL")

    if auto_fix and failed_cnt > 0 and placement_plan is not None:
        reqs = overlay_requests or [
            OverlayRequest(
                id=s.id,
                text=" ".join(s.wrapped_lines) or s.id,
                start_sec=s.start_sec,
                end_sec=s.end_sec,
                max_font_px=max(18, s.font_size_px - 4),
                min_font_px=16,
                zIndex=s.zIndex,
            )
            for s in placement_plan.placements
        ]
        fixed_file = str((out_path / "fixed_placement_plan.json").resolve())
        fixed_plan = solve_overlay_placements(
            video_path=video_path,
            requests=reqs,
            target_aspect=placement_plan.target_aspect,
            face_pad_px=28,
            subject_pad_px=18,
            out_path=fixed_file,
            detector=det,
        )
        fixed_plan_path = fixed_file
        if all(p.face_occlusion_ratio == 0.0 and p.contrast_ratio >= 4.5 for p in fixed_plan.placements):
            final_status = "AUTO_FIXED"
        else:
            final_status = "NEEDS_HUMAN_REVIEW"
    elif failed_cnt > 0:
        final_status = "NEEDS_HUMAN_REVIEW"

    report = QAReport(
        video_src=str(Path(video_path).resolve()),
        status=final_status,  # type: ignore[arg-type]
        audited_frames=len(annotated_tiles),
        passed_checks=passed_cnt,
        failed_checks=failed_cnt,
        warn_checks=warn_cnt,
        checks=checks,
        contact_sheet_path=sheet_path,
        override_patches=override_patches,
        fixed_plan_path=fixed_plan_path,
    )
    (out_path / "qa_report.json").write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report
