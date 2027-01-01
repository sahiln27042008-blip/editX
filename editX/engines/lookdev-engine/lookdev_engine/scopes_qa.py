"""Module 8: Broadcast Color QA & Before/After Verification (`scopes_qa.py`).

Computes objective broadcast Rec.709 color metrics:
  - Luma clipping % (crushed blacks < 2%, blown whites > 98%)
  - Skin-tone vectorscope hue drift (flags shift outside safe I-line corridor)
  - Shot-to-shot CIE Delta-E consistency across frame/cut boundaries
  - Rec.709 gamut legality check

Exports ``color_qa_report.json`` (PASS | WARN | FAIL) and a split-wipe
side-by-side ``before_after_preview.jpg`` for fast visual inspection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .skin_guard import build_skin_matte

REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _to_f32(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _circular_hue_diff_deg(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    diff = np.abs(h1 - h2)
    return np.minimum(diff, 360.0 - diff)


def _mean_lab(rgb_f32: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(np.clip(rgb_f32, 0.0, 1.0), cv2.COLOR_RGB2LAB)
    return np.mean(lab.reshape(-1, 3), axis=0).astype(np.float32)


def compute_frame_metrics(
    graded_rgb: np.ndarray,
    before_rgb: Optional[np.ndarray] = None,
) -> Dict:
    """Compute broadcast color QA metrics for a single frame."""
    raw = np.asarray(graded_rgb)
    is_float = raw.dtype.kind == "f"
    out_of_gamut_pct = 0.0
    if is_float:
        oor = (raw < -0.005) | (raw > 1.005)
        out_of_gamut_pct = float(np.mean(np.any(oor, axis=-1)) * 100.0)

    g = _to_f32(raw)
    luma = (
        g[..., 0] * REC709_LUMA[0]
        + g[..., 1] * REC709_LUMA[1]
        + g[..., 2] * REC709_LUMA[2]
    )
    crushed_pct = float(np.mean(luma < 0.02) * 100.0)
    blown_pct = float(np.mean(luma > 0.98) * 100.0)

    skin_hue_drift_deg = 0.0
    skin_coverage_pct = 0.0
    if before_rgb is not None:
        b = _to_f32(before_rgb)
        if b.shape[:2] != g.shape[:2]:
            b = cv2.resize(b, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
        matte = build_skin_matte(b)
        mask = matte > 0.45
        skin_coverage_pct = float(np.mean(mask) * 100.0)
        if np.count_nonzero(mask) >= 16:
            hsv_b = cv2.cvtColor(b, cv2.COLOR_RGB2HSV)
            hsv_g = cv2.cvtColor(g, cv2.COLOR_RGB2HSV)
            diffs = _circular_hue_diff_deg(hsv_b[..., 0][mask], hsv_g[..., 0][mask])
            skin_hue_drift_deg = float(np.median(diffs))

    return {
        "crushed_blacks_pct": round(crushed_pct, 3),
        "blown_whites_pct": round(blown_pct, 3),
        "out_of_gamut_pct": round(out_of_gamut_pct, 3),
        "mean_luma": round(float(np.mean(luma)), 4),
        "skin_coverage_pct": round(skin_coverage_pct, 3),
        "skin_hue_drift_deg": round(skin_hue_drift_deg, 3),
        "mean_lab": [round(float(v), 3) for v in _mean_lab(g)],
    }


def _evaluate_status(summary: Dict) -> tuple[str, List[str]]:
    flags: List[str] = []
    status = "PASS"

    def _bump(level: str, msg: str) -> None:
        nonlocal status
        flags.append(msg)
        if level == "FAIL":
            status = "FAIL"
        elif level == "WARN" and status != "FAIL":
            status = "WARN"

    if summary["crushed_blacks_pct"] > 12.0:
        _bump("FAIL", f"Severe crushed blacks ({summary['crushed_blacks_pct']:.1f}% > 12%)")
    elif summary["crushed_blacks_pct"] > 5.0:
        _bump("WARN", f"Elevated crushed blacks ({summary['crushed_blacks_pct']:.1f}% > 5%)")

    if summary["blown_whites_pct"] > 8.0:
        _bump("FAIL", f"Severe blown whites ({summary['blown_whites_pct']:.1f}% > 8%)")
    elif summary["blown_whites_pct"] > 2.5:
        _bump("WARN", f"Elevated blown whites ({summary['blown_whites_pct']:.1f}% > 2.5%)")

    if summary["skin_coverage_pct"] >= 0.5:
        if summary["skin_hue_drift_deg"] > 14.0:
            _bump("FAIL", f"Skin hue drift outside safe I-line ({summary['skin_hue_drift_deg']:.1f}° > 14°)")
        elif summary["skin_hue_drift_deg"] > 8.0:
            _bump("WARN", f"Noticeable skin hue drift ({summary['skin_hue_drift_deg']:.1f}° > 8°)")

    if summary["max_cut_delta_e"] > 18.0:
        _bump("FAIL", f"Large shot-to-shot CIE ΔE jump ({summary['max_cut_delta_e']:.1f} > 18)")
    elif summary["max_cut_delta_e"] > 10.0:
        _bump("WARN", f"Moderate shot-to-shot CIE ΔE jump ({summary['max_cut_delta_e']:.1f} > 10)")

    if summary["out_of_gamut_pct"] > 1.0:
        _bump("FAIL", f"Rec.709 gamut overflow ({summary['out_of_gamut_pct']:.2f}% > 1%)")

    return status, flags


def save_before_after_preview(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    out_path: str | Path,
    *,
    mode: str = "split",
) -> Path:
    """Export a high-clarity before-vs-after preview JPEG for Telegram/Discord QA."""
    b_u8 = np.clip(np.round(_to_f32(before_rgb) * 255.0), 0, 255).astype(np.uint8)
    a_u8 = np.clip(np.round(_to_f32(after_rgb) * 255.0), 0, 255).astype(np.uint8)
    h, w = a_u8.shape[:2]
    if b_u8.shape[:2] != (h, w):
        b_u8 = cv2.resize(b_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    if mode == "side_by_side":
        canvas = np.concatenate([b_u8, a_u8], axis=1)
        divider_x = w
    else:
        split_x = w // 2
        canvas = a_u8.copy()
        canvas[:, :split_x] = b_u8[:, :split_x]
        divider_x = split_x

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.line([(divider_x, 0), (divider_x, h)], fill=(255, 255, 255), width=2)
    draw.rectangle([12, 12, 118, 40], fill=(0, 0, 0))
    draw.text((22, 19), "BEFORE", fill=(230, 230, 230))
    right_x = max(divider_x + 12, 130)
    draw.rectangle([right_x, 12, right_x + 92, 40], fill=(0, 0, 0))
    draw.text((right_x + 14, 19), "AFTER", fill=(255, 210, 120))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="JPEG", quality=92)
    return out


def audit_frames(
    graded_frames: List[np.ndarray],
    before_frames: Optional[List[np.ndarray]] = None,
) -> Dict:
    """Audit a sequence of graded frames and optional matching before frames."""
    if not graded_frames:
        raise ValueError("graded_frames cannot be empty")

    per_frame = []
    labs = []
    for i, gf in enumerate(graded_frames):
        bf = before_frames[i] if (before_frames and i < len(before_frames)) else None
        m = compute_frame_metrics(gf, bf)
        m["sample_index"] = i
        per_frame.append(m)
        labs.append(np.asarray(m["mean_lab"], dtype=np.float32))

    # Shot-to-shot CIE Delta-E between consecutive sampled frames
    delta_es = [
        float(np.linalg.norm(labs[i] - labs[i - 1]))
        for i in range(1, len(labs))
    ]
    max_de = max(delta_es) if delta_es else 0.0
    mean_de = float(np.mean(delta_es)) if delta_es else 0.0

    summary = {
        "samples": len(per_frame),
        "crushed_blacks_pct": round(float(np.mean([m["crushed_blacks_pct"] for m in per_frame])), 3),
        "blown_whites_pct": round(float(np.mean([m["blown_whites_pct"] for m in per_frame])), 3),
        "out_of_gamut_pct": round(float(np.mean([m["out_of_gamut_pct"] for m in per_frame])), 3),
        "mean_luma": round(float(np.mean([m["mean_luma"] for m in per_frame])), 4),
        "skin_coverage_pct": round(float(np.mean([m["skin_coverage_pct"] for m in per_frame])), 3),
        "skin_hue_drift_deg": round(float(np.mean([m["skin_hue_drift_deg"] for m in per_frame])), 3),
        "mean_cut_delta_e": round(mean_de, 3),
        "max_cut_delta_e": round(max_de, 3),
    }
    status, flags = _evaluate_status(summary)
    return {
        "status": status,
        "flags": flags,
        "summary": summary,
        "frames": per_frame,
    }


def _sample_video_frames(path: str | Path, num_samples: int = 12) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video for QA audit: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = np.unique(np.linspace(0, max(total - 1, 0), max(1, num_samples)).astype(int))
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def audit_video(
    graded_video_path: str | Path,
    out_dir: str | Path,
    *,
    before_video_path: Optional[str | Path] = None,
    num_samples: int = 12,
    preview_mode: str = "split",
) -> Dict:
    """Run full broadcast Rec.709 QA on a graded clip and export report + preview JPEG."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    graded_frames = _sample_video_frames(graded_video_path, num_samples=num_samples)
    before_frames = (
        _sample_video_frames(before_video_path, num_samples=num_samples)
        if before_video_path
        else None
    )

    report = audit_frames(graded_frames, before_frames)
    report["graded_video"] = str(graded_video_path)
    if before_video_path:
        report["before_video"] = str(before_video_path)

    report_path = out / "color_qa_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Export before/after comparison image from the middle sampled frame
    mid = len(graded_frames) // 2
    ref_img = before_frames[min(mid, len(before_frames) - 1)] if before_frames else graded_frames[mid]
    preview_path = out / "before_after_preview.jpg"
    save_before_after_preview(ref_img, graded_frames[mid], preview_path, mode=preview_mode)

    return {
        "status": report["status"],
        "report_path": str(report_path),
        "preview_path": str(preview_path),
        "report": report,
    }
