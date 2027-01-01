"""Module 9b: Automated Matte & Depth QA Auditor + 4-Panel Diagnostic Sheet.

Computes:
- temporal_area_flicker_pct (>15% FAIL, >8% WARN)
- edge_halo_score (>0.32 FAIL, >0.18 WARN)
- hole_and_island_count (>6 FAIL, >2 WARN)
- depth_pump_score (>0.12 FAIL, >0.06 WARN)

Emits comp_qa_report.json (PASS | WARN | FAIL + actionable fix hints) and
comp_qa_sheet.jpg (RGB | Alpha Matte | Depth Heatmap | Final Composite).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from compositing_engine.color_math import linear_to_uint8, over, premultiply, to_linear


@dataclass(frozen=True)
class QAThresholds:
    """PASS / WARN / FAIL thresholds for automated compositing QA."""

    flicker_warn_pct: float = 8.0
    flicker_fail_pct: float = 15.0
    halo_warn: float = 0.18
    halo_fail: float = 0.32
    hole_island_warn: int = 2
    hole_island_fail: int = 6
    depth_pump_warn: float = 0.06
    depth_pump_fail: float = 0.12


def compute_temporal_area_flicker_pct(mattes: list[np.ndarray]) -> float:
    """Measure max frame-to-frame relative foreground area jump (%)."""
    if len(mattes) < 2:
        return 0.0
    areas = [float((np.asarray(m, dtype=np.float32) >= 0.5).sum()) for m in mattes]
    jumps: list[float] = []
    for prev_a, curr_a in zip(areas[:-1], areas[1:]):
        denom = max(prev_a, curr_a, 1.0)
        jumps.append(abs(curr_a - prev_a) / denom * 100.0)
    return float(max(jumps)) if jumps else 0.0


def compute_edge_halo_score(
    frames_rgb: list[np.ndarray],
    mattes: list[np.ndarray],
) -> float:
    """Measure boundary color spike in semi-transparent edge band vs inner foreground."""
    scores: list[float] = []
    for rgb, m in zip(frames_rgb, mattes):
        a = np.clip(np.asarray(m, dtype=np.float32), 0.0, 1.0)
        lin = to_linear(rgb)
        edge = (a > 0.05) & (a < 0.95)
        inner = a >= 0.95
        if not np.any(edge) or not np.any(inner):
            continue
        inner_mean = lin[inner].mean(axis=0)
        edge_colors = lin[edge]
        dist = np.linalg.norm(edge_colors - inner_mean[None, :], axis=-1)
        scores.append(float(np.percentile(dist, 90)))
    return float(np.mean(scores)) if scores else 0.0


def compute_hole_and_island_count(mattes: list[np.ndarray]) -> int:
    """Count maximum interior holes + detached small islands across frames."""
    max_defects = 0
    for m in mattes:
        a = np.asarray(m, dtype=np.float32)
        binary = (a >= 0.5).astype(np.uint8)
        # Count detached foreground islands (all components minus the largest main subject)
        num_fg, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        islands = max(0, num_fg - 2) if num_fg > 1 else 0

        # Count enclosed holes inside foreground
        filled = ndimage.binary_fill_holes(binary > 0).astype(np.uint8)
        holes_mask = (filled - binary).astype(np.uint8)
        num_holes, _ = cv2.connectedComponents(holes_mask, connectivity=8)
        holes = max(0, num_holes - 1)

        max_defects = max(max_defects, int(islands + holes))
    return max_defects


def compute_depth_pump_score(depths: list[np.ndarray] | None) -> float:
    """Measure frame-to-frame depth range/median pumping across the shot."""
    if not depths or len(depths) < 2:
        return 0.0
    stats = []
    for d in depths:
        arr = np.clip(np.asarray(d, dtype=np.float32), 0.0, 1.0)
        med = float(np.median(arr))
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        stats.append((med, iqr))
    drifts = [
        abs(c_med - p_med) + abs(c_iqr - p_iqr)
        for (p_med, p_iqr), (c_med, c_iqr) in zip(stats[:-1], stats[1:])
    ]
    return float(max(drifts)) if drifts else 0.0


def render_qa_sheet(
    frame_rgb: np.ndarray,
    matte: np.ndarray,
    *,
    depth: np.ndarray | None = None,
    composite_rgb: np.ndarray | None = None,
    out_path: str | Path,
) -> Path:
    """Render 4-panel diagnostic sheet: RGB | Alpha Matte | Depth Heatmap | Final Composite."""
    h, w = frame_rgb.shape[:2]
    a = np.clip(np.asarray(matte, dtype=np.float32), 0.0, 1.0)

    panel_rgb = frame_rgb.copy()
    matte_u8 = np.rint(a * 255.0).astype(np.uint8)
    panel_matte = np.stack([matte_u8, matte_u8, matte_u8], axis=-1)

    if depth is not None:
        d_u8 = np.rint(np.clip(depth, 0.0, 1.0) * 255.0).astype(np.uint8)
        if d_u8.shape[:2] != (h, w):
            d_u8 = cv2.resize(d_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        heat_bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
        panel_depth = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    else:
        panel_depth = np.full((h, w, 3), 24, dtype=np.uint8)

    if composite_rgb is not None:
        panel_comp = (
            cv2.resize(composite_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            if composite_rgb.shape[:2] != (h, w)
            else composite_rgb.copy()
        )
    else:
        # Composite over a dark obsidian checkerboard for immediate halo inspection
        checker = np.zeros((h, w, 3), dtype=np.uint8)
        tile = max(8, min(h, w) // 16)
        yy, xx = np.indices((h, w))
        grid = ((yy // tile) + (xx // tile)) % 2 == 0
        checker[grid] = (28, 30, 36)
        checker[~grid] = (16, 18, 22)
        fg_p = premultiply(to_linear(frame_rgb), a)
        bg_p = premultiply(to_linear(checker), np.ones((h, w), dtype=np.float32))
        panel_comp = linear_to_uint8(over(fg_p, bg_p)[..., :3])

    labels = ["RGB", "Alpha Matte", "Depth Heatmap", "Final Composite"]
    panels = [panel_rgb, panel_matte, panel_depth, panel_comp]
    annotated: list[np.ndarray] = []
    for p, lbl in zip(panels, labels):
        bgr = cv2.cvtColor(p, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (min(w, 220), 28), (12, 12, 16), -1)
        cv2.putText(
            bgr,
            lbl,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        annotated.append(bgr)

    sheet_bgr = np.concatenate(annotated, axis=1)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


def run_qa_audit(
    frames_rgb: list[np.ndarray],
    mattes: list[np.ndarray],
    *,
    depths: list[np.ndarray] | None = None,
    composites_rgb: list[np.ndarray] | None = None,
    out_dir: str | Path | None = None,
    thresholds: QAThresholds | None = None,
) -> dict[str, Any]:
    """Run automated Matte & Depth QA, emit comp_qa_report.json and comp_qa_sheet.jpg."""
    if not frames_rgb or not mattes:
        raise ValueError("frames_rgb and mattes must be non-empty")
    th = thresholds or QAThresholds()

    flicker_pct = compute_temporal_area_flicker_pct(mattes)
    halo_score = compute_edge_halo_score(frames_rgb, mattes)
    hole_island_cnt = compute_hole_and_island_count(mattes)
    depth_pump = compute_depth_pump_score(depths)

    status = "PASS"
    fix_hints: list[str] = []

    def escalate(level: str) -> None:
        nonlocal status
        if level == "FAIL":
            status = "FAIL"
        elif level == "WARN" and status == "PASS":
            status = "WARN"

    if flicker_pct > th.flicker_fail_pct:
        escalate("FAIL")
        fix_hints.append(
            f"temporal_area_flicker_pct={flicker_pct:.1f}% exceeds {th.flicker_fail_pct}%: "
            "enable --stabilize (bidirectional optical-flow EMA) or switch to rvm_gpu."
        )
    elif flicker_pct > th.flicker_warn_pct:
        escalate("WARN")
        fix_hints.append(
            f"temporal_area_flicker_pct={flicker_pct:.1f}% above {th.flicker_warn_pct}%: "
            "increase static_prev_weight in temporal_stabilizer."
        )

    if halo_score > th.halo_fail:
        escalate("FAIL")
        fix_hints.append(
            f"edge_halo_score={halo_score:.3f} exceeds {th.halo_fail}: "
            "enable --decontaminate and add slight sub-pixel erode_px=0.5..1.5."
        )
    elif halo_score > th.halo_warn:
        escalate("WARN")
        fix_hints.append(
            f"edge_halo_score={halo_score:.3f} above {th.halo_warn}: "
            "run foreground color decontamination in linear space."
        )

    if hole_island_cnt > th.hole_island_fail:
        escalate("FAIL")
        fix_hints.append(
            f"hole_and_island_count={hole_island_cnt} exceeds {th.hole_island_fail}: "
            "enable fill_holes=True and raise min_area_frac in MatteRefineConfig."
        )
    elif hole_island_cnt > th.hole_island_warn:
        escalate("WARN")
        fix_hints.append(
            f"hole_and_island_count={hole_island_cnt} above {th.hole_island_warn}: "
            "increase min_area_frac to clean stray islands."
        )

    if depths is not None:
        if depth_pump > th.depth_pump_fail:
            escalate("FAIL")
            fix_hints.append(
                f"depth_pump_score={depth_pump:.3f} exceeds {th.depth_pump_fail}: "
                "lock shot-level p2..p98 calibration and enable temporal depth EMA."
            )
        elif depth_pump > th.depth_pump_warn:
            escalate("WARN")
            fix_hints.append(
                f"depth_pump_score={depth_pump:.3f} above {th.depth_pump_warn}: "
                "increase temporal EMA weight on depth_engine."
            )

    report: dict[str, Any] = {
        "schema_version": "editx.compositing.qa_report.v1",
        "status": status,
        "frame_count": len(mattes),
        "metrics": {
            "temporal_area_flicker_pct": round(flicker_pct, 3),
            "edge_halo_score": round(halo_score, 4),
            "hole_and_island_count": int(hole_island_cnt),
            "depth_pump_score": round(depth_pump, 4),
        },
        "thresholds": asdict(th),
        "fix_hints": fix_hints,
        "diagnostic_sheet": None,
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        mid = len(frames_rgb) // 2
        sheet_path = render_qa_sheet(
            frames_rgb[mid],
            mattes[mid],
            depth=depths[mid] if depths is not None else None,
            composite_rgb=composites_rgb[mid] if composites_rgb is not None else None,
            out_path=out_p / "comp_qa_sheet.jpg",
        )
        report["diagnostic_sheet"] = str(sheet_path)
        (out_p / "comp_qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
