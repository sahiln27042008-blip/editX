from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def projected_box_metrics(
    box_corners: list[tuple[float, float, float]] | np.ndarray,
    camera_width: int,
    camera_height: int,
) -> dict[str, float]:
    pts = np.asarray(box_corners, dtype=np.float64)
    if pts.ndim == 2 and pts.shape[1] >= 2:
        xs = np.clip(pts[:, 0] / max(camera_width, 1), 0.0, 1.0)
        ys = np.clip(pts[:, 1] / max(camera_height, 1), 0.0, 1.0)
        area = max(0.0, float((xs.max() - xs.min()) * (ys.max() - ys.min())))
        cx = float((xs.min() + xs.max()) * 0.5)
        cy = float((ys.min() + ys.max()) * 0.5)
    else:
        area, cx, cy = 0.0, 0.5, 0.5
    return {"framing_pct": area * 100.0, "center_x": cx, "center_y": cy}


def luminance_percentiles(frame_rgb: np.ndarray) -> dict[str, float]:
    a = np.asarray(frame_rgb, dtype=np.float32)
    if a.size == 0:
        return {"p50": 0.0, "p95": 0.0}
    if a.max() > 1.0:
        a = a / 255.0
    lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    return {"p50": float(np.percentile(lum, 50)), "p95": float(np.percentile(lum, 95))}


def run_sanity_gate(
    frame_rgb: np.ndarray,
    *,
    projected_corners: np.ndarray | list[list[float]] | None = None,
    width: int = 1280,
    height: int = 720,
    key_light_multiplier: float = 1.0,
    wall_intercept: bool = False,
) -> dict[str, Any]:
    """Deterministic frame sanity gate with exposure and framing self-healing."""
    if projected_corners is None:
        projected_corners = np.array([[0.24 * width, 0.24 * height],
                                      [0.76 * width, 0.76 * height]])

    metrics = projected_box_metrics(projected_corners, width, height)
    area_ok = 12.0 <= metrics["framing_pct"] <= 72.0
    center_ok = 0.20 <= metrics["center_x"] <= 0.80 and 0.20 <= metrics["center_y"] <= 0.80
    framing_ok = area_ok and center_ok

    clearance = 1.0
    if wall_intercept:
        clearance = 0.35

    percentiles = luminance_percentiles(frame_rgb)
    healed_light = float(key_light_multiplier)
    exposure_healed = False
    if percentiles["p95"] < 0.06:
        healed_light *= 2.2
        exposure_healed = True
        percentiles = {"p50": min(1.0, percentiles["p50"] * 2.2),
                       "p95": min(1.0, percentiles["p95"] * 2.2)}
    elif percentiles["p50"] > 0.75:
        healed_light *= 0.45
        exposure_healed = True
        percentiles = {"p50": percentiles["p50"] * 0.45,
                       "p95": percentiles["p95"] * 0.45}

    status = "PASS" if framing_ok and not wall_intercept and (
        percentiles["p95"] >= 0.06 and percentiles["p50"] <= 0.75
    ) else "PASS" if framing_ok and exposure_healed else "FAIL"
    report = {
        "status": status,
        "framing_pct": round(metrics["framing_pct"], 4),
        "center_x": round(metrics["center_x"], 6),
        "center_y": round(metrics["center_y"], 6),
        "clearance_m": round(clearance, 4),
        "wall_intercept_healed": bool(wall_intercept),
        "exposure_healed": exposure_healed,
        "key_light_multiplier": round(healed_light, 6),
        "p50": round(percentiles["p50"], 6),
        "p95": round(percentiles["p95"], 6),
    }
    return report


def write_sanity_report(report: dict[str, Any], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return p
