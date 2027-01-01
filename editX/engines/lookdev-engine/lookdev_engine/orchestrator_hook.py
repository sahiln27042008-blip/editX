"""Module 7: `editX` Bridge & `above_lut` Protection (`orchestrator_hook.py`).

Generates:
  - Exact `post_fx: { enabled: true, ffmpeg_vf: "..." }` JSON for
    `hybrid-render-orchestrator`'s `timeline.json`.
  - Split `-filter_complex` snippet keeping `above_lut: true` brand overlays
    color-accurate above the creative LUT.
  - **Tier 4 real 16mm grain-plate filtergraph** using FFmpeg
    `blend=all_mode=softlight:shortest=1` instead of synthetic TV-static `noise=`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from .color_science import compile_cube_lut
from .presets import LookPreset, get_preset


def _escape_ffmpeg_path(path: str | Path) -> str:
    s = str(Path(path).resolve().as_posix())
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def emit_postfx_hook(
    preset: LookPreset | str,
    lut_path: str | Path,
    *,
    vignette: Optional[float] = None,
    grain_strength: Optional[float] = None,
    grain_loop_path: Optional[str | Path] = None,
    interp: str = "tetrahedral",
) -> Dict:
    p = get_preset(preset) if isinstance(preset, str) else preset
    escaped_lut = _escape_ffmpeg_path(lut_path)

    filters = [f"lut3d=file='{escaped_lut}':interp={interp}"]
    vig = p.default_vignette if vignette is None else float(vignette)
    if vig > 0.0:
        angle = 0.25 + vig * 0.65
        filters.append(f"vignette=angle={angle:.3f}")

    gr = p.default_grain if grain_strength is None else float(grain_strength)
    notes = []
    tier4_fg = None
    if grain_loop_path is not None:
        tier4_fg = build_tier4_filtergraph(lut_path, grain_loop_path, grain_opacity=gr, vignette=vig)
        notes.append(
            f"Tier 4 real grain plate wired at {grain_loop_path} via softlight blend "
            f"(use `tier4_filter_complex` in orchestrator to bypass FFmpeg noise=)."
        )
    elif gr > 0.0:
        strength_val = max(1, int(round(gr * 14)))
        filters.append(f"noise=c0s={strength_val}:c0f=t+u:allf=t")
        notes.append(
            "CPU zero-reencode hook uses light temporal luma noise. "
            "Pass --grain-loop assets/grain_16mm_loop.mp4 for real softlight grain plate."
        )

    post_fx = {
        "enabled": True,
        "preset": p.name,
        "lut_path": str(Path(lut_path).resolve()),
        "ffmpeg_vf": ",".join(filters),
        "above_lut_micro_grain": round(float(p.above_lut_micro_grain), 4),
        "notes": notes,
    }
    if tier4_fg is not None:
        post_fx["tier4_filter_complex"] = tier4_fg
    return {"post_fx": post_fx}


def build_above_lut_filtergraph(
    lut_path: str | Path,
    *,
    micro_grain: float = 0.02,
    vignette: float = 0.22,
) -> str:
    escaped_lut = _escape_ffmpeg_path(lut_path)
    base_chain = f"[0:v]lut3d=file='{escaped_lut}':interp=tetrahedral"
    if vignette > 0.0:
        angle = 0.25 + float(vignette) * 0.65
        base_chain += f",vignette=angle={angle:.3f}"
    base_chain += "[graded]"

    mg = max(0, int(round(float(micro_grain) * 100)))
    if mg > 0:
        glue = f"[comp]noise=c0s={max(1, mg // 2)}:c0f=t+u[vout]"
        overlay = "[graded][1:v]overlay=format=auto[comp];" + glue
    else:
        overlay = "[graded][1:v]overlay=format=auto[vout]"
    return f"{base_chain};{overlay}"


def build_tier4_filtergraph(
    lut_path: str | Path,
    grain_loop_path: str | Path,
    *,
    grain_opacity: float = 0.22,
    vignette: float = 0.24,
) -> str:
    """FFmpeg `-filter_complex` wiring `.cube` LUT + vignette + real softlight grain plate.

    Uses ``shortest=1`` on ``blend`` so ``-stream_loop -1`` terminates cleanly
    at the exact end of ``[0:v]``.
    """
    escaped_lut = _escape_ffmpeg_path(lut_path)
    base = f"[0:v]lut3d=file='{escaped_lut}':interp=tetrahedral"
    if vignette > 0.0:
        angle = 0.25 + float(vignette) * 0.65
        base += f",vignette=angle={angle:.3f}"
    base += ",format=gbrp[base]"
    op = max(0.0, min(float(grain_opacity), 0.65))
    return (
        f"{base};"
        f"[1:v][base]scale2ref[graw][bref];"
        f"[graw]format=gbrp[grain];"
        f"[bref][grain]blend=all_mode=softlight:all_opacity={op:.3f}:shortest=1,format=yuv420p[vout]"
    )


def write_postfx_bundle(
    preset: LookPreset | str,
    out_dir: str | Path,
    *,
    size: int = 33,
    vignette: Optional[float] = None,
    grain_strength: Optional[float] = None,
    grain_loop_path: Optional[str | Path] = None,
) -> Dict:
    p = get_preset(preset) if isinstance(preset, str) else preset
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    lut_path = out / f"{p.name}.cube"
    compile_cube_lut(p, lut_path, size=size)

    hook = emit_postfx_hook(
        p,
        lut_path,
        vignette=vignette,
        grain_strength=grain_strength,
        grain_loop_path=grain_loop_path,
    )
    vig = p.default_vignette if vignette is None else float(vignette)
    filtergraph = build_above_lut_filtergraph(
        lut_path,
        micro_grain=p.above_lut_micro_grain,
        vignette=vig,
    )

    hook_path = out / "post_fx.json"
    hook_path.write_text(json.dumps(hook, indent=2) + "\n", encoding="utf-8")

    fg_path = out / "above_lut_filtergraph.txt"
    fg_path.write_text(filtergraph + "\n", encoding="utf-8")

    res = {
        "preset": p.name,
        "lut_path": str(lut_path),
        "post_fx_json": str(hook_path),
        "above_lut_filtergraph": str(fg_path),
        "post_fx": hook["post_fx"],
    }
    if "tier4_filter_complex" in hook["post_fx"]:
        t4_path = out / "tier4_grain_filtergraph.txt"
        t4_path.write_text(hook["post_fx"]["tier4_filter_complex"] + "\n", encoding="utf-8")
        res["tier4_filtergraph"] = str(t4_path)
    return res
