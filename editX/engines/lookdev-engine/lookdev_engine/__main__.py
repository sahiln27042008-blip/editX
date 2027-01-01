"""CLI entry point for editX lookdev-engine (`python3 -m lookdev_engine ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

import numpy as np

from .agx_tonemap import agx_tonemap
from .color_science import apply_color_transform, compile_cube_lut
from .color_space import (
    SUPPORTED_IDTS,
    aces_gamut_compress,
    decode_idt_to_linear,
    dwg_to_rec709,
    rec709_to_dwg,
)
from .film_emulsion import (
    apply_film_emulsion_2383,
    apply_lateral_chromatic_aberration,
)
from .film_optics import (
    apply_black_pro_mist,
    apply_film_grain,
    apply_gate_weave,
    apply_halation,
    apply_optical_vignette,
)
from .normalize import encode_rec709, linearize_rec709, normalize_frame
from .orchestrator_hook import write_postfx_bundle
from .presets import get_preset, list_presets
from .scopes_qa import audit_video
from .shot_matcher import match_clip
from .skin_guard import protect_skin_tones
from .video_io import stream_process_video


def grade_frame_tier3(
    frame_rgb: np.ndarray,
    preset,
    *,
    frame_idx: int = 0,
    skin_protect: float = 0.70,
    halation: float = 0.24,
    promist: float = 0.14,
    grain: float = 0.18,
    vignette: float = 0.22,
    gate_weave: float = 0.12,
    agx_strength: float = 0.55,
    do_normalize: bool = True,
    seed: int = 1337,
) -> np.ndarray:
    """Tier 3 node pipeline: pre-LUT linear optics + AgX tone mapping."""
    lin = normalize_frame(frame_rgb, return_linear=True) if do_normalize else linearize_rec709(frame_rgb)
    if halation > 0.0:
        lin = apply_halation(lin, strength=halation, threshold=0.60)
    if promist > 0.0:
        lin = apply_black_pro_mist(lin, strength=promist, threshold=0.45)

    base = agx_tonemap(lin, strength=agx_strength) if agx_strength > 0.0 else encode_rec709(lin)
    graded = apply_color_transform(base, preset)
    if skin_protect > 0.0:
        graded, _ = protect_skin_tones(base, graded, skin_protection=skin_protect, use_face_prior=False)
    if vignette > 0.0:
        graded = apply_optical_vignette(graded, strength=vignette)
    if grain > 0.0:
        graded = apply_film_grain(graded, strength=grain, frame_idx=frame_idx, seed=seed)
    if gate_weave > 0.0:
        graded = apply_gate_weave(graded, frame_idx=frame_idx, amplitude_px=gate_weave, seed=seed)
    return graded


def grade_frame_tier4(
    frame_rgb: np.ndarray,
    preset,
    *,
    idt: str = "rec709",
    frame_idx: int = 0,
    skin_protect: float = 0.72,
    halation: float = 0.26,
    promist: float = 0.14,
    grain: float = 0.18,
    vignette: float = 0.24,
    gate_weave: float = 0.12,
    agx_strength: float = 0.52,
    emulsion_strength: float = 0.42,
    chromatic_aberration: float = 0.0018,
    do_normalize: bool = True,
    seed: int = 1337,
) -> np.ndarray:
    """Tier 4 Scene-Referred Wide-Gamut DI Pipeline.

    1. Camera IDT (`rec709`, `srgb`, `slog3`, `clog`, `logc3`, `vlog`) -> scene-linear
    2. Normalize AE / Shades-of-Gray WB (optional)
    3. DaVinci Wide Gamut (DWG) + ACES 1.3 Reference Gamut Compression (RGC)
    4. Pre-LUT linear-light red-orange halation & Black Pro-Mist scatter
    5. DWG -> Rec.709 linear -> Kodak 5219/2383 H&D dye coupler emulsion + AgX blend
    6. Creative LookPreset transforms (wheels, S-curve, subtractive density, split-tone)
    7. Hybrid semantic face-prior + YCrCb/HSV I-line skin-tone protection
    8. Lens lateral chromatic aberration + cosine-fourth vignette + organic grain + gate weave
    """
    if idt.strip().lower() in ("rec709", "srgb") and do_normalize:
        lin = normalize_frame(frame_rgb, return_linear=True)
    else:
        lin = decode_idt_to_linear(frame_rgb, idt=idt)

    # Wide-gamut DWG + ACES Reference Gamut Compression
    dwg = rec709_to_dwg(lin)
    dwg = aces_gamut_compress(dwg)

    # Linear emulsion halation & diffusion inside wide-gamut scene-referred space
    if halation > 0.0:
        dwg = apply_halation(dwg, strength=halation, threshold=0.58)
    if promist > 0.0:
        dwg = apply_black_pro_mist(dwg, strength=promist, threshold=0.44)

    lin_clean = np.maximum(dwg_to_rec709(dwg), 0.0)

    # Kodak 5219 -> 2383 H&D emulsion curve + AgX gamut-safe roll-off
    profile = "forensic" if preset.name == "forensic_cold" else "kodak_2383"
    emul = apply_film_emulsion_2383(lin_clean, profile=profile, strength=emulsion_strength)
    agx = agx_tonemap(lin_clean, strength=agx_strength) if agx_strength > 0.0 else encode_rec709(lin_clean)
    base = np.clip(0.55 * emul + 0.45 * agx, 0.0, 1.0).astype(np.float32)

    graded = apply_color_transform(base, preset)
    if skin_protect > 0.0:
        graded, _ = protect_skin_tones(base, graded, skin_protection=skin_protect, use_face_prior=True)

    if chromatic_aberration > 0.0:
        graded = apply_lateral_chromatic_aberration(graded, strength=chromatic_aberration)
    if vignette > 0.0:
        graded = apply_optical_vignette(graded, strength=vignette)
    if grain > 0.0:
        graded = apply_film_grain(graded, strength=grain, frame_idx=frame_idx, seed=seed)
    if gate_weave > 0.0:
        graded = apply_gate_weave(graded, frame_idx=frame_idx, amplitude_px=gate_weave, seed=seed)
    return graded


def _cmd_compile_lut(args: argparse.Namespace) -> int:
    out = compile_cube_lut(args.preset, args.out, size=args.size)
    print(json.dumps({"preset": args.preset, "size": args.size, "lut_path": str(out)}, indent=2))
    return 0


def _cmd_match_clip(args: argparse.Namespace) -> int:
    info = match_clip(
        args.video,
        args.ref,
        args.out,
        strength=args.strength,
        num_samples=args.samples,
        scene_cut_aware=not args.no_scene_cuts,
    )
    print(json.dumps(info, indent=2))
    return 0


def _cmd_grade(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    skin_protect = preset.default_skin_protect if args.skin_protect is None else float(args.skin_protect)
    halation = preset.default_halation if args.halation is None else float(args.halation)
    promist = preset.default_promist if args.promist is None else float(args.promist)
    grain = preset.default_grain if args.grain is None else float(args.grain)
    vignette = preset.default_vignette if args.vignette is None else float(args.vignette)
    weave = preset.default_gate_weave if args.gate_weave is None else float(args.gate_weave)

    if args.tier == 3:
        def _grade_fn(frame_rgb: np.ndarray, idx: int, _fps: float) -> np.ndarray:
            return grade_frame_tier3(
                frame_rgb, preset, frame_idx=idx, skin_protect=skin_protect,
                halation=halation, promist=promist, grain=grain,
                vignette=vignette, gate_weave=weave, agx_strength=args.agx,
                do_normalize=not args.no_normalize, seed=args.seed,
            )
        pipeline_name = "tier3_prelut_linear_agx"
    else:
        def _grade_fn(frame_rgb: np.ndarray, idx: int, _fps: float) -> np.ndarray:
            return grade_frame_tier4(
                frame_rgb, preset, idt=args.idt, frame_idx=idx,
                skin_protect=skin_protect, halation=halation, promist=promist,
                grain=grain, vignette=vignette, gate_weave=weave,
                agx_strength=args.agx, emulsion_strength=args.emulsion,
                chromatic_aberration=args.ca,
                do_normalize=not args.no_normalize, seed=args.seed,
            )
        pipeline_name = "tier4_dwg_aces_rgc_2383_di"

    info = stream_process_video(args.video, args.out, _grade_fn, crf=args.crf)
    info.update(
        {
            "pipeline": pipeline_name,
            "preset": preset.name,
            "idt": args.idt,
            "agx": args.agx,
            "emulsion": args.emulsion,
            "chromatic_aberration": args.ca,
            "skin_protect": skin_protect,
            "halation": halation,
            "promist": promist,
            "grain": grain,
            "vignette": vignette,
            "gate_weave": weave,
        }
    )
    print(json.dumps(info, indent=2))
    return 0


def _cmd_emit_postfx(args: argparse.Namespace) -> int:
    bundle = write_postfx_bundle(
        args.preset,
        args.out_dir,
        size=args.size,
        vignette=args.vignette,
        grain_strength=args.grain,
        grain_loop_path=args.grain_loop,
    )
    print(json.dumps(bundle, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    result = audit_video(
        args.video,
        args.out_dir,
        before_video_path=args.before,
        num_samples=args.samples,
        preview_mode=args.preview_mode,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "report_path": result["report_path"],
                "preview_path": result["preview_path"],
                "summary": result["report"]["summary"],
                "flags": result["report"]["flags"],
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lookdev_engine",
        description="editX lookdev-engine (Tier 4 DI) — Camera IDTs, DWG/ACES RGC, 5219->2383 emulsion, AgX, semantic skin guard, .cube LUT compiler.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    presets = list_presets()

    p_lut = sub.add_parser("compile-lut", help="Compile a LookPreset to a DaVinci-compatible .cube 3D LUT.")
    p_lut.add_argument("--preset", required=True, choices=presets)
    p_lut.add_argument("--size", type=int, default=33, choices=[17, 33, 65])
    p_lut.add_argument("--out", required=True)
    p_lut.set_defaults(func=_cmd_compile_lut)

    p_match = sub.add_parser("match-clip", help="Match a clip (per scene segment) via CIE LAB / MKL.")
    p_match.add_argument("--video", required=True)
    p_match.add_argument("--ref", required=True)
    p_match.add_argument("--strength", type=float, default=0.65)
    p_match.add_argument("--samples", type=int, default=16)
    p_match.add_argument("--no-scene-cuts", action="store_true")
    p_match.add_argument("--out", required=True)
    p_match.set_defaults(func=_cmd_match_clip)

    p_grade = sub.add_parser("grade", help="Run Tier 4 DI grade (default) or Tier 3 grade.")
    p_grade.add_argument("--video", required=True)
    p_grade.add_argument("--preset", required=True, choices=presets)
    p_grade.add_argument("--tier", type=int, default=4, choices=[3, 4])
    p_grade.add_argument("--idt", default="rec709", choices=list(SUPPORTED_IDTS))
    p_grade.add_argument("--agx", type=float, default=0.52)
    p_grade.add_argument("--emulsion", type=float, default=0.42)
    p_grade.add_argument("--ca", type=float, default=0.0018, help="Lateral chromatic aberration strength.")
    p_grade.add_argument("--skin-protect", type=float, default=None)
    p_grade.add_argument("--halation", type=float, default=None)
    p_grade.add_argument("--promist", type=float, default=None)
    p_grade.add_argument("--grain", type=float, default=None)
    p_grade.add_argument("--vignette", type=float, default=None)
    p_grade.add_argument("--gate-weave", type=float, default=None)
    p_grade.add_argument("--seed", type=int, default=1337)
    p_grade.add_argument("--crf", type=int, default=18)
    p_grade.add_argument("--no-normalize", action="store_true")
    p_grade.add_argument("--out", required=True)
    p_grade.set_defaults(func=_cmd_grade)

    p_fx = sub.add_parser("emit-postfx", help="Compile .cube LUT and emit hybrid-render-orchestrator post_fx JSON.")
    p_fx.add_argument("--preset", required=True, choices=presets)
    p_fx.add_argument("--size", type=int, default=33, choices=[17, 33, 65])
    p_fx.add_argument("--vignette", type=float, default=None)
    p_fx.add_argument("--grain", type=float, default=None)
    p_fx.add_argument("--grain-loop", default=None)
    p_fx.add_argument("--out-dir", required=True)
    p_fx.set_defaults(func=_cmd_emit_postfx)

    p_qa = sub.add_parser("audit", help="Run Rec.709 color QA and export before/after preview image.")
    p_qa.add_argument("--video", required=True)
    p_qa.add_argument("--before", default=None)
    p_qa.add_argument("--samples", type=int, default=12)
    p_qa.add_argument("--preview-mode", default="split", choices=["split", "side_by_side"])
    p_qa.add_argument("--out-dir", required=True)
    p_qa.set_defaults(func=_cmd_audit)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
