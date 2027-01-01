"""Module 10: Command-Line Interface for `python3 -m compositing_engine ...`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from compositing_engine.cache_and_recipes import ContentHashCache, build_orchestrator_layers
from compositing_engine.clean_plate import build_clean_plate
from compositing_engine.color_math import linear_to_uint8, to_linear
from compositing_engine.decontamination import decontaminate_foreground
from compositing_engine.depth_engine import (
    create_depth_backend,
    estimate_shot_depth,
    save_depth_png16_sequence,
    slice_depth_band,
)
from compositing_engine.keying import ChromaKeyConfig, chroma_key
from compositing_engine.matting import MatteRefineConfig, create_matting_backend, refine_matte
from compositing_engine.qa_audit import run_qa_audit
from compositing_engine.relighting_25d import (
    apply_light_wrap,
    generate_contact_shadow,
    generate_rim_light,
)
from compositing_engine.temporal_stabilizer import stabilize_sequence
from compositing_engine.types import (
    load_bbox_prompts,
    parse_hex_color,
    probe_video,
    read_video_frames,
    write_rgb_video,
    write_rgba_video,
)


def _cmd_cutout(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".mov" if args.codec == "prores4444" else ".webm"
    fg_out = out_dir / f"foreground_alpha{ext}"
    matte_out = out_dir / "matte_mask.mp4"

    cache = ContentHashCache(args.cache_dir) if not args.no_cache else None
    cache_params = {
        "op": "cutout",
        "codec": args.codec,
        "stabilize": bool(args.stabilize),
        "decontaminate": bool(args.decontaminate),
        "erode_px": float(args.erode_px),
        "feather_px": float(args.feather_px),
        "bbox_json": str(args.bbox_json) if args.bbox_json else None,
    }
    cache_key: str | None = None
    if cache is not None:
        cache_key = cache.compute_key(
            input_file=args.video,
            frame_range=None,
            backend=args.backend,
            params=cache_params,
        )
        restored = cache.restore_to(cache_key, out_dir)
        if restored is not None:
            print(json.dumps({"status": "cache_hit", "cache_key": cache_key, "out_dir": str(out_dir)}))
            return 0

    frames_rgb, meta = read_video_frames(args.video, as_rgba=False)
    prompts = load_bbox_prompts(args.bbox_json) if args.bbox_json else {}
    backend = create_matting_backend(args.backend, model_path=args.model_path)
    backend.reset_state()

    refine_cfg = MatteRefineConfig(
        erode_px=float(args.erode_px),
        feather_px=float(args.feather_px),
    )

    mattes: list[np.ndarray] = []
    for idx, fr in enumerate(frames_rgb):
        raw_a = backend.predict_alpha(fr, prompt=prompts.get(idx))
        mattes.append(refine_matte(fr, raw_a, config=refine_cfg))

    if args.stabilize and len(mattes) > 1:
        mattes = stabilize_sequence(frames_rgb, mattes)

    rgba_frames: list[np.ndarray] = []
    matte_frames: list[np.ndarray] = []
    for fr, alpha in zip(frames_rgb, mattes):
        lin_rgb = to_linear(fr)
        if args.decontaminate:
            lin_rgb = decontaminate_foreground(lin_rgb, alpha)
        rgb_u8 = linear_to_uint8(lin_rgb)
        a_u8 = np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgba_frames.append(np.concatenate([rgb_u8, a_u8[..., None]], axis=-1))
        matte_frames.append(a_u8)

    write_rgba_video(rgba_frames, fg_out, meta.fps, codec=args.codec)
    write_rgb_video(matte_frames, matte_out, meta.fps, grayscale=True)

    if cache is not None and cache_key is not None:
        cache.put(
            cache_key,
            artifacts={"foreground_alpha": fg_out, "matte_mask": matte_out},
            metadata={"fps": meta.fps, "frame_count": len(frames_rgb), "backend": backend.name},
        )

    print(
        json.dumps(
            {
                "status": "ok",
                "foreground_alpha": str(fg_out),
                "matte_mask": str(matte_out),
                "frame_count": len(frames_rgb),
                "fps": meta.fps,
            }
        )
    )
    return 0


def _cmd_chroma_key(args: argparse.Namespace) -> int:
    frames_rgb, meta = read_video_frames(args.video, as_rgba=False)
    cfg = ChromaKeyConfig(
        screen_color=args.color,
        despill_method=args.despill,
        clip_black=float(args.clip_black),
        clip_white=float(args.clip_white),
    )

    rgba_frames: list[np.ndarray] = []
    for fr in frames_rgb:
        despilled_lin, alpha, _, _ = chroma_key(fr, config=cfg)
        if args.decontaminate:
            despilled_lin = decontaminate_foreground(despilled_lin, alpha)
        rgb_u8 = linear_to_uint8(despilled_lin)
        a_u8 = np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgba_frames.append(np.concatenate([rgb_u8, a_u8[..., None]], axis=-1))

    codec = "prores4444" if str(args.out).lower().endswith(".mov") else args.codec
    write_rgba_video(rgba_frames, args.out, meta.fps, codec=codec)
    print(json.dumps({"status": "ok", "out": str(args.out), "frame_count": len(rgba_frames)}))
    return 0


def _cmd_depth(args: argparse.Namespace) -> int:
    frames_rgb, meta = read_video_frames(args.video, as_rgba=False)
    backend = create_depth_backend(args.backend, model_path=args.model_path)
    depths, cal = estimate_shot_depth(
        frames_rgb,
        backend=backend,
        guided_upsample=bool(args.guided_upsample),
        temporal_stabilize=not bool(args.no_stabilize),
    )

    depth_u8 = [np.rint(np.clip(d, 0.0, 1.0) * 255.0).astype(np.uint8) for d in depths]
    write_rgb_video(depth_u8, args.out, meta.fps, grayscale=True)

    if args.png16_dir:
        save_depth_png16_sequence(depths, args.png16_dir)

    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "convention": cal.convention,
                "p_low_raw": round(cal.p_low_raw, 6),
                "p_high_raw": round(cal.p_high_raw, 6),
                "frame_count": len(depths),
            }
        )
    )
    return 0


def _cmd_z_slice(args: argparse.Namespace) -> int:
    frames_rgb, meta = read_video_frames(args.depth, as_rgba=False)
    sliced_u8: list[np.ndarray] = []
    for fr in frames_rgb:
        d = fr[..., 0].astype(np.float32) / 255.0
        matte = slice_depth_band(d, z_min=float(args.z_min), z_max=float(args.z_max), falloff=float(args.falloff))
        sliced_u8.append(np.rint(matte * 255.0).astype(np.uint8))

    write_rgb_video(sliced_u8, args.out, meta.fps, grayscale=True)
    print(json.dumps({"status": "ok", "out": str(args.out), "frame_count": len(sliced_u8)}))
    return 0


def _cmd_relight(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fg_rgba_frames, fg_meta = read_video_frames(args.fg, as_rgba=True)
    bg_rgb_frames, _ = read_video_frames(args.bg, as_rgba=False)
    depth_frames = None
    if args.depth:
        d_rgb, _ = read_video_frames(args.depth, as_rgba=False)
        depth_frames = [fr[..., 0].astype(np.float32) / 255.0 for fr in d_rgb]

    rim_color = parse_hex_color(args.rim_color)
    n_frames = min(len(fg_rgba_frames), len(bg_rgb_frames))

    wrapped_fg_out: list[np.ndarray] = []
    rim_out: list[np.ndarray] = []
    shadow_out: list[np.ndarray] = []

    for i in range(n_frames):
        fg_rgba = fg_rgba_frames[i]
        fg_lin = to_linear(fg_rgba[..., :3])
        fg_a = fg_rgba[..., 3].astype(np.float32) / 255.0
        bg_lin = to_linear(bg_rgb_frames[i])
        d_map = depth_frames[i] if depth_frames is not None and i < len(depth_frames) else None

        wrapped_lin, _ = apply_light_wrap(
            fg_lin, fg_a, bg_lin, wrap_px=int(args.wrap_px), strength=float(args.wrap_strength)
        )
        rim_premult = generate_rim_light(
            fg_a,
            depth=d_map,
            light_angle_deg=float(args.rim_angle),
            elevation_deg=float(args.rim_elevation),
            rim_color_rgb=rim_color,
            rim_strength=float(args.rim_strength),
            rim_width_px=int(args.rim_width_px),
        )
        shadow_premult = generate_contact_shadow(
            fg_a,
            light_angle_deg=float(args.rim_angle),
        )

        w_rgb_u8 = linear_to_uint8(wrapped_lin)
        a_u8 = fg_rgba[..., 3:4]
        wrapped_fg_out.append(np.concatenate([w_rgb_u8, a_u8], axis=-1))
        rim_out.append(linear_to_uint8(rim_premult))
        shadow_out.append(linear_to_uint8(shadow_premult))

    fg_path = write_rgba_video(wrapped_fg_out, out_dir / "foreground_wrapped_alpha.webm", fg_meta.fps)
    rim_path = write_rgba_video(rim_out, out_dir / "rim_light_alpha.webm", fg_meta.fps)
    shadow_path = write_rgba_video(shadow_out, out_dir / "contact_shadow_alpha.webm", fg_meta.fps)

    print(
        json.dumps(
            {
                "status": "ok",
                "foreground_wrapped_alpha": str(fg_path),
                "rim_light_alpha": str(rim_path),
                "contact_shadow_alpha": str(shadow_path),
                "frame_count": n_frames,
            }
        )
    )
    return 0


def _cmd_clean_plate(args: argparse.Namespace) -> int:
    frames_rgb, _ = read_video_frames(args.video, as_rgba=False)
    plate = build_clean_plate(
        frames_rgb,
        method=args.method,
        percentile=float(args.percentile),
        align=bool(args.align),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(plate, cv2.COLOR_RGB2BGR))
    print(json.dumps({"status": "ok", "out": str(out), "samples": len(frames_rgb)}))
    return 0


def _cmd_recipe_text_behind(args: argparse.Namespace) -> int:
    fps = float(args.fps)
    res: tuple[int, int] | None = None
    base_p = Path(args.base)
    if base_p.exists():
        meta = probe_video(base_p)
        fps = meta.fps
        res = (meta.width, meta.height)

    recipe = build_orchestrator_layers(
        base_video=args.base,
        foreground_alpha=args.fg,
        text_alpha=args.text,
        fog_alpha=args.fog,
        contact_shadow_alpha=args.shadow,
        rim_light_alpha=args.rim,
        depth_map=args.depth,
        fps=fps,
        resolution=res,
        out_json=args.out,
    )
    print(json.dumps({"status": "ok", "out": str(args.out), "layer_count": len(recipe["layers"])}))
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    rgb_frames, _ = read_video_frames(args.rgb, as_rgba=False)
    matte_meta = probe_video(args.matte)
    if matte_meta.has_alpha or str(args.matte).lower().endswith((".webm", ".mov")):
        m_rgba, _ = read_video_frames(args.matte, as_rgba=True)
        mattes = [fr[..., 3].astype(np.float32) / 255.0 for fr in m_rgba]
    else:
        m_rgb, _ = read_video_frames(args.matte, as_rgba=False)
        mattes = [fr[..., 0].astype(np.float32) / 255.0 for fr in m_rgb]

    depths = None
    if args.depth:
        d_rgb, _ = read_video_frames(args.depth, as_rgba=False)
        depths = [fr[..., 0].astype(np.float32) / 255.0 for fr in d_rgb]

    comps = None
    if args.comp:
        comps, _ = read_video_frames(args.comp, as_rgba=False)

    n = min(len(rgb_frames), len(mattes))
    report = run_qa_audit(
        rgb_frames[:n],
        mattes[:n],
        depths=depths[:n] if depths is not None else None,
        composites_rgb=comps[:n] if comps is not None else None,
        out_dir=args.out_dir,
    )
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compositing_engine",
        description="editX production VFX compositing, matting, depth, and 2.5D relighting engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. cutout
    p_cut = sub.add_parser("cutout", help="Extract foreground alpha matte and decontaminated cutout.")
    p_cut.add_argument("--video", required=True)
    p_cut.add_argument(
        "--backend",
        default="onnx_cpu",
        choices=["rvm_gpu", "birefnet_sam2_gpu", "onnx_cpu", "trimap_grabcut_fallback"],
    )
    p_cut.add_argument("--model-path", default=None)
    p_cut.add_argument("--bbox-json", default=None)
    p_cut.add_argument("--stabilize", action="store_true")
    p_cut.add_argument("--decontaminate", action="store_true")
    p_cut.add_argument("--erode-px", type=float, default=0.0)
    p_cut.add_argument("--feather-px", type=float, default=0.0)
    p_cut.add_argument("--codec", default="vp9", choices=["vp9", "prores4444"])
    p_cut.add_argument("--cache-dir", default=".comp_cache")
    p_cut.add_argument("--no-cache", action="store_true")
    p_cut.add_argument("--out-dir", required=True)
    p_cut.set_defaults(func=_cmd_cutout)

    # 2. chroma-key
    p_ck = sub.add_parser("chroma-key", help="Broadcast core+edge chroma keyer + luma-preserving despill.")
    p_ck.add_argument("--video", required=True)
    p_ck.add_argument("--color", default="green", choices=["green", "blue"])
    p_ck.add_argument("--despill", default="average", choices=["average", "max_other", "blue_red_limit"])
    p_ck.add_argument("--clip-black", type=float, default=0.08)
    p_ck.add_argument("--clip-white", type=float, default=0.42)
    p_ck.add_argument("--decontaminate", action="store_true")
    p_ck.add_argument("--codec", default="vp9", choices=["vp9", "prores4444"])
    p_ck.add_argument("--out", required=True)
    p_ck.set_defaults(func=_cmd_chroma_key)

    # 3. depth
    p_dep = sub.add_parser("depth", help="Shot-normalized RGB-guided monocular depth map (255=near, 0=far).")
    p_dep.add_argument("--video", required=True)
    p_dep.add_argument(
        "--backend",
        default="depth_anything_v2_onnx",
        choices=["depth_anything_v2_onnx", "depth_anything_v2_torch", "focus_edge_fallback"],
    )
    p_dep.add_argument("--model-path", default=None)
    p_dep.add_argument("--guided-upsample", action="store_true")
    p_dep.add_argument("--no-stabilize", action="store_true")
    p_dep.add_argument("--png16-dir", default=None)
    p_dep.add_argument("--out", required=True)
    p_dep.set_defaults(func=_cmd_depth)

    # 4. z-slice
    p_zs = sub.add_parser("z-slice", help="Extract soft feathered Z-depth plane band matte.")
    p_zs.add_argument("--depth", required=True)
    p_zs.add_argument("--z-min", type=float, default=0.45)
    p_zs.add_argument("--z-max", type=float, default=1.0)
    p_zs.add_argument("--falloff", type=float, default=0.08)
    p_zs.add_argument("--out", required=True)
    p_zs.set_defaults(func=_cmd_z_slice)

    # 5. relight
    p_rl = sub.add_parser("relight", help="Generate linear light wrap, 2.5D rim light, and contact shadow.")
    p_rl.add_argument("--fg", required=True)
    p_rl.add_argument("--bg", required=True)
    p_rl.add_argument("--depth", default=None)
    p_rl.add_argument("--wrap-px", type=int, default=8)
    p_rl.add_argument("--wrap-strength", type=float, default=0.35)
    p_rl.add_argument("--rim-angle", type=float, default=45.0)
    p_rl.add_argument("--rim-elevation", type=float, default=25.0)
    p_rl.add_argument("--rim-color", default="#F5C542")
    p_rl.add_argument("--rim-strength", type=float, default=0.85)
    p_rl.add_argument("--rim-width-px", type=int, default=6)
    p_rl.add_argument("--out-dir", required=True)
    p_rl.set_defaults(func=_cmd_relight)

    # 6. clean-plate
    p_cp = sub.add_parser("clean-plate", help="Synthesize static/stabilized clean plate via temporal median.")
    p_cp.add_argument("--video", required=True)
    p_cp.add_argument("--method", default="median", choices=["median", "percentile"])
    p_cp.add_argument("--percentile", type=float, default=50.0)
    p_cp.add_argument("--align", action="store_true")
    p_cp.add_argument("--out", required=True)
    p_cp.set_defaults(func=_cmd_clean_plate)

    # 7. recipe-text-behind
    p_rec = sub.add_parser("recipe-text-behind", help="Emit orchestrator_layers.json for hybrid-render-orchestrator.")
    p_rec.add_argument("--base", required=True)
    p_rec.add_argument("--fg", required=True)
    p_rec.add_argument("--text", required=True)
    p_rec.add_argument("--fog", default=None)
    p_rec.add_argument("--shadow", default=None)
    p_rec.add_argument("--rim", default=None)
    p_rec.add_argument("--depth", default=None)
    p_rec.add_argument("--fps", type=float, default=24.0)
    p_rec.add_argument("--out", required=True)
    p_rec.set_defaults(func=_cmd_recipe_text_behind)

    # 8. qa
    p_qa = sub.add_parser("qa", help="Run automated Matte & Depth QA and render 4-panel diagnostic sheet.")
    p_qa.add_argument("--rgb", required=True)
    p_qa.add_argument("--matte", required=True)
    p_qa.add_argument("--depth", default=None)
    p_qa.add_argument("--comp", default=None)
    p_qa.add_argument("--out-dir", required=True)
    p_qa.set_defaults(func=_cmd_qa)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
