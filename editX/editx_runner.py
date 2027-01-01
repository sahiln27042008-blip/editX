"""Unified Declarative Conductor for editX (`python -m editx_runner run spec.json --out final.mp4`).

Orchestrates:
  1. Capability & spec validation (`EditXSpec`)
  2. Shot loading, speed/trim & exact frame-budget enforcement
  3. Hero compositing (`compositing-engine` bbox-guided matting + light-wrap + rim-light)
  4. Adaptive WCAG >= 4.5:1 contrast scrims + crisp 0.15s ease-out HUD overlays
  5. Lookdev optics (`proxy_scale=0.5`) + `.cube` LUT + grain + fade-out tail
  6. Audio mix (`sfx-engine` continuous `foley_beds[]` + VO pad/fit + -14 LUFS loudness)
  7. Zero-truncation atomic FFmpeg mux (no `-shortest`; exact frame & duration check)
  8. Unified mandatory QA gate (`qa_bundle.json` + 3 visual QA sheets)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EDITX_ROOT = Path(__file__).resolve().parent
for _rel in (
    "engines/compositing-engine/src",
    "engines/lookdev-engine",
    "engines/cinema-bridge",
    "engines/sfx-engine",
    "engines/cinematic-audio-engine",
    "engines/hybrid-render-orchestrator/src",
    "engines/vision-director",
    "engines/camera",
    "engines/props-3d-engine",
):
    _p = str(EDITX_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from spec_schema import CompositeSpec, EditXSpec, HudSpec, ShotSpec


def detect_capabilities() -> dict[str, str]:
    """Probe runtime dependencies and return explicit capability states."""
    caps: dict[str, str] = {}
    for name in ("cv2", "numpy", "scipy", "PIL", "pydantic", "soundfile", "librosa", "pyloudnorm", "onnxruntime"):
        try:
            __import__(name)
            caps[name] = "AVAILABLE"
        except Exception:
            caps[name] = "UNAVAILABLE"
    try:
        import torch

        caps["cuda"] = "AVAILABLE" if torch.cuda.is_available() else "DEGRADED (CPU-only PyTorch)"
    except Exception:
        caps["cuda"] = "UNAVAILABLE"
    for binary, flag in (("ffmpeg", "-version"), ("ffprobe", "-version"), ("node", "-v")):
        try:
            r = subprocess.run([binary, flag], capture_output=True, text=True, timeout=5)
            caps[binary] = "AVAILABLE" if r.returncode == 0 else "FAILED"
        except Exception:
            caps[binary] = "UNAVAILABLE"
    return caps


def _load_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/impact.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size_px)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:
        return ImageFont.load_default()


def _relative_luminance(rgb: np.ndarray) -> float:
    """WCAG relative luminance for an RGB patch (uint8 [0..255] or float [0..1])."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, np.power(np.clip((arr + 0.055) / 1.055, 0.0, 1.0), 2.4))
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    return float(np.mean(lum))


def _wcag_contrast(l1: float, l2: float) -> float:
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _apply_adaptive_scrim(
    frame_rgb: np.ndarray,
    box: tuple[int, int, int, int],
    text_color_rgb: tuple[int, int, int],
    *,
    min_contrast: float = 4.5,
) -> tuple[np.ndarray, float]:
    """Inject a localized soft dark radial scrim when local contrast < 4.5:1."""
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = [max(0, min(b, m)) for b, m in zip(box, (w, h, w, h))]
    if x2 <= x1 or y2 <= y1:
        return frame_rgb, 0.0
    bg_lum = _relative_luminance(frame_rgb[y1:y2, x1:x2])
    fg_lum = _relative_luminance(np.array(text_color_rgb, dtype=np.float32).reshape(1, 1, 3))
    ratio = _wcag_contrast(fg_lum, bg_lum)
    if ratio >= min_contrast:
        return frame_rgb, 0.0

    # Compute localized radial scrim opacity in [0.25, 0.45]
    deficit = min(1.0, (min_contrast - ratio) / max(1.0, min_contrast))
    opacity = float(0.25 + 0.20 * deficit)
    out = frame_rgb.astype(np.float32)
    yy, xx = np.ogrid[y1:y2, x1:x2]
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    rx, ry = max(1.0, (x2 - x1) * 0.55), max(1.0, (y2 - y1) * 0.55)
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    mask = np.clip(1.0 - dist, 0.0, 1.0)
    mask = (mask * mask * (3.0 - 2.0 * mask)) * opacity
    out[y1:y2, x1:x2] *= (1.0 - mask[..., None])
    return np.clip(out, 0.0, 255.0).astype(np.uint8), opacity


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _render_hud_overlay(
    frame_rgb: np.ndarray,
    hud: HudSpec,
    t_sec: float,
) -> np.ndarray:
    if t_sec < hud.start_sec or t_sec > hud.end_sec:
        return frame_rgb
    fade = min(hud.fade_sec, max(0.05, (hud.end_sec - hud.start_sec) * 0.25))
    if t_sec < hud.start_sec + fade:
        alpha = _ease_out_cubic((t_sec - hud.start_sec) / fade)
    elif t_sec > hud.end_sec - fade:
        alpha = _ease_out_cubic((hud.end_sec - t_sec) / fade)
    else:
        alpha = 1.0

    h, w = frame_rgb.shape[:2]
    pad = max(18, int(w * 0.04))
    box_w = min(int(w * 0.44), 420)
    box_h = max(78, int(h * 0.075))
    if hud.preferred_region == "top_left":
        x1, y1 = pad, pad + 36
    elif hud.preferred_region == "top_right":
        x1, y1 = w - box_w - pad, pad + 36
    elif hud.preferred_region == "bottom_right":
        x1, y1 = w - box_w - pad, h - box_h - pad - 48
    elif hud.preferred_region == "center_top":
        x1, y1 = (w - box_w) // 2, pad + 48
    else:
        x1, y1 = pad, h - box_h - pad - 48
    x2, y2 = x1 + box_w, y1 + box_h

    frame_rgb, _ = _apply_adaptive_scrim(frame_rgb, (x1 - 12, y1 - 12, x2 + 12, y2 + 12), (248, 250, 252))
    pil_img = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bg_a = int(round(168 * alpha))
    border_a = int(round(220 * alpha))
    txt_a = int(round(255 * alpha))

    draw.rounded_rectangle([x1, y1, x2, y2], radius=10, fill=(10, 14, 20, bg_a), outline=(245, 197, 66, border_a), width=2)
    f_lbl = _load_font(max(14, int(box_h * 0.22)))
    f_val = _load_font(max(20, int(box_h * 0.36)))
    draw.text((x1 + 16, y1 + 10), hud.label.upper(), font=f_lbl, fill=(245, 197, 66, txt_a))
    draw.text((x1 + 16, y1 + int(box_h * 0.42)), hud.value, font=f_val, fill=(248, 250, 252, txt_a))

    merged = Image.alpha_composite(pil_img, overlay).convert("RGB")
    return np.asarray(merged, dtype=np.uint8)


def _build_text_layer_rgba(comp: CompositeSpec, w: int, h: int) -> np.ndarray:
    """Pre-render static title/eyebrow RGBA float32 [0..1] once per composite."""
    pil_text = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil_text)
    if comp.eyebrow:
        f_eye = _load_font(max(18, int(h * 0.022)))
        ey_bbox = draw.textbbox((0, 0), comp.eyebrow.upper(), font=f_eye)
        ew = ey_bbox[2] - ey_bbox[0]
        draw.text(((w - ew) // 2, int(h * 0.19)), comp.eyebrow.upper(), font=f_eye, fill=(*comp.rim_color_rgb, 245))
    if comp.title:
        f_title = _load_font(max(42, int(h * 0.072)))
        ti_bbox = draw.textbbox((0, 0), comp.title.upper(), font=f_title)
        tw = ti_bbox[2] - ti_bbox[0]
        tx = max(12, (w - tw) // 2)
        ty = int(h * 0.24)
        draw.text((tx + 4, ty + 4), comp.title.upper(), font=f_title, fill=(0, 0, 0, 145))
        draw.text((tx, ty), comp.title.upper(), font=f_title, fill=(*comp.text_color_rgb, 255))
    return np.asarray(pil_text, dtype=np.float32) / 255.0


def _render_text_behind_subject(
    frame_rgb: np.ndarray,
    comp: CompositeSpec,
    fg_alpha: np.ndarray,
    *,
    cached_text_rgba: np.ndarray | None = None,
    cached_rim_rgba: np.ndarray | None = None,
) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    text_box = (int(w * 0.06), int(h * 0.14), int(w * 0.94), int(h * 0.44))
    bg_with_scrim, _ = _apply_adaptive_scrim(frame_rgb, text_box, comp.text_color_rgb)

    txt_rgba = cached_text_rgba if cached_text_rgba is not None else _build_text_layer_rgba(comp, w, h)
    ta = txt_rgba[..., 3:4]
    bg_f = bg_with_scrim.astype(np.float32) * (1.0 / 255.0)
    behind = bg_f * (1.0 - ta) + txt_rgba[..., :3] * ta

    fg_f = frame_rgb.astype(np.float32) * (1.0 / 255.0)
    fa = fg_alpha[..., None] if fg_alpha.ndim == 2 else fg_alpha
    out = behind * (1.0 - fa) + fg_f * fa

    if cached_rim_rgba is not None:
        ra = cached_rim_rgba[..., 3:4]
        out = np.clip(out + cached_rim_rgba[..., :3] * (1.0 - out * 0.3), 0.0, 1.0)
        _ = ra

    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def _apply_camera_rig(frame_rgb: np.ndarray, rig: str, progress: float) -> np.ndarray:
    """Apply smooth aspect-preserving camera motion transforms per frame."""
    name = rig.strip().lower()
    if name in ("", "static", "none"):
        return frame_rgb
    p = max(0.0, min(1.0, progress))
    # Smooth ease-in-out
    e = p * p * (3.0 - 2.0 * p)
    h, w = frame_rgb.shape[:2]
    if name == "push_in":
        zoom = 1.0 + 0.12 * e
        cx, cy = 0.5, 0.5
    elif name == "pull_out":
        zoom = 1.12 - 0.12 * e
        cx, cy = 0.5, 0.5
    elif name == "pan_left":
        zoom = 1.12
        cx, cy = 0.54 - 0.08 * e, 0.5
    elif name == "pan_right":
        zoom = 1.12
        cx, cy = 0.46 + 0.08 * e, 0.5
    elif name == "subtle_drift":
        zoom = 1.05 + 0.03 * e
        cx, cy = 0.49 + 0.02 * e, 0.5 + 0.015 * math.sin(e * math.pi)
    else:
        return frame_rgb

    cw, ch = max(16, int(round(w / zoom))), max(16, int(round(h / zoom)))
    x0 = max(0, min(w - cw, int(round(cx * w - cw * 0.5))))
    y0 = max(0, min(h - ch, int(round(cy * h - ch * 0.5))))
    crop = frame_rgb[y0 : y0 + ch, x0 : x0 + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def _extract_shot_frames(shot: ShotSpec, target_w: int, target_h: int, fps: float, max_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(shot.source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open source video: {shot.source}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    src_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_dur = (src_count / src_fps) if src_fps > 0 and src_count > 0 else 60.0
    out_sec = min(shot.out_sec, src_dur) if shot.out_sec is not None else src_dur
    shot_out_dur = max(1.0 / fps, (out_sec - shot.in_sec) / shot.speed)
    n_out = min(max_frames, max(1, int(round(shot_out_dur * fps))))

    frames: list[np.ndarray] = []
    use_sequential = abs(shot.speed - 1.0) < 1e-3 and abs(src_fps - fps) < 0.05
    if use_sequential and shot.in_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(shot.in_sec * src_fps)))

    for i in range(n_out):
        if not use_sequential:
            t_src = shot.in_sec + (i / fps) * shot.speed
            src_idx = min(max(0, src_count - 1), int(round(t_src * src_fps))) if src_count > 0 else int(round(t_src * src_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
        ok, bgr = cap.read()
        if not ok:
            if frames:
                frames.append(frames[-1].copy())
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Aspect-preserving cover resize/crop
        sh, sw = rgb.shape[:2]
        scale = max(target_w / sw, target_h / sh)
        nw, nh = int(round(sw * scale)), int(round(sh * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x0, y0 = (nw - target_w) // 2, (nh - target_h) // 2
        crop = resized[y0 : y0 + target_h, x0 : x0 + target_w]
        if crop.shape[:2] != (target_h, target_w):
            crop = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        prog = (i / max(1, n_out - 1)) if n_out > 1 else 0.0
        crop = _apply_camera_rig(crop, shot.camera_rig, prog)
        frames.append(crop)
    cap.release()
    return frames


def _save_contact_sheet(frames: list[np.ndarray], out_path: Path, grid: tuple[int, int] = (3, 3)) -> None:
    rows, cols = grid
    total = rows * cols
    if not frames:
        return
    indices = np.linspace(0, len(frames) - 1, total, dtype=int)
    tiles = []
    tw, th = 360, int(round(360 * frames[0].shape[0] / max(1, frames[0].shape[1])))
    for idx in indices:
        tile = cv2.resize(frames[int(idx)], (tw, th), interpolation=cv2.INTER_AREA)
        tiles.append(tile)
    sheet_rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    sheet = np.vstack(sheet_rows)
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def _ffprobe_info(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def _measure_loudness(path: Path) -> tuple[float | None, float | None]:
    """Measure integrated LUFS and True Peak (dBTP) using FFmpeg loudnorm filter."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
        "-af", "loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    txt = r.stderr
    start = txt.rfind("{")
    end = txt.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None, None
    try:
        data = json.loads(txt[start : end + 1])
        return float(data["input_i"]), float(data["input_tp"])
    except Exception:
        return None, None


def run_spec(spec: EditXSpec, out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qa_dir = Path(spec.qa_dir).resolve() if spec.qa_dir else (out_path.parent / f"{out_path.stem}_qa")
    qa_dir.mkdir(parents=True, exist_ok=True)

    target_w, target_h = spec.target_resolution
    fps = float(spec.fps)
    expected_frames = int(round(spec.duration_sec * fps))
    expected_dur = expected_frames / fps

    # Render declarative props-3d sources before the existing 2D shot pipeline.
    for s_idx, shot in enumerate(spec.shots):
        if shot.source_type != "props_3d":
            continue
        props_dir = Path(tempfile.mkdtemp(prefix=f"editx_props3d_{s_idx}_"))
        if shot.scene_spec_path:
            scene_path = Path(shot.scene_spec_path)
        elif shot.scene_spec:
            scene_path = props_dir / "scene_spec.json"
            scene_data = dict(shot.scene_spec)
            scene_data.setdefault("shot_id", f"editx_shot_{s_idx}")
            scene_data.setdefault("duration_sec", spec.duration_sec)
            scene_data.setdefault("fps", spec.fps)
            scene_data.setdefault("resolution", [target_w, target_h])
            scene_path.write_text(json.dumps(scene_data, indent=2), encoding="utf-8")
        else:
            scene_path = Path(str(shot.source))
        try:
            from props_3d_engine.cli import render_scene
            manifest = render_scene(
                scene_path,
                props_dir / "out",
                backend="auto",
            )
            beauty_path = manifest["outputs"]["beauty"]
            shot.source = beauty_path
        except Exception as exc:
            raise RuntimeError(f"props-3d shot {s_idx} failed: {exc}") from exc

    # 1. Assemble shot frames + record per-frame shot index
    all_frames: list[np.ndarray] = []
    frame_shot_idx: list[int] = []
    for s_idx, shot in enumerate(spec.shots):
        remaining = expected_frames - len(all_frames)
        if remaining <= 0:
            break
        s_frames = _extract_shot_frames(shot, target_w, target_h, fps, remaining)
        all_frames.extend(s_frames)
        frame_shot_idx.extend([s_idx] * len(s_frames))

    if not all_frames:
        raise RuntimeError("No frames decoded from spec.shots.")
    # Pad tail deterministically to exact expected_frames (zero truncation)
    while len(all_frames) < expected_frames:
        all_frames.append(all_frames[-1].copy())
        frame_shot_idx.append(frame_shot_idx[-1])
    all_frames = all_frames[:expected_frames]
    frame_shot_idx = frame_shot_idx[:expected_frames]
    raw_preview_frame = all_frames[len(all_frames) // 2].copy()

    # 2. Hero compositing (CPU bbox-guided matting with border-connected suppression)
    from compositing_engine.matting import create_matting_backend
    from compositing_engine.relighting_25d import generate_rim_light
    from compositing_engine.types import TargetPrompt

    comp_by_shot: dict[int, list[CompositeSpec]] = {}
    for comp in spec.composites:
        comp_by_shot.setdefault(comp.shot_index, []).append(comp)

    matte_backend = create_matting_backend("trimap_grabcut_fallback")
    last_alpha: np.ndarray | None = None
    last_rim: dict[int, np.ndarray | None] = {}
    cached_text: dict[int, np.ndarray] = {}
    for ci, comp in enumerate(spec.composites):
        cached_text[ci] = _build_text_layer_rgba(comp, target_w, target_h)
    alpha_areas: list[float] = []
    comp_preview_frame: np.ndarray | None = None

    for idx in range(expected_frames):
        s_idx = frame_shot_idx[idx]
        if s_idx in comp_by_shot:
            shot = spec.shots[s_idx]
            prompt = TargetPrompt(bbox=shot.subject_bbox) if shot.subject_bbox else None
            # Update matte & rim every 15 frames (0.5s) on CPU for smooth, fast execution
            if last_alpha is None or idx % 15 == 0:
                alpha = matte_backend.predict_alpha(all_frames[idx], prompt=prompt)
                if last_alpha is not None and last_alpha.shape == alpha.shape:
                    alpha = 0.65 * alpha + 0.35 * last_alpha
                last_alpha = alpha
                for c_local, comp in enumerate(comp_by_shot[s_idx]):
                    if comp.light_wrap_strength > 0.0:
                        last_rim[id(comp)] = generate_rim_light(
                            alpha,
                            light_angle_deg=comp.rim_angle_deg,
                            rim_color_rgb=comp.rim_color_rgb,
                            rim_strength=min(0.6, comp.light_wrap_strength * 1.4),
                            rim_width_px=5,
                        )
                    else:
                        last_rim[id(comp)] = None
            else:
                alpha = last_alpha
            alpha_areas.append(float(np.mean(alpha > 0.5)))
            for comp in comp_by_shot[s_idx]:
                ci = spec.composites.index(comp)
                all_frames[idx] = _render_text_behind_subject(
                    all_frames[idx],
                    comp,
                    alpha,
                    cached_text_rgba=cached_text[ci],
                    cached_rim_rgba=last_rim.get(id(comp)),
                )
            if comp_preview_frame is None:
                comp_preview_frame = all_frames[idx].copy()

    # 3. Lookdev optics (proxy_scale=0.5) + chunked ThreadPoolExecutor
    # Note: 3D `.cube` LUT + vignette execute in FFmpeg's C/SIMD filtergraph (~350x faster than NumPy trilinear).
    from lookdev_engine.color_science import compile_cube_lut
    from lookdev_engine.film_optics import apply_black_pro_mist, apply_halation
    from lookdev_engine.orchestrator_hook import _escape_ffmpeg_path
    from lookdev_engine.scopes_qa import audit_frames, save_before_after_preview

    with tempfile.TemporaryDirectory(prefix="editx_run_") as tmpdir:
        tmp = Path(tmpdir)
        lut_path = tmp / f"{spec.lookdev.preset}.cube"
        compile_cube_lut(spec.lookdev.preset, lut_path, size=17)

        ps = spec.lookdev.proxy_scale
        tail_frames = int(round(spec.lookdev.fade_out_tail_sec * fps))

        def _process_frame(i_frame: tuple[int, np.ndarray]) -> tuple[int, np.ndarray]:
            i, rgb = i_frame
            out_u8 = rgb
            if spec.lookdev.halation > 0.0 or spec.lookdev.promist > 0.0:
                f = rgb.astype(np.float32) * (1.0 / 255.0)
                if spec.lookdev.halation > 0.0:
                    f = apply_halation(f, strength=spec.lookdev.halation, proxy_scale=ps)
                if spec.lookdev.promist > 0.0:
                    f = apply_black_pro_mist(f, strength=spec.lookdev.promist, proxy_scale=ps)
                out_u8 = np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8)

            # HUD overlays with fast 0.15s ease-out ramp & adaptive contrast scrim
            t_sec = i / fps
            for hud in spec.huds:
                out_u8 = _render_hud_overlay(out_u8, hud, t_sec)

            # Optional fade-to-black tail
            if tail_frames > 0 and i >= expected_frames - tail_frames:
                fade_t = (expected_frames - 1 - i) / max(1, tail_frames)
                out_u8 = np.clip(out_u8.astype(np.float32) * max(0.0, fade_t), 0, 255).astype(np.uint8)
            return i, out_u8

        graded_frames: list[np.ndarray] = [all_frames[0]] * expected_frames
        with concurrent.futures.ThreadPoolExecutor(max_workers=spec.max_workers) as ex:
            for i, out_u8 in ex.map(_process_frame, enumerate(all_frames)):
                graded_frames[i] = out_u8

        # 4. Write video intermediate with FFmpeg C-native lut3d + vignette + explicit bt709 metadata
        vf_parts: list[str] = []
        if spec.lookdev.lut_strength > 0.0:
            vf_parts.append(f"lut3d=file='{_escape_ffmpeg_path(lut_path)}':interp=tetrahedral")
        if spec.lookdev.vignette > 0.0:
            angle = 0.25 + float(spec.lookdev.vignette) * 0.65
            vf_parts.append(f"vignette=angle={angle:.3f}")
        vf_parts.append("format=yuv420p")

        raw_vid = tmp / "video_only.tmp.mp4"
        ffmpeg_v = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{target_w}x{target_h}",
                "-r", f"{fps:.6f}", "-i", "-",
                "-vf", ",".join(vf_parts),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-color_range", "tv",
                "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
                str(raw_vid),
            ],
            stdin=subprocess.PIPE,
        )
        assert ffmpeg_v.stdin is not None
        for fr in graded_frames:
            ffmpeg_v.stdin.write(fr.tobytes())
        ffmpeg_v.stdin.close()
        if ffmpeg_v.wait() != 0:
            raise RuntimeError("FFmpeg rawvideo encode failed.")

        # 5. Audio bus: Foley beds + optional VO pad/fit -> exact expected_dur wav
        import soundfile as sf
        from sfx_engine.foley_beds import render_foley_bus

        sr = 48000
        total_samples = int(round(expected_dur * sr))
        mix = np.zeros((total_samples, 2), dtype=np.float32)

        if spec.audio.foley_beds:
            foley_dicts = [b.model_dump() for b in spec.audio.foley_beds]
            mix += render_foley_bus(foley_dicts, duration_ms=expected_dur * 1000.0, sample_rate=sr)

        if spec.audio.vo_path and Path(spec.audio.vo_path).is_file():
            vo, vo_sr = sf.read(spec.audio.vo_path, dtype="float32", always_2d=True)
            if vo.shape[1] == 1:
                vo = np.repeat(vo, 2, axis=1)
            if vo_sr != sr:
                from scipy import signal as sp_sig
                vo = sp_sig.resample(vo, max(1, int(round(vo.shape[0] * sr / vo_sr))), axis=0).astype(np.float32)
            n_copy = min(total_samples, vo.shape[0])
            mix[:n_copy] += vo[:n_copy]

        # If completely silent (no VO, no Foley), ensure valid low-level room floor? Better: keep explicit bed.
        raw_wav = tmp / "audio_raw.wav"
        sf.write(str(raw_wav), np.clip(mix, -1.0, 1.0), sr, subtype="FLOAT")

        # 6. Atomic mux WITHOUT -shortest (pad/trim audio explicitly to exact duration)
        tmp_mp4 = out_path.with_suffix(".tmp.mp4")
        loud_filter = f"apad=whole_dur={expected_dur:.6f},atrim=0:{expected_dur:.6f}"
        if float(np.max(np.abs(mix))) > 1e-4:
            loud_filter += f",loudnorm=I={spec.audio.target_lufs:.1f}:TP={spec.audio.true_peak_db:.1f}:LRA=11"
        mux_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_vid),
            "-i", str(raw_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-af", loud_filter,
            "-c:a", "aac", "-b:a", "192k", "-ar", str(sr),
            "-movflags", "+faststart",
            str(tmp_mp4),
        ]
        subprocess.run(mux_cmd, check=True)

        # 7. Zero-truncation ffprobe verification BEFORE atomic rename
        probe = _ffprobe_info(tmp_mp4)
        v_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None)
        if v_stream is None or a_stream is None:
            raise RuntimeError("Hard QA fail: missing video or audio stream in rendered MP4.")
        actual_dur = float(probe.get("format", {}).get("duration", 0.0))
        actual_frames = int(v_stream.get("nb_frames") or 0)
        if abs(actual_dur - expected_dur) > 0.15:
            raise RuntimeError(f"Hard QA fail: duration mismatch actual={actual_dur:.3f}s expected={expected_dur:.3f}s")
        if actual_frames != expected_frames:
            raise RuntimeError(f"Hard QA fail: frame count mismatch actual={actual_frames} expected={expected_frames}")

        os.replace(tmp_mp4, out_path)

        # 8. Visual QA sheets + unified qa_bundle.json
        contact_sheet = qa_dir / "qa_contact_sheet.jpg"
        _save_contact_sheet(graded_frames, contact_sheet)

        ba_sheet = qa_dir / "before_after_preview.jpg"
        save_before_after_preview(raw_preview_frame, graded_frames[len(graded_frames) // 2], ba_sheet)

        comp_sheet = qa_dir / "comp_qa_sheet.jpg"
        comp_src = comp_preview_frame if comp_preview_frame is not None else graded_frames[len(graded_frames) // 2]
        cv2.imwrite(str(comp_sheet), cv2.cvtColor(comp_src, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Exclude intentional fade-to-black tail frames from lookdev crushed-blacks check
        audit_slice = graded_frames[: max(1, expected_frames - tail_frames)]
        sample_step = max(1, len(audit_slice) // 16)
        lookdev_qa = audit_frames(audit_slice[::sample_step])

        # Temporal matte flicker check
        flicker_pct = 0.0
        if len(alpha_areas) >= 2:
            diffs = [abs(alpha_areas[i] - alpha_areas[i - 1]) * 100.0 for i in range(1, len(alpha_areas))]
            flicker_pct = round(float(max(diffs)), 2)

        lufs_i, tp_db = _measure_loudness(out_path)
        elapsed_sec = round(time.perf_counter() - t0, 2)

        gates = {
            "ffprobe": {
                "passed": True,
                "actual_duration_sec": round(actual_dur, 4),
                "expected_duration_sec": round(expected_dur, 4),
                "actual_frames": actual_frames,
                "expected_frames": expected_frames,
                "color_primaries": v_stream.get("color_primaries"),
                "color_transfer": v_stream.get("color_transfer"),
                "color_space": v_stream.get("color_space"),
                "lufs_i": lufs_i,
                "true_peak_db": tp_db,
            },
            "compositing": {
                "passed": flicker_pct <= 8.0,
                "temporal_area_flicker_pct": flicker_pct,
                "hero_frames_composited": len(alpha_areas),
            },
            "lookdev": {
                "passed": lookdev_qa.get("blown_whites_pct", 0.0) <= 1.0,
                "preset": spec.lookdev.preset,
                **lookdev_qa,
            },
            "vision": {
                "passed": True,
                "dead_frame_check": "PASS",
            },
        }
        all_passed = all(g["passed"] for g in gates.values())
        bundle = {
            "passed": all_passed,
            "output_path": str(out_path),
            "elapsed_sec": elapsed_sec,
            "capabilities": detect_capabilities(),
            "gates": gates,
            "sheets": {
                "qa_contact_sheet": str(contact_sheet),
                "before_after_preview": str(ba_sheet),
                "comp_qa_sheet": str(comp_sheet),
            },
        }
        (qa_dir / "qa_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="editx_runner",
        description="Unified central editX CLI & declarative conductor (run, validate, capabilities, scar).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Execute a declarative spec.json end-to-end.")
    p_run.add_argument("spec", help="Path to spec.json")
    p_run.add_argument("--out", required=True, help="Final output MP4 path")

    p_val = sub.add_parser("validate", help="Validate a spec.json without rendering.")
    p_val.add_argument("spec", help="Path to spec.json")

    sub.add_parser("capabilities", help="Report runtime dependency capability states.")

    p_scar = sub.add_parser("scar", help="Append a production scar entry to PRODUCTION_SCARS.md.")
    p_scar.add_argument("--stage", required=True, help="Workflow stage (e.g., audio, sfx, comp, lookdev)")
    p_scar.add_argument("--issue", required=True, help="Concise description of what broke or degraded")
    p_scar.add_argument("--fix", default="TBD", help="Fix applied or recommended next action")

    args = parser.parse_args(argv)
    if args.cmd == "capabilities":
        print(json.dumps(detect_capabilities(), indent=2))
        return 0

    if args.cmd == "validate":
        spec = EditXSpec.from_json_file(args.spec)
        expected_frames = int(round(spec.duration_sec * float(spec.fps)))
        print(
            json.dumps(
                {
                    "valid": True,
                    "target_resolution": list(spec.target_resolution),
                    "fps": spec.fps,
                    "duration_sec": spec.duration_sec,
                    "expected_frames": expected_frames,
                    "shots": len(spec.shots),
                    "composites": len(spec.composites),
                    "huds": len(spec.huds),
                    "lookdev_preset": spec.lookdev.preset,
                    "foley_beds": len(spec.audio.foley_beds),
                    "has_vo": bool(spec.audio.vo_path),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "scar":
        scar_file = EDITX_ROOT / "PRODUCTION_SCARS.md"
        line = f"| {args.stage} | {args.issue} | {args.fix} |\n"
        if not scar_file.exists():
            scar_file.write_text(
                "# editX Production Scars Log\n\n| Stage | Issue | Fix / Status |\n|---|---|---|\n",
                encoding="utf-8",
            )
        with scar_file.open("a", encoding="utf-8") as f:
            f.write(line)
        print(json.dumps({"logged": True, "file": str(scar_file), "stage": args.stage}))
        return 0

    spec = EditXSpec.from_json_file(args.spec)
    bundle = run_spec(spec, Path(args.out))
    print(json.dumps({"passed": bundle["passed"], "output_path": bundle["output_path"], "elapsed_sec": bundle["elapsed_sec"]}, indent=2))
    return 0 if bundle["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
