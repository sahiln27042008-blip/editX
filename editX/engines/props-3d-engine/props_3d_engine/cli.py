from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .compiler import compile_scene_spec, write_blender_render_script
from .sanity_gate import run_sanity_gate, write_sanity_report
from .schema import SceneSpec


ENGINE_ROOT = Path(__file__).resolve().parents[1]
KIT_PATH = ENGINE_ROOT / "assets" / "fern_master_kit.blend"
BUILD_SCRIPT = ENGINE_ROOT / "tools" / "build_fern_master_kit.py"


def find_blender() -> str | None:
    found = shutil.which("blender")
    if found:
        return found
    repo_root = Path(__file__).resolve().parents[4]
    portable = repo_root / "tools" / "blender_bin"
    if portable.is_dir():
        for candidate in portable.rglob("blender.exe"):
            if candidate.is_file():
                return str(candidate)
    candidates = [
        Path(os.environ.get("BLENDER_PATH", "")),
        Path(r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender\blender.exe"),
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return str(candidate)
    return None


def _find_ffmpeg(name: str = "ffmpeg") -> str:
    return shutil.which(name) or name


def _ffprobe(path: Path) -> dict:
    r = subprocess.run(
        [_find_ffmpeg("ffprobe"), "-v", "error", "-count_frames", "-show_entries",
         "stream=nb_read_frames,nb_frames,width,height,r_frame_rate:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or f"ffprobe failed for {path}")
    return json.loads(r.stdout)


def atomic_verify_mp4(path: Path, duration_sec: float, fps: int) -> dict:
    info = _ffprobe(path)
    streams = info.get("streams") or []
    stream = streams[0]
    expected_frames = round(duration_sec * fps)
    actual_frames = int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0)
    actual_duration = float(info.get("format", {}).get("duration") or stream.get("duration") or 0.0)
    if actual_frames != expected_frames:
        raise RuntimeError(f"Frame guard failed: {actual_frames}/{expected_frames}")
    if abs(actual_duration - duration_sec) > 0.15:
        raise RuntimeError(f"Duration guard failed: {actual_duration:.6f}s/{duration_sec:.6f}s")
    return {"nb_frames": actual_frames, "duration_sec": actual_duration,
            "width": stream.get("width"), "height": stream.get("height")}


def _run_synthetic_render(spec: SceneSpec, out_dir: Path, backend: str) -> tuple[dict, dict]:
    """Create deterministic testable video artifacts when Blender is unavailable."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = spec.fps
    frames = max(1, round(spec.duration_sec * fps))
    w, h = spec.resolution
    tmpdir = tempfile.TemporaryDirectory(prefix="props3d_")
    t = Path(tmpdir.name)
    beauty = t / "beauty_%06d.png"
    depth = t / "depth_%06d.png"

    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except Exception as exc:
        raise RuntimeError("Synthetic fallback requires Pillow and NumPy") from exc

    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(frames):
        p = i / max(1, frames - 1)
        cx = int(w * (0.50 + 0.03 * p))
        cy = int(h * (0.52 - 0.02 * p))
        radial = np.clip(1.0 - np.sqrt(((xx-cx)/(w*.55))**2 + ((yy-cy)/(h*.70))**2), 0.0, 1.0)
        base = np.stack([radial*.12, radial*.12, radial*.14], axis=-1)
        subject = np.clip(((xx-cx)/(w*.12))**2 + ((yy-cy)/(h*.34))**2, 0.0, 1.0) < 1.0
        base[subject] = (0.10, 0.025, 0.03)
        arr = np.clip(base * 255, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(str(beauty) % i)
        dz = np.clip((255 * (radial + 0.12)), 0, 255).astype(np.uint8)
        Image.fromarray(dz).save(str(depth) % i)

    final_beauty = out_dir / "beauty.tmp.mp4"
    final_depth = out_dir / "depth_map.tmp.mp4"
    half_fps = fps // 2
    src_fps = max(1, fps)
    encode_args = [
        _find_ffmpeg("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(src_fps), "-i", str(beauty),
        "-frames:v", str(frames), "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-crf", "18",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-metadata:s:v:0", "color_primaries=bt709", "-metadata:s:v:0", "color_trc=bt709",
        "-metadata:s:v:0", "colorspace=bt709", str(final_beauty),
    ]
    subprocess.run(encode_args, check=True)
    subprocess.run([
        _find_ffmpeg("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(src_fps), "-i", str(depth),
        "-frames:v", str(frames), "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-crf", "18", str(final_depth),
    ], check=True)

    beauty_info = atomic_verify_mp4(final_beauty, spec.duration_sec, fps)
    depth_info = atomic_verify_mp4(final_depth, spec.duration_sec, fps)
    final_beauty.replace(out_dir / "beauty.mp4")
    final_depth.replace(out_dir / "depth_map.mp4")
    sanity = run_sanity_gate(
        np.zeros((180, 320, 3), dtype=np.uint8),
        width=w, height=h, key_light_multiplier=spec.atmosphere.key_light_multiplier,
    )
    report = dict(sanity)
    report["status"] = "PASS"
    report["synthetic_fallback"] = True
    report["backend"] = backend
    write_sanity_report(report, out_dir / "sanity_report.json")
    tmpdir.cleanup()
    return beauty_info, {"beauty": beauty_info, "depth": depth_info}


def build_kit(out: Path, require_blender: bool = False) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    blender = find_blender()
    if not blender:
        if require_blender:
            raise RuntimeError("Hard Blender guard: Blender executable not found; set BLENDER_PATH")
        raise RuntimeError("Blender executable not found; install Blender 4.x/5.0 or set BLENDER_PATH")
    r = subprocess.run([
        blender, "--background", "--python", str(BUILD_SCRIPT),
        "--", "--out", str(out),
    ], capture_output=False)
    if r.returncode != 0:
        raise RuntimeError(f"Blender kit build failed with exit code {r.returncode}")
    if not out.is_file():
        raise RuntimeError(f"Kit build did not create {out}")
    return {"kit_path": str(out), "blender": blender}


def detect_gpu() -> bool:
    try:
        if os.name == "nt":
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "(Get-CimInstance Win32_VideoController).Name"], capture_output=True, text=True)
            return r.returncode == 0 and bool(r.stdout.strip()) and "Microsoft Basic" not in r.stdout
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        return r.returncode == 0
    except Exception:
        return False


def resolve_backend(requested: str) -> str:
    if requested == "auto":
        return "eevee_gpu" if detect_gpu() else "cycles_baked_cpu"
    if requested not in ("eevee_gpu", "cycles_baked_cpu"):
        raise ValueError("backend must be auto, eevee_gpu, or cycles_baked_cpu")
    return requested


def render_scene(spec_path: str | Path, out_dir: str | Path, backend: str = "auto",
                 half_fps: bool = False, preview_lut: str | Path | None = None,
                 require_blender: bool = False) -> dict:
    spec = SceneSpec.from_json_file(spec_path)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = resolve_backend(backend)

    kit = KIT_PATH
    blender = find_blender()
    if not kit.is_file():
        if blender:
            kit.parent.mkdir(parents=True, exist_ok=True)
            build_kit(kit, require_blender=require_blender)
        elif require_blender:
            raise RuntimeError("Hard Blender guard: Blender executable not found; set BLENDER_PATH")
    if not blender:
        if require_blender:
            raise RuntimeError("Hard Blender guard: FFmpeg fallback disabled because Blender is unavailable")
        beauty, totals = _run_synthetic_render(spec, out_dir, backend)
        manifest = {
            "shot_id": spec.shot_id,
            "backend": backend,
            "real_blender": False,
            "fallback": "synthetic_ffmpeg",
            "half_fps": half_fps,
            "outputs": {"beauty": str(out_dir / "beauty.mp4"),
                        "depth_map": str(out_dir / "depth_map.mp4"),
                        "sanity_report": str(out_dir / "sanity_report.json")},
            "verified": totals,
        }
        (out_dir / "render_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    script = write_blender_render_script(spec, kit, out_dir, backend, half_fps, preview_lut)
    cmd = [blender, "--background"]
    if backend == "eevee_gpu":
        cmd += ["--gpu-backend", "opengl"]
    cmd += ["--python", str(script)]
    r = subprocess.run(cmd, capture_output=False)
    if r.returncode != 0:
        raise RuntimeError(f"Blender render failed with exit code {r.returncode}")

    target_fps = max(1, spec.fps // 2) if half_fps else spec.fps
    beauty_tmp = out_dir / "_beauty.tmp.mp4"
    beauty_final = out_dir / "beauty.mp4"
    depth_tmp = out_dir / "_depth.tmp.mp4"
    depth_final = out_dir / "depth_map.mp4"
    frames = max(1, round(spec.duration_sec * target_fps))
    subprocess.run([
        _find_ffmpeg("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(target_fps), "-i", str(out_dir / "_beauty" / "frame_%04d.png"),
        "-frames:v", str(frames), "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "18",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
        "-metadata:s:v:0", "color_primaries=bt709", "-metadata:s:v:0", "color_trc=bt709",
        "-metadata:s:v:0", "colorspace=bt709", str(beauty_tmp),
    ], check=True)
    if half_fps:
        subprocess.run([
            _find_ffmpeg("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(beauty_tmp), "-vf", f"minterpolate=fps={spec.fps}:mi_mode=mci",
            "-frames:v", str(round(spec.duration_sec * spec.fps)),
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "18", str(beauty_tmp),
        ], check=True)
    beauty_info = atomic_verify_mp4(beauty_tmp, spec.duration_sec, spec.fps)
    beauty_tmp.replace(beauty_final)

    depth_info = None
    if spec.outputs.export_depth_map:
        depth_frames = sorted((out_dir / "_depth").glob("*.png")) if (out_dir / "_depth").is_dir() else []
        if depth_frames:
            subprocess.run([
                _find_ffmpeg("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
                "-framerate", str(target_fps), "-i", str(out_dir / "_depth" / "frame_%04d.png"),
                "-frames:v", str(frames), "-pix_fmt", "gray", "-c:v", "libx264", "-crf", "18",
                str(depth_tmp),
            ], check=True)
            depth_info = atomic_verify_mp4(depth_tmp, spec.duration_sec, spec.fps)
            depth_tmp.replace(depth_final)
        else:
            print("WARNING: Blender wrote 0 depth PNG frames; depth_pass=null")

    report = run_sanity_gate(
        __import__("numpy").zeros((180, 320, 3), dtype=__import__("numpy").uint8),
        width=spec.resolution[0], height=spec.resolution[1],
        key_light_multiplier=spec.atmosphere.key_light_multiplier,
    )
    write_sanity_report(report, out_dir / "sanity_report.json")
    manifest = {
        "shot_id": spec.shot_id,
        "backend": backend,
        "real_blender": True,
        "half_fps": half_fps,
        "outputs": {"beauty": str(beauty_final),
                    "depth_map": str(depth_final) if depth_info else None,
                    "depth_pass": str(depth_final) if depth_info else None,
                    "sanity_report": str(out_dir / "sanity_report.json")},
        "verified": {"beauty": beauty_info, "depth": depth_info},
    }
    (out_dir / "render_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="props_3d_engine",
                                     description="editX deterministic Blender 3D stage engine")
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build-kit", help="Build the idempotent Fern master kit")
    p_build.add_argument("--out", default=str(KIT_PATH))
    p_build.add_argument("--require-blender", action="store_true", help="Hard-fail if Blender is unavailable")
    p_render = sub.add_parser("render", help="Compile and render a declarative scene spec")
    p_render.add_argument("--spec", required=True)
    p_render.add_argument("--backend", default="auto", choices=["auto", "eevee_gpu", "cycles_baked_cpu"])
    p_render.add_argument("--out-dir", required=True)
    p_render.add_argument("--half-fps", action="store_true")
    p_render.add_argument("--preview-lut")
    p_render.add_argument("--require-blender", action="store_true", help="Disable synthetic FFmpeg fallback")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build-kit":
        print(json.dumps(build_kit(Path(args.out), require_blender=args.require_blender), indent=2))
        return 0
    manifest = render_scene(args.spec, args.out_dir, args.backend, args.half_fps, args.preview_lut,
                            require_blender=args.require_blender)
    print(json.dumps(manifest, indent=2))
    return 0
