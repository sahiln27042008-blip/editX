"""Optional GLSL 330 GPU Shader Runner (`moderngl`) with Graceful CPU Fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .color_science import apply_cube_lut
from .film_optics import apply_film_optics

SHADER_PATH = Path(__file__).parent / "shaders" / "lookdev.frag"

VERTEX_SHADER = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""


def has_moderngl() -> bool:
    """Return True if optional `moderngl` dependency is importable."""
    try:
        import moderngl  # noqa: F401
        return True
    except ImportError:
        return False


class GLSLShaderBackend:
    """Single-pass GPU shader accelerator that falls back cleanly to CPU.

    When ``moderngl`` or a headless OpenGL context is unavailable (e.g. standard
    CPU GitHub Actions runners), ``process_frame`` transparently runs the exact
    matching NumPy/OpenCV pipeline.
    """

    def __init__(self, lut_rgb: Optional[np.ndarray] = None, force_cpu: bool = False) -> None:
        self.lut_rgb = lut_rgb
        self.active_backend = "cpu"
        self._ctx = None
        self._prog = None
        self._vao = None
        self._lut_tex = None

        if not force_cpu and has_moderngl() and SHADER_PATH.exists():
            try:
                import moderngl

                ctx = moderngl.create_standalone_context()
                frag_src = SHADER_PATH.read_text(encoding="utf-8")
                prog = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=frag_src)
                quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
                vbo = ctx.buffer(quad.tobytes())
                vao = ctx.simple_vertex_array(prog, vbo, "in_pos")

                if lut_rgb is not None:
                    size = lut_rgb.shape[0]
                    lut_tex = ctx.texture3d((size, size, size), 3, lut_rgb.astype(np.float32).tobytes(), dtype="f4")
                    lut_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    lut_tex.repeat_x = lut_tex.repeat_y = lut_tex.repeat_z = False
                    self._lut_tex = lut_tex

                self._ctx = ctx
                self._prog = prog
                self._vao = vao
                self.active_backend = "gpu_moderngl"
            except Exception:
                # Gracefully fall back to CPU when headless GL context is absent
                self.active_backend = "cpu"

    def process_frame(
        self,
        rgb_frame: np.ndarray,
        *,
        frame_idx: int = 0,
        halation: float = 0.20,
        promist: float = 0.12,
        grain: float = 0.16,
        vignette: float = 0.22,
        seed: int = 1337,
    ) -> np.ndarray:
        """Process a frame using GPU GLSL shader if active, else CPU fallback."""
        arr = np.asarray(rgb_frame)
        f32 = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)

        if self.active_backend == "gpu_moderngl" and self._ctx is not None:
            import moderngl

            h, w = f32.shape[:2]
            in_tex = self._ctx.texture((w, h), 3, f32.tobytes(), dtype="f4")
            in_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            out_tex = self._ctx.texture((w, h), 3, dtype="f4")
            fbo = self._ctx.framebuffer(color_attachments=[out_tex])

            fbo.use()
            in_tex.use(location=0)
            self._prog["u_frame"].value = 0
            if self._lut_tex is not None:
                self._lut_tex.use(location=1)
                self._prog["u_lut3d"].value = 1
                self._prog["u_lut_size"].value = float(self.lut_rgb.shape[0])
                self._prog["u_use_lut"].value = 1.0
            else:
                self._prog["u_use_lut"].value = 0.0

            self._prog["u_resolution"].value = (float(w), float(h))
            self._prog["u_frame_idx"].value = float(frame_idx)
            self._prog["u_halation"].value = float(halation)
            self._prog["u_halation_thresh"].value = 0.78
            self._prog["u_promist"].value = float(promist)
            self._prog["u_grain"].value = float(grain)
            self._prog["u_vignette"].value = float(vignette)

            self._vao.render(moderngl.TRIANGLE_STRIP)
            data = np.frombuffer(fbo.read(components=3, dtype="f4"), dtype=np.float32)
            out = np.clip(data.reshape(h, w, 3), 0.0, 1.0)

            in_tex.release()
            out_tex.release()
            fbo.release()
            return out

        # CPU fallback matching exact shader stages
        out = apply_cube_lut(f32, self.lut_rgb) if self.lut_rgb is not None else f32
        return apply_film_optics(
            out,
            frame_idx=frame_idx,
            halation=halation,
            promist=promist,
            grain=grain,
            vignette=vignette,
            gate_weave=0.0,
            seed=seed,
        )

    def close(self) -> None:
        if self._lut_tex is not None:
            self._lut_tex.release()
            self._lut_tex = None
        if self._ctx is not None:
            self._ctx.release()
            self._ctx = None
