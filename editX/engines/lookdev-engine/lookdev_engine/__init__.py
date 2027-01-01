"""editX lookdev-engine: Tier 4 Scene-Referred Wide-Gamut Cinema DI Pipeline."""

from .presets import LookPreset, PRESETS, get_preset, list_presets
from .normalize import (
    linearize_rec709,
    encode_rec709,
    auto_exposure,
    shades_of_gray_wb,
    soft_shoulder_rolloff,
    normalize_frame,
)
from .color_space import (
    SUPPORTED_IDTS,
    decode_idt_to_linear,
    rec709_to_dwg,
    dwg_to_rec709,
    rec709_to_acescg,
    acescg_to_rec709,
    aces_gamut_compress,
)
from .agx_tonemap import agx_log_encode, agx_tonemap, apply_agx_tonemap
from .film_emulsion import (
    apply_film_emulsion_2383,
    apply_lateral_chromatic_aberration,
)
from .shot_matcher import (
    compute_mkl_params,
    apply_mkl_transfer,
    compute_clip_lab_stats,
    detect_scene_segments,
    match_frame_to_ref,
    match_clip,
)
from .skin_guard import build_skin_matte, protect_skin_tones
from .color_science import (
    apply_color_transform,
    compile_cube_lut,
    load_cube_lut,
    apply_cube_lut,
)
from .film_optics import (
    apply_halation,
    apply_black_pro_mist,
    synthesize_organic_grain,
    apply_film_grain,
    apply_optical_vignette,
    apply_gate_weave,
    apply_film_optics,
)
from .gpu_shader import GLSLShaderBackend, has_moderngl
from .atmosphere import composite_atmosphere_frame, composite_atmosphere_clip
from .orchestrator_hook import (
    emit_postfx_hook,
    build_above_lut_filtergraph,
    build_tier4_filtergraph,
    write_postfx_bundle,
)
from .scopes_qa import audit_frames, audit_video, save_before_after_preview

__all__ = [
    "LookPreset",
    "PRESETS",
    "get_preset",
    "list_presets",
    "SUPPORTED_IDTS",
    "decode_idt_to_linear",
    "rec709_to_dwg",
    "dwg_to_rec709",
    "rec709_to_acescg",
    "acescg_to_rec709",
    "aces_gamut_compress",
    "linearize_rec709",
    "encode_rec709",
    "auto_exposure",
    "shades_of_gray_wb",
    "soft_shoulder_rolloff",
    "normalize_frame",
    "agx_log_encode",
    "agx_tonemap",
    "apply_agx_tonemap",
    "apply_film_emulsion_2383",
    "apply_lateral_chromatic_aberration",
    "compute_mkl_params",
    "apply_mkl_transfer",
    "compute_clip_lab_stats",
    "detect_scene_segments",
    "match_frame_to_ref",
    "match_clip",
    "build_skin_matte",
    "protect_skin_tones",
    "apply_color_transform",
    "compile_cube_lut",
    "load_cube_lut",
    "apply_cube_lut",
    "apply_halation",
    "apply_black_pro_mist",
    "synthesize_organic_grain",
    "apply_film_grain",
    "apply_optical_vignette",
    "apply_gate_weave",
    "apply_film_optics",
    "GLSLShaderBackend",
    "has_moderngl",
    "composite_atmosphere_frame",
    "composite_atmosphere_clip",
    "emit_postfx_hook",
    "build_above_lut_filtergraph",
    "build_tier4_filtergraph",
    "write_postfx_bundle",
    "audit_frames",
    "audit_video",
    "save_before_after_preview",
]
__version__ = "2.0.0-tier4"
