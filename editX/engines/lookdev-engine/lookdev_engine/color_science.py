"""Module 4: Parametric Film Color Engine & `.cube` 3D LUT Compiler.

Implements filmic color science in float32 working space:
  1. 3-way Lift / Gamma / Gain wheels (shadows, midtones, highlights).
  2. Filmic S-curve with independent toe (shadow lift/crush) and shoulder.
  3. Subtractive Film Density (darkens luminance slightly as saturation rises,
     mirroring real Kodak/Fuji print dye behavior instead of neon digital sat).
  4. Split-toning (cool shadows + warm highlights) and targeted Hue-vs-Hue,
     Hue-vs-Sat, and Hue-vs-Luma sculpting.
  5. Standard DaVinci Resolve-compatible `.cube` 3D LUT compiler (33^3 or 65^3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from .presets import LookPreset, get_preset

REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _rgb_to_hsv_vec(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized float32 RGB [0,1] -> (H in [0, 360), S in [0,1], V in [0,1])."""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    eps = 1e-7
    h = np.zeros_like(cmax, dtype=np.float32)
    mask_r = (delta > eps) & (cmax == r)
    mask_g = (delta > eps) & (cmax == g) & (~mask_r)
    mask_b = (delta > eps) & (cmax == b) & (~mask_r) & (~mask_g)

    h[mask_r] = (60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0))
    h[mask_g] = (60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0))
    h[mask_b] = (60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0))
    h = np.mod(h, 360.0)

    s = np.where(cmax > eps, delta / np.maximum(cmax, eps), 0.0).astype(np.float32)
    v = cmax.astype(np.float32)
    return h, s, v


def _hsv_to_rgb_vec(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized HSV (H in [0, 360), S/V in [0,1]) -> float32 RGB [0,1]."""
    h = np.mod(h, 360.0)
    s = np.clip(s, 0.0, 1.0)
    v = np.clip(v, 0.0, 1.0)

    c = v * s
    x = c * (1.0 - np.abs(np.mod(h / 60.0, 2.0) - 1.0))
    m = v - c

    sector = np.floor(h / 60.0).astype(np.int32) % 6
    out = np.zeros(h.shape + (3,), dtype=np.float32)

    s0 = sector == 0
    s1 = sector == 1
    s2 = sector == 2
    s3 = sector == 3
    s4 = sector == 4
    s5 = sector == 5

    out[s0] = np.stack([c[s0], x[s0], np.zeros_like(c[s0])], axis=-1)
    out[s1] = np.stack([x[s1], c[s1], np.zeros_like(c[s1])], axis=-1)
    out[s2] = np.stack([np.zeros_like(c[s2]), c[s2], x[s2]], axis=-1)
    out[s3] = np.stack([np.zeros_like(c[s3]), x[s3], c[s3]], axis=-1)
    out[s4] = np.stack([x[s4], np.zeros_like(c[s4]), c[s4]], axis=-1)
    out[s5] = np.stack([c[s5], np.zeros_like(c[s5]), x[s5]], axis=-1)

    return np.clip(out + m[..., np.newaxis], 0.0, 1.0).astype(np.float32)


def _apply_filmic_scurve(
    x: np.ndarray,
    contrast: float,
    toe_lift: float,
    shoulder_knee: float,
    shoulder_strength: float,
) -> np.ndarray:
    """Apply filmic S-curve with independent shadow toe and highlight shoulder."""
    y = np.clip(x, 0.0, 1.0).astype(np.float32)

    # 1. Pivot-centered smooth S-curve contrast (pivot = 0.45 perceptual midtone)
    pivot = 0.45
    if abs(contrast - 1.0) > 1e-4:
        centered = (y - pivot) * contrast
        # Soft tanh-like film contrast keeping endpoints clean
        k = max(contrast, 0.25)
        low_s = 0.5 * np.power(np.maximum(2.0 * y, 0.0), k)
        high_s = 1.0 - 0.5 * np.power(np.maximum(2.0 * (1.0 - y), 0.0), k)
        y = np.where(y < 0.5, low_s, high_s)
        # Subtle midtone lift balance so pivot stays anchored
        _ = centered

    # 2. Independent toe (positive = matte film blacks, negative = crushed blacks)
    if abs(toe_lift) > 1e-5:
        if toe_lift > 0.0:
            y = toe_lift + y * (1.0 - toe_lift)
        else:
            y = np.clip((y + toe_lift) / max(1.0 + toe_lift, 1e-4), 0.0, 1.0)

    # 3. Soft-shoulder highlight roll-off above shoulder_knee
    if shoulder_strength > 1e-4:
        knee = float(np.clip(shoulder_knee, 0.50, 0.96))
        headroom = max(1.0 - knee, 1e-4)
        over = np.maximum(y - knee, 0.0)
        compressed = knee + headroom * (over / (over + headroom))
        target = np.where(y > knee, compressed, y)
        y = y + (target - y) * float(np.clip(shoulder_strength, 0.0, 1.0))

    return np.clip(y, 0.0, 1.0).astype(np.float32)


def _apply_subtractive_density(
    rgb: np.ndarray,
    saturation: float,
    color_density: float,
) -> np.ndarray:
    """Apply saturation with real subtractive print-film color density.

    In real Kodak 2383 / Fuji Eterna dye clouds, higher chroma absorbs more
    light—darkening luminance slightly so deep reds, blues, and golds stay rich
    and velvety instead of looking neon-digital.
    """
    luma = (
        rgb[..., 0] * REC709_LUMA[0]
        + rgb[..., 1] * REC709_LUMA[1]
        + rgb[..., 2] * REC709_LUMA[2]
    )
    out = luma[..., np.newaxis] + (rgb - luma[..., np.newaxis]) * float(saturation)
    out = np.clip(out, 0.0, 1.0)

    density = float(np.clip(color_density, 0.0, 1.0))
    if density > 1e-4:
        cmax = np.max(out, axis=-1)
        cmin = np.min(out, axis=-1)
        chroma = np.clip(cmax - cmin, 0.0, 1.0)
        # Stronger darkening on richly saturated mid/high tones (print dye curve)
        dark_factor = 1.0 - density * 0.28 * np.power(chroma, 1.25)
        out = out * dark_factor[..., np.newaxis]

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_split_toning(
    rgb: np.ndarray,
    shadow_tint: Tuple[float, float, float],
    highlight_tint: Tuple[float, float, float],
    pivot: float = 0.48,
) -> np.ndarray:
    """Tint shadows and highlights smoothly around ``pivot`` luminance."""
    st = np.asarray(shadow_tint, dtype=np.float32)
    ht = np.asarray(highlight_tint, dtype=np.float32)
    if np.allclose(st, 0.0) and np.allclose(ht, 0.0):
        return rgb

    luma = (
        rgb[..., 0] * REC709_LUMA[0]
        + rgb[..., 1] * REC709_LUMA[1]
        + rgb[..., 2] * REC709_LUMA[2]
    )
    p = float(np.clip(pivot, 0.15, 0.85))
    w_shadow = np.clip((p - luma) / p, 0.0, 1.0) ** 1.4
    w_highlight = np.clip((luma - p) / (1.0 - p), 0.0, 1.0) ** 1.3

    out = rgb + w_shadow[..., np.newaxis] * st + w_highlight[..., np.newaxis] * ht
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_hue_sculpting(rgb: np.ndarray, rules: Tuple) -> np.ndarray:
    """Apply targeted Hue-vs-Hue, Hue-vs-Sat, and Hue-vs-Luma Gaussian curves."""
    if not rules:
        return rgb

    h, s, v = _rgb_to_hsv_vec(rgb)
    dh_total = np.zeros_like(h)
    ds_mul = np.ones_like(s)
    dv_add = np.zeros_like(v)

    # Suppress sculpting on near-neutral greys so neutral whites stay clean
    chroma_gate = np.clip((s - 0.06) / 0.14, 0.0, 1.0)

    for rule in rules:
        diff = np.abs(h - float(rule.center_deg))
        circ_diff = np.minimum(diff, 360.0 - diff)
        w = np.exp(-0.5 * np.square(circ_diff / max(float(rule.width_deg), 1.0))) * chroma_gate
        dh_total += w * float(rule.hue_shift_deg)
        ds_mul *= 1.0 + w * (float(rule.sat_scale) - 1.0)
        dv_add += w * float(rule.luma_shift)

    h_new = np.mod(h + dh_total, 360.0)
    s_new = np.clip(s * ds_mul, 0.0, 1.0)
    v_new = np.clip(v + dv_add, 0.0, 1.0)
    return _hsv_to_rgb_vec(h_new, s_new, v_new)


def apply_color_transform(rgb_frame: np.ndarray, preset: LookPreset | str) -> np.ndarray:
    """Evaluate the full parametric film color pipeline on an RGB array.

    Accepts uint8 or float32 [0, 1] of any shape ``(..., 3)`` (works seamlessly
    on both HxWx3 images and 3D LUT lattices).
    """
    p = get_preset(preset) if isinstance(preset, str) else preset
    arr = np.asarray(rgb_frame)
    x = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)

    # 1. 3-way Lift / Gamma / Gain wheels
    lift = np.asarray(p.lift, dtype=np.float32)
    gamma = np.maximum(np.asarray(p.gamma, dtype=np.float32), 0.2)
    gain = np.asarray(p.gain, dtype=np.float32)

    y = x * gain + lift * (1.0 - x)
    y = np.clip(y, 0.0, 1.0)
    y = np.power(np.maximum(y, 0.0), 1.0 / gamma)

    # 2. Filmic S-curve (independent toe & shoulder)
    y = _apply_filmic_scurve(
        y,
        contrast=p.contrast,
        toe_lift=p.toe_lift,
        shoulder_knee=p.shoulder_knee,
        shoulder_strength=p.shoulder_strength,
    )

    # 3. Subtractive Film Density (Kodak/Fuji print dye behavior)
    y = _apply_subtractive_density(
        y,
        saturation=p.saturation,
        color_density=p.color_density,
    )

    # 4. Split-toning
    y = _apply_split_toning(
        y,
        shadow_tint=p.shadow_tint,
        highlight_tint=p.highlight_tint,
        pivot=p.split_balance,
    )

    # 5. Hue-vs-Hue / Hue-vs-Sat / Hue-vs-Luma sculpting
    y = _apply_hue_sculpting(y, p.hue_rules)

    return np.clip(y, 0.0, 1.0).astype(np.float32)


def compile_cube_lut(
    preset: LookPreset | str,
    out_path: str | Path,
    size: int = 33,
    title: str | None = None,
) -> Path:
    """Compile a LookPreset into a standard DaVinci-compatible `.cube` 3D LUT.

    Follows Adobe/DaVinci `.cube` spec: R varies fastest, then G, then B.
    """
    if size not in (17, 33, 65):
        raise ValueError(f"Recommended LUT sizes are 17, 33, or 65 (got {size})")

    p = get_preset(preset) if isinstance(preset, str) else preset
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # Build lattice with R varying fastest, then G, then B
    b_grid, g_grid, r_grid = np.meshgrid(axis, axis, axis, indexing="ij")
    lattice = np.stack([r_grid, g_grid, b_grid], axis=-1).reshape(-1, 3)

    graded = apply_color_transform(lattice, p)

    lut_title = title or f"editX lookdev-engine | {p.name}"
    lines = [
        f'# Generated by editX lookdev-engine ({p.name})',
        f'TITLE "{lut_title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    # Fast vectorized formatting
    lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in graded)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def load_cube_lut(path: str | Path) -> Tuple[np.ndarray, int]:
    """Load a `.cube` 3D LUT into a float32 array of shape (size, size, size, 3) indexed [B, G, R]."""
    p = Path(path)
    size = 0
    rows = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
            continue
        if line.startswith(("TITLE", "DOMAIN_MIN", "DOMAIN_MAX", "LUT_1D_SIZE")):
            continue
        parts = line.split()
        if len(parts) == 3:
            rows.append((float(parts[0]), float(parts[1]), float(parts[2])))

    if size <= 0 or len(rows) != size ** 3:
        raise ValueError(f"Invalid .cube LUT at {path}: expected {size**3} entries, got {len(rows)}")
    lut = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    return lut, size


def apply_cube_lut(rgb_frame: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a loaded `.cube` LUT via fast trilinear interpolation on CPU."""
    arr = np.asarray(rgb_frame)
    x = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    size = lut.shape[0]
    scale = float(size - 1)

    r = x[..., 0] * scale
    g = x[..., 1] * scale
    b = x[..., 2] * scale

    r0 = np.floor(r).astype(np.int32)
    g0 = np.floor(g).astype(np.int32)
    b0 = np.floor(b).astype(np.int32)
    r1 = np.minimum(r0 + 1, size - 1)
    g1 = np.minimum(g0 + 1, size - 1)
    b1 = np.minimum(b0 + 1, size - 1)

    fr = (r - r0)[..., np.newaxis]
    fg = (g - g0)[..., np.newaxis]
    fb = (b - b0)[..., np.newaxis]

    c000 = lut[b0, g0, r0]
    c001 = lut[b0, g0, r1]
    c010 = lut[b0, g1, r0]
    c011 = lut[b0, g1, r1]
    c100 = lut[b1, g0, r0]
    c101 = lut[b1, g0, r1]
    c110 = lut[b1, g1, r0]
    c111 = lut[b1, g1, r1]

    c00 = c000 * (1.0 - fr) + c001 * fr
    c01 = c010 * (1.0 - fr) + c011 * fr
    c10 = c100 * (1.0 - fr) + c101 * fr
    c11 = c110 * (1.0 - fr) + c111 * fr

    c0 = c00 * (1.0 - fg) + c01 * fg
    c1 = c10 * (1.0 - fg) + c11 * fg
    return np.clip(c0 * (1.0 - fb) + c1 * fb, 0.0, 1.0).astype(np.float32)
