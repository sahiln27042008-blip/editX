"""Tier 4: Physically Based 2.5D Relighting (Spherical Harmonics IBL + GGX Specular + SSS)
& 3D Perspective Ground-Plane Shadow Projection.

- Estimates 2nd-order Spherical Harmonics (9 basis coefficients x RGB) + dominant
  specular key light directly from a scene-linear background plate.
- Evaluates diffuse SH irradiance, GGX Cook-Torrance microfacet specular BRDF,
  and warm subsurface scattering (SSS) backlit transmission on isolated subjects.
- Projects true 3D homography shadows onto an angled perspective ground plane
  with physically widening penumbra blur.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from compositing_engine.color_math import premultiply
from compositing_engine.depth_engine import depth_to_normals


@dataclass(frozen=True)
class SHLighting:
    """2nd-order Spherical Harmonics environment lighting + dominant key lobe."""

    coeffs: np.ndarray        # (9, 3) float32 SH RGB irradiance coefficients
    key_dir: tuple[float, float, float]  # unit (lx, ly, lz)
    key_color: np.ndarray     # (3,) float32 linear RGB
    key_intensity: float


def _sh_basis_9(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray) -> np.ndarray:
    """Evaluate real 2nd-order Spherical Harmonics basis Y_lm (9 channels)."""
    c0 = 0.282095
    c1 = 0.488603
    c2 = 1.092548
    c3 = 0.315392
    c4 = 0.546274
    ones = np.ones_like(nx, dtype=np.float32)
    return np.stack(
        [
            c0 * ones,
            c1 * ny,
            c1 * nz,
            c1 * nx,
            c2 * nx * ny,
            c2 * ny * nz,
            c3 * (3.0 * nz * nz - 1.0),
            c2 * nx * nz,
            c4 * (nx * nx - ny * ny),
        ],
        axis=-1,
    )


def estimate_sh_lighting(env_linear: np.ndarray) -> SHLighting:
    """Project a scene-linear background plate into 9-band Spherical Harmonics IBL."""
    env = np.asarray(env_linear, dtype=np.float32)
    # Downsample for fast, noise-free angular integration
    small = cv2.resize(env, (64, 32), interpolation=cv2.INTER_AREA)
    sh_h, sh_w = small.shape[:2]

    yy, xx = np.mgrid[0:sh_h, 0:sh_w].astype(np.float32)
    # Map image hemisphere to unit directions (+X right, -Y up, +Z toward viewer)
    nx = (xx / max(1.0, sh_w - 1.0)) * 2.0 - 1.0
    ny = (yy / max(1.0, sh_h - 1.0)) * 2.0 - 1.0
    nz = np.sqrt(np.maximum(0.05, 1.0 - np.clip(nx * nx + ny * ny, 0.0, 0.95)))
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

    basis = _sh_basis_9(nx, ny, nz)  # (H, W, 9)
    # Solid-angle weight ~ hemisphere cosine weighting
    weight = np.maximum(nz, 0.1)
    w_norm = weight / (float(weight.sum()) + 1e-8)

    # Project RGB onto 9 SH bands
    coeffs = np.einsum("hwk,hwc,hw->kc", basis, small, w_norm * math.pi).astype(np.float32)

    # Extract dominant specular key light from top 3% brightest pixels
    luma = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
    thresh = float(np.percentile(luma, 97))
    hi = luma >= max(thresh, 1e-4)
    if np.any(hi):
        hw = luma[hi]
        ws = float(hw.sum()) + 1e-8
        lx = float((nx[hi] * hw).sum() / ws)
        ly = float((ny[hi] * hw).sum() / ws)
        lz = float((nz[hi] * hw).sum() / ws)
        ll = math.sqrt(lx * lx + ly * ly + lz * lz) + 1e-8
        key_dir = (lx / ll, ly / ll, lz / ll)
        key_color = ((small[hi] * hw[:, None]).sum(axis=0) / ws).astype(np.float32)
        key_intensity = float(np.clip(thresh, 0.2, 4.0))
    else:
        key_dir = (0.577, 0.577, 0.577)
        key_color = np.array([1.0, 0.95, 0.88], dtype=np.float32)
        key_intensity = 0.8

    return SHLighting(
        coeffs=coeffs,
        key_dir=key_dir,
        key_color=key_color,
        key_intensity=key_intensity,
    )


def relight_pbr_25d(
    albedo_linear: np.ndarray,
    alpha: np.ndarray,
    depth: np.ndarray,
    lighting: SHLighting,
    *,
    roughness: float = 0.42,
    f0: float = 0.04,
    sh_mix: float = 0.55,
    specular_strength: float = 0.45,
    sss_strength: float = 0.30,
    sss_color: tuple[float, float, float] = (1.0, 0.26, 0.08),
) -> tuple[np.ndarray, np.ndarray]:
    """Physically based 2.5D relighting: SH diffuse IBL + GGX specular + SSS backlit wrap.

    Returns:
        (relit_linear_rgb, specular_and_sss_pass_premult_rgba)
    """
    albedo = np.asarray(albedo_linear, dtype=np.float32)
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]

    normals = depth_to_normals(depth, strength=5.0, smooth_sigma=1.5)
    nx, ny, nz = normals[..., 0], normals[..., 1], normals[..., 2]

    # 1. Diffuse Spherical Harmonics irradiance
    basis = _sh_basis_9(nx, ny, nz)
    irradiance = np.maximum(np.einsum("hwk,kc->hwc", basis, lighting.coeffs), 0.0)
    # Normalize irradiance relative to neutral white so albedo exposure stays balanced
    mean_irr = float(np.mean(irradiance[a > 0.5])) if np.any(a > 0.5) else 1.0
    irradiance_norm = irradiance / max(mean_irr, 0.15)
    diffuse = albedo * ((1.0 - sh_mix) + sh_mix * irradiance_norm)

    # 2. GGX Cook-Torrance Microfacet Specular BRDF (View vector V = (0, 0, 1))
    lx, ly, lz = lighting.key_dir
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    ndotv = np.clip(nz, 1e-4, 1.0)

    # Half-vector H = normalize(L + V)
    hx, hy, hz = lx, ly, lz + 1.0
    h_len = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-8
    hx, hy, hz = hx / h_len, hy / h_len, hz / h_len

    ndoth = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)
    vdoth = max(0.0, hz)

    r = float(np.clip(roughness, 0.08, 1.0))
    alpha_g = r * r
    alpha2 = alpha_g * alpha_g

    # GGX normal distribution D
    denom_d = ndoth * ndoth * (alpha2 - 1.0) + 1.0
    D = alpha2 / (math.pi * denom_d * denom_d + 1e-6)

    # Schlick Fresnel F
    F = f0 + (1.0 - f0) * ((1.0 - vdoth) ** 5)

    # Smith-Schlick Geometry G
    k_g = ((r + 1.0) ** 2) / 8.0
    g_v = ndotv / (ndotv * (1.0 - k_g) + k_g + 1e-6)
    g_l = ndotl / (ndotl * (1.0 - k_g) + k_g + 1e-6)
    G = g_v * g_l

    spec_scalar = (D * F * G) / (4.0 * ndotv * np.maximum(ndotl, 1e-4) + 1e-4)
    spec_rgb = (
        np.clip(spec_scalar * ndotl * float(specular_strength), 0.0, 3.0)[..., None]
        * lighting.key_color[None, None, :]
    )

    # 3. Subsurface Scattering (SSS) backlit wrap on silhouette rim
    eroded_a = cv2.GaussianBlur(a, (0, 0), sigmaX=7.0, borderType=cv2.BORDER_CONSTANT)
    thin_edge = np.clip(a * (1.0 - eroded_a) * 2.4, 0.0, 1.0)
    # Directional grazing backlit wrap (strong on sun-facing rim, zero on shadow side)
    sss_wrap = np.power(np.clip((nx * lx + ny * ly + nz * lz + 0.15) / 1.15, 0.0, 1.0), 2.2)
    sss_col = np.array(sss_color, dtype=np.float32) * lighting.key_color
    sss_rgb = (thin_edge * sss_wrap * float(sss_strength))[..., None] * sss_col[None, None, :]

    emissive_pass = spec_rgb + sss_rgb
    relit = np.maximum(diffuse + emissive_pass, 0.0).astype(np.float32, copy=False)
    pass_premult = premultiply(emissive_pass, a)
    return relit, pass_premult


def project_planar_shadow(
    fg_alpha: np.ndarray,
    *,
    light_dir_3d: tuple[float, float, float] = (0.6, 0.65, 0.45),
    camera_pitch_deg: float = 14.0,
    shadow_opacity: float = 0.72,
    penumbra_scale: float = 0.22,
) -> np.ndarray:
    """Project a true 3D perspective planar shadow onto the ground plane beneath the subject.

    Uses a perspective homography anchored at the subject's bottom contact line
    and applies distance-proportional penumbra softening (crisp near contact,
    soft far away).
    """
    a = np.clip(np.asarray(fg_alpha, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]
    h, w = a.shape

    fg_bin = a >= 0.5
    if not np.any(fg_bin):
        return np.zeros((h, w, 4), dtype=np.float32)

    ys, xs = np.where(fg_bin)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    subj_h = max(4.0, float(y_max - y_min))

    lx, ly, lz = light_dir_3d
    # Avoid division by zero when light is on the horizon
    ly_eff = max(0.25, abs(float(ly)))
    pitch_squash = math.sin(math.radians(float(np.clip(camera_pitch_deg, 5.0, 60.0))))

    # Project top of subject (x_min..x_max, y_min) onto ground plane along -L
    shear_x = -(float(lx) / ly_eff) * subj_h * 0.55
    proj_y = float(y_max) + subj_h * pitch_squash * (0.65 + 0.35 * abs(float(lz)))
    proj_y = min(float(h - 1), max(float(y_max + 4), proj_y))
    # Subtle perspective spread away from contact line
    spread = subj_h * 0.06

    src_pts = np.array(
        [
            [x_min, y_max],
            [x_max, y_max],
            [x_min, y_min],
            [x_max, y_min],
        ],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [
            [x_min, y_max],
            [x_max, y_max],
            [x_min + shear_x - spread, proj_y],
            [x_max + shear_x + spread, proj_y],
        ],
        dtype=np.float32,
    )

    H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    raw_shadow = cv2.warpPerspective(
        a, H_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )

    # Distance-proportional penumbra softening: sharp at y_max, progressively softer down-plane
    y_grid = np.arange(h, dtype=np.float32)[:, None]
    dist_norm = np.clip(np.abs(y_grid - float(y_max)) / max(6.0, proj_y - float(y_max)), 0.0, 1.0)

    s_near = cv2.GaussianBlur(raw_shadow, (0, 0), sigmaX=2.0, borderType=cv2.BORDER_CONSTANT)
    s_mid = cv2.GaussianBlur(raw_shadow, (0, 0), sigmaX=max(4.0, subj_h * penumbra_scale * 0.35), borderType=cv2.BORDER_CONSTANT)
    s_far = cv2.GaussianBlur(raw_shadow, (0, 0), sigmaX=max(7.0, subj_h * penumbra_scale * 0.75), borderType=cv2.BORDER_CONSTANT)

    w_far = np.clip((dist_norm - 0.5) * 2.0, 0.0, 1.0)
    w_mid = np.clip(dist_norm * 2.0, 0.0, 1.0) * (1.0 - w_far)
    w_near = 1.0 - w_mid - w_far
    soft_shadow = w_near * s_near + w_mid * s_mid + w_far * s_far

    # Physically attenuate shadow density with distance from contact
    atten = np.exp(-dist_norm * 1.15)
    shadow_alpha = np.clip(
        soft_shadow * atten * (1.0 - a * 0.90) * float(np.clip(shadow_opacity, 0.0, 1.0)),
        0.0,
        1.0,
    )
    return premultiply(np.zeros((h, w, 3), dtype=np.float32), shadow_alpha)
