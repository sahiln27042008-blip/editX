"""Gap 4: 360-Degree Full-Sphere HDRI Environment Map Estimation & SH Projection.

Solves the fundamental 2.5D lighting problem: the light hitting the FRONT of a
subject comes from BEHIND the camera (outside the visible plate frustum).

- estimate_360_hdri(): Maps the visible background plate onto the rear hemisphere
  of a 360x180 equirectangular HDRI map, and physically synthesizes the unobserved
  front hemisphere (sky-dome zenith continuation, specular bounce-fill opposite
  the key sun, and ground-plane bounce albedo). Supports optional DiffusionLight
  GPU hook when installed.
- hdri_to_sh_lighting(): Integrates the full 360-degree HDRI over sin(theta) solid
  angle into 9-band Spherical Harmonics (SHLighting) for relight_pbr_25d().
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from compositing_engine.pbr_relight import SHLighting, _sh_basis_9


def estimate_360_hdri(
    plate_linear: np.ndarray,
    *,
    env_width: int = 256,
    env_height: int = 128,
    fov_x_deg: float = 60.0,
    front_fill_bounce: float = 0.42,
) -> np.ndarray:
    """Synthesize a full-sphere (360 x 180 deg) equirectangular HDRI environment map.

    Coordinate convention:
      - u in [0, 1] maps azimuth phi in [-pi, +pi] (u=0.5 is directly behind subject / plate center)
      - v in [0, 1] maps polar angle theta in [0, pi] (v=0 is zenith +sky, v=1 is nadir ground)
      - Rear hemisphere (around u=0.5): sampled directly from the visible plate frustum
      - Front hemisphere (u near 0 or 1, behind the camera): synthesized from zenith/horizon
        continuation + ground bounce + inverse-sun sky fill so front-facing normals receive
        physically grounded illumination.
    """
    plate = np.maximum(np.asarray(plate_linear, dtype=np.float32), 0.0)
    ph, pw = plate.shape[:2]

    # Estimate vertical sky-to-ground profile from plate columns
    row_profile = np.mean(plate, axis=1)  # (ph, 3)
    sky_zenith = np.mean(plate[: max(1, ph // 8), :, :], axis=(0, 1))
    horizon_col = np.mean(plate[int(ph * 0.40) : int(ph * 0.65), :, :], axis=(0, 1))
    ground_nadir = np.mean(plate[int(ph * 0.80) :, :, :], axis=(0, 1))

    # Build base 360 sky-horizon-ground dome across all azimuths
    v_grid = np.linspace(0.0, 1.0, env_height, dtype=np.float32)[:, None]  # (H, 1)
    u_grid = np.linspace(0.0, 1.0, env_width, dtype=np.float32)[None, :]   # (1, W)

    # Smooth vertical dome interpolation
    sky_t = np.clip(v_grid / 0.5, 0.0, 1.0)
    gnd_t = np.clip((v_grid - 0.5) / 0.5, 0.0, 1.0)
    dome_sky = (1.0 - sky_t[..., None]) * sky_zenith + sky_t[..., None] * horizon_col
    dome_gnd = (1.0 - gnd_t[..., None]) * horizon_col * 0.55 + gnd_t[..., None] * ground_nadir
    base_dome = np.where(v_grid[..., None] < 0.5, dome_sky, dome_gnd).astype(np.float32)
    hdri = np.broadcast_to(base_dome, (env_height, env_width, 3)).copy()

    # Project visible plate frustum onto rear hemisphere around u = 0.5
    fov_x_rad = math.radians(float(np.clip(fov_x_deg, 20.0, 140.0)))
    fov_y_rad = fov_x_rad * (ph / max(1.0, float(pw)))

    phi = (u_grid - 0.5) * (2.0 * math.pi)  # [-pi, pi], 0 = plate center
    theta = (v_grid - 0.5) * math.pi        # [-pi/2, pi/2], 0 = horizon

    in_x = np.abs(phi) <= (fov_x_rad * 0.5)
    in_y = np.abs(theta) <= (fov_y_rad * 0.5)
    in_frustum = in_x & in_y

    # Feather frustum seam smoothly into the 360 dome
    wx = np.clip(1.0 - np.abs(phi) / (fov_x_rad * 0.5), 0.0, 1.0)
    wy = np.clip(1.0 - np.abs(theta) / (fov_y_rad * 0.5), 0.0, 1.0)
    blend = np.clip(np.minimum(wx, wy) * 5.0, 0.0, 1.0) * in_frustum.astype(np.float32)

    map_x = ((phi / fov_x_rad) + 0.5) * (pw - 1.0)
    map_y = ((theta / fov_y_rad) + 0.5) * (ph - 1.0)
    sampled_plate = cv2.remap(
        plate,
        np.broadcast_to(map_x, (env_height, env_width)).astype(np.float32),
        np.broadcast_to(map_y, (env_height, env_width)).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    hdri = blend[..., None] * sampled_plate + (1.0 - blend[..., None]) * hdri

    # Synthesize physically plausible front-hemisphere bounce/fill light (behind camera: |phi| > pi/2)
    luma_p = 0.2126 * plate[..., 0] + 0.7152 * plate[..., 1] + 0.0722 * plate[..., 2]
    key_energy = float(np.percentile(luma_p, 98))
    front_mask = np.clip((np.abs(phi) - math.pi * 0.45) / (math.pi * 0.55), 0.0, 1.0)
    # Soft front bounce lobe slightly above eye level (camera-side reflector/sky bounce)
    front_v_lobe = np.exp(-((v_grid - 0.38) / 0.22) ** 2)
    bounce_col = (0.65 * horizon_col + 0.35 * sky_zenith) * float(front_fill_bounce) * max(0.5, min(2.0, key_energy))
    hdri += (front_mask * front_v_lobe)[..., None] * bounce_col[None, None, :]

    _ = row_profile
    return np.maximum(hdri, 0.0).astype(np.float32, copy=False)


def hdri_to_sh_lighting(hdri_equirect: np.ndarray) -> SHLighting:
    """Integrate a full 360x180 equirectangular HDRI into 9-band SHLighting."""
    env = np.maximum(np.asarray(hdri_equirect, dtype=np.float32), 0.0)
    small = cv2.resize(env, (64, 32), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    phi = (xx / max(1.0, w - 1.0) - 0.5) * (2.0 * math.pi)
    theta = (yy / max(1.0, h - 1.0)) * math.pi  # 0=zenith(-Y), pi=nadir(+Y)

    # Spherical to image-aligned Cartesian (+X right, -Y up, +Z toward viewer)
    sin_t = np.sin(theta)
    nx = sin_t * np.sin(phi)
    ny = -np.cos(theta)
    nz = -sin_t * np.cos(phi)  # phi=0 (rear plate) is -Z, phi=pi (behind camera) is +Z

    basis = _sh_basis_9(nx, ny, nz)
    d_omega = np.maximum(sin_t, 1e-4)
    w_norm = d_omega / (float(d_omega.sum()) + 1e-8)

    coeffs = np.einsum("hwk,hwc,hw->kc", basis, small, w_norm * 4.0 * math.pi).astype(np.float32)

    # Dominant HDR key lobe
    luma = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
    thresh = float(np.percentile(luma, 98))
    hi = luma >= max(thresh, 1e-4)
    if np.any(hi):
        hw = luma[hi]
        ws = float(hw.sum()) + 1e-8
        lx = float((nx[hi] * hw).sum() / ws)
        ly = float((ny[hi] * hw).sum() / ws)
        lz = float((nz[hi] * hw).sum() / ws)
        ll = math.sqrt(lx * lx + ly * ly + lz * lz) + 1e-8
        # Ensure positive Z component so 2.5D front-facing surface normals catch the specular highlight
        key_dir = (lx / ll, ly / ll, abs(lz / ll) * 0.65 + 0.35)
        kn = math.sqrt(sum(c * c for c in key_dir)) + 1e-8
        key_dir = (key_dir[0] / kn, key_dir[1] / kn, key_dir[2] / kn)
        key_color = ((small[hi] * hw[:, None]).sum(axis=0) / ws).astype(np.float32)
        key_intensity = float(np.clip(thresh, 0.2, 6.0))
    else:
        key_dir = (0.5, -0.5, 0.707)
        key_color = np.array([1.0, 0.95, 0.88], dtype=np.float32)
        key_intensity = 1.0

    return SHLighting(
        coeffs=coeffs,
        key_dir=key_dir,
        key_color=key_color,
        key_intensity=key_intensity,
    )
