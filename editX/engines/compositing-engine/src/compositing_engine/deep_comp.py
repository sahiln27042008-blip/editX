"""Tier 4: Deep Image / Volumetric Deep-Sample Compositing Engine.

Implements per-pixel Z-ordered deep compositing (like OpenEXR 2.0 Deep / Nuke
DeepMerge + DeepToImage):
- Every layer carries per-pixel (z_front, z_back, premult_rgba) in linear space.
- Depth convention: smaller z = closer to camera (or convert from editX depth
  255=near via `z = 1.0 - depth_norm`).
- Volumetric slabs (z_front < z_back, e.g. fog, mist, glowing titles) that
  overlap a hard surface (subject at z_subj) are analytically split at z_subj
  using Beer-Lambert optical thickness:
      alpha_part = 1 - (1 - alpha)^(fraction)
  eliminating hard Z-fighting seams and binary plane-cut artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DeepSampleLayer:
    """One deep layer with per-pixel depth bounds and linear premultiplied RGBA."""

    name: str
    rgba_premult: np.ndarray  # (H, W, 4) float32 linear premultiplied
    z_front: np.ndarray       # (H, W) float32 distance from camera (0=near, 1=far)
    z_back: np.ndarray        # (H, W) float32 >= z_front (z_back > z_front => volumetric slab)

    @staticmethod
    def from_editx_depth(
        name: str,
        rgba_premult: np.ndarray,
        depth_norm: np.ndarray,
        thickness: float = 0.0,
    ) -> "DeepSampleLayer":
        """Construct a DeepSampleLayer from editX depth convention (1.0=near, 0.0=far)."""
        z_f = np.clip(1.0 - np.asarray(depth_norm, dtype=np.float32), 0.0, 1.0)
        z_b = np.clip(z_f + max(0.0, float(thickness)), 0.0, 1.0)
        return DeepSampleLayer(
            name=name,
            rgba_premult=np.asarray(rgba_premult, dtype=np.float32),
            z_front=z_f,
            z_back=z_b,
        )


def _split_volumetric_sample(
    rgba_premult: np.ndarray,
    frac: np.ndarray,
) -> np.ndarray:
    """Analytically split a volumetric deep sample by fractional depth overlap in [0, 1].

    Uses Beer-Lambert optical transmittance:
        a_sub = 1 - (1 - a)^frac
        rgb_sub = rgb * (a_sub / a)
    """
    f = np.clip(frac, 0.0, 1.0)
    a = np.clip(rgba_premult[..., 3], 0.0, 0.999999)
    rgb = rgba_premult[..., :3]

    a_sub = 1.0 - np.power(np.maximum(1.0 - a, 1e-6), f)
    ratio = np.where(a > 1e-6, a_sub / np.maximum(a, 1e-6), 0.0)
    rgb_sub = rgb * ratio[..., None]
    return np.concatenate([rgb_sub, a_sub[..., None]], axis=-1).astype(np.float32, copy=False)


def deep_holdout(
    layer: DeepSampleLayer,
    holdout_z: np.ndarray,
) -> DeepSampleLayer:
    """Discard any portion of `layer` occluded behind `holdout_z` (deep holdout)."""
    hz = np.asarray(holdout_z, dtype=np.float32)
    zf = layer.z_front
    zb = layer.z_back
    span = zb - zf

    # Hard surface: keep if zf <= hz
    hard_keep = (zf <= hz).astype(np.float32)
    # Volumetric slab: keep fraction in front of hz
    vol_frac = np.clip((hz - zf) / np.maximum(span, 1e-6), 0.0, 1.0)
    frac = np.where(span > 1e-5, vol_frac, hard_keep)

    clipped_rgba = _split_volumetric_sample(layer.rgba_premult, frac)
    new_zb = np.minimum(zb, hz)
    return DeepSampleLayer(
        name=f"{layer.name}_holdout",
        rgba_premult=clipped_rgba,
        z_front=np.minimum(zf, new_zb),
        z_back=new_zb,
    )


def deep_flatten(layers: list[DeepSampleLayer]) -> np.ndarray:
    """Flatten multiple deep layers into a single 2D linear premultiplied RGBA image.

    Analytically splits volumetric slabs around every intersecting surface depth
    and composites front-to-back per pixel in linear light.
    """
    if not layers:
        raise ValueError("layers cannot be empty")
    h, w = layers[0].rgba_premult.shape[:2]

    # Collect all unique per-pixel depth split planes from hard surfaces and slab bounds
    split_planes: list[np.ndarray] = []
    for lyr in layers:
        split_planes.append(lyr.z_front)
        split_planes.append(lyr.z_back)

    # Sort depth intervals per pixel: shape (K, H, W)
    z_stack = np.sort(np.stack(split_planes, axis=0), axis=0)
    k = z_stack.shape[0]

    # Front-to-back linear premultiplied accumulation:
    # C_out += (1 - A_out) * C_step; A_out += (1 - A_out) * A_step
    out_rgb = np.zeros((h, w, 3), dtype=np.float32)
    out_a = np.zeros((h, w), dtype=np.float32)

    # Step 1: Handle exact zero-thickness surfaces & volumetric slabs interval-by-interval
    # Track which hard surfaces have already been composited at each pixel
    surface_done = [np.zeros((h, w), dtype=bool) for _ in layers]

    for i in range(k):
        z_cur = z_stack[i]

        # 1a. Composite any hard surfaces (z_front == z_back) sitting at z_cur
        for idx, lyr in enumerate(layers):
            is_hard = (lyr.z_back - lyr.z_front) <= 1e-5
            at_plane = is_hard & (~surface_done[idx]) & (np.abs(lyr.z_front - z_cur) <= 1e-5)
            if np.any(at_plane):
                trans = 1.0 - out_a
                a_l = np.where(at_plane, np.clip(lyr.rgba_premult[..., 3], 0.0, 1.0), 0.0)
                rgb_l = np.where(at_plane[..., None], lyr.rgba_premult[..., :3], 0.0)
                out_rgb += trans[..., None] * rgb_l
                out_a += trans * a_l
                surface_done[idx] |= at_plane

        # 1b. Composite volumetric slab slices spanning [z_cur, z_next]
        if i + 1 < k:
            z_next = z_stack[i + 1]
            dz = z_next - z_cur
            if float(dz.max()) <= 1e-6:
                continue
            for lyr in layers:
                span = lyr.z_back - lyr.z_front
                is_vol = span > 1e-5
                overlap = np.clip(np.minimum(lyr.z_back, z_next) - np.maximum(lyr.z_front, z_cur), 0.0, 1.0)
                frac = np.where(is_vol & (overlap > 1e-6), overlap / np.maximum(span, 1e-6), 0.0)
                if float(frac.max()) > 1e-6:
                    sub = _split_volumetric_sample(lyr.rgba_premult, frac)
                    trans = 1.0 - out_a
                    out_rgb += trans[..., None] * sub[..., :3]
                    out_a += trans * sub[..., 3]

    return np.concatenate([out_rgb, np.clip(out_a, 0.0, 1.0)[..., None]], axis=-1).astype(
        np.float32, copy=False
    )
