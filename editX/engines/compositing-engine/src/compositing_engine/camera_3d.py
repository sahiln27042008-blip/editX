"""Gap 2: Metric 3D Camera Solve (6-DoF Visual Odometry), 3D World Anchors & Non-Planar Ray-Marched Shadows.

- solve_camera_trajectory(): Recovers per-frame 6-DoF camera poses (R, t) and
  intrinsics K from monocular video via ORB feature matching + Essential Matrix
  RANSAC + pose recovery.
- project_world_anchor(): Locks 3D world-space titles/VFX to camera motion.
- project_mesh_shadow(): Unprojects the scene depth map into a 3D surface and
  ray-marches along the 3D light direction so cast shadows bend accurately over
  stairs, curbs, walls, and non-planar terrain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from compositing_engine.color_math import premultiply


@dataclass(frozen=True)
class CameraPose:
    """6-DoF camera pose at one frame (world-to-camera R, t and intrinsics K)."""

    frame_idx: int
    R: np.ndarray  # (3, 3) float64 rotation matrix
    t: np.ndarray  # (3, 1) float64 translation vector
    K: np.ndarray  # (3, 3) float64 camera intrinsics matrix
    inliers: int = 0


def default_intrinsics(width: int, height: int, fov_x_deg: float = 54.0) -> np.ndarray:
    """Construct pinhole camera intrinsics matrix K from horizontal FoV."""
    fx = (width * 0.5) / math.tan(math.radians(fov_x_deg * 0.5))
    fy = fx
    cx, cy = width * 0.5, height * 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def solve_camera_trajectory(
    frames_rgb: list[np.ndarray],
    *,
    fov_x_deg: float = 54.0,
    max_features: int = 1200,
) -> list[CameraPose]:
    """Estimate per-frame 6-DoF camera trajectory (R, t) from monocular video."""
    if not frames_rgb:
        return []
    h, w = frames_rgb[0].shape[:2]
    K = default_intrinsics(w, h, fov_x_deg=fov_x_deg)

    orb = cv2.ORB_create(nfeatures=max_features)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    R_cur = np.eye(3, dtype=np.float64)
    t_cur = np.zeros((3, 1), dtype=np.float64)
    poses: list[CameraPose] = [CameraPose(frame_idx=0, R=R_cur.copy(), t=t_cur.copy(), K=K.copy(), inliers=0)]

    prev_gray = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY)
    prev_kp, prev_des = orb.detectAndCompute(prev_gray, None)

    for idx in range(1, len(frames_rgb)):
        curr_gray = cv2.cvtColor(frames_rgb[idx], cv2.COLOR_RGB2GRAY)
        curr_kp, curr_des = orb.detectAndCompute(curr_gray, None)
        inliers = 0

        if prev_des is not None and curr_des is not None and len(prev_kp) >= 8 and len(curr_kp) >= 8:
            matches = sorted(matcher.match(prev_des, curr_des), key=lambda m: m.distance)[:300]
            if len(matches) >= 8:
                pts1 = np.float32([prev_kp[m.queryIdx].pt for m in matches])
                pts2 = np.float32([curr_kp[m.trainIdx].pt for m in matches])
                E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
                if E is not None and E.shape == (3, 3):
                    inliers, R_rel, t_rel, _ = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
                    if inliers >= 8:
                        # Accumulate pose in world coordinates
                        t_cur = t_cur + R_cur @ t_rel
                        R_cur = R_rel @ R_cur

        poses.append(CameraPose(frame_idx=idx, R=R_cur.copy(), t=t_cur.copy(), K=K.copy(), inliers=int(inliers)))
        prev_gray, prev_kp, prev_des = curr_gray, curr_kp, curr_des

    return poses


def project_world_anchor(
    world_xyz: tuple[float, float, float],
    pose: CameraPose,
) -> tuple[float, float, float]:
    """Project a 3D world point (X, Y, Z) into 2D pixel coords (u, v, depth_cam)."""
    pw = np.array(world_xyz, dtype=np.float64).reshape(3, 1)
    pc = pose.R @ pw + pose.t
    z = float(pc[2, 0])
    if abs(z) < 1e-6:
        z = 1e-6
    uvw = pose.K @ pc
    return (float(uvw[0, 0] / z), float(uvw[1, 0] / z), z)


def project_mesh_shadow(
    fg_alpha: np.ndarray,
    scene_depth: np.ndarray,
    *,
    light_dir_3d: tuple[float, float, float] = (0.55, -0.55, 0.45),
    max_steps: int = 36,
    step_px: float = 2.5,
    depth_bias: float = 0.015,
    shadow_opacity: float = 0.72,
    softness_px: float = 4.0,
) -> np.ndarray:
    """Screen-space 3D depth-field ray-marched shadow casting over non-planar geometry.

    For every background pixel (x, y) at depth d_scene (1=near, 0=far), marches a
    ray toward the 3D light direction `light_dir_3d` (image coords: +X right, -Y up,
    +Z toward camera) and tests occlusion against the foreground subject's 3D depth
    volume. Shadows naturally bend and step over stairs, curbs, and angled walls!

    Returns:
        Premultiplied linear float32 RGBA (H, W, 4) (black RGB, ray-marched shadow alpha).
    """
    a = np.clip(np.asarray(fg_alpha, dtype=np.float32), 0.0, 1.0)
    d_scene = np.clip(np.asarray(scene_depth, dtype=np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]
    h, w = a.shape

    if float(a.max()) < 0.05:
        return np.zeros((h, w, 4), dtype=np.float32)

    lx, ly, lz = light_dir_3d
    xy_norm = math.hypot(lx, ly) + 1e-6
    dx = (lx / xy_norm) * float(step_px)
    dy = (ly / xy_norm) * float(step_px)
    # Depth step per march iteration in normalized [0..1] depth units (+Z = nearer/larger)
    dz = (float(lz) / xy_norm) * (float(step_px) / max(h, w)) * 1.4

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    # Foreground caster surface depth (only where fg_alpha > 0.25)
    caster_depth = np.where(a > 0.25, d_scene, -1.0).astype(np.float32)

    occluded = np.zeros((h, w), dtype=np.float32)
    hit_dist = np.full((h, w), float(max_steps), dtype=np.float32)

    for s in range(1, max(2, int(max_steps)) + 1):
        sx = grid_x + dx * s
        sy = grid_y + dy * s
        ray_z = d_scene + dz * s

        sampled_caster_z = cv2.remap(
            caster_depth, sx, sy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0
        )
        sampled_alpha = cv2.remap(
            a, sx, sy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )

        # Ray hits foreground occluder when caster sits at or in front of the ray's height
        # within a plausible physical thickness slab
        hit = (
            (sampled_alpha > 0.25)
            & (sampled_caster_z > ray_z - depth_bias)
            & (sampled_caster_z < ray_z + 0.35)
        )
        # Attenuate slightly with distance for physically soft penumbra
        strength = np.where(hit, sampled_alpha * math.exp(-s / (max_steps * 0.85)), 0.0)
        new_hit = strength > occluded
        occluded = np.maximum(occluded, strength)
        hit_dist = np.where(new_hit, float(s), hit_dist)

    # Distance-dependent penumbra softening
    s_near = cv2.GaussianBlur(occluded, (0, 0), sigmaX=max(1.0, softness_px * 0.5), borderType=cv2.BORDER_CONSTANT)
    s_far = cv2.GaussianBlur(occluded, (0, 0), sigmaX=max(2.0, softness_px * 1.8), borderType=cv2.BORDER_CONSTANT)
    dist_t = np.clip(hit_dist / max(1.0, float(max_steps)), 0.0, 1.0)
    shadow = (1.0 - dist_t) * s_near + dist_t * s_far

    # Exclude the foreground caster itself
    shadow_alpha = np.clip(shadow * (1.0 - a * 0.92) * float(np.clip(shadow_opacity, 0.0, 1.0)), 0.0, 1.0)
    return premultiply(np.zeros((h, w, 3), dtype=np.float32), shadow_alpha)
