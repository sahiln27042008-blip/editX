"""Tier 4 Feature-Film Cinema VFX Demo Showcase.

Demonstrates the full 3-step visual leap side-by-side:
  - Tier 1 (Amateur): Naive sRGB cutout (bright studio halo, flat sticker)
  - Tier 3 (Documentary): Linear premult + decontamination + 2.5D rim/wrap + Z-sliced fog
  - Tier 4 (Feature Film): ACEScg HDR scene-referred pipeline + Deep Volumetric
    Compositing (fog slab analytically split AROUND the subject's 3D depth!) +
    9-band Spherical Harmonics IBL + GGX Specular + Subsurface Scattering (SSS)
    backlit glow + 3D Perspective Planar Shadow + Cinema Lens Distortion &
    Anamorphic Chromatic Aberration + ACES Filmic RRT+ODT highlight rolloff.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from compositing_engine.aces_and_optics import (
    aces_filmic_tonemap,
    apply_lens_distortion,
    linear_srgb_to_acescg,
    save_float32_plate,
)
from compositing_engine.color_math import (
    linear_to_uint8,
    multiply,
    over,
    premultiply,
    screen,
    to_srgb,
)
from compositing_engine.decontamination import decontaminate_foreground
from compositing_engine.deep_comp import DeepSampleLayer, deep_flatten
from compositing_engine.depth_engine import slice_depth_band
from compositing_engine.optical_match import estimate_scene_lighting, match_plate_grain
from compositing_engine.pbr_relight import (
    estimate_sh_lighting,
    project_planar_shadow,
    relight_pbr_25d,
)
from compositing_engine.relighting_25d import (
    apply_light_wrap,
    generate_contact_shadow,
    generate_rim_light,
)
from compositing_engine.types import write_rgb_video

# Reuse scene generators from Tier 3 demo
sys.path.insert(0, str(ROOT / "demo"))
from tier3_showcase import (  # noqa: E402
    _render_bokeh_city_bg,
    _render_kinetic_title_rgba,
    _render_subject_and_contaminated_plate,
)


def run_tier4_demo(out_dir: str | Path) -> dict[str, Path]:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    h, w = 360, 640
    n_frames = 36
    fps = 24.0
    title_premult_srgb = _render_kinetic_title_rgba(h, w)

    trio_frames: list[np.ndarray] = []
    hero_panels: dict[str, np.ndarray] = {}

    for idx in range(n_frames):
        t_norm = idx / max(1, n_frames - 1)
        bg_lin, depth_bg = _render_bokeh_city_bg(h, w, t_norm)
        obs_fg_lin, _, alpha, subj_depth = _render_subject_and_contaminated_plate(h, w, t_norm)
        scene_depth = np.clip(np.where(alpha > 0.35, subj_depth, depth_bg), 0.0, 1.0)

        # ---- TIER 1 (AMATEUR) ----
        bg_srgb = to_srgb(bg_lin)
        title_srgb = to_srgb(title_premult_srgb[..., :3])
        title_a = title_premult_srgb[..., 3:4]
        bg_t_srgb = title_srgb * title_a + bg_srgb * (1.0 - title_a)
        tier1_srgb = to_srgb(obs_fg_lin) * alpha[..., None] + bg_t_srgb * (1.0 - alpha[..., None])
        tier1_u8 = np.rint(np.clip(tier1_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)

        # ---- TIER 3 (DOCUMENTARY) ----
        light_est = estimate_scene_lighting(bg_lin)
        fog_band = slice_depth_band(scene_depth, z_min=0.15, z_max=0.58, falloff=0.12)
        fog_pm = premultiply(np.broadcast_to(np.array([0.36, 0.20, 0.09], np.float32), (h, w, 3)), fog_band * 0.34)
        c3 = premultiply(bg_lin, np.ones((h, w), np.float32))
        c3 = screen(fog_pm, c3)
        c3 = over(title_premult_srgb, c3)
        c3 = multiply(generate_contact_shadow(alpha, light_angle_deg=light_est.azimuth_deg), c3)
        fg_dec = decontaminate_foreground(obs_fg_lin, alpha)
        fg_w3, _ = apply_light_wrap(fg_dec, alpha, c3[..., :3], wrap_px=10, strength=0.45)
        c3 = over(premultiply(fg_w3, alpha), c3)
        c3 = screen(
            generate_rim_light(
                alpha,
                depth=scene_depth,
                light_angle_deg=light_est.azimuth_deg,
                elevation_deg=light_est.elevation_deg,
                rim_color_rgb=light_est.color_rgb,
                rim_strength=0.95,
                rim_width_px=7,
            ),
            c3,
        )
        tier3_u8 = linear_to_uint8(c3[..., :3])

        # ---- TIER 4 (FEATURE FILM: ACEScg + DEEP COMP + SH/GGX/SSS + PLANAR SHADOW + LENS) ----
        # 1. Convert all linear inputs into ACEScg (AP1) HDR scene-linear space
        bg_ap1 = linear_srgb_to_acescg(bg_lin * 1.35)  # true HDR sun > 1.5
        fg_ap1 = linear_srgb_to_acescg(fg_dec)
        title_ap1 = premultiply(linear_srgb_to_acescg(title_premult_srgb[..., :3] * 1.25), title_premult_srgb[..., 3])

        # 2. Estimate 9-band Spherical Harmonics IBL + HDR specular key from ACEScg plate
        sh_light = estimate_sh_lighting(bg_ap1)

        # 3. Physically based 2.5D relighting (SH diffuse + GGX specular + warm SSS backlit rim)
        fg_pbr_ap1, pbr_spec_sss_ap1 = relight_pbr_25d(
            fg_ap1,
            alpha,
            scene_depth,
            sh_light,
            roughness=0.34,
            f0=0.05,
            sh_mix=0.62,
            specular_strength=0.85,
            sss_strength=0.28,
            sss_color=(1.0, 0.68, 0.28),
        )
        fg_pbr_ap1 = match_plate_grain(fg_pbr_ap1, alpha, bg_ap1, strength=0.9, seed=idx)

        # 4. 3D Perspective Planar Shadow projected onto angled ground plane
        planar_shadow = project_planar_shadow(
            alpha,
            light_dir_3d=sh_light.key_dir,
            camera_pitch_deg=15.0,
            shadow_opacity=0.76,
            penumbra_scale=0.22,
        )
        bg_with_shadow = multiply(planar_shadow, premultiply(bg_ap1, np.ones((h, w), np.float32)))

        # 5. Deep Volumetric Compositing (fog slab spans z=[0.04..0.72] and analytically splits
        #    in front of AND behind the subject at z=1-subj_depth and title at z=0.45!)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mist_wave = 0.55 + 0.45 * np.sin((xx / w) * 5.0 + t_norm * 3.0) * np.clip((yy / h - 0.25) / 0.75, 0.0, 1.0)
        deep_fog_col = linear_srgb_to_acescg(np.broadcast_to(np.array([0.62, 0.34, 0.14], np.float32), (h, w, 3)))
        deep_fog_pm = premultiply(deep_fog_col, np.clip(mist_wave * 0.36, 0.0, 0.6))

        deep_layers = [
            DeepSampleLayer(
                name="bg_plate_with_planar_shadow",
                rgba_premult=bg_with_shadow,
                z_front=np.full((h, w), 0.98, dtype=np.float32),
                z_back=np.full((h, w), 0.98, dtype=np.float32),
            ),
            DeepSampleLayer(
                name="volumetric_golden_atmosphere",
                rgba_premult=deep_fog_pm,
                z_front=np.full((h, w), 0.06, dtype=np.float32),
                z_back=np.full((h, w), 0.78, dtype=np.float32),
            ),
            DeepSampleLayer(
                name="kinetic_3d_title",
                rgba_premult=title_ap1,
                z_front=np.full((h, w), 0.48, dtype=np.float32),
                z_back=np.full((h, w), 0.48, dtype=np.float32),
            ),
            DeepSampleLayer.from_editx_depth(
                name="pbr_foreground_subject",
                rgba_premult=premultiply(fg_pbr_ap1, alpha),
                depth_norm=subj_depth,
                thickness=0.0,
            ),
        ]
        deep_flat_ap1 = deep_flatten(deep_layers)

        # 6. Linear light wrap + subtle anamorphic horizontal streak halation in ACEScg HDR
        _, wrap_pass_ap1 = apply_light_wrap(fg_pbr_ap1, alpha, bg_ap1, wrap_px=12, strength=0.50)
        hdr_comp_ap1 = screen(wrap_pass_ap1, deep_flat_ap1)[..., :3]
        # Anamorphic highlight halation (horizontal bloom on HDR highlights > 0.85)
        hi_mask = np.maximum(hdr_comp_ap1 - 0.85, 0.0)
        anamorphic_glow = cv2.GaussianBlur(hi_mask, (0, 0), sigmaX=24.0, sigmaY=3.0)
        hdr_comp_ap1 = hdr_comp_ap1 + anamorphic_glow * 0.42

        # 7. Cinema lens barrel distortion + subtle lateral chromatic aberration
        hdr_lensed_ap1 = apply_lens_distortion(
            hdr_comp_ap1, k1=-0.045, k2=0.008, chromatic_aberration_px=1.2
        )

        # 8. ACES Filmic RRT+ODT tone mapping -> sRGB display uint8
        tonemapped_lin = aces_filmic_tonemap(hdr_lensed_ap1, exposure_ev=0.35, input_is_acescg=True)
        tier4_u8 = linear_to_uint8(tonemapped_lin)

        # Build 3-way animated comparison strip (Tier 1 | Tier 3 | Tier 4)
        p1 = cv2.resize(tier1_u8, (426, 240), interpolation=cv2.INTER_AREA)
        p3 = cv2.resize(tier3_u8, (426, 240), interpolation=cv2.INTER_AREA)
        p4 = cv2.resize(tier4_u8, (426, 240), interpolation=cv2.INTER_AREA)
        for im, label, col in (
            (p1, "TIER 1: NAIVE sRGB", (255, 110, 110)),
            (p3, "TIER 3: DOCUMENTARY", (120, 215, 255)),
            (p4, "TIER 4: ACEScg + DEEP + PBR", (120, 245, 165)),
        ):
            cv2.rectangle(im, (0, 0), (310, 26), (12, 12, 16), -1)
            cv2.putText(im, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        div = np.full((240, 3, 3), (245, 197, 66), dtype=np.uint8)
        trio_frames.append(np.concatenate([p1, div, p3, div, p4], axis=1))

        if idx == n_frames // 2:
            # Save archival 32-bit float HDR ACEScg master plate
            save_float32_plate(hdr_lensed_ap1, dest / "tier4_master_acescg.exr")

            # Visualize PBR Specular + SSS pass & 3D Planar Shadow
            pbr_vis = linear_to_uint8(aces_filmic_tonemap(pbr_spec_sss_ap1[..., :3] * 2.2, input_is_acescg=True))
            sh_vis = np.repeat(np.rint(planar_shadow[..., 3] * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
            # Invert shadow vis so dark shadow shows on light ground for clear inspection
            sh_vis = 255 - sh_vis

            hero_panels = {
                "1. TIER 1: AMATEUR sRGB (HALO + STICKER)": tier1_u8,
                "2. TIER 3: DOCUMENTARY (DECONTAM + 2.5D RIM)": tier3_u8,
                "3. TIER 4: FEATURE FILM (ACEScg + DEEP + PBR)": tier4_u8,
                "4. TIER 4 PBR PASS (SH IBL + GGX + SSS)": pbr_vis,
                "5. TIER 4 3D PLANAR SHADOW (PENUMBRA)": sh_vis,
                "6. ANAMORPHIC HALATION + LENS OPTICS (HDR)": linear_to_uint8(
                    aces_filmic_tonemap(anamorphic_glow * 3.0, input_is_acescg=True)
                ),
            }

    # Assemble 2x3 high-res breakdown PNG
    imgs = []
    for title, panel in hero_panels.items():
        p = panel.copy()
        cv2.rectangle(p, (0, 0), (w, 32), (12, 13, 18), -1)
        col = (120, 245, 165) if "TIER 4" in title else ((255, 115, 115) if "TIER 1" in title else (120, 215, 255))
        cv2.putText(p, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
        imgs.append(p)

    sheet = np.concatenate([np.concatenate(imgs[:3], axis=1), np.concatenate(imgs[3:], axis=1)], axis=0)
    sheet_path = dest / "tier4_cinema_vfx_breakdown.png"
    cv2.imwrite(str(sheet_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    video_path = write_rgb_video(trio_frames, dest / "tier4_cinema_comparison.mp4", fps=fps, crf=18)
    return {"breakdown_png": sheet_path, "comparison_mp4": video_path}


if __name__ == "__main__":
    res = run_tier4_demo(ROOT / "demo_output_t4")
    for k, v in res.items():
        print(f"{k}: {v}")
