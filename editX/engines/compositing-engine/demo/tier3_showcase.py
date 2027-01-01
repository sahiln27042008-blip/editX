"""Tier 3 Documentary VFX Demo Showcase Generator.

Synthesizes a cinematic golden-hour urban documentary scene and runs BOTH:
  - Tier 1 (Amateur): naive sRGB straight cutout over background + title (halos,
    dark rings, flat sticker look, no shadow, no light wrap, no rim light).
  - Tier 3 (editX compositing-engine): linear-light premultiplied compositing,
    push-pull edge color decontamination, shot-normalized depth + Z-sliced
    volumetric mist, giant title sandwiched behind subject (z=20), automatic
    scene lighting estimation, depth-normal directional rim light (z=35),
    linear light wrap, ground contact shadow (z=25), optical motion blur, and
    plate-matched sensor grain.

Outputs:
  - tier3_vfx_demo_breakdown.png : High-res 6-panel documentary VFX breakdown
  - tier3_demo_comparison.mp4    : Animated side-by-side Tier 1 vs Tier 3 video
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Allow running directly without installing package
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from compositing_engine.cache_and_recipes import build_orchestrator_layers
from compositing_engine.color_math import (
    linear_to_uint8,
    multiply,
    over,
    premultiply,
    screen,
    to_linear,
    to_srgb,
)
from compositing_engine.decontamination import decontaminate_foreground
from compositing_engine.depth_engine import slice_depth_band
from compositing_engine.optical_match import (
    estimate_scene_lighting,
    match_motion_blur,
    match_plate_grain,
)
from compositing_engine.qa_audit import run_qa_audit
from compositing_engine.relighting_25d import (
    apply_light_wrap,
    generate_contact_shadow,
    generate_rim_light,
)
from compositing_engine.types import write_rgb_video


def _render_bokeh_city_bg(h: int, w: int, t_norm: float) -> tuple[np.ndarray, np.ndarray]:
    """Render a moody cinematic golden-hour / twilight urban background + depth."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / float(h)
    xn = xx / float(w)

    # Twilight-to-golden-horizon gradient in linear light
    sky_top = np.array([0.015, 0.025, 0.065], dtype=np.float32)
    sky_mid = np.array([0.09, 0.05, 0.09], dtype=np.float32)
    horizon = np.array([0.55, 0.24, 0.06], dtype=np.float32)
    ground = np.array([0.018, 0.020, 0.026], dtype=np.float32)

    bg = np.zeros((h, w, 3), dtype=np.float32)
    sky_mask = yn < 0.72
    t_sky = np.clip(yn / 0.72, 0.0, 1.0)
    bg_sky = (
        (1.0 - t_sky[..., None]) ** 1.6 * sky_top
        + 2.0 * t_sky[..., None] * (1.0 - t_sky[..., None]) * sky_mid
        + (t_sky[..., None] ** 2.4) * horizon
    )
    bg[sky_mask] = bg_sky[sky_mask]
    g_t = np.clip((yn - 0.72) / 0.28, 0.0, 1.0)
    bg[~sky_mask] = (1.0 - g_t[~sky_mask, None]) * np.array([0.06, 0.04, 0.035], dtype=np.float32) + g_t[~sky_mask, None] * ground

    # Golden sun glow in upper-right so estimate_scene_lighting locks onto it
    sun_x = w * (0.78 - 0.04 * t_norm)
    sun_y = h * 0.26
    sun_dist = np.hypot((xx - sun_x) / (w * 0.22), (yy - sun_y) / (h * 0.28))
    sun_glow = np.exp(-sun_dist * sun_dist * 2.2)[..., None] * np.array([1.25, 0.68, 0.18], dtype=np.float32)
    bg += sun_glow

    # Distant architectural skyline silhouettes
    rng = np.random.default_rng(2026)
    parallax_px = int(round((t_norm - 0.5) * 18))
    b_x = -40
    while b_x < w + 60:
        bw = int(rng.integers(26, 64))
        bh = int(rng.integers(int(h * 0.14), int(h * 0.40)))
        x0 = max(0, b_x + parallax_px)
        x1 = min(w, b_x + bw + parallax_px)
        y0 = max(0, int(h * 0.72) - bh)
        y1 = int(h * 0.73)
        if x1 > x0:
            bg[y0:y1, x0:x1] *= 0.22
        b_x += bw + int(rng.integers(4, 14))

    # Warm & cyan cinematic bokeh orbs
    bokeh_layer = np.zeros_like(bg)
    bokeh_specs = [
        (0.18, 0.56, 18, (0.95, 0.58, 0.18)),
        (0.29, 0.64, 12, (0.15, 0.65, 0.90)),
        (0.68, 0.52, 22, (1.10, 0.72, 0.24)),
        (0.84, 0.61, 15, (0.95, 0.42, 0.12)),
        (0.45, 0.66, 10, (0.20, 0.75, 0.95)),
        (0.12, 0.42, 14, (0.85, 0.52, 0.20)),
        (0.90, 0.44, 19, (1.05, 0.64, 0.22)),
    ]
    for bx, by, br, col in bokeh_specs:
        cx = int(bx * w + (t_norm - 0.5) * 28)
        cy = int(by * h)
        cv2.circle(bokeh_layer, (cx, cy), br, col, -1)
    bokeh_layer = cv2.GaussianBlur(bokeh_layer, (0, 0), sigmaX=7.0)
    bg += bokeh_layer * 0.55

    # Subtle realistic sensor film grain on background plate
    grain = rng.normal(0.0, 0.008, size=bg.shape).astype(np.float32)
    bg = np.clip(bg + grain, 0.0, 2.0)

    # Background depth map: sky far (0.05..0.18), ground plane slopes up to 0.65 at bottom
    depth_bg = np.where(
        yn < 0.72,
        0.06 + 0.14 * (yn / 0.72),
        0.22 + 0.48 * ((yn - 0.72) / 0.28),
    ).astype(np.float32)
    return bg, depth_bg


def _render_subject_and_contaminated_plate(
    h: int,
    w: int,
    t_norm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render a documentary speaker silhouette (head, shoulders, coat, soft hair edge)
    captured against a bright studio window so raw cutouts suffer harsh white halos.
    """
    cx = int(round(w * (0.49 + 0.03 * math.sin(t_norm * math.pi))))
    head_y = int(round(h * 0.34))
    head_r = int(round(h * 0.125))

    # Build clean high-res alpha matte with fine hair edge feather
    alpha = np.zeros((h, w), dtype=np.float32)
    # Torso & tailored coat shoulders
    pts = np.array(
        [
            [cx - int(w * 0.19), int(h * 0.87)],
            [cx - int(w * 0.16), int(h * 0.56)],
            [cx - int(w * 0.07), int(h * 0.47)],
            [cx + int(w * 0.07), int(h * 0.47)],
            [cx + int(w * 0.16), int(h * 0.56)],
            [cx + int(w * 0.19), int(h * 0.87)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(alpha, [pts], 1.0)
    # Neck
    cv2.rectangle(
        alpha,
        (cx - int(head_r * 0.34), head_y + int(head_r * 0.65)),
        (cx + int(head_r * 0.34), int(h * 0.52)),
        1.0,
        -1,
    )
    # Head
    cv2.ellipse(alpha, (cx, head_y), (int(head_r * 0.88), head_r), 0, 0, 360, 1.0, -1)
    # Soft hair/shoulder anti-aliased boundary (where halos live!)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=2.2)

    # True linear foreground subject shading (dark obsidian coat + warm directional skin)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / max(1.0, float(w * 0.18))
    dy = (yy - head_y) / max(1.0, float(head_r))

    # Coat (deep charcoal-navy wool)
    coat_shade = np.clip(0.55 + 0.35 * dx, 0.25, 1.0)[..., None]
    fg_true = coat_shade * np.array([0.045, 0.052, 0.070], dtype=np.float32)

    # Skin shading on head/neck
    head_mask = ((xx - cx) / max(1.0, head_r * 0.92)) ** 2 + ((yy - head_y) / max(1.0, head_r * 1.04)) ** 2 <= 1.0
    skin_key = np.clip(0.35 + 0.55 * ((xx - cx) / max(1.0, head_r) + 0.35) - 0.15 * dy, 0.15, 1.0)
    skin_col = skin_key[..., None] * np.array([0.36, 0.19, 0.12], dtype=np.float32)
    fg_true[head_mask] = skin_col[head_mask]

    # Hair cap
    hair_mask = head_mask & (yy < head_y - head_r * 0.20)
    fg_true[hair_mask] = np.array([0.03, 0.025, 0.022], dtype=np.float32)

    # Subject 3D dome depth (0.78..0.95 = near foreground)
    subj_z = np.clip(0.92 - 0.12 * np.hypot(dx * 0.7, (yy - h * 0.55) / (h * 0.45)), 0.74, 0.96)
    subj_depth = subj_z.astype(np.float32)

    # Simulate raw studio capture over a bright cyan-white overcast window (causes severe halo!)
    orig_window_bg = np.array([0.92, 0.97, 1.0], dtype=np.float32)
    observed_raw_linear = alpha[..., None] * fg_true + (1.0 - alpha[..., None]) * orig_window_bg
    return observed_raw_linear, fg_true, alpha, subj_depth


def _render_kinetic_title_rgba(h: int, w: int) -> np.ndarray:
    """Render giant documentary title 'ARCHITECTURE / OF LIGHT' as linear premult RGBA."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_big = None
    font_sub = None
    for fpath in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fpath).exists():
            font_big = ImageFont.truetype(fpath, size=int(h * 0.155))
            font_sub = ImageFont.truetype(fpath, size=int(h * 0.045))
            break
    if font_big is None:
        font_big = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    # Large hero headline sandwiched behind subject at z=20
    text1 = "LIGHT &"
    text2 = "SHADOW"
    b1 = draw.textbbox((0, 0), text1, font=font_big)
    b2 = draw.textbbox((0, 0), text2, font=font_big)
    w1, w2 = b1[2] - b1[0], b2[2] - b2[0]

    draw.text(((w - w1) // 2, int(h * 0.22)), text1, font=font_big, fill=(252, 238, 205, 245))
    draw.text(((w - w2) // 2, int(h * 0.40)), text2, font=font_big, fill=(255, 205, 95, 245))

    sub = "DOCUMENTARY SERIES  |  EDITX COMPOSITING ENGINE"
    bs = draw.textbbox((0, 0), sub, font=font_sub)
    ws = bs[2] - bs[0]
    draw.text(((w - ws) // 2, int(h * 0.13)), sub, font=font_sub, fill=(220, 226, 238, 190))

    arr = np.asarray(img, dtype=np.uint8)
    rgb_lin = to_linear(arr[..., :3])
    a = arr[..., 3].astype(np.float32) / 255.0
    return premultiply(rgb_lin, a)


def run_demo(out_dir: str | Path) -> dict[str, Path]:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    h, w = 360, 640
    n_frames = 36
    fps = 24.0
    title_premult = _render_kinetic_title_rgba(h, w)

    comparison_frames: list[np.ndarray] = []
    tier3_frames_u8: list[np.ndarray] = []
    mattes_list: list[np.ndarray] = []
    depths_list: list[np.ndarray] = []

    hero_panels: dict[str, np.ndarray] = {}

    for idx in range(n_frames):
        t_norm = idx / max(1, n_frames - 1)
        bg_lin, depth_bg = _render_bokeh_city_bg(h, w, t_norm)
        obs_fg_lin, _, alpha, subj_depth = _render_subject_and_contaminated_plate(h, w, t_norm)

        # Combined shot-normalized scene depth (255=near foreground, 0=far sky)
        scene_depth = np.clip(np.where(alpha > 0.35, subj_depth, depth_bg), 0.0, 1.0)
        mattes_list.append(alpha)
        depths_list.append(scene_depth)

        # =====================================================================
        # TIER 1 (AMATEUR): Straight sRGB alpha over, NO decontamination,
        # NO light wrap, NO rim light, NO contact shadow, NO volumetric mist
        # =====================================================================
        bg_srgb = to_srgb(bg_lin)
        title_srgb = to_srgb(title_premult[..., :3])
        title_a = title_premult[..., 3:4]
        bg_with_title_srgb = title_srgb * title_a + bg_srgb * (1.0 - title_a)
        obs_fg_srgb = to_srgb(obs_fg_lin)
        tier1_srgb = obs_fg_srgb * alpha[..., None] + bg_with_title_srgb * (1.0 - alpha[..., None])
        tier1_u8 = np.rint(np.clip(tier1_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)

        # =====================================================================
        # TIER 3 (editX COMPOSITING ENGINE):
        # z=0  base plate
        # z=15 depth-sliced atmospheric mist
        # z=20 kinetic title behind subject
        # z=25 perspective ground contact shadow
        # z=30 decontaminated + light-wrapped + motion-blurred + grain-matched fg
        # z=35 auto-estimated depth-normal directional rim light (screen)
        # =====================================================================
        # 1. Auto-estimate scene lighting from the plate!
        light_est = estimate_scene_lighting(bg_lin)

        # 2. z=15: Depth-sliced atmospheric golden mist (midground z=0.18..0.58)
        fog_band = slice_depth_band(scene_depth, z_min=0.15, z_max=0.58, falloff=0.12)
        fog_col = np.array([0.36, 0.20, 0.09], dtype=np.float32)
        fog_premult = premultiply(np.broadcast_to(fog_col, (h, w, 3)), fog_band * 0.34)

        # Composite z=0 -> z=15 -> z=20 in linear premultiplied light
        comp = premultiply(bg_lin, np.ones((h, w), dtype=np.float32))
        comp = screen(fog_premult, comp)
        comp = over(title_premult, comp)

        # 3. z=25: Perspective ground contact shadow
        shadow_premult = generate_contact_shadow(
            alpha,
            light_angle_deg=light_est.azimuth_deg,
            shadow_length_px=26,
            shadow_opacity=0.68,
            softness_px=14,
        )
        comp = multiply(shadow_premult, comp)

        # 4. Foreground edge color decontamination (kills bright studio window halo!)
        fg_decontam = decontaminate_foreground(obs_fg_lin, alpha, fg_thresh=0.98, bg_thresh=0.02)

        # 5. Linear-light background wrap from behind-subject plate + glowing title
        behind_lin = comp[..., :3]
        fg_wrapped, wrap_pass = apply_light_wrap(
            fg_decontam, alpha, behind_lin, wrap_px=10, strength=0.45
        )

        # 6. Plate-matched film grain on decontaminated boundary
        fg_grained = match_plate_grain(fg_wrapped, alpha, bg_lin, strength=1.0, seed=idx)

        # 7. Subtle 180-deg shutter motion blur along horizontal speaker sway
        vel_x = float(w * 0.03 * math.pi * math.cos(t_norm * math.pi) / max(1, n_frames - 1))
        flow_uv = np.zeros((h, w, 2), dtype=np.float32)
        flow_uv[..., 0] = vel_x * 2.5
        fg_premult = match_motion_blur(premultiply(fg_grained, alpha), flow_uv, shutter_angle_deg=180.0, samples=5)

        # Composite z=30 foreground
        comp = over(fg_premult, comp)

        # 8. z=35: Depth-normal directional rim light driven by auto-estimated scene light
        rim_premult = generate_rim_light(
            alpha,
            depth=scene_depth,
            light_angle_deg=light_est.azimuth_deg,
            elevation_deg=light_est.elevation_deg,
            rim_color_rgb=light_est.color_rgb,
            rim_strength=0.95,
            rim_width_px=7,
        )
        comp = screen(rim_premult, comp)

        tier3_u8 = linear_to_uint8(comp[..., :3])
        tier3_frames_u8.append(tier3_u8)

        # Build side-by-side comparison video frame (Tier 1 vs Tier 3)
        left = tier1_u8.copy()
        right = tier3_u8.copy()
        cv2.rectangle(left, (0, 0), (310, 30), (14, 14, 18), -1)
        cv2.putText(left, "TIER 1: NAIVE sRGB CUTOUT (HALOS)", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 110, 110), 1, cv2.LINE_AA)
        cv2.rectangle(right, (0, 0), (335, 30), (14, 14, 18), -1)
        cv2.putText(right, "TIER 3: EDITX DOCUMENTARY ENGINE", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (115, 240, 165), 1, cv2.LINE_AA)
        divider = np.full((h, 4, 3), (245, 197, 66), dtype=np.uint8)
        comparison_frames.append(np.concatenate([left, divider, right], axis=1))

        # Capture hero frame (middle frame) for the 6-panel breakdown sheet
        if idx == n_frames // 2:
            # Visualize relighting pass (rim + wrap + shadow over dark obsidian)
            relight_vis = screen(
                rim_premult,
                screen(wrap_pass, premultiply(np.full((h, w, 3), 0.015, dtype=np.float32), np.ones((h, w), dtype=np.float32))),
            )
            relight_vis_u8 = linear_to_uint8(relight_vis[..., :3])
            depth_u8 = np.rint(scene_depth * 255.0).astype(np.uint8)
            depth_heat = cv2.cvtColor(cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            matte_u8 = np.repeat(np.rint(alpha * 255.0).astype(np.uint8)[..., None], 3, axis=-1)

            hero_panels = {
                "1. RAW STUDIO CUTOUT + BG": tier1_u8,
                "2. ALPHA MATTE (REFINED)": matte_u8,
                "3. SHOT-NORMALIZED DEPTH (255=NEAR)": depth_heat,
                "4. 2.5D AUTO-RIM + LIGHT WRAP PASS": relight_vis_u8,
                "5. TIER 1 (AMATEUR HALO + STICKER)": tier1_u8,
                "6. TIER 3 (EDITX DOCUMENTARY COMP)": tier3_u8,
            }

    # Render high-res 2x3 breakdown sheet PNG
    titles = list(hero_panels.keys())
    imgs = []
    for title in titles:
        p = hero_panels[title].copy()
        cv2.rectangle(p, (0, 0), (w, 32), (12, 13, 18), -1)
        color = (115, 240, 165) if "TIER 3" in title else ((255, 115, 115) if "TIER 1" in title else (245, 245, 248))
        cv2.putText(p, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)
        imgs.append(p)

    # Replace panel 1 with clean background + title (plate preview before subject)
    row1 = np.concatenate(imgs[:3], axis=1)
    row2 = np.concatenate(imgs[3:], axis=1)
    sheet = np.concatenate([row1, row2], axis=0)

    sheet_path = dest / "tier3_vfx_demo_breakdown.png"
    cv2.imwrite(str(sheet_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    video_path = write_rgb_video(comparison_frames, dest / "tier3_demo_comparison.mp4", fps=fps, crf=18)

    # Run automated QA audit + emit orchestrator_layers.json
    qa_report = run_qa_audit(
        tier3_frames_u8,
        mattes_list,
        depths=depths_list,
        composites_rgb=tier3_frames_u8,
        out_dir=dest / "qa_out",
    )
    recipe_path = dest / "orchestrator_layers.json"
    build_orchestrator_layers(
        base_video="bg_plate.mp4",
        fog_alpha="depth_fog_alpha.webm",
        text_alpha="title_alpha.webm",
        contact_shadow_alpha="contact_shadow_alpha.webm",
        foreground_alpha="foreground_alpha.webm",
        rim_light_alpha="rim_light_alpha.webm",
        depth_map="depth_map.mp4",
        fps=fps,
        resolution=(w, h),
        out_json=recipe_path,
    )

    print(f"QA Status: {qa_report['status']} | Metrics: {qa_report['metrics']}")
    return {
        "breakdown_png": sheet_path,
        "comparison_mp4": video_path,
        "qa_report": dest / "qa_out" / "comp_qa_report.json",
        "recipe_json": recipe_path,
    }


if __name__ == "__main__":
    out = run_demo(ROOT / "demo_output")
    for k, v in out.items():
        print(f"{k}: {v}")
