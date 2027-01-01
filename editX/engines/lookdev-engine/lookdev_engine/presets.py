"""Calibrated built-in Look Presets for editX lookdev-engine."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple


RGB = Tuple[float, float, float]


@dataclass(frozen=True)
class HueSculptRule:
    """Targeted Hue-vs-Hue / Hue-vs-Sat / Hue-vs-Luma sculpting control.

    Attributes:
        center_deg: Target hue center in degrees [0, 360).
        width_deg: Gaussian falloff width in degrees.
        hue_shift_deg: Hue rotation in degrees (+/-).
        sat_scale: Saturation multiplier (1.0 = neutral).
        luma_shift: Luminance offset in [-0.2, 0.2].
    """

    center_deg: float
    width_deg: float = 25.0
    hue_shift_deg: float = 0.0
    sat_scale: float = 1.0
    luma_shift: float = 0.0


@dataclass(frozen=True)
class LookPreset:
    """Complete parametric cinema look definition."""

    name: str
    description: str

    # 3-way Lift / Gamma / Gain wheels (RGB deltas/multipliers)
    lift: RGB = (0.0, 0.0, 0.0)          # shadow additive offset (-0.15..0.15)
    gamma: RGB = (1.0, 1.0, 1.0)         # midtone power multiplier (0.7..1.4)
    gain: RGB = (1.0, 1.0, 1.0)          # highlight multiplier (0.7..1.4)

    # Filmic S-curve with independent toe and shoulder
    contrast: float = 1.0                # midtone S-curve slope multiplier
    toe_lift: float = 0.0                # shadow floor lift (+matte, -crush)
    shoulder_knee: float = 0.82          # highlight roll-off onset
    shoulder_strength: float = 0.65      # highlight compression strength (0..1)

    # Subtractive Film Density (Kodak/Fuji dye behavior)
    saturation: float = 1.0              # global saturation before density
    color_density: float = 0.0           # 0..1: darkens luma as saturation rises

    # Split-toning (shadows vs highlights RGB tint offsets)
    shadow_tint: RGB = (0.0, 0.0, 0.0)
    highlight_tint: RGB = (0.0, 0.0, 0.0)
    split_balance: float = 0.5           # pivot luminance

    # Targeted Hue sculpting rules
    hue_rules: Tuple[HueSculptRule, ...] = field(default_factory=tuple)

    # Default optical film physics parameters
    default_skin_protect: float = 0.65
    default_halation: float = 0.20
    default_promist: float = 0.12
    default_grain: float = 0.16
    default_vignette: float = 0.22
    default_gate_weave: float = 0.0

    # Optional micro-grain glue for above_lut: true overlays
    above_lut_micro_grain: float = 0.02

    def to_dict(self) -> Dict:
        return asdict(self)


PRESETS: Dict[str, LookPreset] = {
    "fern_obsidian": LookPreset(
        name="fern_obsidian",
        description=(
            "Deep matte blacks, cool slate shadows, restrained warm highlights, "
            "and controlled documentary authority."
        ),
        lift=(-0.014, -0.008, 0.002),
        gamma=(0.985, 0.992, 1.010),
        gain=(1.035, 1.012, 0.975),
        contrast=1.18,
        toe_lift=0.024,
        shoulder_knee=0.80,
        shoulder_strength=0.72,
        saturation=0.90,
        color_density=0.45,
        shadow_tint=(-0.026, -0.006, 0.024),
        highlight_tint=(0.024, 0.010, -0.018),
        split_balance=0.48,
        hue_rules=(
            HueSculptRule(center_deg=210.0, width_deg=35.0, hue_shift_deg=-4.0, sat_scale=0.88, luma_shift=-0.02),
            HueSculptRule(center_deg=28.0, width_deg=24.0, hue_shift_deg=0.0, sat_scale=0.96, luma_shift=0.0),
        ),
        default_skin_protect=0.68,
        default_halation=0.18,
        default_promist=0.12,
        default_grain=0.18,
        default_vignette=0.28,
        default_gate_weave=0.0,
    ),
    "kodak_2383_doc": LookPreset(
        name="kodak_2383_doc",
        description=(
            "Classic print-film density, rich warm skin tones, golden highlights, "
            "and subtle teal shadow roll-off."
        ),
        lift=(-0.018, -0.004, 0.006),
        gamma=(1.018, 1.002, 0.975),
        gain=(1.055, 1.018, 0.945),
        contrast=1.22,
        toe_lift=0.012,
        shoulder_knee=0.78,
        shoulder_strength=0.76,
        saturation=1.08,
        color_density=0.62,
        shadow_tint=(-0.032, 0.004, 0.026),
        highlight_tint=(0.034, 0.016, -0.028),
        split_balance=0.46,
        hue_rules=(
            HueSculptRule(center_deg=200.0, width_deg=32.0, hue_shift_deg=-8.0, sat_scale=1.04, luma_shift=-0.03),
            HueSculptRule(center_deg=42.0, width_deg=26.0, hue_shift_deg=-4.0, sat_scale=1.08, luma_shift=-0.01),
            HueSculptRule(center_deg=110.0, width_deg=34.0, hue_shift_deg=12.0, sat_scale=0.82, luma_shift=-0.03),
        ),
        default_skin_protect=0.70,
        default_halation=0.25,
        default_promist=0.14,
        default_grain=0.18,
        default_vignette=0.22,
        default_gate_weave=0.15,
    ),
    "amber_trailer": LookPreset(
        name="amber_trailer",
        description=(
            "High-contrast teal/amber split-tone with punchy midtones designed "
            "for trailers, reveals, and high-energy hooks."
        ),
        lift=(-0.034, -0.008, 0.018),
        gamma=(1.028, 0.996, 0.958),
        gain=(1.095, 1.025, 0.910),
        contrast=1.34,
        toe_lift=0.004,
        shoulder_knee=0.76,
        shoulder_strength=0.78,
        saturation=1.14,
        color_density=0.68,
        shadow_tint=(-0.056, 0.004, 0.052),
        highlight_tint=(0.062, 0.026, -0.048),
        split_balance=0.45,
        hue_rules=(
            HueSculptRule(center_deg=195.0, width_deg=35.0, hue_shift_deg=-10.0, sat_scale=1.18, luma_shift=-0.035),
            HueSculptRule(center_deg=32.0, width_deg=28.0, hue_shift_deg=-2.0, sat_scale=1.15, luma_shift=0.01),
        ),
        default_skin_protect=0.72,
        default_halation=0.30,
        default_promist=0.16,
        default_grain=0.20,
        default_vignette=0.30,
        default_gate_weave=0.10,
    ),
    "forensic_cold": LookPreset(
        name="forensic_cold",
        description=(
            "Desaturated steel-blue/charcoal grade for crime or tech autopsies "
            "with crisp crimson accent preservation."
        ),
        lift=(-0.016, -0.006, 0.014),
        gamma=(0.955, 0.985, 1.032),
        gain=(0.960, 0.995, 1.045),
        contrast=1.20,
        toe_lift=0.010,
        shoulder_knee=0.82,
        shoulder_strength=0.70,
        saturation=0.58,
        color_density=0.38,
        shadow_tint=(-0.030, -0.002, 0.038),
        highlight_tint=(-0.010, 0.004, 0.022),
        split_balance=0.50,
        hue_rules=(
            HueSculptRule(center_deg=0.0, width_deg=20.0, hue_shift_deg=0.0, sat_scale=1.65, luma_shift=0.01),
            HueSculptRule(center_deg=210.0, width_deg=40.0, hue_shift_deg=2.0, sat_scale=1.12, luma_shift=-0.02),
        ),
        default_skin_protect=0.62,
        default_halation=0.14,
        default_promist=0.10,
        default_grain=0.16,
        default_vignette=0.26,
        default_gate_weave=0.0,
    ),
    "clean_rec709": LookPreset(
        name="clean_rec709",
        description=(
            "Neutral broadcast Rec.709 polish with soft highlight roll-off only "
            "and accurate brand/UI colors."
        ),
        lift=(0.0, 0.0, 0.0),
        gamma=(1.0, 1.0, 1.0),
        gain=(1.0, 1.0, 1.0),
        contrast=1.04,
        toe_lift=0.0,
        shoulder_knee=0.85,
        shoulder_strength=0.60,
        saturation=1.0,
        color_density=0.08,
        shadow_tint=(0.0, 0.0, 0.0),
        highlight_tint=(0.0, 0.0, 0.0),
        split_balance=0.50,
        hue_rules=(),
        default_skin_protect=0.85,
        default_halation=0.0,
        default_promist=0.05,
        default_grain=0.05,
        default_vignette=0.10,
        default_gate_weave=0.0,
    ),
}


def get_preset(name: str) -> LookPreset:
    """Return a LookPreset by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in PRESETS:
        available = ", ".join(sorted(PRESETS.keys()))
        raise KeyError(f"Unknown look preset '{name}'. Available: {available}")
    return PRESETS[key]


def list_presets() -> List[str]:
    """Return sorted list of built-in preset names."""
    return sorted(PRESETS.keys())
