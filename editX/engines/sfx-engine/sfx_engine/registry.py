"""Event-to-SFX Mapping Registry decoupling visual engines from filenames."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LayerSpec:
    """Single sonic layer resolved for an event."""

    layer_name: str
    category: str
    gain_offset_db: float = 0.0
    freq_band: str = "mid"


@dataclass(frozen=True)
class EventRule:
    """Mapping rule for an abstract event namespace."""

    event_type: str
    category: str
    polyphony_group: str
    cooldown_ms: float
    base_gain_db: float = -10.0
    default_duration_ms: float | None = None
    default_pre_roll_ms: float | None = None
    motion_pan: bool = False
    compound_threshold: int | None = None
    compound_layers: tuple[LayerSpec, ...] = ()


DEFAULT_POLYPHONY_CAPS: dict[str, int] = {
    "impact": 2,
    "riser": 1,
    "motion": 2,
    "ui": 2,
    "graphic": 2,
    "fx": 2,
}


def default_event_rules() -> dict[str, EventRule]:
    """Built-in event-to-SFX rules matching the 6-piece architecture."""
    compound_impact_layers = (
        LayerSpec("sub_drop", "sub_drop", gain_offset_db=-1.5, freq_band="sub"),
        LayerSpec("mid_punch", "mid_punch", gain_offset_db=-2.0, freq_band="mid"),
        LayerSpec("high_tail", "high_tail", gain_offset_db=-5.5, freq_band="high"),
    )
    rules = [
        EventRule(
            event_type="transition.whip",
            category="whoosh",
            polyphony_group="motion",
            cooldown_ms=160.0,
            base_gain_db=-10.0,
            default_duration_ms=420.0,
            motion_pan=True,
        ),
        EventRule(
            event_type="transition.glitch",
            category="glitch",
            polyphony_group="fx",
            cooldown_ms=140.0,
            base_gain_db=-11.5,
            default_duration_ms=260.0,
            motion_pan=False,
        ),
        EventRule(
            event_type="text.reveal",
            category="ui_click",
            polyphony_group="ui",
            cooldown_ms=80.0,
            base_gain_db=-14.0,
            default_duration_ms=85.0,
        ),
        EventRule(
            event_type="text.tick",
            category="ui_tick",
            polyphony_group="ui",
            cooldown_ms=55.0,
            base_gain_db=-16.0,
            default_duration_ms=45.0,
        ),
        EventRule(
            event_type="graphic.highlighter",
            category="marker_swipe",
            polyphony_group="graphic",
            cooldown_ms=160.0,
            base_gain_db=-12.5,
            default_duration_ms=340.0,
            motion_pan=True,
        ),
        EventRule(
            event_type="graphic.redaction",
            category="redaction_stamp",
            polyphony_group="impact",
            cooldown_ms=180.0,
            base_gain_db=-9.5,
            default_duration_ms=300.0,
        ),
        EventRule(
            event_type="camera.impact",
            category="impact",
            polyphony_group="impact",
            cooldown_ms=220.0,
            base_gain_db=-8.5,
            default_duration_ms=650.0,
            compound_threshold=4,
            compound_layers=compound_impact_layers,
        ),
        EventRule(
            event_type="camera.zoom_hit",
            category="impact",
            polyphony_group="impact",
            cooldown_ms=200.0,
            base_gain_db=-9.0,
            default_duration_ms=550.0,
            compound_threshold=4,
            compound_layers=compound_impact_layers,
        ),
        EventRule(
            event_type="reveal.tension",
            category="riser",
            polyphony_group="riser",
            cooldown_ms=400.0,
            base_gain_db=-11.0,
            default_pre_roll_ms=850.0,
        ),
        EventRule(
            event_type="reveal.heartbeat",
            category="heartbeat",
            polyphony_group="impact",
            cooldown_ms=350.0,
            base_gain_db=-12.0,
            default_duration_ms=480.0,
        ),
        EventRule(
            event_type="ui.blip",
            category="ui_blip",
            polyphony_group="ui",
            cooldown_ms=75.0,
            base_gain_db=-14.5,
            default_duration_ms=110.0,
        ),
    ]
    return {r.event_type: r for r in rules}


@dataclass
class EventRegistry:
    """Resolves abstract event types to categories, cooldowns, and compound layers."""

    rules: dict[str, EventRule] = field(default_factory=default_event_rules)
    polyphony_caps: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_POLYPHONY_CAPS))

    def resolve(self, event_type: str) -> EventRule:
        if event_type in self.rules:
            return self.rules[event_type]
        # Prefix fallback (e.g. "transition.custom" -> first "transition.*" rule)
        prefix = event_type.split(".", 1)[0] + "."
        for key, rule in self.rules.items():
            if key.startswith(prefix):
                return rule
        return EventRule(
            event_type=event_type,
            category="ui_click",
            polyphony_group="ui",
            cooldown_ms=100.0,
            base_gain_db=-14.0,
            default_duration_ms=120.0,
        )

    def layers_for(self, rule: EventRule, intensity: int) -> tuple[LayerSpec, ...]:
        if rule.compound_threshold is not None and intensity >= rule.compound_threshold and rule.compound_layers:
            return rule.compound_layers
        return (LayerSpec("main", rule.category, gain_offset_db=0.0, freq_band="full"),)

    @classmethod
    def from_json(cls, path: str | Path) -> "EventRegistry":
        reg = cls()
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = json.load(f)
        for group, cap in raw.get("polyphony_caps", {}).items():
            reg.polyphony_caps[str(group)] = int(cap)
        for item in raw.get("rules", []):
            layers = tuple(
                LayerSpec(
                    layer_name=str(l["layer_name"]),
                    category=str(l["category"]),
                    gain_offset_db=float(l.get("gain_offset_db", 0.0)),
                    freq_band=str(l.get("freq_band", "mid")),
                )
                for l in item.get("compound_layers", [])
            )
            rule = EventRule(
                event_type=str(item["event_type"]),
                category=str(item["category"]),
                polyphony_group=str(item.get("polyphony_group", "fx")),
                cooldown_ms=float(item.get("cooldown_ms", 120.0)),
                base_gain_db=float(item.get("base_gain_db", -11.0)),
                default_duration_ms=(
                    float(item["default_duration_ms"]) if item.get("default_duration_ms") is not None else None
                ),
                default_pre_roll_ms=(
                    float(item["default_pre_roll_ms"]) if item.get("default_pre_roll_ms") is not None else None
                ),
                motion_pan=bool(item.get("motion_pan", False)),
                compound_threshold=(
                    int(item["compound_threshold"]) if item.get("compound_threshold") is not None else None
                ),
                compound_layers=layers,
            )
            reg.rules[rule.event_type] = rule
        return reg
