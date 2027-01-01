"""Typed schemas and JSON serialization for sfx_engine (Tier 4 / v4.0)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

Direction = Literal["center", "left", "right", "left_to_right", "right_to_left"]
FreqBand = Literal["sub", "mid", "high", "full"]
Distance = Literal["near", "mid", "far"]


@dataclass(frozen=True)
class TimelineEvent:
    """Abstract event emitted by scene-engine/, camera/, or text-engine/."""

    id: str
    type: str
    time_ms: float
    intensity: int = 3
    direction: Direction = "center"
    distance: Distance = "mid"
    duration_ms: float | None = None
    pre_roll_ms: float | None = None
    gain_db: float = 0.0
    tags: tuple[str, ...] = ()
    query: str = ""
    motif: str = ""
    spatial_start: dict[str, float] | None = None
    spatial_end: dict[str, float] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], idx: int = 0) -> "TimelineEvent":
        intensity = max(1, min(5, int(data.get("intensity", 3))))
        direction = str(data.get("direction", "center")).lower()
        if direction not in ("center", "left", "right", "left_to_right", "right_to_left"):
            direction = "center"
        distance = str(data.get("distance", "mid")).lower()
        if distance not in ("near", "mid", "far"):
            distance = "mid"
        return cls(
            id=str(data.get("id") or f"ev_{idx:04d}"),
            type=str(data["type"]).strip(),
            time_ms=float(data["time_ms"]),
            intensity=intensity,
            direction=direction,  # type: ignore[arg-type]
            distance=distance,  # type: ignore[arg-type]
            duration_ms=float(data["duration_ms"]) if data.get("duration_ms") is not None else None,
            pre_roll_ms=float(data["pre_roll_ms"]) if data.get("pre_roll_ms") is not None else None,
            gain_db=float(data.get("gain_db", 0.0)),
            tags=tuple(str(t) for t in data.get("tags", ())),
            query=str(data.get("query", "")).strip(),
            motif=str(data.get("motif", "")).strip(),
            spatial_start=dict(data["spatial_start"]) if data.get("spatial_start") else None,
            spatial_end=dict(data["spatial_end"]) if data.get("spatial_end") else None,
        )


@dataclass(frozen=True)
class AmbienceZone:
    """Continuous room-tone or ambience region + shared acoustic space profile."""

    start_ms: float
    end_ms: float
    bed: str
    gain_db: float = -26.0
    crossfade_ms: float = 1800.0
    acoustic_profile: str = "tight_booth"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AmbienceZone":
        return cls(
            start_ms=max(0.0, float(data["start_ms"])),
            end_ms=max(0.0, float(data["end_ms"])),
            bed=str(data["bed"]).strip(),
            gain_db=float(data.get("gain_db", -26.0)),
            crossfade_ms=max(50.0, float(data.get("crossfade_ms", 1800.0))),
            acoustic_profile=str(data.get("acoustic_profile", "tight_booth")).strip().lower(),
        )


@dataclass(frozen=True)
class SilenceWindow:
    """Intentional silence or pre-impact air-pocket mute window."""

    start_ms: float
    end_ms: float
    depth_db: float = -36.0
    fade_ms: float = 12.0
    reason: str = "upstream"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SilenceWindow":
        return cls(
            start_ms=max(0.0, float(data["start_ms"])),
            end_ms=max(0.0, float(data["end_ms"])),
            depth_db=float(data.get("depth_db", -36.0)),
            fade_ms=max(2.0, float(data.get("fade_ms", 12.0))),
            reason=str(data.get("reason", "upstream")),
        )


@dataclass(frozen=True)
class SfxTimeline:
    """Canonical input contract from upstream visual engines."""

    project_id: str
    duration_ms: float
    sample_rate: int = 48000
    seed: int = 42
    events: tuple[TimelineEvent, ...] = ()
    ambience: tuple[AmbienceZone, ...] = ()
    silence_windows: tuple[SilenceWindow, ...] = ()
    narrative_arcs: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SfxTimeline":
        raw_events = data.get("events", [])
        events = tuple(
            sorted(
                (TimelineEvent.from_dict(e, i) for i, e in enumerate(raw_events)),
                key=lambda ev: (ev.time_ms, -ev.intensity, ev.id),
            )
        )
        raw_amb = data.get("ambience", [])
        ambience = tuple(
            sorted((AmbienceZone.from_dict(z) for z in raw_amb), key=lambda z: z.start_ms)
        )
        raw_sil = data.get("silence_windows", [])
        silence_windows = tuple(
            sorted((SilenceWindow.from_dict(w) for w in raw_sil), key=lambda w: w.start_ms)
        )
        raw_arcs = tuple(dict(a) for a in data.get("narrative_arcs", []))
        duration_ms = float(data["duration_ms"])
        if duration_ms <= 0:
            raise ValueError("timeline duration_ms must be > 0")
        return cls(
            project_id=str(data.get("project_id", "untitled")),
            duration_ms=duration_ms,
            sample_rate=int(data.get("sample_rate", 48000)),
            seed=int(data.get("seed", 42)),
            events=events,
            ambience=ambience,
            silence_windows=silence_windows,
            narrative_arcs=raw_arcs,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "SfxTimeline":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass(frozen=True)
class AssetMeta:
    """Metadata for a single indexed SFX WAV file."""

    id: str
    path: str
    category: str
    intensity: int
    duration_ms: float
    peak_offset_ms: float
    freq_band: FreqBand = "mid"
    tail_ms: float = 120.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssetMeta":
        return cls(
            id=str(data["id"]),
            path=str(data["path"]),
            category=str(data["category"]),
            intensity=max(1, min(5, int(data.get("intensity", 3)))),
            duration_ms=float(data["duration_ms"]),
            peak_offset_ms=float(data.get("peak_offset_ms", 0.0)),
            freq_band=str(data.get("freq_band", "mid")),  # type: ignore[arg-type]
            tail_ms=float(data.get("tail_ms", 120.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CueEntry:
    """Audit record for a scheduled and rendered SFX clip."""

    event_id: str
    logical_id: str
    event_type: str
    layer: str
    category: str
    source: str
    freq_band: str
    event_ms: float
    start_ms: float
    peak_ms: float
    end_ms: float
    trim_head_ms: float
    intensity: int
    pitch_st: float
    gain_db: float
    filter_shift: float
    direction: str
    distance: str = "mid"
    acoustic_profile: str = "tight_booth"
    reverb_send_db: float = -12.0
    doppler_ratio: float = 1.0
    act: str = "default"
    motif: str = ""


@dataclass(frozen=True)
class SuppressedEntry:
    """Audit record for an event dropped by cooldown, polyphony caps, or narrative restraint."""

    event_id: str
    event_type: str
    time_ms: float
    intensity: int
    reason: str
    detail: str


@dataclass
class CueSheet:
    """Complete output telemetry emitted alongside sfx_bus.wav and ambience_bus.wav."""

    project_id: str
    seed: int
    sample_rate: int
    duration_ms: float
    voice_carving_mode: str
    reverb_enabled: bool
    spatial_mode: str
    air_pocket_count: int
    sub_mono_correlation: float
    sfx_peak_dbfs: float
    ambience_peak_dbfs: float
    placed_cues: list[CueEntry] = field(default_factory=list)
    suppressed_events: list[SuppressedEntry] = field(default_factory=list)
    ambience_zones: list[dict[str, Any]] = field(default_factory=list)
    silence_windows: list[dict[str, Any]] = field(default_factory=list)
    motif_counts: dict[str, int] = field(default_factory=dict)
    surround_5_1_exported: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "5.1.0",
            "project_id": self.project_id,
            "seed": self.seed,
            "sample_rate": self.sample_rate,
            "duration_ms": round(self.duration_ms, 2),
            "voice_carving_mode": self.voice_carving_mode,
            "reverb_enabled": self.reverb_enabled,
            "spatial_mode": self.spatial_mode,
            "surround_5_1_exported": self.surround_5_1_exported,
            "sub_mono_correlation": self.sub_mono_correlation,
            "air_pocket_count": self.air_pocket_count,
            "sfx_peak_dbfs": round(self.sfx_peak_dbfs, 2),
            "ambience_peak_dbfs": round(self.ambience_peak_dbfs, 2),
            "motif_counts": self.motif_counts,
            "stats": {
                "placed_count": len(self.placed_cues),
                "suppressed_count": len(self.suppressed_events),
                "ambience_zone_count": len(self.ambience_zones),
                "silence_window_count": len(self.silence_windows),
            },
            "placed_cues": [asdict(c) for c in self.placed_cues],
            "suppressed_events": [asdict(s) for s in self.suppressed_events],
            "ambience_zones": self.ambience_zones,
            "silence_windows": self.silence_windows,
        }

    def write_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
