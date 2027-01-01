"""Tier 4 Narrative Arc & Motif Conductor: macro-density restraint and dynamic contrast."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NarrativeArc:
    """Act-level tension and restraint directive."""

    start_ms: float
    end_ms: float
    act: str = "build"
    tension: float = 0.65  # 0.0 (intimate silence) .. 1.0 (full climax)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NarrativeArc":
        return cls(
            start_ms=max(0.0, float(data["start_ms"])),
            end_ms=max(0.0, float(data["end_ms"])),
            act=str(data.get("act", "build")).strip().lower(),
            tension=max(0.0, min(1.0, float(data.get("tension", 0.65)))),
        )


@dataclass(frozen=True)
class ConductorDecision:
    allow: bool
    gain_trim_db: float
    act: str
    tension: float
    reason: str = ""


class NarrativeConductor:
    """Governs whole-film restraint, dynamic range (LRA), and recurring motif tracking."""

    def __init__(self, arcs: tuple[NarrativeArc, ...] = ()) -> None:
        self.arcs = tuple(sorted(arcs, key=lambda a: a.start_ms))
        self.motif_counts: dict[str, int] = {}

    def _arc_at(self, time_ms: float) -> NarrativeArc | None:
        for a in self.arcs:
            if a.start_ms <= time_ms <= a.end_ms:
                return a
        return None

    def evaluate(
        self,
        time_ms: float,
        polyphony_group: str,
        intensity: int,
        motif: str = "",
    ) -> ConductorDecision:
        if motif:
            self.motif_counts[motif] = self.motif_counts.get(motif, 0) + 1

        arc = self._arc_at(time_ms)
        if arc is None:
            return ConductorDecision(allow=True, gain_trim_db=0.0, act="default", tension=0.65)

        # In intimate/quiet dialogue acts (tension < 0.35), suppress non-essential clutter
        if arc.tension < 0.35 and polyphony_group in ("motion", "fx", "ui") and intensity <= 3 and not motif:
            return ConductorDecision(
                allow=False,
                gain_trim_db=0.0,
                act=arc.act,
                tension=arc.tension,
                reason=f"act='{arc.act}' tension={arc.tension:.2f} suppresses low-priority {polyphony_group}",
            )

        # Smooth dynamic contrast curve: -3.5 dB at tension 0.0 -> +1.5 dB at tension 1.0
        gain_trim_db = round(-3.5 + 5.0 * arc.tension, 2)
        return ConductorDecision(
            allow=True,
            gain_trim_db=gain_trim_db,
            act=arc.act,
            tension=arc.tension,
        )
