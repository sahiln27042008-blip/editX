"""Script-to-visual query expander for editX vision-director.

Translates narration, slang, and sports commentary into literal physical visual
queries + explicit negative filters (`must_not_contain[]`) + `min_energy`.
Uses a single batched Gemini call when `GEMINI_API_KEY` is set, with a
deterministic rule-based fallback for offline/CI runs.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExpandedQuery:
    beat_id: str
    original_text: str
    duration_sec: float
    visual_query: str
    must_not_contain: list[str]
    min_energy: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_FOOTBALL_RULES: list[tuple[list[str], str, list[str], int]] = [
    (
        ["sky-over", "sky over", "lofted", "chip", "lob", "aerial pass"],
        "high lofted aerial pass chip ball flying over defenders",
        ["waiting", "exercising", "gym", "exhausted", "celebrating"],
        4,
    ),
    (
        ["penalty save", "goalkeeper save", "keeper save", "diving save"],
        "goalkeeper diving penalty save blocking shot on goal",
        ["waiting", "exercising", "gym", "celebrating"],
        4,
    ),
    (
        ["sprint", "burst", "pace", "counter", "run past"],
        "footballer sprinting full speed dribbling ball past defenders",
        ["waiting", "exhausted", "resting", "gym"],
        4,
    ),
    (
        ["celebrat", "roar", "crowd goes wild", "fans cheer", "knees slide"],
        "football player celebrating goal crowd cheering arms raised",
        ["waiting", "exercising", "gym", "exhausted"],
        4,
    ),
    (
        ["shot", "strike", "volley", "goal", "finish", "rocket"],
        "footballer striking powerful shot on goal ball flying into net",
        ["waiting", "exercising", "gym", "exhausted"],
        4,
    ),
    (
        ["tackle", "clearance", "block", "intercept"],
        "defender sliding tackle clearing ball aggressively",
        ["waiting", "celebrating", "gym"],
        4,
    ),
]

_DOCUMENTARY_RULES: list[tuple[list[str], str, list[str], int]] = [
    (
        ["collapse", "crash", "plummet", "meltdown"],
        "red stock market chart crashing trading floor panic",
        ["smiling", "celebrating", "nature"],
        3,
    ),
    (
        ["money", "billion", "wealth", "empire", "revenue"],
        "luxury financial skyscraper skyline night cash currency",
        ["gym", "exhausted"],
        2,
    ),
    (
        ["secret", "classified", "leaked", "conspiracy"],
        "dark redacted documents folder spotlight investigation desk",
        ["smiling", "celebrating", "beach"],
        2,
    ),
]


def _rule_expand_beat(beat: dict[str, Any], domain: str) -> ExpandedQuery:
    bid = str(beat.get("beat_id") or beat.get("id") or "beat")
    text = str(beat.get("text") or beat.get("narration") or "").strip()
    dur = float(beat.get("duration_sec") or beat.get("duration") or 3.0)
    low = text.lower()

    rules = _FOOTBALL_RULES if domain == "football" else (_DOCUMENTARY_RULES if domain == "documentary" else _FOOTBALL_RULES + _DOCUMENTARY_RULES)
    for needles, vq, bans, min_e in rules:
        if any(n in low for n in needles):
            return ExpandedQuery(
                beat_id=bid,
                original_text=text,
                duration_sec=dur,
                visual_query=vq,
                must_not_contain=list(bans),
                min_energy=min_e,
            )

    default_bans = ["waiting", "exercising", "gym"] if domain == "football" else []
    return ExpandedQuery(
        beat_id=bid,
        original_text=text,
        duration_sec=dur,
        visual_query=text,
        must_not_contain=default_bans,
        min_energy=2,
    )


def _gemini_expand_beats(
    beats: list[dict[str, Any]],
    domain: str,
    api_key: str,
    model: str | None = None,
) -> list[ExpandedQuery] | None:
    model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    compact = [
        {
            "beat_id": str(b.get("beat_id") or b.get("id") or f"b{i}"),
            "text": str(b.get("text") or b.get("narration") or ""),
            "duration_sec": float(b.get("duration_sec") or b.get("duration") or 3.0),
        }
        for i, b in enumerate(beats)
    ]
    prompt = (
        f"You are translating narration beats (domain='{domain}') into literal physical video search queries. "
        "Return ONLY a JSON array matching input order with keys: beat_id, visual_query (literal visible action, "
        "no slang/metaphor), must_not_contain (array of snake_case/single-word actions that would ruin the shot), "
        "min_energy (int 1-5).\nInput:\n"
        + json.dumps(compact)
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        rows = json.loads(body["candidates"][0]["content"]["parts"][0]["text"])
        if not isinstance(rows, list) or len(rows) != len(compact):
            return None
        out: list[ExpandedQuery] = []
        for orig, row in zip(compact, rows):
            out.append(
                ExpandedQuery(
                    beat_id=orig["beat_id"],
                    original_text=orig["text"],
                    duration_sec=orig["duration_sec"],
                    visual_query=str(row.get("visual_query") or orig["text"]).strip(),
                    must_not_contain=[str(x).strip().lower() for x in (row.get("must_not_contain") or [])],
                    min_energy=max(1, min(5, int(row.get("min_energy", 2)))),
                )
            )
        return out
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None


def rewrite_script_queries(
    beats: list[dict[str, Any]],
    *,
    domain: str = "general",
    use_llm: bool = True,
) -> list[ExpandedQuery]:
    """Expand an entire script's beats into literal visual queries in one batched call."""
    if not beats:
        return []
    api_key = os.environ.get("GEMINI_API_KEY", "").strip() if use_llm else ""
    if api_key:
        res = _gemini_expand_beats(beats, domain, api_key)
        if res is not None:
            return res
    return [_rule_expand_beat(b, domain) for b in beats]
