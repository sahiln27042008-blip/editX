"""Deterministic anti-repetition selector with round-robin rotation and micro-variation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib

import numpy as np

from .library import SfxLibrary
from .schema import AssetMeta


@dataclass(frozen=True)
class SelectionResult:
    """Resolved asset (or procedural fallback) plus deterministic micro-variations."""

    asset: AssetMeta | None
    procedural_recipe: str | None
    pitch_st: float
    gain_jitter_db: float
    filter_shift: float
    rng_seed: int


def deterministic_seed(project_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{project_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


class AntiRepetitionSelector:
    """Rotates sibling assets so the same file never triggers twice in a row."""

    def __init__(self, library: SfxLibrary, project_seed: int = 42) -> None:
        self.library = library
        self.project_seed = project_seed
        self._last_used: dict[str, str] = {}
        self._round_robin_bags: dict[str, deque[str]] = {}

    def select(
        self,
        category: str,
        intensity: int,
        event_id: str,
        layer_name: str,
    ) -> SelectionResult:
        seed = deterministic_seed(self.project_seed, f"{event_id}:{layer_name}:{category}")
        rng = np.random.default_rng(seed)

        # Micro-variation bounds: pitch +/-1.5 st, gain +/-1.5 dB, filter shift +/-10%
        pitch_st = float(np.round(rng.uniform(-1.5, 1.5), 3))
        gain_jitter_db = float(np.round(rng.uniform(-1.5, 1.5), 3))
        filter_shift = float(np.round(rng.uniform(0.90, 1.10), 3))

        candidates = self.library.candidates(category, intensity)
        if not candidates:
            return SelectionResult(
                asset=None,
                procedural_recipe=category,
                pitch_st=pitch_st,
                gain_jitter_db=gain_jitter_db,
                filter_shift=filter_shift,
                rng_seed=seed,
            )

        chosen = self._pick_non_repeating(category, candidates, rng)
        return SelectionResult(
            asset=chosen,
            procedural_recipe=None,
            pitch_st=pitch_st,
            gain_jitter_db=gain_jitter_db,
            filter_shift=filter_shift,
            rng_seed=seed,
        )

    def _pick_non_repeating(
        self, category: str, candidates: list[AssetMeta], rng: np.random.Generator
    ) -> AssetMeta:
        by_id = {c.id: c for c in candidates}
        if len(candidates) == 1:
            only = candidates[0]
            self._last_used[category] = only.id
            return only

        bag = self._round_robin_bags.get(category)
        # Refill bag if empty or no remaining valid candidates
        if not bag or not any(cid in by_id for cid in bag):
            ids = list(by_id.keys())
            rng.shuffle(ids)
            last = self._last_used.get(category)
            # Guarantee no back-to-back repeat across bag boundary
            if last is not None and ids[0] == last:
                ids.append(ids.pop(0))
            bag = deque(ids)
            self._round_robin_bags[category] = bag

        picked_id = None
        while bag:
            cand_id = bag.popleft()
            if cand_id in by_id:
                picked_id = cand_id
                break

        if picked_id is None:
            picked_id = candidates[0].id

        self._last_used[category] = picked_id
        return by_id[picked_id]
