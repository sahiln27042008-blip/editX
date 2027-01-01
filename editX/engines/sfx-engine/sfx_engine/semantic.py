"""Tier 3 Semantic SFX Library Retriever (lexical-acoustic built-in + pluggable CLAP hook)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

from .schema import AssetMeta

_STOP_WORDS = frozenset({"a", "an", "the", "of", "in", "on", "to", "for", "with", "and", "or", "at", "by"})


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOP_WORDS]


# Domain synonym expansion so natural-language VLM queries map cleanly to SFX categories
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "whoosh": ("whip", "swipe", "pass", "wind", "air", "pan", "transition", "fast"),
    "impact": ("hit", "slam", "boom", "punch", "drop", "thump", "crash", "heavy", "zoom"),
    "sub_drop": ("sub", "bass", "deep", "low", "boom", "rumble", "cinematic"),
    "riser": ("swell", "build", "tension", "rise", "reveal", "crescendo", "approach"),
    "glitch": ("stutter", "crt", "static", "digital", "buzz", "error", "corrupt", "flash"),
    "ui_tick": ("tick", "typewriter", "key", "tap", "subtle", "text", "char"),
    "ui_click": ("click", "snap", "button", "mechanical", "pop", "reveal"),
    "marker_swipe": ("marker", "highlighter", "pen", "paper", "scrape", "brush", "write"),
    "redaction_stamp": ("stamp", "redact", "thud", "ink", "rubber", "mute", "heavy", "document"),
    "heartbeat": ("heart", "pulse", "throb", "tension", "chest", "lub"),
}

_WORD_TO_CATEGORY: dict[str, str] = {}
for _cat, _words in _SYNONYMS.items():
    _WORD_TO_CATEGORY[_cat] = _cat
    for _w in _words:
        _WORD_TO_CATEGORY.setdefault(_w, _cat)


def infer_category_from_query(query: str) -> str | None:
    """Map a free-text VLM description to the closest canonical SFX category."""
    tokens = _tokenize(query)
    if not tokens:
        return None
    scores: dict[str, float] = {}
    for tok in tokens:
        if tok in _WORD_TO_CATEGORY:
            cat = _WORD_TO_CATEGORY[tok]
            scores[cat] = scores.get(cat, 0.0) + 1.0
        for cat, words in _SYNONYMS.items():
            if tok in words:
                scores[cat] = scores.get(cat, 0.0) + 0.6
    if not scores:
        return None
    return max(scores.items(), key=lambda kv: kv[1])[0]


@dataclass(frozen=True)
class SemanticMatch:
    asset: AssetMeta
    score: float
    backend: str


class SemanticIndex:
    """Hybrid semantic search over indexed SFX assets.

    Uses a deterministic zero-dependency TF-IDF + acoustic-descriptor scorer by default.
    Accepts optional precomputed CLAP embeddings (`embedding` list in index.json) when available.
    """

    def __init__(self, assets: list[AssetMeta], embeddings: dict[str, list[float]] | None = None) -> None:
        self.assets = list(assets)
        self.embeddings = embeddings or {}
        self._docs: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._build_lexical_index()

    def _asset_text(self, meta: AssetMeta) -> str:
        syn = " ".join(_SYNONYMS.get(meta.category, ()))
        return f"{meta.id.replace('_', ' ')} {meta.category.replace('_', ' ')} {meta.freq_band} intensity_{meta.intensity} {syn}"

    def _build_lexical_index(self) -> None:
        df: dict[str, int] = {}
        raw_tfs: list[dict[str, float]] = []
        for meta in self.assets:
            toks = _tokenize(self._asset_text(meta))
            tf: dict[str, float] = {}
            for t in toks:
                tf[t] = tf.get(t, 0.0) + 1.0
            for t in tf:
                df[t] = df.get(t, 0) + 1
            raw_tfs.append(tf)

        n_docs = max(1, len(self.assets))
        self._idf = {t: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for t, c in df.items()}
        self._docs = []
        for tf in raw_tfs:
            vec = {t: w * self._idf[t] for t, w in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) + 1e-9
            self._docs.append({t: v / norm for t, v in vec.items()})

    def search(
        self,
        query: str,
        target_intensity: int = 3,
        query_embedding: list[float] | None = None,
        min_score: float = 0.22,
        top_k: int = 5,
    ) -> list[SemanticMatch]:
        if not self.assets:
            return []

        results: list[SemanticMatch] = []
        if query_embedding is not None and self.embeddings:
            q_vec = np.asarray(query_embedding, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec)) + 1e-9
            for meta in self.assets:
                emb = self.embeddings.get(meta.id)
                if emb is None:
                    continue
                d_vec = np.asarray(emb, dtype=np.float32)
                sim = float(np.dot(q_vec, d_vec) / (q_norm * (float(np.linalg.norm(d_vec)) + 1e-9)))
                int_bonus = 0.06 if abs(meta.intensity - target_intensity) <= 1 else 0.0
                score = sim + int_bonus
                if score >= min_score:
                    results.append(SemanticMatch(asset=meta, score=round(score, 4), backend="clap"))
            results.sort(key=lambda m: -m.score)
            return results[:top_k]

        q_toks = _tokenize(query)
        if not q_toks:
            return []
        q_tf: dict[str, float] = {}
        for t in q_toks:
            q_tf[t] = q_tf.get(t, 0.0) + 1.0
        q_vec_lex = {t: w * self._idf.get(t, 1.0) for t, w in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec_lex.values())) + 1e-9
        q_vec_lex = {t: v / q_norm for t, v in q_vec_lex.items()}

        inferred_cat = infer_category_from_query(query)
        for meta, d_vec in zip(self.assets, self._docs):
            sim = sum(v * d_vec.get(t, 0.0) for t, v in q_vec_lex.items())
            if inferred_cat and meta.category == inferred_cat:
                sim += 0.18
            if abs(meta.intensity - target_intensity) <= 1:
                sim += 0.05
            if sim >= min_score:
                results.append(SemanticMatch(asset=meta, score=round(sim, 4), backend="lexical_acoustic"))

        results.sort(key=lambda m: -m.score)
        return results[:top_k]
