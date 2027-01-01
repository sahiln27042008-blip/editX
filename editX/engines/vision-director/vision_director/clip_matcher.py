"""Module 2 (Tier 3): Dense Vector + Concept Audio-Visual Semantic Alignment Engine."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import numpy as np

from .schemas import (
    ClipIndex,
    MatchedTimeline,
    MatchedTrack,
    RejectedCandidate,
    ScoreBreakdown,
    ScriptBeat,
    ShotRecord,
    WordAlignment,
)
from .shot_indexer import deterministic_dense_embedding

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "from", "by", "as", "is", "are", "was", "were", "be", "been", "this", "that",
    "it", "its", "we", "they", "you", "our", "their", "into", "over", "under",
    "out", "up", "down", "here", "there", "now", "then", "just", "very", "about",
}

CONCEPT_SYNONYMS: dict[str, set[str]] = {
    "flyover": {"aerial_flyover", "aerial", "drone", "flyover", "overview", "panoramic", "wide", "establishing"},
    "aerial": {"aerial_flyover", "aerial", "drone", "flyover", "overview", "panoramic"},
    "drone": {"aerial_flyover", "aerial", "drone", "flyover", "overview"},
    "stadium": {"stadium", "field", "pitch", "aerial_flyover", "establishing"},
    "overview": {"aerial_flyover", "overview", "establishing", "wide", "panoramic"},
    "running": {"running", "sprint", "action", "handheld_action", "players", "fast", "dynamic", "action_tracking"},
    "players": {"players", "people", "athletes", "person", "action_tracking", "sports_field_action"},
    "sprint": {"running", "sprint", "fast", "action", "handheld_action"},
    "action": {"action", "handheld_action", "dynamic", "fast", "energetic", "action_tracking"},
    "football": {"football", "soccer", "pitch", "field", "players", "sports_ball"},
    "soccer": {"football", "soccer", "pitch", "field", "players", "sports_ball"},
    "interview": {"closeup_speaker", "portrait_interview", "speaker", "face", "talking", "steady"},
    "speaker": {"closeup_speaker", "speaker", "face", "talking", "closeup"},
    "talking": {"closeup_speaker", "speaker", "face", "talking"},
    "calm": {"static", "steady", "calm", "aerial_flyover", "establishing"},
    "pan": {"pan", "pan_left", "pan_right", "establishing_pan", "sweep"},
    "zoom": {"zoom", "dramatic_zoom", "focus", "reveal"},
}

CONTRADICTIONS: dict[str, set[str]] = {
    "flyover": {"handheld_action", "action_tracking", "closeup_speaker"},
    "aerial": {"handheld_action", "action_tracking", "closeup_speaker"},
    "drone": {"handheld_action", "action_tracking", "closeup_speaker"},
    "interview": {"aerial_flyover", "handheld_action"},
    "running": {"static_medium", "closeup_speaker"},
}


def _tokenize(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9_]+", text.lower())
    return {t for t in raw if len(t) >= 2 and t not in STOPWORDS}


def _expand_concepts(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for t in tokens:
        if t in CONCEPT_SYNONYMS:
            expanded.update(CONCEPT_SYNONYMS[t])
    return expanded


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-8:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, 0.0, 1.0))


def beats_from_words(words: list[WordAlignment], max_beat_sec: float = 4.0) -> list[ScriptBeat]:
    """Group word-level alignments into natural script beats when beats.json is omitted."""
    if not words:
        return []
    beats: list[ScriptBeat] = []
    buf: list[WordAlignment] = []
    for w in words:
        buf.append(w)
        dur = buf[-1].end - buf[0].start
        ends_sentence = w.word.strip().endswith((".", "!", "?", ";"))
        if ends_sentence or dur >= max_beat_sec:
            beats.append(
                ScriptBeat(
                    id=f"beat_{len(beats) + 1:03d}",
                    start_sec=round(buf[0].start, 4),
                    end_sec=round(buf[-1].end, 4),
                    text=" ".join(x.word for x in buf),
                )
            )
            buf = []
    if buf:
        beats.append(
            ScriptBeat(
                id=f"beat_{len(beats) + 1:03d}",
                start_sec=round(buf[0].start, 4),
                end_sec=round(buf[-1].end, 4),
                text=" ".join(x.word for x in buf),
            )
        )
    return beats


def score_shot_for_beat(
    beat: ScriptBeat,
    shot: ShotRecord,
    target_aspect: str,
    used_shot_ids: set[str],
    last_src: str | None,
    allow_split_screen: bool = True,
    weights: dict[str, float] | None = None,
    text_embedder: Callable[[str], list[float]] | None = None,
) -> tuple[ScoreBreakdown, str]:
    """Tier-3 5-factor scoring formula blending dense vector cosine + concept recall."""
    w = weights or {
        "semantic": 0.45,
        "energy": 0.20,
        "duration": 0.15,
        "diversity": 0.10,
        "reframe": 0.10,
    }

    beat_tokens = _tokenize(beat.text) | {k.lower() for k in beat.keywords}
    if beat.required_shot_type:
        beat_tokens |= _tokenize(beat.required_shot_type)
    expanded_beat = _expand_concepts(beat_tokens)

    shot_tokens = (
        _tokenize(shot.semantic_caption)
        | _tokenize(shot.shot_type)
        | _tokenize(shot.scene_setting)
        | {t.lower() for t in shot.action_tags}
        | {shot.camera_motion.lower(), shot.shot_size.lower()}
    )

    # Dense vector cosine similarity (works with SigLIP 512/768-dim or offline 128-dim embeddings)
    dense_cos = 0.0
    if shot.embedding:
        embed_fn = text_embedder or (lambda txt: deterministic_dense_embedding(txt, dim=len(shot.embedding)))
        query_text = " ".join(sorted(expanded_beat)) if expanded_beat else beat.text
        beat_vec = embed_fn(query_text)
        dense_cos = _cosine(beat_vec, shot.embedding)

    if not beat_tokens:
        semantic_sim = 0.0
    else:
        direct_hits = len(beat_tokens & shot_tokens)
        expanded_hits = len(expanded_beat & shot_tokens)
        recall_direct = direct_hits / max(1, len(beat_tokens))
        recall_expanded = expanded_hits / max(1, min(len(expanded_beat), 8))
        lexical_sim = min(1.0, 0.55 * recall_direct + 0.45 * recall_expanded)

        # Blend dense cosine with concept recall (dense vector carries higher weight when real SigLIP is active)
        if len(shot.embedding) > 128:
            semantic_sim = 0.65 * dense_cos + 0.35 * lexical_sim
        else:
            semantic_sim = 0.75 * lexical_sim + 0.25 * dense_cos

        contradiction_hit = False
        for bt in beat_tokens:
            bad = CONTRADICTIONS.get(bt)
            if bad and (shot.camera_motion in bad or shot.shot_type in bad):
                contradiction_hit = True
                break
        if contradiction_hit:
            semantic_sim *= 0.25

    # 2. Shot-type, shot-size & motion-energy compatibility
    mood = (beat.mood or "").lower()
    req = (beat.required_shot_type or "").lower()
    if req:
        energy_compat = 1.0 if (req in shot.shot_type.lower() or req in shot.camera_motion.lower()) else 0.25
    elif mood in ("calm", "cinematic", "establishing", "slow", "narrated"):
        energy_compat = 1.0 - min(1.0, abs(shot.motion_energy - 0.22) * 1.4)
    elif mood in ("intense", "hype", "fast", "action", "energetic"):
        energy_compat = 1.0 - min(1.0, abs(shot.motion_energy - 0.72) * 1.4)
    else:
        if beat_tokens & {"flyover", "aerial", "calm", "overview", "stadium", "wide"}:
            energy_compat = 1.0 if shot.camera_motion in ("aerial_flyover", "pan_left", "pan_right", "static") else 0.30
        elif beat_tokens & {"running", "sprint", "fast", "action", "clash", "goal", "chase"}:
            energy_compat = 1.0 if shot.motion_energy >= 0.25 or shot.camera_motion == "handheld_action" else 0.35
        else:
            energy_compat = 0.65

    if beat.required_shot_size and beat.required_shot_size == shot.shot_size:
        energy_compat = min(1.0, energy_compat + 0.15)

    # 3. Duration fit
    beat_dur = max(0.1, beat.end_sec - beat.start_sec)
    duration_fit = 1.0 if shot.duration >= beat_dur else max(0.0, shot.duration / beat_dur)

    # 4. Diversity / anti-repetition
    if shot.shot_id in used_shot_ids:
        diversity = 0.0
    elif last_src is not None and shot.src == last_src:
        diversity = 0.25
    else:
        diversity = 1.0

    # 5. Reframe safety
    is_vertical_target = target_aspect.strip() in ("9:16", "4:5", "2:3")
    if is_vertical_target and shot.aspect_ratio > 1.2:
        total_subj = shot.subject_counts.get("person", 0) + shot.subject_counts.get("face", 0)
        if total_subj >= 2 and shot.max_horizontal_spread_frac > 0.45:
            reframe_safety = 0.75 if allow_split_screen else 0.30
        else:
            reframe_safety = 0.95
    else:
        reframe_safety = 1.0

    total = (
        w["semantic"] * semantic_sim
        + w["energy"] * energy_compat
        + w["duration"] * duration_fit
        + w["diversity"] * diversity
        + w["reframe"] * reframe_safety
    )

    reason = (
        f"semantic={semantic_sim:.2f} (vec={dense_cos:.2f}), energy={energy_compat:.2f}, "
        f"dur={duration_fit:.2f}, div={diversity:.2f}, reframe={reframe_safety:.2f}"
    )
    return (
        ScoreBreakdown(
            semantic_similarity=round(semantic_sim, 4),
            dense_vector_cosine=round(dense_cos, 4),
            shot_energy_compatibility=round(energy_compat, 4),
            duration_fit=round(duration_fit, 4),
            diversity_score=round(diversity, 4),
            reframe_safety=round(reframe_safety, 4),
            total_score=round(total, 4),
        ),
        reason,
    )


def match_clips_to_script(
    clip_index: ClipIndex,
    beats: list[ScriptBeat],
    target_aspect: str = "9:16",
    min_match_score: float = 0.45,
    min_semantic_score: float = 0.22,
    allow_split_screen: bool = True,
    out_path: str | None = None,
    text_embedder: Callable[[str], list[float]] | None = None,
) -> MatchedTimeline:
    """Align indexed atomic shots to script beats with a hard mismatch rejection gate."""
    used_shot_ids: set[str] = set()
    last_src: str | None = None
    tracks: list[MatchedTrack] = []
    needs_clip_count = 0

    for idx, beat in enumerate(beats):
        scored: list[tuple[ShotRecord, ScoreBreakdown, str]] = []
        for shot in clip_index.shots:
            bd, rsn = score_shot_for_beat(
                beat=beat,
                shot=shot,
                target_aspect=target_aspect,
                used_shot_ids=used_shot_ids,
                last_src=last_src,
                allow_split_screen=allow_split_screen,
                text_embedder=text_embedder,
            )
            scored.append((shot, bd, rsn))

        scored.sort(key=lambda item: (item[1].total_score, item[1].semantic_similarity), reverse=True)
        beat_dur = max(0.1, beat.end_sec - beat.start_sec)

        if not scored:
            needs_clip_count += 1
            tracks.append(
                MatchedTrack(
                    id=f"track_{idx + 1:03d}",
                    beat_id=beat.id,
                    status="NEEDS_CLIP",
                    timeline_start_sec=beat.start_sec,
                    timeline_end_sec=beat.end_sec,
                    match_score=0.0,
                    reason="No indexed shots available in clip_index.json.",
                )
            )
            continue

        best_shot, best_bd, best_rsn = scored[0]
        passes_gate = (
            best_bd.total_score >= min_match_score
            and best_bd.semantic_similarity >= min_semantic_score
        )

        if passes_gate:
            used_shot_ids.add(best_shot.shot_id)
            last_src = best_shot.src
            clip_out = round(min(best_shot.out_sec, best_shot.in_sec + beat_dur), 4)
            tracks.append(
                MatchedTrack(
                    id=f"track_{idx + 1:03d}",
                    beat_id=beat.id,
                    status="MATCHED",
                    src=best_shot.src,
                    shot_id=best_shot.shot_id,
                    in_sec=best_shot.in_sec,
                    out_sec=clip_out,
                    timeline_start_sec=beat.start_sec,
                    timeline_end_sec=beat.end_sec,
                    match_score=best_bd.total_score,
                    shot_type=best_shot.shot_type,
                    shot_size=best_shot.shot_size,
                    score_breakdown=best_bd,
                    reason=f"Matched {best_shot.shot_id} ({best_rsn})",
                )
            )
        else:
            needs_clip_count += 1
            rejected = [
                RejectedCandidate(
                    shot_id=s.shot_id,
                    src=s.src,
                    total_score=bd.total_score,
                    semantic_similarity=bd.semantic_similarity,
                    reason=f"Below threshold ({rsn})",
                )
                for s, bd, rsn in scored[:3]
            ]
            tracks.append(
                MatchedTrack(
                    id=f"track_{idx + 1:03d}",
                    beat_id=beat.id,
                    status="NEEDS_CLIP",
                    timeline_start_sec=beat.start_sec,
                    timeline_end_sec=beat.end_sec,
                    match_score=best_bd.total_score,
                    score_breakdown=best_bd,
                    rejected_candidates=rejected,
                    reason=(
                        f"Best candidate '{best_shot.shot_id}' scored total={best_bd.total_score:.2f} "
                        f"(min {min_match_score:.2f}), semantic={best_bd.semantic_similarity:.2f} "
                        f"(min {min_semantic_score:.2f}). Refusing to force mismatched footage."
                    ),
                )
            )

    timeline = MatchedTimeline(
        target_aspect=target_aspect,
        min_match_score=min_match_score,
        base_tracks=tracks,
        pip_tracks=[],
        needs_clip_count=needs_clip_count,
    )
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(timeline.model_dump(), indent=2), encoding="utf-8")
    return timeline
