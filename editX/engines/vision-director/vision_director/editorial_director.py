"""Module 8 (Tier 4): Film & Documentary Editorial Grammar, Continuity, J/L-Cuts & Director Critic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Literal, Protocol

import cv2
import numpy as np

from .clip_matcher import score_shot_for_beat
from .schemas import (
    AudioBeatGrid,
    ClipIndex,
    DirectorCutPlan,
    EditorialContinuityMetrics,
    EditorialCutDecision,
    ScriptBeat,
    ShotRecord,
    ShotSizeType,
    VisualBeatEvent,
    WordAlignment,
)

SHOT_SIZE_ORDER: dict[ShotSizeType, int] = {
    "extreme_wide": 0,
    "wide": 1,
    "medium": 2,
    "closeup": 3,
    "extreme_closeup": 4,
}

OPPOSITE_AXIS = {
    "left": "right",
    "right": "left",
}


# =====================================================================
# Color Harmony (Perceptual CIE LAB Delta-E)
# =====================================================================


def _hex_to_lab(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return np.array([50.0, 0.0, 0.0], dtype=np.float32)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    bgr = np.uint8([[[b, g, r]]])
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    return lab


def compute_palette_delta_e(pal_a: list[str], pal_b: list[str]) -> float:
    """Compute perceptual LAB distance between primary dominant colors of two consecutive shots."""
    if not pal_a or not pal_b:
        return 0.0
    lab_a = _hex_to_lab(pal_a[0])
    lab_b = _hex_to_lab(pal_b[0])
    return round(float(np.linalg.norm(lab_a - lab_b)), 2)


# =====================================================================
# Film Grammar Scoring Functions
# =====================================================================


def score_shot_size_progression(
    prev_sizes: list[ShotSizeType],
    cand_size: ShotSizeType,
    beat_index: int,
    total_beats: int,
    mood: str | None = None,
) -> tuple[float, str]:
    """Reward classic documentary shot-size arc (Establish Wide -> Medium -> Intimate Close-Up)."""
    m = (mood or "").lower()
    if beat_index == 0:
        if cand_size in ("extreme_wide", "wide"):
            return 1.0, "Strong establishing wide opener"
        return 0.55, "Non-wide opener"

    if m in ("emotional", "intimate", "dramatic", "reflective", "climax"):
        if cand_size in ("closeup", "extreme_closeup"):
            return 1.0, "Intimate close-up matches emotional beat"
        if cand_size == "medium":
            return 0.72, "Medium framing on emotional beat"
        return 0.40, "Wide shot distances viewer during emotional beat"

    if not prev_sizes:
        return 0.80, "Neutral progression"

    prev = prev_sizes[-1]
    step = abs(SHOT_SIZE_ORDER[cand_size] - SHOT_SIZE_ORDER[prev])
    # Penalize 3 identical shot sizes in a row (stagnant pacing)
    if len(prev_sizes) >= 2 and prev_sizes[-1] == prev_sizes[-2] == cand_size:
        return 0.30, f"Stagnant 3x repeated {cand_size} framing"
    if step == 1:
        return 1.0, f"Clean 1-step progression ({prev} -> {cand_size})"
    if step == 2:
        return 0.88, f"Dynamic 2-step contrast cut ({prev} -> {cand_size})"
    if step == 0:
        return 0.65, f"Matched shot size ({cand_size})"
    return 0.55, f"Large scale jump ({prev} -> {cand_size})"


def score_axis_continuity(
    prev_dir: str | None,
    cand_dir: str,
    prev_size: ShotSizeType | None,
    cand_size: ShotSizeType,
) -> tuple[float, bool, str]:
    """Enforce 180-degree screen-direction continuity across cuts.

    Returns (score_0_1, axis_violation_bool, note).
    """
    if not prev_dir or prev_dir == "static" or cand_dir == "static":
        return 1.0, False, "Clean axis (static/neutral bridge)"
    if prev_dir == cand_dir:
        return 1.0, False, f"Matched screen direction ({cand_dir} -> {cand_dir})"
    if OPPOSITE_AXIS.get(prev_dir) == cand_dir:
        # Close-up reaction shots can legally bridge an axis shift
        if cand_size in ("closeup", "extreme_closeup") or prev_size in ("closeup", "extreme_closeup"):
            return 0.75, False, f"Axis shift ({prev_dir} -> {cand_dir}) buffered by close-up"
        return 0.15, True, f"180-degree axis violation ({prev_dir} -> {cand_dir})"
    return 0.85, False, f"Orthogonal motion transition ({prev_dir} -> {cand_dir})"


def compute_jl_cut_timing(
    beat_idx: int,
    beat: ScriptBeat,
    prev_beat: ScriptBeat | None,
    shot: ShotRecord,
    prev_shot: ShotRecord | None,
    words: list[WordAlignment] | None = None,
) -> tuple[Literal["hard_cut", "j_cut", "l_cut"], float, float, str]:
    """Determine documentary audio-first cut style (J-Cut, L-Cut, or Hard Cut) and audio offsets."""
    if beat_idx == 0 or prev_beat is None or prev_shot is None:
        return "hard_cut", 0.0, 0.0, "Opening beat clean entry"

    mood = (beat.mood or "").lower()
    prev_mood = (prev_beat.mood or "").lower()
    beat_dur = max(0.2, beat.end_sec - beat.start_sec)

    # Check if there is a natural vocal pause right before this beat in words.json
    has_breath_pause = False
    if words:
        before_words = [w for w in words if w.end <= beat.start_sec + 0.05]
        after_words = [w for w in words if w.start >= beat.start_sec - 0.05]
        if before_words and after_words:
            gap = after_words[0].start - before_words[-1].end
            if gap >= 0.25:
                has_breath_pause = True

    # J-Cut: audio leads video when entering an interview/closeup or calm/emotional revelation
    if shot.shot_type == "closeup_speaker" or mood in ("emotional", "intimate", "reflective", "calm"):
        lead = round(min(0.85, beat_dur * 0.25, 0.55 if not has_breath_pause else 0.75), 3)
        return "j_cut", -lead, 0.0, f"J-Cut: audio leads incoming {shot.shot_size} by {lead:.2f}s"

    # L-Cut: previous voice lingers over incoming B-roll / aerial / action cutaway
    if prev_shot.shot_type == "closeup_speaker" or prev_mood in ("emotional", "narrated", "calm"):
        if shot.shot_type in ("aerial_flyover", "action_tracking", "establishing_pan"):
            linger = round(min(0.75, beat_dur * 0.22), 3)
            return "l_cut", 0.0, linger, f"L-Cut: previous dialogue lingers {linger:.2f}s over B-roll"

    # High-energy action transitions stay crisp on-beat hard cuts
    return "hard_cut", 0.0, 0.0, "On-beat hard cut for kinetic energy"


# =====================================================================
# Pluggable Multimodal VLM Director Critic Protocol
# =====================================================================


class DirectorCriticBackend(Protocol):
    def critique_cut_plan(
        self,
        decisions: list[EditorialCutDecision],
        metrics: EditorialContinuityMetrics,
    ) -> tuple[str, list[str]]:
        """Returns (grade, director_notes)."""
        ...


class DeterministicFilmCritic:
    """Offline documentary editorial critic evaluating pacing, axis continuity, color & J/L-cut rhythm."""

    def critique_cut_plan(
        self,
        decisions: list[EditorialCutDecision],
        metrics: EditorialContinuityMetrics,
    ) -> tuple[str, list[str]]:
        notes: list[str] = []
        if metrics.axis_violations > 0:
            notes.append(
                f"Detected {metrics.axis_violations} 180-degree screen-direction flip(s); insert a close-up reaction bridge or flip horizontal orientation."
            )
        else:
            notes.append("180-degree screen-direction axis preserved cleanly across all cuts.")

        if metrics.jl_cut_ratio >= 0.25:
            notes.append(
                f"Audio-first documentary pacing active ({int(metrics.jl_cut_ratio * 100)}% J/L-cuts softening scene transitions)."
            )
        else:
            notes.append("Timeline uses mostly hard cuts; consider J-cuts into speaker reveals for smoother documentary flow.")

        if metrics.mean_color_delta_e > 48.0:
            notes.append(
                f"High cross-cut LAB color jump (mean ΔE={metrics.mean_color_delta_e:.1f}); apply LUT color-matching in render orchestrator."
            )
        else:
            notes.append(f"Cohesive visual palette continuity across cuts (mean ΔE={metrics.mean_color_delta_e:.1f}).")

        if metrics.emotional_holds_applied > 0:
            notes.append(
                f"Held on speaker/reaction for {metrics.emotional_holds_applied} emotional beat(s) instead of literal B-roll chasing."
            )

        composite = (
            0.30 * metrics.narrative_flow_score
            + 0.30 * metrics.continuity_score
            + 0.20 * metrics.color_harmony_score
            + 0.20 * metrics.pacing_rhythm_score
        )
        if composite >= 0.88:
            grade = "A+"
        elif composite >= 0.80:
            grade = "A"
        elif composite >= 0.68:
            grade = "B"
        else:
            grade = "C"
        return grade, notes


class VLMDirectorCriticCallback:
    """Clean hook for Gemini / GPT-4o / Qwen2.5-VL multimodal director review."""

    def __init__(self, callback: Callable[[list[EditorialCutDecision], EditorialContinuityMetrics], tuple[str, list[str]]]) -> None:
        self._cb = callback

    def critique_cut_plan(
        self,
        decisions: list[EditorialCutDecision],
        metrics: EditorialContinuityMetrics,
    ) -> tuple[str, list[str]]:
        return self._cb(decisions, metrics)


# =====================================================================
# Tier-4 Documentary Editorial Director Orchestrator
# =====================================================================


def direct_documentary_timeline(
    clip_index: ClipIndex,
    beats: list[ScriptBeat],
    target_aspect: str = "9:16",
    words: list[WordAlignment] | None = None,
    min_match_score: float = 0.42,
    min_semantic_score: float = 0.18,
    allow_split_screen: bool = True,
    critic: DirectorCriticBackend | None = None,
    audio_grid: AudioBeatGrid | None = None,
    out_path: str | None = None,
) -> DirectorCutPlan:
    """Assemble a Tier-4 documentary edit optimizing semantics + shot-size arc + 180° continuity + color + J/L-cuts."""
    used_shot_ids: set[str] = set()
    last_src: str | None = None
    prev_shot: ShotRecord | None = None
    prev_beat: ScriptBeat | None = None
    prev_sizes: list[ShotSizeType] = []

    decisions: list[EditorialCutDecision] = []
    visual_events: list[VisualBeatEvent] = []

    flow_scores: list[float] = []
    cont_scores: list[float] = []
    color_scores: list[float] = []
    delta_es: list[float] = []
    axis_violations = 0
    jl_count = 0
    emotional_holds = 0
    needs_clip_count = 0

    for idx, beat in enumerate(beats):
        mood = (beat.mood or "").lower()
        is_emotional = mood in ("emotional", "intimate", "reflective", "dramatic")

        # Emotional Hold Check: if previous shot was a speaker close-up and this beat is emotional/reflective,
        # hold on the speaker rather than cutting away to literal B-roll!
        if (
            is_emotional
            and prev_shot is not None
            and prev_shot.shot_type == "closeup_speaker"
            and (prev_shot.duration >= (beat.end_sec - beat.start_sec))
        ):
            emotional_holds += 1
            cut_style: Literal["hard_cut", "j_cut", "l_cut"] = "l_cut"
            jl_count += 1
            decisions.append(
                EditorialCutDecision(
                    id=f"cut_{idx + 1:03d}",
                    beat_id=beat.id,
                    status="MATCHED",
                    src=prev_shot.src,
                    shot_id=prev_shot.shot_id,
                    in_sec=prev_shot.in_sec,
                    out_sec=round(min(prev_shot.out_sec, prev_shot.in_sec + (beat.end_sec - beat.start_sec)), 4),
                    timeline_start_sec=beat.start_sec,
                    timeline_end_sec=beat.end_sec,
                    shot_type=prev_shot.shot_type,
                    shot_size=prev_shot.shot_size,
                    dominant_motion_dir=prev_shot.dominant_motion_dir,
                    dominant_color=prev_shot.dominant_palette[0] if prev_shot.dominant_palette else "#222222",
                    cut_style=cut_style,
                    audio_in_offset_sec=0.0,
                    audio_out_offset_sec=0.45,
                    emotional_hold=True,
                    editorial_score=0.94,
                    semantic_score=0.85,
                    axis_violation=False,
                    color_delta_e=0.0,
                    director_note="Emotional hold: stayed on speaker close-up to preserve intimacy instead of literal B-roll cut.",
                )
            )
            flow_scores.append(1.0)
            cont_scores.append(1.0)
            color_scores.append(1.0)
            delta_es.append(0.0)
            prev_sizes.append(prev_shot.shot_size)
            prev_beat = beat
            continue

        # Score all candidates with Tier-3 semantic formula + Tier-4 film-grammar bonuses
        ranked: list[tuple[ShotRecord, float, float, float, float, float, bool, float, str]] = []
        for shot in clip_index.shots:
            bd, _ = score_shot_for_beat(
                beat=beat,
                shot=shot,
                target_aspect=target_aspect,
                used_shot_ids=used_shot_ids,
                last_src=last_src,
                allow_split_screen=allow_split_screen,
            )
            prog_score, prog_note = score_shot_size_progression(
                prev_sizes, shot.shot_size, idx, len(beats), mood=beat.mood
            )
            axis_score, axis_viol, axis_note = score_axis_continuity(
                prev_shot.dominant_motion_dir if prev_shot else None,
                shot.dominant_motion_dir,
                prev_shot.shot_size if prev_shot else None,
                shot.shot_size,
            )
            de = (
                compute_palette_delta_e(prev_shot.dominant_palette, shot.dominant_palette)
                if prev_shot
                else 0.0
            )
            color_score = float(np.clip(1.0 - de / 120.0, 0.2, 1.0))

            # Tier-4 composite editorial score: 62% semantic/technical + 38% film grammar
            editorial_total = (
                0.62 * bd.total_score
                + 0.16 * prog_score
                + 0.14 * axis_score
                + 0.08 * color_score
            )
            note = f"{prog_note}; {axis_note}"
            ranked.append((shot, editorial_total, bd.total_score, bd.semantic_similarity, prog_score, axis_score, axis_viol, de, note))

        ranked.sort(key=lambda x: (x[1], x[3]), reverse=True)
        beat_dur = max(0.1, beat.end_sec - beat.start_sec)

        if not ranked or ranked[0][2] < min_match_score or ranked[0][3] < min_semantic_score:
            needs_clip_count += 1
            best_sem = ranked[0][3] if ranked else 0.0
            best_ed = ranked[0][1] if ranked else 0.0
            decisions.append(
                EditorialCutDecision(
                    id=f"cut_{idx + 1:03d}",
                    beat_id=beat.id,
                    status="NEEDS_CLIP",
                    timeline_start_sec=beat.start_sec,
                    timeline_end_sec=beat.end_sec,
                    cut_style="hard_cut",
                    editorial_score=round(best_ed, 4),
                    semantic_score=round(best_sem, 4),
                    director_note="Hard mismatch gate triggered: no indexed footage semantically matches this documentary beat.",
                )
            )
            prev_beat = beat
            continue

        best_shot, ed_score, _, sem_score, prog_s, axis_s, axis_viol, de, note = ranked[0]
        used_shot_ids.add(best_shot.shot_id)
        last_src = best_shot.src
        if axis_viol:
            axis_violations += 1

        c_style, a_in, a_out, cut_note = compute_jl_cut_timing(
            idx, beat, prev_beat, best_shot, prev_shot, words=words
        )
        if c_style in ("j_cut", "l_cut"):
            jl_count += 1

        snapped_ms: int | None = None
        cut_start_sec = beat.start_sec
        if idx > 0 and audio_grid and (audio_grid.downbeats_ms or audio_grid.transients_ms):
            anchors = sorted(set(audio_grid.downbeats_ms + audio_grid.transients_ms))
            target_ms = int(round(beat.start_sec * 1000))
            nearest = min(anchors, key=lambda m: abs(m - target_ms))
            if abs(nearest - target_ms) <= 120:
                snapped_ms = nearest
                cut_start_sec = round(nearest / 1000.0, 4)

        room_xfade = audio_grid.room_tone_crossfade_sec if (audio_grid and c_style == "l_cut") else 0.0

        if idx > 0:
            visual_events.append(
                VisualBeatEvent(
                    id=f"evt_edcut_{idx:03d}",
                    type=f"visual.editorial_{c_style}",
                    time_ms=int(round(cut_start_sec * 1000)),
                    intensity=4 if c_style == "hard_cut" else 2,
                    direction="cut",
                )
            )

        decisions.append(
            EditorialCutDecision(
                id=f"cut_{idx + 1:03d}",
                beat_id=beat.id,
                status="MATCHED",
                src=best_shot.src,
                shot_id=best_shot.shot_id,
                in_sec=best_shot.in_sec,
                out_sec=round(min(best_shot.out_sec, best_shot.in_sec + beat_dur), 4),
                timeline_start_sec=cut_start_sec,
                timeline_end_sec=beat.end_sec,
                shot_type=best_shot.shot_type,
                shot_size=best_shot.shot_size,
                dominant_motion_dir=best_shot.dominant_motion_dir,
                dominant_color=best_shot.dominant_palette[0] if best_shot.dominant_palette else "#222222",
                cut_style=c_style,
                audio_in_offset_sec=a_in,
                audio_out_offset_sec=a_out,
                room_tone_crossfade_sec=room_xfade,
                snapped_to_downbeat_ms=snapped_ms,
                emotional_hold=False,
                editorial_score=round(ed_score, 4),
                semantic_score=round(sem_score, 4),
                axis_violation=axis_viol,
                color_delta_e=de,
                director_note=f"{cut_note} | {note}",
            )
        )

        flow_scores.append(prog_s)
        cont_scores.append(axis_s)
        color_scores.append(float(np.clip(1.0 - de / 120.0, 0.2, 1.0)))
        delta_es.append(de)
        prev_sizes.append(best_shot.shot_size)
        prev_shot = best_shot
        prev_beat = beat

    matched_cnt = sum(1 for d in decisions if d.status == "MATCHED")
    jl_ratio = jl_count / max(1, matched_cnt - 1) if matched_cnt > 1 else 0.0
    pacing_score = float(np.clip(0.65 + 0.35 * min(1.0, jl_ratio * 1.6), 0.0, 1.0))

    metrics = EditorialContinuityMetrics(
        narrative_flow_score=round(float(np.mean(flow_scores)) if flow_scores else 0.0, 3),
        continuity_score=round(float(np.mean(cont_scores)) if cont_scores else 0.0, 3),
        color_harmony_score=round(float(np.mean(color_scores)) if color_scores else 0.0, 3),
        pacing_rhythm_score=round(pacing_score, 3),
        mean_color_delta_e=round(float(np.mean(delta_es)) if delta_es else 0.0, 2),
        axis_violations=axis_violations,
        jl_cut_ratio=round(jl_ratio, 3),
        emotional_holds_applied=emotional_holds,
    )

    film_critic = critic or DeterministicFilmCritic()
    grade, notes = film_critic.critique_cut_plan(decisions, metrics)

    plan = DirectorCutPlan(
        target_aspect=target_aspect,
        director_grade=grade,  # type: ignore[arg-type]
        metrics=metrics,
        decisions=decisions,
        visual_events=visual_events,
        director_notes=notes,
        needs_clip_count=needs_clip_count,
    )
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(plan.model_dump(), indent=2), encoding="utf-8")
    return plan
