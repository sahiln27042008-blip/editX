"""Peak-aligned scheduler (Tier 4): 3D spatializer, Doppler, narrative conductor, and air pockets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .cascade import HybridSoundCascade
from .conductor import NarrativeArc, NarrativeConductor
from .dsp import (
    apply_directional_pan,
    apply_distance_air_rolloff,
    apply_filter_shift,
    db_to_linear,
    pitch_shift_resample,
)
from .generators import synthesize_procedural
from .library import SfxLibrary
from .registry import EventRegistry
from .reverb import DISTANCE_REVERB_SEND_DB
from .schema import AmbienceZone, CueEntry, SfxTimeline, SilenceWindow, SuppressedEntry
from .selector import AntiRepetitionSelector
from .spatial import apply_doppler_shift, render_binaural_3d, trajectory_from_direction


@dataclass
class ScheduledClip:
    audio: np.ndarray
    start_sample: int
    cue: CueEntry


@dataclass
class ScheduleResult:
    clips: list[ScheduledClip]
    suppressed: list[SuppressedEntry]
    air_pockets: list[SilenceWindow]
    spatial_objects: list[dict[str, Any]]
    motif_counts: dict[str, int]


def _resolve_acoustic_profile(time_ms: float, ambience_zones: tuple[AmbienceZone, ...]) -> str:
    for z in ambience_zones:
        if z.start_ms <= time_ms <= z.end_ms:
            return z.acoustic_profile
    return ambience_zones[0].acoustic_profile if ambience_zones else "tight_booth"


def schedule_timeline(
    timeline: SfxTimeline,
    registry: EventRegistry,
    library: SfxLibrary,
    enable_air_pockets: bool = True,
    cascade: HybridSoundCascade | None = None,
    spatial_mode: str = "binaural_3d",
) -> ScheduleResult:
    sr = timeline.sample_rate
    selector = AntiRepetitionSelector(library=library, project_seed=timeline.seed)
    arcs = tuple(NarrativeArc.from_dict(a) for a in timeline.narrative_arcs)
    conductor = NarrativeConductor(arcs=arcs)

    last_trigger_by_type: dict[str, float] = {}
    active_windows: dict[str, list[tuple[float, float, str]]] = {}

    clips: list[ScheduledClip] = []
    suppressed: list[SuppressedEntry] = []
    air_pockets: list[SilenceWindow] = list(timeline.silence_windows)
    spatial_objects: list[dict[str, Any]] = []

    for ev in timeline.events:
        if ev.time_ms < 0.0 or ev.time_ms > timeline.duration_ms:
            suppressed.append(
                SuppressedEntry(
                    event_id=ev.id,
                    event_type=ev.type,
                    time_ms=ev.time_ms,
                    intensity=ev.intensity,
                    reason="out_of_bounds",
                    detail=f"time_ms={ev.time_ms} outside [0, {timeline.duration_ms}]",
                )
            )
            continue

        rule = registry.resolve(ev.type)

        # Tier 4 Narrative Arc Restraint check
        decision = conductor.evaluate(ev.time_ms, rule.polyphony_group, ev.intensity, motif=ev.motif)
        if not decision.allow:
            suppressed.append(
                SuppressedEntry(
                    event_id=ev.id,
                    event_type=ev.type,
                    time_ms=ev.time_ms,
                    intensity=ev.intensity,
                    reason="narrative_restraint",
                    detail=decision.reason,
                )
            )
            continue

        # 1. Per-event-type cooldown check
        prev_t = last_trigger_by_type.get(ev.type)
        if prev_t is not None and (ev.time_ms - prev_t) < rule.cooldown_ms:
            suppressed.append(
                SuppressedEntry(
                    event_id=ev.id,
                    event_type=ev.type,
                    time_ms=ev.time_ms,
                    intensity=ev.intensity,
                    reason="cooldown",
                    detail=f"dt={ev.time_ms - prev_t:.1f}ms < cooldown={rule.cooldown_ms:.1f}ms",
                )
            )
            continue

        # 2. Polyphony cap check
        cap = registry.polyphony_caps.get(rule.polyphony_group, 2)
        group_list = active_windows.setdefault(rule.polyphony_group, [])
        overlapping = [w for w in group_list if w[0] <= ev.time_ms < w[1]]
        if len(overlapping) >= cap:
            suppressed.append(
                SuppressedEntry(
                    event_id=ev.id,
                    event_type=ev.type,
                    time_ms=ev.time_ms,
                    intensity=ev.intensity,
                    reason="polyphony_cap",
                    detail=f"group '{rule.polyphony_group}' active={len(overlapping)} >= cap={cap}",
                )
            )
            continue

        # Pre-impact air-pocket mute before intensity >= 4 impacts
        if (
            enable_air_pockets
            and rule.polyphony_group == "impact"
            and ev.intensity >= 4
            and ev.time_ms >= 60.0
        ):
            pocket_start = max(0.0, ev.time_ms - 55.0)
            pocket_end = max(pocket_start + 15.0, ev.time_ms - 5.0)
            air_pockets.append(
                SilenceWindow(
                    start_ms=round(pocket_start, 2),
                    end_ms=round(pocket_end, 2),
                    depth_db=-32.0,
                    fade_ms=10.0,
                    reason=f"pre_impact:{ev.id}",
                )
            )

        acoustic_profile = _resolve_acoustic_profile(ev.time_ms, timeline.ambience)
        reverb_send_db = DISTANCE_REVERB_SEND_DB.get(ev.distance, -12.0)
        traj = trajectory_from_direction(ev.direction, ev.distance, ev.spatial_start, ev.spatial_end)

        layers = registry.layers_for(rule, ev.intensity)
        logical_id = ev.id
        logical_start_ms = ev.time_ms
        logical_end_ms = ev.time_ms + 80.0
        intensity_gain_db = (ev.intensity - 3) * 1.5

        for layer in layers:
            sel = selector.select(
                category=layer.category,
                intensity=ev.intensity,
                event_id=ev.id,
                layer_name=layer.layer_name,
            )

            if rule.category == "riser":
                req_dur_ms = ev.pre_roll_ms or ev.duration_ms or rule.default_pre_roll_ms or 850.0
                req_dur_ms = float(np.clip(req_dur_ms, 400.0, 1200.0))
            else:
                req_dur_ms = ev.duration_ms or rule.default_duration_ms

            if sel.asset is not None:
                raw_audio = library.load_audio(sel.asset, sr)
                peak_offset_ms = sel.asset.peak_offset_ms
                freq_band = sel.asset.freq_band
                source_label = f"asset:{sel.asset.id}"
            elif cascade is not None and ev.query:
                rng = np.random.default_rng(sel.rng_seed)
                cres = cascade.resolve_via_neural_or_fallback(
                    query=ev.query,
                    fallback_category=layer.category,
                    intensity=ev.intensity,
                    duration_ms=req_dur_ms,
                    sample_rate=sr,
                    rng=rng,
                )
                raw_audio = cres.audio
                peak_offset_ms = cres.peak_offset_ms
                freq_band = cres.freq_band
                source_label = cres.source_label
            else:
                rng = np.random.default_rng(sel.rng_seed)
                gen = synthesize_procedural(
                    recipe=sel.procedural_recipe or layer.category,
                    intensity=ev.intensity,
                    duration_ms=req_dur_ms,
                    sample_rate=sr,
                    rng=rng,
                )
                raw_audio = gen.audio
                peak_offset_ms = gen.peak_offset_ms
                freq_band = gen.freq_band
                source_label = f"procedural:{sel.procedural_recipe}"

            shifted_audio, pitch_ratio = pitch_shift_resample(raw_audio, sel.pitch_st)
            effective_peak_ms = peak_offset_ms / pitch_ratio

            proc_audio = apply_filter_shift(shifted_audio, sr, sel.filter_shift, freq_band=freq_band)
            if freq_band != "sub":
                proc_audio = apply_distance_air_rolloff(proc_audio, sr, ev.distance)

            doppler_ratio = 1.0
            direction = ev.direction if (rule.motion_pan or ev.direction != "center") else "center"
            if freq_band != "sub":
                if spatial_mode == "binaural_3d" and (direction != "center" or ev.spatial_start is not None):
                    proc_audio, doppler_ratio = apply_doppler_shift(proc_audio, sr, traj)
                    proc_audio = render_binaural_3d(proc_audio, sr, traj)
                elif direction != "center":
                    proc_audio = apply_directional_pan(proc_audio, direction, strength=0.78)

            total_gain_db = (
                rule.base_gain_db
                + layer.gain_offset_db
                + intensity_gain_db
                + decision.gain_trim_db
                + ev.gain_db
                + sel.gain_jitter_db
            )
            proc_audio = (proc_audio * db_to_linear(total_gain_db)).astype(np.float32)

            raw_start_ms = ev.time_ms - effective_peak_ms
            trim_head_ms = 0.0
            if raw_start_ms < 0.0:
                trim_head_ms = abs(raw_start_ms)
                trim_samples = int(round(trim_head_ms * sr / 1000.0))
                if trim_samples >= len(proc_audio):
                    continue
                proc_audio = proc_audio[trim_samples:]
                start_ms = 0.0
            else:
                start_ms = raw_start_ms

            clip_dur_ms = len(proc_audio) * 1000.0 / sr
            end_ms = start_ms + clip_dur_ms
            start_sample = int(round(start_ms * sr / 1000.0))

            logical_start_ms = min(logical_start_ms, start_ms)
            logical_end_ms = max(logical_end_ms, min(end_ms, ev.time_ms + 450.0))

            if freq_band != "sub":
                spatial_objects.append(
                    {
                        "event_id": ev.id,
                        "layer": layer.layer_name,
                        "source": source_label,
                        "doppler_ratio": round(doppler_ratio, 4),
                        "keyframes": traj.to_keyframes(start_ms, end_ms),
                    }
                )

            cue = CueEntry(
                event_id=ev.id,
                logical_id=logical_id,
                event_type=ev.type,
                layer=layer.layer_name,
                category=layer.category,
                source=source_label,
                freq_band=freq_band,
                event_ms=round(ev.time_ms, 2),
                start_ms=round(start_ms, 2),
                peak_ms=round(ev.time_ms, 2),
                end_ms=round(end_ms, 2),
                trim_head_ms=round(trim_head_ms, 2),
                intensity=ev.intensity,
                pitch_st=sel.pitch_st,
                gain_db=round(total_gain_db, 2),
                filter_shift=sel.filter_shift,
                direction=direction,
                distance=ev.distance,
                acoustic_profile=acoustic_profile,
                reverb_send_db=reverb_send_db if freq_band != "sub" else -30.0,
                doppler_ratio=round(doppler_ratio, 4),
                act=decision.act,
                motif=ev.motif,
            )
            clips.append(ScheduledClip(audio=proc_audio, start_sample=start_sample, cue=cue))

        last_trigger_by_type[ev.type] = ev.time_ms
        group_list.append((logical_start_ms, logical_end_ms, logical_id))

    return ScheduleResult(
        clips=clips,
        suppressed=suppressed,
        air_pockets=air_pockets,
        spatial_objects=spatial_objects,
        motif_counts=dict(conductor.motif_counts),
    )
