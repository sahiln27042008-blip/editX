"""End-to-end orchestration (Tier 5.1): split stems, BS.1770-4 LUFS/dBTP, full auto-heal & Audio-LLM hook."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .ambience import render_ambience_bus
from .cascade import CommandNeuralFoleyBackend, HybridSoundCascade
from .critic import CommandAudioCriticBackend, audit_render_dir, measure_bs1770_loudness
from .dsp import (
    apply_air_pockets,
    compute_voice_envelope_from_vad,
    compute_voice_envelope_from_wav,
    db_to_linear,
    enforce_mono_sub,
    linear_to_db,
    load_mono_voice_signal,
    measure_sub_mono_correlation,
    soft_peak_limiter,
)
from .library import SfxLibrary
from .mixer import mix_sfx_bus, write_wav_24bit, write_wav_24bit_multichannel
from .registry import EventRegistry
from .reverb import ReverbEngine
from .schema import CueSheet, SfxTimeline
from .scheduler import schedule_timeline
from .spatial import render_surround_5_1_from_stereo
from .stems import DELIVERY_SPECS, classify_stem


def render_sfx_timeline(
    timeline_path: str | Path,
    out_dir: str | Path,
    library_index_path: str | Path | None = None,
    registry_path: str | Path | None = None,
    ambience_wav_dir: str | Path | None = None,
    ir_dir: str | Path | None = None,
    voice_wav_path: str | Path | None = None,
    voice_vad_path: str | Path | None = None,
    carve_mode: str = "spectral",
    spatial_mode: str = "binaural_3d",
    export_5_1: bool = False,
    export_split_stems: bool = False,
    delivery_profile: str = "youtube_stereo",
    normalize_lufs: bool = False,
    auto_heal: bool = True,
    critic_cmd: str | None = None,
    enable_reverb: bool = True,
    enable_air_pockets: bool = True,
    neural_cmd: str | None = None,
    neural_cache_dir: str | Path | None = None,
    ceiling_db: float | None = None,
) -> CueSheet:
    spec = DELIVERY_SPECS.get(delivery_profile, DELIVERY_SPECS["youtube_stereo"])
    eff_ceiling = spec.peak_ceiling_db if ceiling_db is None else float(ceiling_db)

    timeline = SfxTimeline.from_json(timeline_path)
    registry = EventRegistry.from_json(registry_path) if registry_path else EventRegistry()
    library = SfxLibrary(library_index_path)
    neural_backend = CommandNeuralFoleyBackend(neural_cmd) if neural_cmd else None
    critic_backend = CommandAudioCriticBackend(critic_cmd) if critic_cmd else None
    cascade = HybridSoundCascade(
        library=library,
        cache_dir=neural_cache_dir,
        index_path=library_index_path,
        neural_backend=neural_backend,
    )
    reverb_engine = ReverbEngine(timeline.sample_rate, ir_dir=ir_dir) if enable_reverb else None

    total_samples = max(1, int(round(timeline.duration_ms * timeline.sample_rate / 1000.0)))
    voice_mono: np.ndarray | None = None
    voice_env: np.ndarray | None = None

    if voice_wav_path is not None:
        voice_mono = load_mono_voice_signal(voice_wav_path, timeline.sample_rate, total_samples)
        voice_env = compute_voice_envelope_from_wav(voice_wav_path, timeline.sample_rate, total_samples)
    elif voice_vad_path is not None:
        with open(voice_vad_path, "r", encoding="utf-8") as f:
            vad_data = json.load(f)
        segments = vad_data.get("segments", vad_data) if isinstance(vad_data, dict) else vad_data
        voice_env = compute_voice_envelope_from_vad(segments, timeline.sample_rate, total_samples)

    effective_carve_mode = carve_mode if (voice_mono is not None or voice_env is not None) else "off"

    sched = schedule_timeline(
        timeline,
        registry,
        library,
        enable_air_pockets=enable_air_pockets,
        cascade=cascade,
        spatial_mode=spatial_mode,
    )

    def _render_from_clips(
        clips_list,
        ceil_db: float,
        gain_trim_db: float = 0.0,
        mono_sub_hz: float = 90.0,
        do_norm_lufs: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        sfx_b, _ = mix_sfx_bus(
            clips_list,
            duration_ms=timeline.duration_ms,
            sample_rate=timeline.sample_rate,
            voice_mono=voice_mono,
            voice_env=voice_env,
            carve_mode=effective_carve_mode,
            reverb_engine=reverb_engine,
            air_pockets=sched.air_pockets if enable_air_pockets else None,
            ceiling_db=ceil_db,
        )
        if abs(gain_trim_db) > 1e-4:
            sfx_b = (sfx_b * db_to_linear(gain_trim_db)).astype(np.float32)
        if do_norm_lufs and len(sfx_b):
            cur_lufs, _, _ = measure_bs1770_loudness(sfx_b, timeline.sample_rate)
            if cur_lufs > -65.0:
                delta_db = float(np.clip(spec.target_lufs - cur_lufs, -18.0, 18.0))
                sfx_b = (sfx_b * db_to_linear(delta_db)).astype(np.float32)
        sfx_b = soft_peak_limiter(enforce_mono_sub(sfx_b, timeline.sample_rate, cutoff_hz=mono_sub_hz), ceiling_db=ceil_db)
        sfx_pk = linear_to_db(float(np.max(np.abs(sfx_b))) if len(sfx_b) else 0.0)
        sub_c = measure_sub_mono_correlation(sfx_b, timeline.sample_rate, cutoff_hz=mono_sub_hz)

        amb_b, _ = render_ambience_bus(timeline, ambience_wav_dir=ambience_wav_dir)
        if enable_air_pockets and sched.air_pockets:
            amb_b = apply_air_pockets(amb_b, timeline.sample_rate, sched.air_pockets)
        amb_b = soft_peak_limiter(enforce_mono_sub(amb_b, timeline.sample_rate, cutoff_hz=mono_sub_hz), ceiling_db=ceil_db)
        amb_pk = linear_to_db(float(np.max(np.abs(amb_b))) if len(amb_b) else 0.0)
        return sfx_b, amb_b, sfx_pk, amb_pk, sub_c

    sfx_bus, amb_bus, sfx_peak_dbfs, amb_peak_dbfs, sub_corr = _render_from_clips(
        sched.clips, eff_ceiling, gain_trim_db=0.0, mono_sub_hz=90.0, do_norm_lufs=normalize_lufs
    )
    _, amb_zones = render_ambience_bus(timeline, ambience_wav_dir=ambience_wav_dir)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    write_wav_24bit(out_path / "sfx_bus.wav", sfx_bus, timeline.sample_rate)
    write_wav_24bit(out_path / "ambience_bus.wav", amb_bus, timeline.sample_rate)

    if export_5_1:
        surr = render_surround_5_1_from_stereo(sfx_bus, timeline.sample_rate, lfe_cutoff_hz=90.0)
        write_wav_24bit_multichannel(out_path / "sfx_bus_5_1.wav", surr, timeline.sample_rate)

    if export_split_stems:
        fx_clips = [c for c in sched.clips if classify_stem(c.cue.category) == "fx"]
        foley_clips = [c for c in sched.clips if classify_stem(c.cue.category) == "foley"]
        fx_bus, _ = mix_sfx_bus(fx_clips, timeline.duration_ms, timeline.sample_rate, voice_mono=voice_mono, voice_env=voice_env, carve_mode=effective_carve_mode, reverb_engine=reverb_engine, air_pockets=sched.air_pockets if enable_air_pockets else None, ceiling_db=eff_ceiling)
        foley_bus, _ = mix_sfx_bus(foley_clips, timeline.duration_ms, timeline.sample_rate, voice_mono=voice_mono, voice_env=voice_env, carve_mode=effective_carve_mode, reverb_engine=reverb_engine, air_pockets=sched.air_pockets if enable_air_pockets else None, ceiling_db=eff_ceiling)
        write_wav_24bit(out_path / "fx_stem.wav", enforce_mono_sub(fx_bus, timeline.sample_rate, 90.0), timeline.sample_rate)
        write_wav_24bit(out_path / "foley_stem.wav", enforce_mono_sub(foley_bus, timeline.sample_rate, 90.0), timeline.sample_rate)
        write_wav_24bit(out_path / "bg_stem.wav", amb_bus, timeline.sample_rate)

    with open(out_path / "spatial_objects.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "5.1.0",
                "project_id": timeline.project_id,
                "spatial_mode": spatial_mode,
                "objects": sched.spatial_objects,
            },
            f,
            indent=2,
        )

    cue_sheet = CueSheet(
        project_id=timeline.project_id,
        seed=timeline.seed,
        sample_rate=timeline.sample_rate,
        duration_ms=timeline.duration_ms,
        voice_carving_mode=effective_carve_mode,
        reverb_enabled=enable_reverb,
        spatial_mode=spatial_mode,
        air_pocket_count=len(sched.air_pockets) if enable_air_pockets else 0,
        sub_mono_correlation=sub_corr,
        sfx_peak_dbfs=sfx_peak_dbfs,
        ambience_peak_dbfs=amb_peak_dbfs,
        placed_cues=[c.cue for c in sched.clips],
        suppressed_events=sched.suppressed,
        ambience_zones=amb_zones,
        silence_windows=[asdict(w) for w in sched.air_pockets] if enable_air_pockets else [],
        motif_counts=sched.motif_counts,
        surround_5_1_exported=export_5_1,
    )
    cue_sheet.write_json(out_path / "sfx_cue_sheet.json")

    # Closed-loop AI Mix Critic audit + FULL self-healing patch execution
    qc = audit_render_dir(out_path, delivery_profile=delivery_profile, critic_backend=critic_backend)
    applied_patches: list[dict] = []
    if auto_heal and qc.patches:
        new_ceil = eff_ceiling
        gain_trim = 0.0
        mono_sub_hz = 90.0
        suppress_ids: set[str] = set()
        for patch in qc.patches:
            if patch.action == "lower_ceiling":
                new_ceil = min(new_ceil, float(patch.value))
                applied_patches.append(asdict(patch))
            elif patch.action == "trim_global_gain_db":
                gain_trim += float(patch.value)
                applied_patches.append(asdict(patch))
            elif patch.action == "enforce_mono_sub":
                mono_sub_hz = max(mono_sub_hz, float(patch.value))
                applied_patches.append(asdict(patch))
            elif patch.action == "suppress_event":
                suppress_ids.add(str(patch.value))
                applied_patches.append(asdict(patch))

        if applied_patches:
            active_clips = [c for c in sched.clips if c.cue.event_id not in suppress_ids]
            sfx_bus, amb_bus, sfx_peak_dbfs, amb_peak_dbfs, sub_corr = _render_from_clips(
                active_clips,
                ceil_db=new_ceil,
                gain_trim_db=gain_trim,
                mono_sub_hz=mono_sub_hz,
                do_norm_lufs=normalize_lufs,
            )
            write_wav_24bit(out_path / "sfx_bus.wav", sfx_bus, timeline.sample_rate)
            write_wav_24bit(out_path / "ambience_bus.wav", amb_bus, timeline.sample_rate)
            cue_sheet.placed_cues = [c.cue for c in active_clips]
            cue_sheet.sfx_peak_dbfs = sfx_peak_dbfs
            cue_sheet.ambience_peak_dbfs = amb_peak_dbfs
            cue_sheet.sub_mono_correlation = sub_corr
            cue_sheet.write_json(out_path / "sfx_cue_sheet.json")
            qc = audit_render_dir(out_path, delivery_profile=delivery_profile, critic_backend=critic_backend)
            qc.applied_patches = applied_patches

    qc.write_json(out_path / "qc_report.json")
    return cue_sheet
