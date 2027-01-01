"""
Timeline-driven multitrack cinematic documentary audio rendering engine.
Orchestrates all 8 subsystems deterministically and exports independent stems,
broadcast-validated WAV master, optional MP3 listening copy, and JSON QA report.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .dsp import (
    AudioAnalysis,
    analyze_audio_file,
    apply_dynamic_eq_carve,
    apply_mid_side_width,
    apply_sentence_automation,
    compute_stereo_metrics,
    gentle_compress,
    highpass_filter,
    insert_asymmetric_pauses,
    lowpass_filter,
    master_audio,
    split_band_deess,
)
from .generators import (
    generate_foley,
    generate_music_stem,
    generate_room_tone,
    generate_sub_bass,
)
from .io_utils import (
    db_to_linear,
    encode_mp3,
    ensure_mono,
    ensure_stereo,
    read_audio,
    write_wav,
)
from .schema import load_timeline, resolve_asset_path, validate_timeline

logger = logging.getLogger("cinematic_audio")


@dataclass
class RenderResult:
    wav_path: Path
    mp3_path: Optional[Path]
    report_path: Path
    stems: Dict[str, Path]
    analysis: AudioAnalysis
    mastering_stats: Dict[str, float]
    dynamic_eq_stats: Dict[str, Any]
    pause_log: List[Dict[str, Any]] = field(default_factory=list)


def _pad_or_trim(arr: np.ndarray, target_len: int) -> np.ndarray:
    if len(arr) == target_len:
        return arr
    if len(arr) > target_len:
        return arr[:target_len]
    pad_len = target_len - len(arr)
    if arr.ndim == 1:
        return np.pad(arr, (0, pad_len))
    return np.pad(arr, ((0, pad_len), (0, 0)))


def _loop_to_length(arr: np.ndarray, target_len: int, xfade_samples: int = 2400) -> np.ndarray:
    """Seamlessly loop an ambience or stem asset to target_len with click-free crossfades."""
    st = ensure_stereo(arr)
    if len(st) >= target_len:
        return st[:target_len].copy()
    xf = min(xfade_samples, len(st) // 4)
    out = st.copy()
    while len(out) < target_len:
        if xf > 0 and len(out) > xf and len(st) > xf:
            fade_out = np.linspace(1.0, 0.0, xf)[:, None]
            fade_in = np.linspace(0.0, 1.0, xf)[:, None]
            seam = out[-xf:] * fade_out + st[:xf] * fade_in
            out = np.concatenate([out[:-xf], seam, st[xf:]], axis=0)
        else:
            out = np.concatenate([out, st], axis=0)
    return out[:target_len]


def _apply_edge_ramp(arr: np.ndarray, fade_in_samples: int, fade_out_samples: int) -> np.ndarray:
    out = arr.copy()
    n = len(out)
    fi = min(n // 2, max(0, fade_in_samples))
    fo = min(n // 2, max(0, fade_out_samples))
    if fi > 0:
        r = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi)))
        out[:fi] *= r[:, None] if out.ndim == 2 else r
    if fo > 0:
        r = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo)))
        out[-fo:] *= r[:, None] if out.ndim == 2 else r
    return out


def _apply_transient_shaper(mono: np.ndarray, sr: int, boost: float) -> np.ndarray:
    """Optional transient shaper preserving or accentuating tactile foley attacks."""
    if abs(boost) < 1e-4:
        return mono
    from .dsp import compute_envelope
    fast = compute_envelope(mono, sr, attack_ms=1.0, release_ms=18.0)
    slow = compute_envelope(mono, sr, attack_ms=15.0, release_ms=80.0)
    diff = np.maximum(0.0, fast - slow)
    gain = np.clip(1.0 + boost * 3.0 * diff / (slow + 1e-4), 0.35, 2.2)
    return mono * gain


def _constant_power_pan(mono: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power stereo panning: pan in [-1.0 (left), +1.0 (right)]."""
    angle = (np.clip(pan, -1.0, 1.0) + 1.0) * (np.pi / 4.0)
    return np.column_stack([mono * np.cos(angle), mono * np.sin(angle)])


def render_project(
    timeline_path: str | Path,
    output_wav: str | Path | None = None,
    stems_dir: str | Path | None = None,
) -> RenderResult:
    """
    Validate and deterministically render a timeline JSON/YAML project into
    a synchronized broadcast-compliant WAV master, optional MP3, and stems.
    """
    tl_path = Path(timeline_path).resolve()
    base_dir = tl_path.parent
    spec = load_timeline(tl_path)
    warnings = validate_timeline(spec, base_dir=base_dir, check_assets=True)
    for w in warnings:
        logger.warning("[validate] %s", w)

    proj = spec["project"]
    sr = int(proj.get("sample_rate", 48000))
    seed = int(proj.get("seed", 42))
    name = proj["name"]

    if output_wav is None:
        output_wav = base_dir / "outputs" / f"{name}.wav"
    out_wav_path = Path(output_wav).resolve()
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)

    export_stems = bool(proj.get("export_stems", True))
    stems_out_dir = Path(stems_dir).resolve() if stems_dir else (out_wav_path.parent / f"{name}_stems")

    # ------------------------------------------------------------------
    # Stage 1: Dialogue loading, asymmetric pauses & vocal processing
    # ------------------------------------------------------------------
    dlg_cfg = spec["dialogue"]
    dlg_path = resolve_asset_path(base_dir, dlg_cfg["asset"])
    logger.info("[stage 1/7] Loading dialogue: %s", dlg_path)
    dlg_mono, _ = read_audio(dlg_path, target_sr=sr, mono=True)

    # Asymmetric pause insertion (sample-accurate with micro-crossfades)
    dlg_mono, pause_log = insert_asymmetric_pauses(dlg_mono, sr, dlg_cfg.get("pauses", []))

    # Determine master timeline length
    scene_end = max(float(s["end"]) for s in spec["scenes"])
    explicit_dur = proj.get("duration")
    total_sec = float(explicit_dur) if explicit_dur else max(scene_end, len(dlg_mono) / sr)
    total_samples = int(round(total_sec * sr))
    dlg_mono = _pad_or_trim(dlg_mono, total_samples)

    # Optional dialogue HPF, gentle compression, split-band de-essing, sentence automation
    hpf = dlg_cfg.get("highpass_hz", 75.0)
    if hpf:
        dlg_mono = highpass_filter(dlg_mono, sr, float(hpf), order=2)

    comp = dlg_cfg.get("compression", {})
    if comp.get("enabled", True):
        dlg_mono = gentle_compress(
            dlg_mono,
            sr,
            threshold_db=float(comp.get("threshold_db", -20.0)),
            ratio=float(comp.get("ratio", 2.2)),
            attack_ms=float(comp.get("attack_ms", 18.0)),
            release_ms=float(comp.get("release_ms", 160.0)),
            makeup_db=float(comp.get("makeup_db", 1.5)),
        )

    deess = dlg_cfg.get("deesser", {})
    if deess.get("enabled", True):
        dlg_mono = split_band_deess(
            dlg_mono,
            sr,
            freq_low_hz=float(deess.get("freq_low_hz", 5500.0)),
            freq_high_hz=float(deess.get("freq_high_hz", 9500.0)),
            threshold_db=float(deess.get("threshold_db", -28.0)),
            max_reduction_db=float(deess.get("max_reduction_db", 4.5)),
        )

    dlg_mono = apply_sentence_automation(dlg_mono, sr, dlg_cfg.get("sentences", []))
    dlg_mono *= db_to_linear(float(dlg_cfg.get("gain_db", 0.0)))

    ms_cfg = spec.get("mid_side", {})
    ms_enabled = bool(ms_cfg.get("enabled", True))
    dialogue_bus = ensure_stereo(dlg_mono)
    if ms_enabled:
        dialogue_bus = apply_mid_side_width(dialogue_bus, width=float(ms_cfg.get("dialogue_width", 0.0)))

    # ------------------------------------------------------------------
    # Stage 2: Per-scene room-tone ambience bus
    # ------------------------------------------------------------------
    logger.info("[stage 2/7] Rendering per-scene room tones (%d scenes)", len(spec["scenes"]))
    ambience_bus = np.zeros((total_samples, 2), dtype=np.float64)
    for idx, sc in enumerate(spec["scenes"]):
        amb = sc.get("ambience")
        if not amb:
            continue
        s0 = max(0, min(total_samples, int(round(float(sc["start"]) * sr))))
        s1 = max(s0, min(total_samples, int(round(float(sc["end"]) * sr))))
        seg_len = s1 - s0
        if seg_len <= 0:
            continue

        if amb.get("asset") and not amb.get("procedural"):
            raw, _ = read_audio(resolve_asset_path(base_dir, amb["asset"]), target_sr=sr, mono=False)
            clip = _loop_to_length(raw, seg_len)
        else:
            kind = amb.get("procedural", "indoor_room_tone")
            clip = generate_room_tone(
                kind=kind,
                duration_sec=seg_len / sr,
                sr=sr,
                seed=int(amb.get("seed", seed + 100 + idx * 17)),
                hum_hz=amb.get("hum_hz"),
            )
            clip = _pad_or_trim(clip, seg_len)

        clip *= db_to_linear(float(amb.get("gain_db", -34.0)))
        width = float(amb.get("stereo_width", ms_cfg.get("ambience_width", 1.25)))
        if ms_enabled:
            clip = apply_mid_side_width(clip, width=width)

        trans = amb.get("transition", "hard_cut")
        # Even hard_cut uses a 4 ms anti-click micro-ramp so zero DC pops occur
        if trans == "hard_cut":
            ramp = max(4, int(round(sr * 0.004)))
            clip = _apply_edge_ramp(clip, ramp, ramp)
        else:
            f_samples = max(4, int(round(sr * (float(amb.get("fade_ms", 250.0)) / 1000.0))))
            clip = _apply_edge_ramp(clip, f_samples, f_samples)

        ambience_bus[s0:s1] += clip

    # ------------------------------------------------------------------
    # Stage 3: Micro-foley event bus
    # ------------------------------------------------------------------
    events = spec.get("events", [])
    foley_events = [e for e in events if e["type"] == "foley"]
    logger.info("[stage 3/7] Placing %d micro-foley events", len(foley_events))
    foley_bus = np.zeros((total_samples, 2), dtype=np.float64)
    foley_cache: Dict[str, np.ndarray] = {}

    for idx, ev in enumerate(foley_events):
        t0 = max(0, min(total_samples - 1, int(round(float(ev["time"]) * sr))))
        if ev.get("asset") and not ev.get("procedural"):
            ap = str(resolve_asset_path(base_dir, ev["asset"]))
            if ap not in foley_cache:
                raw, _ = read_audio(ap, target_sr=sr, mono=True)
                foley_cache[ap] = raw
            mono = foley_cache[ap].copy()
        else:
            mono = generate_foley(
                kind=ev.get("procedural", "relay_click"),
                sr=sr,
                seed=int(ev.get("seed", seed + 500 + idx * 13)),
                duration_sec=ev.get("duration"),
            )

        if ev.get("highpass_hz"):
            mono = highpass_filter(mono, sr, float(ev["highpass_hz"]), order=2)
        if ev.get("lowpass_hz"):
            mono = lowpass_filter(mono, sr, float(ev["lowpass_hz"]), order=2)
        if ev.get("transient_boost"):
            mono = _apply_transient_shaper(mono, sr, float(ev["transient_boost"]))

        att = int(round(sr * (float(ev.get("attack_ms", 2.0)) / 1000.0)))
        rel = int(round(sr * (float(ev.get("release_ms", 18.0)) / 1000.0)))
        mono = _apply_edge_ramp(mono, att, rel)
        mono *= db_to_linear(float(ev.get("gain_db", -20.0)))
        stereo_ev = _constant_power_pan(mono, float(ev.get("pan", 0.0)))

        end = min(total_samples, t0 + len(stereo_ev))
        foley_bus[t0:end] += stereo_ev[: end - t0]

    # ------------------------------------------------------------------
    # Stage 4: Multistem music bus (scene + sentence + dropout automation)
    # ------------------------------------------------------------------
    stem_names = ["drone", "pulse", "sub_bass", "motif", "air_texture"]
    music_stem_cfgs = spec.get("music_stems", {})
    used_stems = set(music_stem_cfgs.keys())
    for sc in spec["scenes"]:
        for k, v in (sc.get("music") or {}).items():
            if v is not None:
                used_stems.add(k)
    for sent in dlg_cfg.get("sentences", []):
        for k, v in (sent.get("music_overrides") or {}).items():
            if v is not None:
                used_stems.add(k)
    for ev in events:
        if ev["type"] == "stem_automation" and ev.get("stem"):
            used_stems.add(ev["stem"])

    ordered_stems = [s for s in stem_names if s in used_stems] + sorted(used_stems - set(stem_names))
    logger.info("[stage 4/7] Rendering %d independent music stems: %s", len(ordered_stems), ordered_stems)

    music_stems_rendered: Dict[str, np.ndarray] = {}
    music_bus = np.zeros((total_samples, 2), dtype=np.float64)

    for idx, sname in enumerate(ordered_stems):
        cfg = music_stem_cfgs.get(sname, {})
        if cfg.get("asset") and not cfg.get("procedural"):
            raw, _ = read_audio(resolve_asset_path(base_dir, cfg["asset"]), target_sr=sr, mono=False)
            src_stem = _loop_to_length(raw, total_samples)
        else:
            src_stem = generate_music_stem(
                stem_type=cfg.get("procedural", sname),
                duration_sec=total_sec,
                sr=sr,
                seed=int(cfg.get("seed", seed + 800 + idx * 29)),
            )
            src_stem = _pad_or_trim(src_stem, total_samples)

        # Build sample-level gain envelope from scenes -> sentences -> stem_automation events
        env = np.zeros(total_samples, dtype=np.float64)
        fade_in_s = max(4, int(round(sr * (float(cfg.get("fade_in_ms", 250.0)) / 1000.0))))
        fade_out_s = max(4, int(round(sr * (float(cfg.get("fade_out_ms", 250.0)) / 1000.0))))
        trans = cfg.get("transition", "fade")

        for sc in spec["scenes"]:
            g_db = (sc.get("music") or {}).get(sname)
            if g_db is None:
                continue
            s0 = max(0, min(total_samples, int(round(float(sc["start"]) * sr))))
            s1 = max(s0, min(total_samples, int(round(float(sc["end"]) * sr))))
            if s1 <= s0:
                continue
            target_g = db_to_linear(float(g_db))
            seg_env = np.full(s1 - s0, target_g, dtype=np.float64)
            if trans == "hard_cut":
                r = max(4, int(round(sr * 0.005)))
                seg_env = _apply_edge_ramp(seg_env, r, r)
            else:
                seg_env = _apply_edge_ramp(seg_env, fade_in_s, fade_out_s)
            env[s0:s1] = np.maximum(env[s0:s1], seg_env)

        # Sentence-level overrides (e.g. drop motif when lead fails, bring in pulse on acceleration)
        for sent in dlg_cfg.get("sentences", []):
            overrides = sent.get("music_overrides") or {}
            if sname not in overrides:
                continue
            s0 = max(0, min(total_samples, int(round(float(sent["start"]) * sr))))
            s1 = max(s0, min(total_samples, int(round(float(sent["end"]) * sr))))
            if s1 <= s0:
                continue
            val = overrides[sname]
            target_g = 0.0 if val is None else db_to_linear(float(val))
            ramp = min((s1 - s0) // 2, max(4, int(round(sr * 0.08))))
            if ramp > 0:
                env[s0 : s0 + ramp] = np.linspace(env[s0], target_g, ramp)
                env[s0 + ramp : s1 - ramp] = target_g
                end_val = env[min(total_samples - 1, s1)]
                env[s1 - ramp : s1] = np.linspace(target_g, end_val, ramp)
            else:
                env[s0:s1] = target_g

        # Explicit stem_automation events
        for ev in events:
            if ev["type"] == "stem_automation" and ev.get("stem") == sname:
                s0 = max(0, min(total_samples, int(round(float(ev["time"]) * sr))))
                dur_e = float(ev.get("duration", 1.0))
                s1 = max(s0, min(total_samples, int(round((float(ev["time"]) + dur_e) * sr))))
                if s1 <= s0:
                    continue
                val = ev.get("target_gain_db")
                target_g = 0.0 if val is None else db_to_linear(float(val))
                ramp = min((s1 - s0) // 2, max(4, int(round(sr * (float(ev.get("fade_ms", 60.0)) / 1000.0)))))
                env[s0 + ramp : s1 - ramp] = target_g
                if ramp > 0:
                    env[s0 : s0 + ramp] = np.linspace(env[s0], target_g, ramp)
                    env[s1 - ramp : s1] = np.linspace(target_g, env[min(total_samples - 1, s1)], ramp)

        rendered = src_stem * env[:, None]
        if ms_enabled:
            default_w = 0.0 if sname == "sub_bass" else float(ms_cfg.get("music_width", 1.18))
            rendered = apply_mid_side_width(rendered, width=float(cfg.get("stereo_width", default_w)))

        music_stems_rendered[sname] = rendered
        music_bus += rendered

    # Apply strategic music_dropout events (complete music removal before reveals)
    for ev in events:
        if ev["type"] == "music_dropout":
            s0 = max(0, min(total_samples, int(round(float(ev["time"]) * sr))))
            dur_d = float(ev.get("duration", 1.2))
            s1 = max(s0, min(total_samples, int(round((float(ev["time"]) + dur_d) * sr))))
            if s1 <= s0:
                continue
            fade_s = min((s1 - s0) // 3, max(4, int(round(sr * (float(ev.get("fade_ms", 35.0)) / 1000.0)))))
            mask = np.ones(total_samples, dtype=np.float64)
            mask[s0 + fade_s : s1 - fade_s] = 0.0
            if fade_s > 0:
                mask[s0 : s0 + fade_s] = np.linspace(1.0, 0.0, fade_s)
                mask[s1 - fade_s : s1] = np.linspace(0.0, 1.0, fade_s)
            music_bus *= mask[:, None]
            for k in music_stems_rendered:
                music_stems_rendered[k] *= mask[:, None]
            if not ev.get("keep_ambience", True):
                ambience_bus *= mask[:, None]

    # ------------------------------------------------------------------
    # Stage 5: Event-triggered sub-bass pressure drones (centered mono)
    # ------------------------------------------------------------------
    sub_events = [e for e in events if e["type"] == "sub_bass"]
    logger.info("[stage 5/7] Generating %d reveal sub-bass pressure events", len(sub_events))
    sub_bus = np.zeros((total_samples, 2), dtype=np.float64)
    for ev in sub_events:
        s0 = max(0, min(total_samples - 1, int(round(float(ev["time"]) * sr))))
        dur_s = float(ev.get("duration", 2.0))
        sub = generate_sub_bass(
            duration_sec=dur_s,
            sr=sr,
            frequency=float(ev.get("frequency", 45.0)),
            upper_harmonics=bool(ev.get("upper_harmonics", True)),
            fade_in_sec=float(ev.get("fade_ms", 250.0)) / 1000.0,
            fade_out_sec=max(0.3, float(ev.get("fade_ms", 450.0)) / 1000.0),
        )
        sub *= db_to_linear(float(ev.get("gain_db", -18.0)))
        if ms_enabled:
            sub = apply_mid_side_width(sub, width=float(ms_cfg.get("sub_bass_width", 0.0)))
        end = min(total_samples, s0 + len(sub))
        sub_bus[s0:end] += sub[: end - s0]

    # ------------------------------------------------------------------
    # Stage 6: Dynamic EQ vocal-presence carving + Mid/Side bus sum
    # ------------------------------------------------------------------
    deq_cfg = spec.get("dynamic_eq", {})
    deq_enabled = bool(deq_cfg.get("enabled", True))
    logger.info("[stage 6/7] Applying Dynamic EQ carving (enabled=%s)", deq_enabled)
    music_carved, music_deq_stats = apply_dynamic_eq_carve(
        music_bus,
        dlg_mono,
        sr=sr,
        freq_low_hz=float(deq_cfg.get("freq_low_hz", 1500.0)),
        freq_high_hz=float(deq_cfg.get("freq_high_hz", 4500.0)),
        max_attenuation_db=float(deq_cfg.get("max_attenuation_db", 3.5)),
        attack_ms=float(deq_cfg.get("attack_ms", 25.0)),
        release_ms=float(deq_cfg.get("release_ms", 260.0)),
        threshold_db=float(deq_cfg.get("threshold_db", -34.0)),
        enabled=deq_enabled,
    )
    amb_deq_stats: Dict[str, Any] = {"enabled": False, "max_gr_db": 0.0}
    amb_carved = ambience_bus
    if deq_enabled and deq_cfg.get("apply_to_ambience", True):
        amb_carved, amb_deq_stats = apply_dynamic_eq_carve(
            ambience_bus,
            dlg_mono,
            sr=sr,
            freq_low_hz=float(deq_cfg.get("freq_low_hz", 1500.0)),
            freq_high_hz=float(deq_cfg.get("freq_high_hz", 4500.0)),
            max_attenuation_db=min(2.5, float(deq_cfg.get("max_attenuation_db", 3.5))),
            attack_ms=float(deq_cfg.get("attack_ms", 30.0)),
            release_ms=float(deq_cfg.get("release_ms", 300.0)),
            threshold_db=float(deq_cfg.get("threshold_db", -34.0)),
            enabled=True,
        )

    mix = dialogue_bus + amb_carved + foley_bus + music_carved + sub_bus
    if ms_enabled:
        mix = apply_mid_side_width(mix, width=float(ms_cfg.get("master_width", 1.0)))

    # ------------------------------------------------------------------
    # Stage 7: Configurable mastering, stem export & EBU R128 validation
    # ------------------------------------------------------------------
    mast_cfg = spec.get("mastering", {})
    if mast_cfg.get("enabled", True):
        logger.info("[stage 7/7] Mastering to %.1f LUFS / %.1f dBTP",
                    float(mast_cfg.get("target_lufs", -14.0)),
                    float(mast_cfg.get("max_true_peak_dbtp", -1.0)))
        mastered, mast_stats = master_audio(
            mix,
            sr=sr,
            target_lufs=float(mast_cfg.get("target_lufs", -14.0)),
            max_true_peak_dbtp=float(mast_cfg.get("max_true_peak_dbtp", -1.0)),
        )
    else:
        mastered = np.clip(mix, -0.99, 0.99)
        mast_stats = {"enabled": False}

    # Export master WAV
    if int(proj.get("channels", 2)) == 1:
        write_wav(out_wav_path, ensure_mono(mastered), sr, subtype="PCM_24")
    else:
        write_wav(out_wav_path, mastered, sr, subtype="PCM_24")

    # Export optional MP3 listening copy
    mp3_path: Optional[Path] = None
    if proj.get("export_mp3", False):
        mp3_path = out_wav_path.with_suffix(".mp3")
        encode_mp3(out_wav_path, mp3_path, bitrate=str(proj.get("mp3_bitrate", "192k")))

    # Export independent stems
    exported_stems: Dict[str, Path] = {}
    if export_stems:
        stems_out_dir.mkdir(parents=True, exist_ok=True)
        bus_map = {
            "dialogue": dialogue_bus,
            "ambience": amb_carved,
            "foley": foley_bus,
            "music_bus": music_carved,
            "sub_bass_events": sub_bus,
        }
        for sname, s_arr in music_stems_rendered.items():
            bus_map[f"music_{sname}"] = s_arr
        for bname, arr in bus_map.items():
            if float(np.max(np.abs(arr))) > 1e-9 or bname == "dialogue":
                sp = stems_out_dir / f"{bname}.wav"
                write_wav(sp, arr, sr, subtype="PCM_24")
                exported_stems[bname] = sp

    # Final EBU R128 + stereo + clipping audit on the written master file
    analysis = analyze_audio_file(out_wav_path)
    report_path = out_wav_path.with_suffix(".report.json")
    report_payload = {
        "project": name,
        "timeline": str(tl_path),
        "outputs": {
            "wav": str(out_wav_path),
            "mp3": str(mp3_path) if mp3_path else None,
            "stems": {k: str(v) for k, v in exported_stems.items()},
        },
        "analysis": analysis.to_dict(),
        "mastering": mast_stats,
        "dynamic_eq": {"music": music_deq_stats, "ambience": amb_deq_stats},
        "pauses": pause_log,
    }
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    return RenderResult(
        wav_path=out_wav_path,
        mp3_path=mp3_path,
        report_path=report_path,
        stems=exported_stems,
        analysis=analysis,
        mastering_stats=mast_stats,
        dynamic_eq_stats={"music": music_deq_stats, "ambience": amb_deq_stats},
        pause_log=pause_log,
    )
