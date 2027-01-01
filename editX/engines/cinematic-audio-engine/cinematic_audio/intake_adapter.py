"""
Dialogue Intake Adapter — AudioHarness Layer 1 × Cinematic Audio Engine.

Read-only analysis ingestion, timing extraction, and non-destructive QA gate.
Never mutates the source dialogue WAV, never trims silence, never applies DSP,
and never performs global acoustic target matching or second mastering.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dsp import analyze_audio_file
from .io_utils import probe_audio
from .schema import TimelineValidationError, load_timeline, validate_timeline

ADAPTER_VERSION = "1.0.0"

OPTIONAL_HARNESS_DEPS = ("soundfile", "librosa", "parselmouth", "torch", "silero_vad", "torchfcpe")


@dataclass
class QAThresholds:
    """Configurable non-destructive QA warning thresholds."""
    max_clipped_samples: int = 0
    max_true_peak_dbtp: float = -0.5
    max_speaking_rate_sps: float = 5.5
    min_speaking_rate_sps: float = 1.5
    min_pause_ratio: float = 0.05
    max_single_pause_sec: float = 3.5
    max_duration_mismatch_sec: float = 0.5
    supported_sample_rates: Tuple[int, ...] = (24000, 44100, 48000, 96000)
    sentence_gap_sec: float = 0.65
    candidate_pause_min_gap_sec: float = 0.50
    default_reveal_pause_sec: float = 0.85


@dataclass
class IntakeResult:
    report: Dict[str, Any]
    report_path: Optional[Path]
    augmented_timeline: Optional[Dict[str, Any]]
    timeline_out_path: Optional[Path]
    timeline_valid: Optional[bool]
    timeline_error: Optional[str] = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_optional_dependencies() -> Dict[str, bool]:
    return {mod: (importlib.util.find_spec(mod) is not None) for mod in OPTIONAL_HARNESS_DEPS}


def _extract_confidence(section: Any, default: str = "UNAVAILABLE") -> str:
    if isinstance(section, dict):
        status = section.get("status")
        if status in ("MEASURED", "INFERRED", "UNCERTAIN", "UNAVAILABLE", "FAILED"):
            return str(status)
    return default


def _parse_audioharness_qa(
    qa_path: Optional[Path],
    wav_duration: float,
    thresholds: QAThresholds,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Parse an AudioHarness Layer 1 JSON report (either harness.py --json wrapper
    {"report": ..., "top_findings": ...} or direct report dict).
    Returns: (measurements, confidence_map, speech_regions, silence_regions, warnings, provenance_extra)
    """
    warnings: List[Dict[str, Any]] = []
    measurements: Dict[str, Any] = {
        "speaking_rate_syll_per_sec": None,
        "voiced_duration_sec": None,
        "loudness_db_std": None,
        "loudness_range_db": None,
        "f0_min_hz": None,
        "f0_max_hz": None,
        "f0_median_hz": None,
        "f0_range_semitones": None,
        "jitter_local_pct": None,
        "shimmer_local_pct": None,
        "hnr_db": None,
        "nasality_low_to_mid_ratio": None,
        "clarity_mean_spectral_flatness": None,
        "clarity_mean_zcr": None,
        "baseline_local_rate": None,
    }
    confidence: Dict[str, str] = {
        "overall_qa": "UNAVAILABLE",
        "speaking_rate": "UNAVAILABLE",
        "silence_regions": "UNAVAILABLE",
        "pitch": "UNAVAILABLE",
        "voice_quality": "UNAVAILABLE",
        "nasality": "UNAVAILABLE",
        "clarity": "UNAVAILABLE",
        "phrases": "UNAVAILABLE",
        "asr": "UNAVAILABLE",
    }
    speech_regions: List[Dict[str, Any]] = []
    silence_regions: List[Dict[str, Any]] = []
    prov: Dict[str, Any] = {"qa_report_path": str(qa_path) if qa_path else None, "qa_report_status": "MISSING"}

    if qa_path is None:
        warnings.append({
            "code": "QA_REPORT_MISSING",
            "severity": "info",
            "message": "No AudioHarness Layer 1 QA report supplied; speech/silence and voice-quality fields remain null.",
        })
        return measurements, confidence, speech_regions, silence_regions, warnings, prov

    if not qa_path.exists():
        prov["qa_report_status"] = "NOT_FOUND"
        warnings.append({
            "code": "QA_REPORT_NOT_FOUND",
            "severity": "warning",
            "message": f"Supplied QA report file does not exist: {qa_path}",
        })
        return measurements, confidence, speech_regions, silence_regions, warnings, prov

    try:
        raw = json.loads(qa_path.read_text(encoding="utf-8"))
    except Exception as exc:
        prov["qa_report_status"] = "MALFORMED"
        warnings.append({
            "code": "QA_REPORT_MALFORMED",
            "severity": "error",
            "message": f"Failed to parse AudioHarness QA JSON: {exc}",
        })
        return measurements, confidence, speech_regions, silence_regions, warnings, prov

    if not isinstance(raw, dict):
        prov["qa_report_status"] = "MALFORMED"
        warnings.append({
            "code": "QA_REPORT_MALFORMED",
            "severity": "error",
            "message": "AudioHarness QA JSON root must be an object.",
        })
        return measurements, confidence, speech_regions, silence_regions, warnings, prov

    rep = raw["report"] if isinstance(raw.get("report"), dict) else raw
    prov["qa_report_status"] = "LOADED"
    prov["qa_report_sha256"] = _sha256_file(qa_path)
    prov["qa_source_file"] = rep.get("file")
    prov["qa_duration_sec"] = rep.get("duration_sec")

    # Duration consistency check
    qa_dur = rep.get("duration_sec")
    if isinstance(qa_dur, (int, float)) and abs(float(qa_dur) - wav_duration) > thresholds.max_duration_mismatch_sec:
        warnings.append({
            "code": "DURATION_MISMATCH",
            "severity": "warning",
            "message": f"QA report duration ({qa_dur:.2f}s) differs from source WAV duration ({wav_duration:.2f}s).",
        })

    # MEASURED block
    measured = rep.get("MEASURED")
    if isinstance(measured, dict):
        confidence["overall_qa"] = "MEASURED"
        if measured.get("speaking_rate_syll_per_sec_overall") is not None:
            measurements["speaking_rate_syll_per_sec"] = measured["speaking_rate_syll_per_sec_overall"]
            confidence["speaking_rate"] = "MEASURED"
        if measured.get("voiced_duration_sec") is not None:
            measurements["voiced_duration_sec"] = measured["voiced_duration_sec"]
        if measured.get("loudness_db_std") is not None:
            measurements["loudness_db_std"] = measured["loudness_db_std"]
        if measured.get("loudness_range_db") is not None:
            measurements["loudness_range_db"] = measured["loudness_range_db"]

        raw_silences = measured.get("silence_regions_sec")
        if isinstance(raw_silences, list):
            confidence["silence_regions"] = "MEASURED"
            prev_end = 0.0
            for idx, pair in enumerate(raw_silences):
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    s, e = float(pair[0]), float(pair[1])
                    if e <= s or s < 0 or s < prev_end - 1e-6:
                        warnings.append({
                            "code": "INVALID_SILENCE_INTERVAL",
                            "severity": "warning",
                            "message": f"Silence interval #{idx} [{s}, {e}] is invalid or out of order.",
                        })
                        continue
                    silence_regions.append({
                        "index": idx,
                        "start": round(s, 3),
                        "end": round(e, 3),
                        "duration_sec": round(e - s, 3),
                        "confidence": "MEASURED",
                        "source": "audio_harness.MEASURED.silence_regions_sec",
                    })
                    prev_end = e
    else:
        warnings.append({
            "code": "MISSING_MEASURED_BLOCK",
            "severity": "warning",
            "message": "QA report is missing the MEASURED block; core metrics remain null.",
        })

    # Pitch block (preserves MEASURED / UNCERTAIN)
    pitch = rep.get("pitch")
    if isinstance(pitch, dict):
        p_status = _extract_confidence(pitch, "UNCERTAIN")
        confidence["pitch"] = p_status
        if p_status == "MEASURED":
            measurements["f0_min_hz"] = pitch.get("f0_min_hz")
            measurements["f0_max_hz"] = pitch.get("f0_max_hz")
            measurements["f0_median_hz"] = pitch.get("f0_median_hz")
            measurements["f0_range_semitones"] = pitch.get("f0_range_semitones")
        else:
            warnings.append({
                "code": "PITCH_UNCERTAIN",
                "severity": "info",
                "message": f"Pitch status is {p_status}; F0 values not promoted to confirmed facts.",
            })

    # Voice quality block (preserves MEASURED / UNCERTAIN)
    vq = rep.get("voice_quality")
    if isinstance(vq, dict):
        vq_status = _extract_confidence(vq, "UNCERTAIN")
        confidence["voice_quality"] = vq_status
        if vq_status == "MEASURED":
            measurements["jitter_local_pct"] = vq.get("jitter_local_pct")
            measurements["shimmer_local_pct"] = vq.get("shimmer_local_pct")
            measurements["hnr_db"] = vq.get("hnr_db")
        else:
            warnings.append({
                "code": "VOICE_QUALITY_UNCERTAIN",
                "severity": "info",
                "message": f"Voice quality status is {vq_status}.",
            })

    # Nasality (always UNCERTAIN by AudioHarness design)
    nas = rep.get("nasality")
    if isinstance(nas, dict):
        confidence["nasality"] = _extract_confidence(nas, "UNCERTAIN")
        measurements["nasality_low_to_mid_ratio"] = nas.get("low_to_mid_energy_ratio")

    # Clarity (INFERRED by AudioHarness design)
    clar = rep.get("clarity")
    if isinstance(clar, dict):
        confidence["clarity"] = _extract_confidence(clar, "INFERRED")
        measurements["clarity_mean_spectral_flatness"] = clar.get("mean_spectral_flatness")
        measurements["clarity_mean_zcr"] = clar.get("mean_zero_crossing_rate")

    # INFERRED block
    inferred = rep.get("INFERRED")
    if isinstance(inferred, dict):
        measurements["baseline_local_rate"] = inferred.get("baseline_local_rate")

    # Speech regions: prefer AudioHarness `phrases` (marked INFERRED speech regions, NOT semantic sentences),
    # else derive complement of MEASURED silence_regions_sec.
    phrases = rep.get("phrases")
    if isinstance(phrases, list) and phrases:
        confidence["phrases"] = "INFERRED"
        for idx, ph in enumerate(phrases):
            if isinstance(ph, dict) and ph.get("start") is not None and ph.get("end") is not None:
                s, e = float(ph["start"]), float(ph["end"])
                if e > s:
                    speech_regions.append({
                        "index": int(ph.get("index", idx)),
                        "start": round(s, 3),
                        "end": round(e, 3),
                        "duration_sec": round(e - s, 3),
                        "speaking_rate": ph.get("speaking_rate"),
                        "pause_before_sec": ph.get("pause_before_sec"),
                        "pause_after_sec": ph.get("pause_after_sec"),
                        "pitch_contour": ph.get("pitch_contour"),
                        "classification": "speech_region",
                        "confidence": "INFERRED",
                        "source": "audio_harness.phrases",
                    })
    elif silence_regions:
        confidence["phrases"] = "INFERRED"
        cursor = 0.0
        idx = 0
        for sil in silence_regions:
            if sil["start"] > cursor + 0.05:
                speech_regions.append({
                    "index": idx,
                    "start": round(cursor, 3),
                    "end": round(sil["start"], 3),
                    "duration_sec": round(sil["start"] - cursor, 3),
                    "classification": "speech_region",
                    "confidence": "INFERRED",
                    "source": "derived_from_silence_regions",
                })
                idx += 1
            cursor = sil["end"]
        if wav_duration > cursor + 0.05:
            speech_regions.append({
                "index": idx,
                "start": round(cursor, 3),
                "end": round(wav_duration, 3),
                "duration_sec": round(wav_duration - cursor, 3),
                "classification": "speech_region",
                "confidence": "INFERRED",
                "source": "derived_from_silence_regions",
            })

    # ASR status preservation
    asr = rep.get("asr")
    if isinstance(asr, dict):
        confidence["asr"] = _extract_confidence(asr, "UNAVAILABLE")

    # Speaking rate & pause QA checks
    rate = measurements["speaking_rate_syll_per_sec"]
    if isinstance(rate, (int, float)):
        if rate > thresholds.max_speaking_rate_sps:
            warnings.append({
                "code": "EXCESSIVE_SPEAKING_RATE",
                "severity": "warning",
                "message": (
                    f"Speaking rate ({rate:.2f} events/sec) exceeds restrained documentary threshold "
                    f"({thresholds.max_speaking_rate_sps:.2f} events/sec)."
                ),
            })
        elif rate < thresholds.min_speaking_rate_sps:
            warnings.append({
                "code": "VERY_SLOW_SPEAKING_RATE",
                "severity": "info",
                "message": f"Speaking rate ({rate:.2f} events/sec) is below {thresholds.min_speaking_rate_sps:.2f} events/sec.",
            })

    if silence_regions:
        total_sil = sum(s["duration_sec"] for s in silence_regions)
        pause_ratio = total_sil / max(wav_duration, 1e-6)
        if pause_ratio < thresholds.min_pause_ratio:
            warnings.append({
                "code": "INSUFFICIENT_PAUSES",
                "severity": "warning",
                "message": f"Total pause ratio ({pause_ratio:.3f}) is below {thresholds.min_pause_ratio:.3f}; narration may feel rushed.",
            })
        for s in silence_regions:
            if s["duration_sec"] > thresholds.max_single_pause_sec:
                warnings.append({
                    "code": "ABNORMAL_LONG_PAUSE",
                    "severity": "warning",
                    "message": f"Pause at {s['start']}s–{s['end']}s lasts {s['duration_sec']}s (> {thresholds.max_single_pause_sec}s).",
                })
    elif confidence["overall_qa"] == "MEASURED":
        warnings.append({
            "code": "NO_SILENCE_REGIONS_DETECTED",
            "severity": "warning",
            "message": "Layer 1 report contains zero silence regions; insufficient pause information for automatic beat timing.",
        })

    return measurements, confidence, speech_regions, silence_regions, warnings, prov


def _parse_word_timestamps(
    timestamps_path: Optional[Path],
    wav_duration: float,
    thresholds: QAThresholds,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Parse optional word-level timestamps JSON.
    Accepts either a list of {word, start, end} dicts or {"words": [...]}.
    Returns: (sentences, candidate_pauses, warnings, provenance)
    Never invents sentence boundaries when timestamps are missing or invalid.
    """
    warnings: List[Dict[str, Any]] = []
    sentences: List[Dict[str, Any]] = []
    candidate_pauses: List[Dict[str, Any]] = []
    prov: Dict[str, Any] = {
        "timestamps_path": str(timestamps_path) if timestamps_path else None,
        "timestamps_status": "MISSING",
        "word_count": 0,
    }

    if timestamps_path is None:
        return sentences, candidate_pauses, warnings, prov

    if not timestamps_path.exists():
        prov["timestamps_status"] = "NOT_FOUND"
        warnings.append({
            "code": "TIMESTAMPS_NOT_FOUND",
            "severity": "warning",
            "message": f"Word timestamps file not found: {timestamps_path}",
        })
        return sentences, candidate_pauses, warnings, prov

    try:
        raw = json.loads(timestamps_path.read_text(encoding="utf-8"))
    except Exception as exc:
        prov["timestamps_status"] = "MALFORMED"
        warnings.append({
            "code": "TIMESTAMPS_MALFORMED",
            "severity": "error",
            "message": f"Failed to parse word timestamps JSON: {exc}",
        })
        return sentences, candidate_pauses, warnings, prov

    words = raw.get("words") if isinstance(raw, dict) else raw
    if not isinstance(words, list) or not words:
        prov["timestamps_status"] = "MALFORMED"
        warnings.append({
            "code": "TIMESTAMPS_EMPTY_OR_INVALID",
            "severity": "warning",
            "message": "Word timestamps JSON contains no valid word list.",
        })
        return sentences, candidate_pauses, warnings, prov

    # Validate individual word intervals, ordering, and overlaps
    valid_words: List[Dict[str, Any]] = []
    prev_start = -1.0
    prev_end = -1.0
    has_ordering_error = False

    for idx, w in enumerate(words):
        if not isinstance(w, dict) or "start" not in w or "end" not in w:
            warnings.append({
                "code": "INVALID_WORD_ENTRY",
                "severity": "error",
                "message": f"Word entry #{idx} missing start/end fields.",
            })
            has_ordering_error = True
            continue
        s, e = float(w["start"]), float(w["end"])
        text = str(w.get("word", w.get("text", ""))).strip()
        if s < 0 or e <= s:
            warnings.append({
                "code": "INVALID_TIMESTAMP_ORDERING",
                "severity": "error",
                "message": f"Word #{idx} ('{text}') has invalid interval [{s}, {e}].",
            })
            has_ordering_error = True
            continue
        if s < prev_start - 1e-6:
            warnings.append({
                "code": "INVALID_TIMESTAMP_ORDERING",
                "severity": "error",
                "message": f"Word #{idx} ('{text}') starts at {s}s before previous word start {prev_start}s.",
            })
            has_ordering_error = True
            continue
        if s < prev_end - 1e-6:
            warnings.append({
                "code": "OVERLAPPING_WORD_TIMESTAMPS",
                "severity": "warning",
                "message": f"Word #{idx} ('{text}') starts at {s}s overlapping previous word end {prev_end}s.",
            })
        if e > wav_duration + 0.5:
            warnings.append({
                "code": "TIMESTAMP_EXCEEDS_DURATION",
                "severity": "warning",
                "message": f"Word #{idx} ('{text}') ends at {e}s beyond WAV duration ({wav_duration:.2f}s).",
            })
        valid_words.append({"word": text, "start": round(s, 3), "end": round(e, 3)})
        prev_start = s
        prev_end = max(prev_end, e)

    prov["word_count"] = len(valid_words)
    prov["timestamps_sha256"] = _sha256_file(timestamps_path)

    if has_ordering_error and not valid_words:
        prov["timestamps_status"] = "INVALID"
        return sentences, candidate_pauses, warnings, prov

    prov["timestamps_status"] = "LOADED_WITH_WARNINGS" if has_ordering_error else "LOADED"

    # Group words into genuine sentence/phrase intervals using punctuation or natural gaps
    buf: List[Dict[str, Any]] = []
    sent_idx = 1

    def _flush(items: List[Dict[str, Any]], idx_num: int):
        if not items:
            return
        sentences.append({
            "id": f"sent_{idx_num:02d}",
            "start": items[0]["start"],
            "end": items[-1]["end"],
            "text": " ".join(w["word"] for w in items).strip(),
            "word_count": len(items),
            "words": items,
            "classification": "word_aligned_sentence",
            "confidence": "MEASURED",
            "source": "word_timestamps",
        })

    for i, w in enumerate(valid_words):
        if buf:
            gap = w["start"] - buf[-1]["end"]
            prev_ends_sent = buf[-1]["word"].endswith((".", "?", "!"))
            if prev_ends_sent or gap >= thresholds.sentence_gap_sec:
                _flush(buf, sent_idx)
                # Candidate pause at genuine inter-sentence / inter-phrase boundary
                if gap >= thresholds.candidate_pause_min_gap_sec or prev_ends_sent:
                    candidate_pauses.append({
                        "source_time": round(buf[-1]["end"] + max(0.0, gap * 0.5), 3),
                        "duration": thresholds.default_reveal_pause_sec,
                        "position": "before",
                        "label": f"candidate_pause_before_sent_{sent_idx + 1:02d}",
                        "observed_gap_sec": round(max(0.0, gap), 3),
                        "confidence": "INFERRED",
                    })
                sent_idx += 1
                buf = []
        buf.append(w)
    _flush(buf, sent_idx)

    return sentences, candidate_pauses, warnings, prov


def run_dialogue_intake(
    dialogue_wav: str | Path,
    qa_path: Optional[str | Path] = None,
    timestamps_path: Optional[str | Path] = None,
    project_path: Optional[str | Path] = None,
    out_timeline_path: Optional[str | Path] = None,
    report_path: Optional[str | Path] = None,
    converted_wav: Optional[str | Path] = None,
    converted_qa_approved: bool = False,
    apply_candidate_pauses: bool = False,
    thresholds: Optional[QAThresholds] = None,
) -> IntakeResult:
    """
    Execute read-only dialogue intake:
      1. Inspect source dialogue WAV (immutable; never written to).
      2. Ingest optional AudioHarness Layer 1 QA JSON.
      3. Ingest optional word-level timestamp JSON.
      4. Enforce non-destructive QA gate & optional future converted-WAV selection policy.
      5. Optionally augment a copy of an existing cinematic timeline and validate it.
      6. Always emit a deterministic JSON intake report.
    """
    cfg = thresholds or QAThresholds()
    orig_wav = Path(dialogue_wav).resolve()
    if not orig_wav.exists():
        raise FileNotFoundError(f"Dialogue WAV not found: {orig_wav}")

    warnings: List[Dict[str, Any]] = []

    # Quality-based dialogue selection (default: original WAV; converted WAV requires explicit QA approval)
    selected_wav = orig_wav
    selection_reason = "default_original_dialogue"
    if converted_wav is not None:
        conv_p = Path(converted_wav).resolve()
        if converted_qa_approved and conv_p.exists():
            selected_wav = conv_p
            selection_reason = "converted_wav_explicitly_qa_approved"
        else:
            warnings.append({
                "code": "CONVERTED_WAV_NOT_APPROVED",
                "severity": "warning",
                "message": "Converted WAV was supplied without explicit QA approval (or missing); keeping original dialogue WAV.",
            })

    # Inspect audio via read-only ffprobe + EBU R128 analysis
    meta = probe_audio(selected_wav)
    ana = analyze_audio_file(selected_wav)
    wav_sha = _sha256_file(selected_wav)

    if meta["sample_rate"] not in cfg.supported_sample_rates:
        warnings.append({
            "code": "NONSTANDARD_SAMPLE_RATE",
            "severity": "warning",
            "message": f"Source sample rate {meta['sample_rate']} Hz is outside preferred broadcast rates {list(cfg.supported_sample_rates)}.",
        })
    if ana.clipped_samples > cfg.max_clipped_samples:
        warnings.append({
            "code": "DIALOGUE_CLIPPING",
            "severity": "error",
            "message": f"Detected {ana.clipped_samples} clipped samples in dialogue audio (threshold={cfg.max_clipped_samples}).",
        })
    if ana.true_peak_dbtp > cfg.max_true_peak_dbtp:
        warnings.append({
            "code": "HIGH_TRUE_PEAK",
            "severity": "warning",
            "message": f"Dialogue true peak ({ana.true_peak_dbtp} dBTP) exceeds {cfg.max_true_peak_dbtp} dBTP.",
        })

    # Check optional AudioHarness dependencies (informational; never fails when JSON is provided)
    opt_deps = _check_optional_dependencies()
    missing_deps = sorted([k for k, v in opt_deps.items() if not v])
    if missing_deps:
        warnings.append({
            "code": "MISSING_OPTIONAL_DEPENDENCIES",
            "severity": "info",
            "message": f"Optional AudioHarness live-analysis packages not installed: {', '.join(missing_deps)}. Pre-generated QA JSON ingestion works without them.",
        })

    # Ingest Layer 1 QA report
    qa_p = Path(qa_path).resolve() if qa_path else None
    measurements, confidence, speech_regions, silence_regions, qa_warns, qa_prov = _parse_audioharness_qa(
        qa_p, ana.duration_sec, cfg
    )
    warnings.extend(qa_warns)

    # Ingest word-level timestamps
    ts_p = Path(timestamps_path).resolve() if timestamps_path else None
    sentences, candidate_pauses, ts_warns, ts_prov = _parse_word_timestamps(
        ts_p, ana.duration_sec, cfg
    )
    warnings.extend(ts_warns)

    # Optional timeline augmentation (never overwrites original project file)
    augmented: Optional[Dict[str, Any]] = None
    timeline_valid: Optional[bool] = None
    timeline_error: Optional[str] = None
    tl_out_p: Optional[Path] = Path(out_timeline_path).resolve() if out_timeline_path else None
    timeline_status = "NOT_REQUESTED"

    if project_path is not None:
        proj_p = Path(project_path).resolve()
        if tl_out_p is None:
            tl_out_p = proj_p.with_name(f"{proj_p.stem}.intake.json")
        if tl_out_p == proj_p:
            raise ValueError("Refusing to overwrite original project file; specify a distinct --out path.")

        try:
            orig_proj = load_timeline(proj_p)
            augmented = copy.deepcopy(orig_proj)

            # Set dialogue asset path relative to output timeline directory when possible
            try:
                rel_asset = str(selected_wav.relative_to(tl_out_p.parent))
            except ValueError:
                rel_asset = str(selected_wav)
            augmented.setdefault("dialogue", {})["asset"] = rel_asset

            # Populate cinematic schema-compatible dialogue.sentences ONLY when genuine word-aligned sentences exist
            if sentences and not augmented["dialogue"].get("sentences"):
                augmented["dialogue"]["sentences"] = [
                    {"id": s["id"], "start": s["start"], "end": s["end"], "gain_db": 0.0}
                    for s in sentences
                ]

            # Optionally populate candidate pauses only if explicitly enabled and none exist yet
            if apply_candidate_pauses and candidate_pauses and not augmented["dialogue"].get("pauses"):
                augmented["dialogue"]["pauses"] = [
                    {
                        "source_time": p["source_time"],
                        "duration": p["duration"],
                        "position": p["position"],
                        "label": p["label"],
                    }
                    for p in candidate_pauses
                ]

            val_warnings = validate_timeline(augmented, base_dir=tl_out_p.parent, check_assets=True)
            for vw in val_warnings:
                warnings.append({"code": "TIMELINE_VALIDATION_WARNING", "severity": "warning", "message": vw})

            tl_out_p.parent.mkdir(parents=True, exist_ok=True)
            tl_out_p.write_text(json.dumps(augmented, indent=2, sort_keys=False), encoding="utf-8")
            timeline_valid = True
            timeline_status = "VALIDATED_AND_WRITTEN"
        except (TimelineValidationError, Exception) as exc:
            timeline_valid = False
            timeline_error = str(exc)
            timeline_status = "VALIDATION_FAILED"
            warnings.append({
                "code": "TIMELINE_INTEGRATION_FAILED",
                "severity": "error",
                "message": timeline_error,
            })

    report: Dict[str, Any] = {
        "adapter_version": ADAPTER_VERSION,
        "source_audio": {
            "original_path": str(orig_wav),
            "selected_path": str(selected_wav),
            "selection_reason": selection_reason,
            "sha256": wav_sha,
            "duration_sec": ana.duration_sec,
            "sample_rate": meta["sample_rate"],
            "channels": meta["channels"],
            "format": meta["codec"],
            "integrated_lufs": ana.integrated_lufs,
            "true_peak_dbtp": ana.true_peak_dbtp,
            "clipped_samples": ana.clipped_samples,
        },
        "layer1_measurements": measurements,
        "measurement_confidence": confidence,
        "speech_regions": speech_regions,
        "silence_regions": silence_regions,
        "sentences": sentences,
        "candidate_pauses": candidate_pauses,
        "qa_warnings": warnings,
        "qa_thresholds": asdict(cfg),
        "optional_dependencies": opt_deps,
        "provenance": {
            **qa_prov,
            **ts_prov,
            "source_project_path": str(Path(project_path).resolve()) if project_path else None,
            "output_timeline_path": str(tl_out_p) if (tl_out_p and timeline_valid) else None,
        },
        "timeline_integration": {
            "status": timeline_status,
            "valid": timeline_valid,
            "error": timeline_error,
        },
    }

    rep_p: Optional[Path] = Path(report_path).resolve() if report_path else None
    if rep_p is not None:
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return IntakeResult(
        report=report,
        report_path=rep_p,
        augmented_timeline=augmented if timeline_valid else None,
        timeline_out_path=tl_out_p if timeline_valid else None,
        timeline_valid=timeline_valid,
        timeline_error=timeline_error,
    )
