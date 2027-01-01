"""Forced alignment, ASR transcription validation, and word-interval QA.

Uses `faster-whisper` (MIT-licensed Whisper weights via CTranslate2 int8 CPU)
for English narration transcription and word-level timestamps without requiring
PyTorch or a GPU.

Design guarantees:
- Read-only with respect to the source narration WAV.
- Distinguishes clearly between a supplied reference transcript and an
  ASR-generated transcript (never claims alignment proves transcription accuracy).
- Handles punctuation and case normalization strictly for comparison, never
  silently altering spoken word tokens.
- Validates every word interval for duration bounds, ordering, overlaps, and
  alignment confidence.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_LOW_CONF_THRESHOLD = 0.70
DEFAULT_DURATION_SLACK_SEC = 0.05


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_token(word: str) -> str:
    """Normalize punctuation and casing strictly for comparison (never mutates output words)."""
    cleaned = word.strip().casefold()
    # Keep internal apostrophes (e.g., don't), strip outer punctuation
    cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", cleaned)
    cleaned = re.sub(r"[^\w']", "", cleaned)
    return cleaned


def tokenize_text(text: str) -> List[str]:
    """Split text into raw tokens preserving spoken words."""
    return [tok for tok in text.strip().split() if normalize_token(tok)]


def compare_transcripts(
    reference_text: Optional[str],
    observed_words: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare a supplied reference transcript against ASR/aligned word tokens.

    If no reference transcript is supplied, explicitly returns
    ``UNVERIFIED_NO_REFERENCE`` so callers never assume ASR output is verified.
    """
    obs_raw = [str(w.get("word", "")).strip() for w in observed_words]
    obs_norm = [normalize_token(w) for w in obs_raw if normalize_token(w)]
    obs_text = " ".join(w for w in obs_raw if w)

    if not reference_text or not reference_text.strip():
        return {
            "status": "UNVERIFIED_NO_REFERENCE",
            "transcript_source": "asr_generated",
            "reference_word_count": None,
            "observed_word_count": len(obs_norm),
            "matched_tokens": None,
            "wer": None,
            "mismatches": [],
            "observed_transcript": obs_text,
            "note": (
                "No reference transcript supplied; word timestamps come from ASR "
                "and do not independently establish transcription correctness."
            ),
        }

    ref_raw = tokenize_text(reference_text)
    ref_norm = [normalize_token(t) for t in ref_raw]

    sm = difflib.SequenceMatcher(a=ref_norm, b=obs_norm, autojunk=False)
    matched = 0
    substitutions = 0
    deletions = 0
    insertions = 0
    mismatches: List[Dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            matched += i2 - i1
        elif tag == "replace":
            span = max(i2 - i1, j2 - j1)
            substitutions += min(i2 - i1, j2 - j1)
            if (i2 - i1) > (j2 - j1):
                deletions += (i2 - i1) - (j2 - j1)
            elif (j2 - i1) > 0 and (j2 - j1) > (i2 - i1):
                insertions += (j2 - j1) - (i2 - i1)
            mismatches.append({
                "type": "replace",
                "reference": " ".join(ref_raw[i1:i2]),
                "observed": " ".join(obs_raw[j1:j2]),
                "ref_index_range": [i1, i2],
                "obs_index_range": [j1, j2],
            })
            _ = span
        elif tag == "delete":
            deletions += i2 - i1
            mismatches.append({
                "type": "deletion",
                "reference": " ".join(ref_raw[i1:i2]),
                "observed": "",
                "ref_index_range": [i1, i2],
                "obs_index_range": [j1, j2],
            })
        elif tag == "insert":
            insertions += j2 - j1
            mismatches.append({
                "type": "insertion",
                "reference": "",
                "observed": " ".join(obs_raw[j1:j2]),
                "ref_index_range": [i1, i2],
                "obs_index_range": [j1, j2],
            })

    denom = max(len(ref_norm), 1)
    wer = round((substitutions + deletions + insertions) / denom, 4)
    if wer == 0.0:
        status = "EXACT_MATCH"
    elif wer <= 0.10:
        status = "MINOR_MISMATCH"
    else:
        status = "MAJOR_MISMATCH"

    return {
        "status": status,
        "transcript_source": "reference_compared_against_asr",
        "reference_word_count": len(ref_norm),
        "observed_word_count": len(obs_norm),
        "matched_tokens": matched,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "wer": wer,
        "mismatches": mismatches,
        "reference_transcript": reference_text.strip(),
        "observed_transcript": obs_text,
    }


def validate_word_intervals(
    words: List[Dict[str, Any]],
    duration_sec: float,
    low_conf_threshold: float = DEFAULT_LOW_CONF_THRESHOLD,
    duration_slack_sec: float = DEFAULT_DURATION_SLACK_SEC,
) -> Dict[str, Any]:
    """Validate word-level timestamps strictly and return structured diagnostics."""
    warnings: List[Dict[str, Any]] = []
    uncertain_words: List[Dict[str, Any]] = []
    overlapping_pairs: List[Dict[str, Any]] = []
    invalid_intervals: List[Dict[str, Any]] = []

    prev_start: Optional[float] = None
    prev_end: Optional[float] = None
    prev_word: Optional[str] = None
    confs: List[float] = []

    for idx, entry in enumerate(words):
        w = str(entry.get("word", "")).strip()
        start = entry.get("start")
        end = entry.get("end")
        conf = entry.get("confidence")

        if start is None or end is None or not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            invalid_intervals.append({"index": idx, "word": w, "reason": "missing_or_non_numeric_timestamp"})
            warnings.append({
                "code": "INVALID_TIMESTAMP",
                "severity": "error",
                "message": f"Word #{idx} ('{w}') has missing or non-numeric timestamp.",
            })
            continue

        start_f = float(start)
        end_f = float(end)

        if start_f < -duration_slack_sec:
            invalid_intervals.append({"index": idx, "word": w, "start": start_f, "end": end_f, "reason": "negative_start"})
            warnings.append({
                "code": "NEGATIVE_TIMESTAMP",
                "severity": "error",
                "message": f"Word #{idx} ('{w}') starts before 0.0s ({start_f:.3f}s).",
            })

        if end_f <= start_f:
            invalid_intervals.append({"index": idx, "word": w, "start": start_f, "end": end_f, "reason": "start_gte_end"})
            warnings.append({
                "code": "NON_POSITIVE_DURATION",
                "severity": "error",
                "message": f"Word #{idx} ('{w}') has start >= end ({start_f:.3f}s >= {end_f:.3f}s).",
            })

        if end_f > duration_sec + duration_slack_sec:
            invalid_intervals.append({"index": idx, "word": w, "start": start_f, "end": end_f, "reason": "exceeds_duration"})
            warnings.append({
                "code": "TIMESTAMP_EXCEEDS_DURATION",
                "severity": "error",
                "message": f"Word #{idx} ('{w}') ends at {end_f:.3f}s beyond audio duration {duration_sec:.3f}s.",
            })

        if prev_start is not None and start_f < prev_start - 1e-6:
            invalid_intervals.append({"index": idx, "word": w, "start": start_f, "prev_start": prev_start, "reason": "out_of_order"})
            warnings.append({
                "code": "OUT_OF_ORDER_TIMESTAMP",
                "severity": "error",
                "message": f"Word #{idx} ('{w}') starts at {start_f:.3f}s before previous word '{prev_word}' ({prev_start:.3f}s).",
            })

        if prev_end is not None and start_f < prev_end - 1e-4:
            overlap_sec = round(prev_end - start_f, 4)
            overlapping_pairs.append({
                "prev_index": idx - 1,
                "prev_word": prev_word,
                "prev_end": prev_end,
                "index": idx,
                "word": w,
                "start": start_f,
                "overlap_sec": overlap_sec,
            })
            warnings.append({
                "code": "OVERLAPPING_WORD_TIMESTAMP",
                "severity": "warning",
                "message": f"Word #{idx} ('{w}') overlaps previous word '{prev_word}' by {overlap_sec:.3f}s.",
            })

        if isinstance(conf, (int, float)):
            conf_f = float(conf)
            confs.append(conf_f)
            if conf_f < low_conf_threshold:
                uncertain_words.append({
                    "index": idx,
                    "word": w,
                    "start": start_f,
                    "end": end_f,
                    "confidence": round(conf_f, 4),
                })

        prev_start = start_f
        prev_end = end_f
        prev_word = w

    mean_conf = round(sum(confs) / len(confs), 4) if confs else None
    min_conf = round(min(confs), 4) if confs else None
    coverage_sec = 0.0
    if words:
        valid_ends = [float(w["end"]) for w in words if isinstance(w.get("end"), (int, float))]
        valid_starts = [float(w["start"]) for w in words if isinstance(w.get("start"), (int, float))]
        if valid_starts and valid_ends:
            coverage_sec = round(max(valid_ends) - min(valid_starts), 3)

    return {
        "valid": len(invalid_intervals) == 0,
        "word_count": len(words),
        "invalid_intervals": invalid_intervals,
        "overlapping_pairs": overlapping_pairs,
        "uncertain_words": uncertain_words,
        "uncertain_word_count": len(uncertain_words),
        "mean_confidence": mean_conf,
        "min_confidence": min_conf,
        "low_conf_threshold": low_conf_threshold,
        "span_sec": coverage_sec,
        "warnings": warnings,
    }


def check_alignment_backend() -> Dict[str, Any]:
    """Check whether faster-whisper is importable in the current interpreter."""
    try:
        import faster_whisper  # type: ignore
        return {
            "available": True,
            "backend": "faster-whisper",
            "version": getattr(faster_whisper, "__version__", "unknown"),
            "license": "MIT (faster-whisper + OpenAI Whisper model weights)",
        }
    except ImportError as exc:
        return {
            "available": False,
            "backend": "faster-whisper",
            "version": None,
            "error": str(exc),
        }


def run_forced_alignment(
    audio_path: str | Path,
    model_size: str = "tiny.en",
    device: str = "cpu",
    compute_type: str = "int8",
    language: str = "en",
    reference_transcript: Optional[str] = None,
    low_conf_threshold: float = DEFAULT_LOW_CONF_THRESHOLD,
    out_json: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run real faster-whisper word-level transcription & alignment on a WAV file."""
    wav = Path(audio_path)
    if not wav.exists():
        raise FileNotFoundError(f"Audio file not found: {wav}")

    backend_info = check_alignment_backend()
    if not backend_info["available"]:
        raise RuntimeError(
            "faster-whisper is not installed in this Python environment. "
            "Run inside the isolated live-QA venv (.venv_live_qa/bin/python) "
            "or install faster-whisper."
        )

    from faster_whisper import WhisperModel  # type: ignore

    sha_before = _sha256_file(wav)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(
        str(wav),
        language=language,
        word_timestamps=True,
        vad_filter=False,
    )
    segs = list(segments)

    words: List[Dict[str, Any]] = []
    segment_summaries: List[Dict[str, Any]] = []
    for s in segs:
        segment_summaries.append({
            "start": round(float(s.start), 3),
            "end": round(float(s.end), 3),
            "text": s.text.strip(),
            "avg_logprob": round(float(s.avg_logprob), 4),
        })
        for w in (s.words or []):
            token = w.word.strip()
            if not token:
                continue
            words.append({
                "word": token,
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "confidence": round(float(w.probability), 4),
            })

    duration_sec = round(float(info.duration), 3)
    validation = validate_word_intervals(
        words=words,
        duration_sec=duration_sec,
        low_conf_threshold=low_conf_threshold,
    )
    transcript_validation = compare_transcripts(
        reference_text=reference_transcript,
        observed_words=words,
    )

    sha_after = _sha256_file(wav)
    result: Dict[str, Any] = {
        "schema_version": "1.0",
        "backend": {
            "name": "faster-whisper",
            "version": backend_info["version"],
            "model_size": model_size,
            "device": device,
            "compute_type": compute_type,
            "license": backend_info["license"],
        },
        "source_audio": {
            "path": str(wav.resolve()),
            "duration_sec": duration_sec,
            "language": info.language,
            "language_probability": round(float(info.language_probability), 4),
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "immutable": sha_before == sha_after,
        },
        "transcript": transcript_validation.get("observed_transcript", ""),
        "transcript_validation": transcript_validation,
        "quality_summary": validation,
        "segments": segment_summaries,
        "words": words,
    }

    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result
