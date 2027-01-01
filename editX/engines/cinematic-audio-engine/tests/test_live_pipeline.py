"""Tests for live narration-to-cinematic-audio pipeline, forced alignment, and Voice Director metadata."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cinematic_audio.alignment import (
    check_alignment_backend,
    compare_transcripts,
    normalize_token,
    run_forced_alignment,
    validate_word_intervals,
)
from cinematic_audio.live_pipeline import run_audio_harness_layer1
from cinematic_audio.voice_director import load_voice_director, validate_voice_director


ENGINE_ROOT = Path(__file__).resolve().parent.parent
DEMO_WAV = ENGINE_ROOT / "examples" / "mumbai_vault" / "assets" / "narration_demo_30s.wav"
DEMO_PROJECT = ENGINE_ROOT / "examples" / "mumbai_vault" / "project_full.json"
DEMO_DIRECTOR = ENGINE_ROOT / "examples" / "mumbai_vault" / "voice_director_demo.json"
LIVE_QA_PYTHON = ENGINE_ROOT.parent / ".venv_live_qa" / "bin" / "python"
HARNESS_SCRIPT = Path("/tmp/audiooo_audit/audio_harness_project/layer1_infogiving/analysis/harness.py")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestLivePipeline(unittest.TestCase):
    def test_01_alignment_output_parsing_and_valid_intervals(self) -> None:
        words = [
            {"word": "At", "start": 0.0, "end": 0.25, "confidence": 0.98},
            {"word": "midnight,", "start": 0.26, "end": 0.85, "confidence": 0.95},
            {"word": "it", "start": 0.90, "end": 1.05, "confidence": 0.99},
            {"word": "stopped.", "start": 1.08, "end": 1.60, "confidence": 0.97},
        ]
        res = validate_word_intervals(words, duration_sec=2.0)
        self.assertTrue(res["valid"])
        self.assertEqual(res["word_count"], 4)
        self.assertEqual(res["uncertain_word_count"], 0)
        self.assertEqual(res["overlapping_pairs"], [])
        self.assertGreater(res["mean_confidence"], 0.9)

    def test_02_invalid_alignment_intervals_detected(self) -> None:
        words = [
            {"word": "bad_neg", "start": -0.5, "end": 0.2, "confidence": 0.9},
            {"word": "bad_order", "start": 0.8, "end": 0.5, "confidence": 0.9},
            {"word": "overlap", "start": 0.6, "end": 1.1, "confidence": 0.9},
            {"word": "too_late", "start": 1.2, "end": 3.5, "confidence": 0.9},
        ]
        res = validate_word_intervals(words, duration_sec=2.0)
        self.assertFalse(res["valid"])
        reasons = {item["reason"] for item in res["invalid_intervals"]}
        self.assertIn("negative_start", reasons)
        self.assertIn("start_gte_end", reasons)
        self.assertIn("out_of_order", reasons)
        self.assertIn("exceeds_duration", reasons)

    def test_03_transcript_mismatch_and_punctuation_normalization(self) -> None:
        self.assertEqual(normalize_token("Mumbai,"), "mumbai")
        self.assertEqual(normalize_token("don't!"), "don't")

        words_exact = [
            {"word": "Hello,", "start": 0.0, "end": 0.4, "confidence": 0.99},
            {"word": "Mumbai!", "start": 0.45, "end": 0.9, "confidence": 0.99},
        ]
        exact = compare_transcripts("hello mumbai", words_exact)
        self.assertEqual(exact["status"], "EXACT_MATCH")
        self.assertEqual(exact["wer"], 0.0)
        # Original spoken words preserved verbatim
        self.assertEqual(words_exact[1]["word"], "Mumbai!")

        words_mismatch = [
            {"word": "a", "start": 0.0, "end": 0.2, "confidence": 0.9},
            {"word": "relay", "start": 0.25, "end": 0.6, "confidence": 0.9},
            {"word": "flichard", "start": 0.65, "end": 1.0, "confidence": 0.45},
            {"word": "once", "start": 1.05, "end": 1.4, "confidence": 0.95},
        ]
        mismatch = compare_transcripts("a relay flickered once", words_mismatch)
        self.assertEqual(mismatch["status"], "MAJOR_MISMATCH")
        self.assertGreater(mismatch["wer"], 0.1)
        self.assertEqual(mismatch["mismatches"][0]["reference"], "flickered")
        self.assertEqual(mismatch["mismatches"][0]["observed"], "flichard")

    def test_04_missing_reference_transcript_is_not_verified(self) -> None:
        words = [{"word": "test", "start": 0.0, "end": 0.3, "confidence": 0.95}]
        res = compare_transcripts(None, words)
        self.assertEqual(res["status"], "UNVERIFIED_NO_REFERENCE")
        self.assertEqual(res["transcript_source"], "asr_generated")
        self.assertIsNone(res["wer"])

    def test_05_low_confidence_alignment_flagged(self) -> None:
        words = [
            {"word": "clear", "start": 0.0, "end": 0.3, "confidence": 0.95},
            {"word": "muffled", "start": 0.35, "end": 0.8, "confidence": 0.42},
        ]
        res = validate_word_intervals(words, duration_sec=1.0, low_conf_threshold=0.70)
        self.assertTrue(res["valid"])
        self.assertEqual(res["uncertain_word_count"], 1)
        self.assertEqual(res["uncertain_words"][0]["word"], "muffled")

    def test_06_missing_alignment_dependency_reported(self) -> None:
        with patch("cinematic_audio.alignment.check_alignment_backend", return_value={
            "available": False,
            "backend": "faster-whisper",
            "version": None,
            "error": "No module named 'faster_whisper'",
        }):
            with self.assertRaises(RuntimeError) as ctx:
                run_forced_alignment(DEMO_WAV)
            self.assertIn("faster-whisper is not installed", str(ctx.exception))

    def test_07_voice_director_schema_validation(self) -> None:
        loaded = load_voice_director(DEMO_DIRECTOR, duration_sec=25.78)
        self.assertFalse(loaded["applied_to_audio"])
        self.assertEqual(loaded["warnings"], [])
        self.assertEqual(loaded["metadata"]["delivery_style"], "restrained_investigative")

        with self.assertRaises(Exception):
            validate_voice_director({"emotional_state": "tense", "intensity": 1.8, "delivery_style": "fast"})
        with self.assertRaises(ValueError):
            validate_voice_director({
                "emotional_state": "tense",
                "intensity": 0.5,
                "delivery_style": "calm",
                "narrative_tension_trajectory": [
                    {"time_sec": 5.0, "tension": 0.3},
                    {"time_sec": 2.0, "tension": 0.5},
                ],
            })

    def test_08_failure_recovery_missing_files(self) -> None:
        with self.assertRaises(FileNotFoundError):
            run_forced_alignment(ENGINE_ROOT / "does_not_exist.wav")
        with self.assertRaises(FileNotFoundError):
            run_audio_harness_layer1(DEMO_WAV, ENGINE_ROOT / "missing_harness.py", "/tmp/unused_qa.json")

    def test_09_real_layer1_harness_execution_and_immutability(self) -> None:
        if not LIVE_QA_PYTHON.exists() or not HARNESS_SCRIPT.exists():
            self.skipTest("Isolated live-QA venv or harness.py not present in this environment.")

        sha_before = _sha256(DEMO_WAV)
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "real_qa.json"
            data = run_audio_harness_layer1(
                audio_path=DEMO_WAV,
                harness_script=HARNESS_SCRIPT,
                out_json=out_json,
                python_executable=LIVE_QA_PYTHON,
            )
            self.assertIn("report", data)
            self.assertIn("top_findings", data)
            report = data["report"]
            self.assertAlmostEqual(report["duration_sec"], 25.78, places=1)
            self.assertIn("MEASURED", report)
            self.assertIn("phrases", report)
            self.assertEqual(report["pitch"]["status"], "MEASURED")
            self.assertEqual(report["voice_quality"]["status"], "MEASURED")
            self.assertEqual(report["asr"]["status"], "MEASURED")
        self.assertEqual(sha_before, _sha256(DEMO_WAV))

    def test_10_deterministic_backend_check(self) -> None:
        first = check_alignment_backend()
        second = check_alignment_backend()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
