"""
18 automated unit and integration tests for cinematic_audio.intake_adapter:
  1. Valid dialogue ingestion
  2. Missing QA report
  3. Malformed QA report
  4. Missing measurement fields
  5. MEASURED/INFERRED/UNCERTAIN preservation
  6. Speech-region mapping (distinct from semantic sentences)
  7. Silence mapping
  8. Valid word timestamps
  9. Overlapping word timestamps
 10. Invalid timestamp ordering
 11. Missing word timestamps
 12. Clipping warnings
 13. Excessive speaking-rate warnings
 14. Original WAV immutability
 15. Existing timeline preservation
 16. Timeline schema validation
 17. Missing optional dependencies reporting
 18. Deterministic output for identical inputs
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cinematic_audio.intake_adapter import QAThresholds, run_dialogue_intake
from cinematic_audio.io_utils import write_wav
from cinematic_audio.schema import validate_timeline


def _make_clean_wav(path: Path, sr: int = 48000, duration: float = 5.0, amplitude: float = 0.25):
    t = np.arange(int(sr * duration)) / sr
    sig = amplitude * np.sin(2 * np.pi * 220 * t)
    write_wav(path, sig, sr, subtype="PCM_16")


def _sample_harness_report(wav_path: Path, duration: float = 5.0, rate: float = 3.2) -> dict:
    """Fixture matching actual audio_harness_project/layer1_infogiving/analysis/harness.py --json output."""
    return {
        "report": {
            "file": str(wav_path),
            "duration_sec": duration,
            "MEASURED": {
                "speaking_rate_syll_per_sec_overall": rate,
                "voiced_duration_sec": round(duration - 1.0, 2),
                "silence_regions_sec": [[1.4, 2.0], [3.5, 3.9]],
                "loudness_db_std": 6.4,
                "loudness_range_db": [-58.2, -3.1],
            },
            "pitch": {
                "status": "MEASURED",
                "f0_min_hz": 92.4,
                "f0_max_hz": 168.1,
                "f0_median_hz": 118.5,
                "f0_range_semitones": 10.4,
                "abrupt_pitch_changes": [],
            },
            "voice_quality": {
                "status": "UNCERTAIN",
                "note": "voice quality could not be computed: low voicing",
            },
            "nasality": {
                "status": "UNCERTAIN",
                "low_to_mid_energy_ratio": 0.412,
                "note": "Rough spectral proxy only — flagged as UNCERTAIN by design.",
            },
            "clarity": {
                "status": "INFERRED",
                "mean_spectral_flatness": 0.0124,
                "mean_zero_crossing_rate": 0.0681,
            },
            "INFERRED": {
                "fast_sections": [],
                "slow_sections": [],
                "long_sentence_regions": [],
                "baseline_local_rate": rate,
            },
            "phrases": [
                {"index": 0, "start": 0.1, "end": 1.4, "duration_sec": 1.3, "speaking_rate": 3.1, "pause_before_sec": 0.1, "pause_after_sec": 0.6, "pitch_contour": "falling"},
                {"index": 1, "start": 2.0, "end": 3.5, "duration_sec": 1.5, "speaking_rate": 3.3, "pause_before_sec": 0.6, "pause_after_sec": 0.4, "pitch_contour": "flat"},
                {"index": 2, "start": 3.9, "end": 4.9, "duration_sec": 1.0, "speaking_rate": 3.0, "pause_before_sec": 0.4, "pause_after_sec": 0.1, "pitch_contour": "falling"},
            ],
            "asr": {"status": "UNAVAILABLE", "note": "local ASR could not run"},
        },
        "top_findings": [],
    }


def _sample_project(wav_path: Path) -> dict:
    return {
        "project": {"name": "intake_test_proj", "sample_rate": 48000, "channels": 2, "duration": 5.0, "seed": 7},
        "dialogue": {"asset": str(wav_path), "gain_db": 0.0, "pauses": [], "sentences": []},
        "scenes": [{"id": "s1", "start": 0.0, "end": 5.0, "ambience": {"procedural": "indoor_room_tone", "gain_db": -34.0}, "music": None}],
        "events": [],
        "mastering": {"enabled": True, "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
    }


class TestDialogueIntakeAdapter(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="test_intake_")
        self.tmp = Path(self._tmp.name)
        self.wav = self.tmp / "narration.wav"
        _make_clean_wav(self.wav)
        self.qa = self.tmp / "harness_qa.json"
        self.qa.write_text(json.dumps(_sample_harness_report(self.wav), indent=2))
        self.words = self.tmp / "words.json"
        self.words.write_text(json.dumps({
            "words": [
                {"word": "At", "start": 0.10, "end": 0.25},
                {"word": "midnight.", "start": 0.30, "end": 0.90},
                {"word": "The", "start": 1.75, "end": 1.95},
                {"word": "vault", "start": 2.00, "end": 2.45},
                {"word": "opened.", "start": 2.50, "end": 3.10},
            ]
        }))
        self.proj = self.tmp / "project.json"
        self.proj.write_text(json.dumps(_sample_project(self.wav), indent=2))

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_valid_dialogue_ingestion(self):
        res = run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=self.words, report_path=self.tmp / "rep.json")
        self.assertEqual(res.report["source_audio"]["sample_rate"], 48000)
        self.assertEqual(res.report["source_audio"]["channels"], 1)
        self.assertEqual(res.report["layer1_measurements"]["speaking_rate_syll_per_sec"], 3.2)
        self.assertTrue((self.tmp / "rep.json").exists())

    def test_02_missing_qa_report(self):
        res = run_dialogue_intake(self.wav, qa_path=None)
        codes = [w["code"] for w in res.report["qa_warnings"]]
        self.assertIn("QA_REPORT_MISSING", codes)
        self.assertIsNone(res.report["layer1_measurements"]["speaking_rate_syll_per_sec"])

    def test_03_malformed_qa_report(self):
        bad = self.tmp / "bad.json"
        bad.write_text("{not valid json")
        res = run_dialogue_intake(self.wav, qa_path=bad)
        codes = [w["code"] for w in res.report["qa_warnings"]]
        self.assertIn("QA_REPORT_MALFORMED", codes)

    def test_04_missing_measurement_fields_remain_null(self):
        partial = self.tmp / "partial.json"
        partial.write_text(json.dumps({"report": {"duration_sec": 5.0, "MEASURED": {}}}))
        res = run_dialogue_intake(self.wav, qa_path=partial)
        self.assertIsNone(res.report["layer1_measurements"]["f0_median_hz"])
        self.assertIsNone(res.report["layer1_measurements"]["speaking_rate_syll_per_sec"])
        self.assertIsNone(res.report["layer1_measurements"]["hnr_db"])

    def test_05_confidence_categories_preserved(self):
        res = run_dialogue_intake(self.wav, qa_path=self.qa)
        conf = res.report["measurement_confidence"]
        self.assertEqual(conf["pitch"], "MEASURED")
        self.assertEqual(conf["clarity"], "INFERRED")
        self.assertEqual(conf["nasality"], "UNCERTAIN")
        self.assertEqual(conf["voice_quality"], "UNCERTAIN")
        self.assertIsNone(res.report["layer1_measurements"]["hnr_db"])

    def test_06_speech_region_mapping_distinct_from_sentences(self):
        res = run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=None)
        self.assertEqual(len(res.report["speech_regions"]), 3)
        self.assertEqual(res.report["speech_regions"][0]["classification"], "speech_region")
        self.assertEqual(res.report["speech_regions"][0]["confidence"], "INFERRED")
        # Without word timestamps, sentences[] must NOT be fabricated from speech regions
        self.assertEqual(res.report["sentences"], [])

    def test_07_silence_mapping(self):
        res = run_dialogue_intake(self.wav, qa_path=self.qa)
        self.assertEqual(len(res.report["silence_regions"]), 2)
        self.assertAlmostEqual(res.report["silence_regions"][0]["duration_sec"], 0.6, places=2)

    def test_08_valid_word_timestamps(self):
        res = run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=self.words)
        self.assertEqual(len(res.report["sentences"]), 2)
        self.assertEqual(res.report["sentences"][0]["text"], "At midnight.")
        self.assertEqual(res.report["sentences"][1]["text"], "The vault opened.")
        self.assertEqual(len(res.report["candidate_pauses"]), 1)

    def test_09_overlapping_word_timestamps(self):
        ov = self.tmp / "overlap.json"
        ov.write_text(json.dumps([
            {"word": "one", "start": 0.2, "end": 0.8},
            {"word": "two", "start": 0.6, "end": 1.1},
        ]))
        res = run_dialogue_intake(self.wav, timestamps_path=ov)
        codes = [w["code"] for w in res.report["qa_warnings"]]
        self.assertIn("OVERLAPPING_WORD_TIMESTAMPS", codes)

    def test_10_invalid_timestamp_ordering(self):
        bad_ts = self.tmp / "bad_order.json"
        bad_ts.write_text(json.dumps([
            {"word": "first", "start": 2.0, "end": 1.5},
            {"word": "second", "start": 0.5, "end": 0.9},
        ]))
        res = run_dialogue_intake(self.wav, timestamps_path=bad_ts)
        codes = [w["code"] for w in res.report["qa_warnings"]]
        self.assertIn("INVALID_TIMESTAMP_ORDERING", codes)

    def test_11_missing_word_timestamps_no_fabricated_pauses(self):
        res = run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=None)
        self.assertEqual(res.report["sentences"], [])
        self.assertEqual(res.report["candidate_pauses"], [])

    def test_12_clipping_warnings(self):
        clip_wav = self.tmp / "clipped.wav"
        _make_clean_wav(clip_wav, amplitude=1.0)
        res = run_dialogue_intake(clip_wav)
        codes = [w["code"] for w in res.report["qa_warnings"]]
        self.assertIn("DIALOGUE_CLIPPING", codes)

    def test_13_excessive_speaking_rate_warning(self):
        fast_qa = self.tmp / "fast_qa.json"
        fast_qa.write_text(json.dumps(_sample_harness_report(self.wav, rate=6.8)))
        res = run_dialogue_intake(self.wav, qa_path=fast_qa)
        codes = [w["code"] for w in res.report["qa_warnings"]]
        self.assertIn("EXCESSIVE_SPEAKING_RATE", codes)

    def test_14_original_wav_immutability(self):
        h_before = hashlib.sha256(self.wav.read_bytes()).hexdigest()
        run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=self.words, project_path=self.proj, out_timeline_path=self.tmp / "out_proj.json")
        h_after = hashlib.sha256(self.wav.read_bytes()).hexdigest()
        self.assertEqual(h_before, h_after)

    def test_15_existing_timeline_preservation(self):
        orig_bytes = self.proj.read_bytes()
        out_tl = self.tmp / "augmented.json"
        res = run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=self.words, project_path=self.proj, out_timeline_path=out_tl)
        self.assertEqual(self.proj.read_bytes(), orig_bytes)
        self.assertEqual(res.augmented_timeline["project"]["name"], "intake_test_proj")
        self.assertEqual(res.augmented_timeline["scenes"][0]["id"], "s1")

    def test_16_timeline_schema_validation(self):
        out_tl = self.tmp / "validated.json"
        res = run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=self.words, project_path=self.proj, out_timeline_path=out_tl)
        self.assertTrue(res.timeline_valid)
        validate_timeline(res.augmented_timeline, base_dir=out_tl.parent, check_assets=True)

    def test_17_missing_optional_dependencies_reported(self):
        res = run_dialogue_intake(self.wav, qa_path=self.qa)
        self.assertIn("optional_dependencies", res.report)
        self.assertIsInstance(res.report["optional_dependencies"], dict)

    def test_18_deterministic_output(self):
        r1 = self.tmp / "det1.json"
        r2 = self.tmp / "det2.json"
        t1 = self.tmp / "tl1.json"
        t2 = self.tmp / "tl2.json"
        run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=self.words, project_path=self.proj, out_timeline_path=t1, report_path=r1)
        run_dialogue_intake(self.wav, qa_path=self.qa, timestamps_path=self.words, project_path=self.proj, out_timeline_path=t2, report_path=r2)
        d1 = json.loads(r1.read_text())
        d2 = json.loads(r2.read_text())
        # Compare ignoring output_timeline_path which intentionally differs (tl1 vs tl2)
        d1["provenance"]["output_timeline_path"] = None
        d2["provenance"]["output_timeline_path"] = None
        self.assertEqual(d1, d2)
        self.assertEqual(t1.read_text(), t2.read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
