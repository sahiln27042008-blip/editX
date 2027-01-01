"""
Automated verification test suite for cinematic_audio (14 tests covering all subsystems):
  1. Timeline parsing and schema validation
  2. Scene-boundary alignment
  3. Foley event timing
  4. Music stem automation
  5. Pause and dropout behaviour
  6. Room-tone transition behaviour (hard-cut & fade, zero click discontinuities)
  7. Dynamic EQ operation (presence-band reduction vs. sub-bass preservation)
  8. Mid/Side processing
  9. Mono compatibility
 10. Loudness and true-peak compliance
 11. Clipping detection
 12. Missing and corrupt assets
 13. Deterministic rendering
 14. Repeat-render bit-exact comparison
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cinematic_audio.dsp import (
    analyze_audio_file,
    apply_dynamic_eq_carve,
    apply_mid_side_width,
    bandpass_filter,
    compute_stereo_metrics,
    insert_asymmetric_pauses,
    lowpass_filter,
)
from cinematic_audio.engine import render_project
from cinematic_audio.generators import generate_foley, generate_music_stem, generate_room_tone, generate_sub_bass
from cinematic_audio.io_utils import read_audio, write_wav
from cinematic_audio.schema import TimelineValidationError, validate_timeline


def _make_speech_fixture(sr: int = 48000, duration: float = 6.0) -> np.ndarray:
    """Synthetic harmonic vocal-band fixture with speech-like bursts."""
    t = np.arange(int(sr * duration)) / sr
    carrier = (
        0.5 * np.sin(2 * np.pi * 165 * t)
        + 0.3 * np.sin(2 * np.pi * 495 * t)
        + 0.25 * np.sin(2 * np.pi * 2200 * t)
    )
    # 3 distinct speech phrases with gaps
    env = np.zeros_like(t)
    for s, e in [(0.3, 1.8), (2.2, 3.8), (4.3, 5.6)]:
        m = (t >= s) & (t <= e)
        env[m] = 0.45
    return carrier * env


class TestCinematicAudioEngine(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="test_ca_")
        self.tmp = Path(self._tmp.name)
        self.sr = 48000
        self.dlg_wav = self.tmp / "speech.wav"
        write_wav(self.dlg_wav, _make_speech_fixture(self.sr, 6.0), self.sr, subtype="PCM_24")

    def tearDown(self):
        self._tmp.cleanup()

    def _base_project(self, name: str = "unit_test") -> dict:
        return {
            "project": {
                "name": name,
                "sample_rate": self.sr,
                "channels": 2,
                "duration": 7.0,
                "seed": 42,
                "export_stems": True,
                "export_mp3": False,
            },
            "dialogue": {
                "asset": str(self.dlg_wav),
                "gain_db": 0.0,
                "highpass_hz": 75.0,
                "compression": {"enabled": True, "threshold_db": -20.0, "ratio": 2.2},
                "deesser": {"enabled": True},
                "pauses": [{"source_time": 4.0, "duration": 0.8, "position": "before", "label": "reveal"}],
                "sentences": [
                    {"id": "s1", "start": 0.3, "end": 1.8, "gain_db": 0.0},
                    {"id": "s2", "start": 2.2, "end": 3.8, "gain_db": -1.5, "music_overrides": {"motif": None}},
                ],
            },
            "scenes": [
                {
                    "id": "sc1",
                    "start": 0.0,
                    "end": 3.5,
                    "ambience": {"procedural": "server_room", "gain_db": -28.0, "transition": "hard_cut", "hum_hz": 50.0},
                    "music": {"drone": -22.0, "pulse": None, "motif": -24.0},
                },
                {
                    "id": "sc2",
                    "start": 3.5,
                    "end": 7.0,
                    "ambience": {"procedural": "rooftop_wind", "gain_db": -28.0, "transition": "fade", "fade_ms": 120.0},
                    "music": {"drone": -24.0, "pulse": -22.0, "motif": None},
                },
            ],
            "events": [
                {"type": "foley", "procedural": "relay_click", "time": 2.0, "gain_db": -12.0, "pan": -0.35},
                {"type": "music_dropout", "time": 4.1, "duration": 0.9, "keep_ambience": True},
                {"type": "sub_bass", "time": 4.2, "duration": 1.6, "frequency": 45.0, "gain_db": -16.0, "upper_harmonics": True},
            ],
            "dynamic_eq": {
                "enabled": True,
                "freq_low_hz": 1500.0,
                "freq_high_hz": 4500.0,
                "max_attenuation_db": 3.5,
            },
            "mid_side": {"enabled": True, "dialogue_width": 0.0, "sub_bass_width": 0.0, "ambience_width": 1.25, "music_width": 1.15},
            "mastering": {"enabled": True, "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
        }

    # 1. Timeline parsing and schema validation
    def test_01_schema_validation(self):
        proj = self._base_project()
        warnings = validate_timeline(proj, base_dir=self.tmp, check_assets=True)
        self.assertEqual(warnings, [])

        bad = self._base_project()
        bad["scenes"][0]["end"] = 0.0  # invalid end <= start
        with self.assertRaises(TimelineValidationError):
            validate_timeline(bad, base_dir=self.tmp, check_assets=True)

    # 2. Scene-boundary alignment
    def test_02_scene_boundary_alignment(self):
        proj = self._base_project("boundary_test")
        proj["scenes"][0]["ambience"]["gain_db"] = -14.0
        proj["scenes"][1]["ambience"] = None  # silence ambience in scene 2
        tl = self.tmp / "boundary.json"
        tl.write_text(json.dumps(proj))
        res = render_project(tl, output_wav=self.tmp / "boundary.wav")
        amb, _ = read_audio(res.stems["ambience"], target_sr=self.sr)
        rms_s1 = float(np.sqrt(np.mean(amb[: int(3.4 * self.sr)] ** 2)))
        rms_s2 = float(np.sqrt(np.mean(amb[int(3.6 * self.sr) :] ** 2)))
        self.assertGreater(rms_s1, 0.01)
        self.assertLess(rms_s2, 1e-6)

    # 3. Foley event timing
    def test_03_foley_event_timing(self):
        proj = self._base_project("foley_test")
        tl = self.tmp / "foley.json"
        tl.write_text(json.dumps(proj))
        res = render_project(tl, output_wav=self.tmp / "foley.wav")
        foley, _ = read_audio(res.stems["foley"], target_sr=self.sr)
        peak_idx = int(np.argmax(np.abs(foley[:, 0])))
        peak_time = peak_idx / self.sr
        self.assertAlmostEqual(peak_time, 2.0, delta=0.05)

    # 4. Music stem automation (scene activation + sentence override)
    def test_04_music_stem_automation(self):
        proj = self._base_project("stem_test")
        tl = self.tmp / "stem.json"
        tl.write_text(json.dumps(proj))
        res = render_project(tl, output_wav=self.tmp / "stem.wav")
        pulse, _ = read_audio(res.stems["music_pulse"], target_sr=self.sr)
        # Pulse is inactive in sc1 (0..3.5s) and active in sc2 (5.2..6.8s after dropout)
        rms_off = float(np.sqrt(np.mean(pulse[int(0.5 * self.sr) : int(3.0 * self.sr)] ** 2)))
        rms_on = float(np.sqrt(np.mean(pulse[int(5.2 * self.sr) : int(6.6 * self.sr)] ** 2)))
        self.assertLess(rms_off, 1e-5)
        self.assertGreater(rms_on, 0.003)

    # 5. Asymmetric pause and music dropout behaviour
    def test_05_pause_and_dropout(self):
        sig = np.ones(self.sr * 4, dtype=np.float64) * 0.2
        spliced, log = insert_asymmetric_pauses(sig, self.sr, [{"source_time": 2.0, "duration": 0.75}])
        self.assertEqual(len(spliced), int(round(4.75 * self.sr)))
        self.assertLess(float(np.max(np.abs(spliced[int(2.1 * self.sr) : int(2.65 * self.sr)]))), 1e-6)
        self.assertEqual(len(log), 1)

        proj = self._base_project("dropout_test")
        tl = self.tmp / "dropout.json"
        tl.write_text(json.dumps(proj))
        res = render_project(tl, output_wav=self.tmp / "dropout.wav")
        mus, _ = read_audio(res.stems["music_bus"], target_sr=self.sr)
        amb, _ = read_audio(res.stems["ambience"], target_sr=self.sr)
        # Inside dropout (4.25..4.85s): music must be silent, ambience preserved
        mus_drop = float(np.sqrt(np.mean(mus[int(4.25 * self.sr) : int(4.85 * self.sr)] ** 2)))
        amb_drop = float(np.sqrt(np.mean(amb[int(4.25 * self.sr) : int(4.85 * self.sr)] ** 2)))
        self.assertLess(mus_drop, 1e-5)
        self.assertGreater(amb_drop, 0.001)

    # 6. Room-tone transition behaviour (zero click discontinuity)
    def test_06_room_tone_transitions_no_clicks(self):
        proj = self._base_project("room_test")
        tl = self.tmp / "room.json"
        tl.write_text(json.dumps(proj))
        res = render_project(tl, output_wav=self.tmp / "room.wav")
        amb, _ = read_audio(res.stems["ambience"], target_sr=self.sr)
        # Inspect sample-to-sample derivative across boundary at 3.5s
        b_idx = int(3.5 * self.sr)
        window = amb[b_idx - 500 : b_idx + 500, 0]
        max_step = float(np.max(np.abs(np.diff(window))))
        self.assertLess(max_step, 0.05)

    # 7. Dynamic EQ operation (carves 1.5–4.5 kHz while preserving sub-bass)
    def test_07_dynamic_eq_carving(self):
        t = np.arange(self.sr * 2) / self.sr
        bed_low = 0.25 * np.sin(2 * np.pi * 100 * t)
        bed_mid = 0.25 * np.sin(2 * np.pi * 2500 * t)
        bed = np.column_stack([bed_low + bed_mid, bed_low + bed_mid])
        voice = np.zeros_like(t)
        voice[int(0.6 * self.sr) : int(1.6 * self.sr)] = 0.5 * np.sin(2 * np.pi * 300 * t[int(0.6 * self.sr) : int(1.6 * self.sr)])

        carved, stats = apply_dynamic_eq_carve(bed, voice, self.sr, 1500.0, 4500.0, max_attenuation_db=4.0, enabled=True)
        self.assertGreater(stats["max_gr_db"], 2.0)

        # Mid band during speech should drop clearly; 100 Hz band should remain virtually untouched
        seg = slice(int(0.8 * self.sr), int(1.4 * self.sr))
        mid_orig = float(np.sqrt(np.mean(bandpass_filter(bed[:, 0], self.sr, 1500, 4500)[seg] ** 2)))
        mid_carv = float(np.sqrt(np.mean(bandpass_filter(carved[:, 0], self.sr, 1500, 4500)[seg] ** 2)))
        low_orig = float(np.sqrt(np.mean(lowpass_filter(bed[:, 0], self.sr, 300)[seg] ** 2)))
        low_carv = float(np.sqrt(np.mean(lowpass_filter(carved[:, 0], self.sr, 300)[seg] ** 2)))
        self.assertLess(mid_carv, mid_orig * 0.82)
        self.assertAlmostEqual(low_carv, low_orig, delta=0.02)

    # 8. Mid/Side processing
    def test_08_mid_side_processing(self):
        st = generate_room_tone("rooftop_wind", 1.0, sr=self.sr, seed=11)
        mono_out = apply_mid_side_width(st, width=0.0)
        wide_out = apply_mid_side_width(st, width=1.4)
        self.assertLess(float(np.max(np.abs(mono_out[:, 0] - mono_out[:, 1]))), 1e-12)
        side_orig = float(np.sqrt(np.mean((st[:, 0] - st[:, 1]) ** 2)))
        side_wide = float(np.sqrt(np.mean((wide_out[:, 0] - wide_out[:, 1]) ** 2)))
        self.assertGreater(side_wide, side_orig * 1.2)

    # 9. Mono compatibility
    def test_09_mono_compatibility(self):
        proj = self._base_project("mono_compat")
        tl = self.tmp / "mono.json"
        tl.write_text(json.dumps(proj))
        res = render_project(tl, output_wav=self.tmp / "mono.wav")
        self.assertGreater(res.analysis.phase_correlation, 0.5)
        self.assertGreater(res.analysis.mono_energy_retention, 0.75)
        self.assertLess(abs(res.analysis.lr_balance_db), 1.5)

    # 10. Loudness and true-peak compliance
    def test_10_loudness_and_true_peak(self):
        proj = self._base_project("loudness_test")
        tl = self.tmp / "loudness.json"
        tl.write_text(json.dumps(proj))
        res = render_project(tl, output_wav=self.tmp / "loudness.wav")
        self.assertAlmostEqual(res.analysis.integrated_lufs, -14.0, delta=1.0)
        self.assertLessEqual(res.analysis.true_peak_dbtp, -0.95)

    # 11. Clipping detection
    def test_11_clipping_detection(self):
        clipped = np.ones((self.sr, 2), dtype=np.float64) * 1.0
        p = self.tmp / "clipped.wav"
        write_wav(p, clipped, self.sr, subtype="PCM_16")
        ana = analyze_audio_file(p)
        self.assertGreater(ana.clipped_samples, 0)

    # 12. Missing and corrupt assets
    def test_12_missing_and_corrupt_assets(self):
        proj = self._base_project("missing")
        proj["dialogue"]["asset"] = str(self.tmp / "does_not_exist.wav")
        with self.assertRaises(TimelineValidationError):
            validate_timeline(proj, base_dir=self.tmp, check_assets=True)

        corrupt = self.tmp / "corrupt.wav"
        corrupt.write_bytes(b"NOT_A_VALID_WAV_HEADER_12345")
        with self.assertRaises(ValueError):
            read_audio(corrupt, target_sr=self.sr)

    # 13. Deterministic procedural generators
    def test_13_deterministic_generators(self):
        a = generate_room_tone("server_room", 1.0, sr=self.sr, seed=777, hum_hz=50.0)
        b = generate_room_tone("server_room", 1.0, sr=self.sr, seed=777, hum_hz=50.0)
        np.testing.assert_array_equal(a, b)
        f1 = generate_foley("paper_slide", sr=self.sr, seed=888)
        f2 = generate_foley("paper_slide", sr=self.sr, seed=888)
        np.testing.assert_array_equal(f1, f2)
        s1 = generate_sub_bass(1.0, sr=self.sr, frequency=45.0)
        s2 = generate_sub_bass(1.0, sr=self.sr, frequency=45.0)
        np.testing.assert_array_equal(s1, s2)
        m1 = generate_music_stem("pulse", 1.5, sr=self.sr, seed=999)
        m2 = generate_music_stem("pulse", 1.5, sr=self.sr, seed=999)
        np.testing.assert_array_equal(m1, m2)

    # 14. Repeat-render bit-exact comparison
    def test_14_repeat_render_bit_exact(self):
        proj = self._base_project("det_render")
        tl = self.tmp / "det.json"
        tl.write_text(json.dumps(proj))
        out1 = self.tmp / "run1.wav"
        out2 = self.tmp / "run2.wav"
        render_project(tl, output_wav=out1, stems_dir=self.tmp / "s1")
        render_project(tl, output_wav=out2, stems_dir=self.tmp / "s2")
        h1 = hashlib.sha256(out1.read_bytes()).hexdigest()
        h2 = hashlib.sha256(out2.read_bytes()).hexdigest()
        self.assertEqual(h1, h2, "Repeat renders produced different SHA-256 hashes!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
