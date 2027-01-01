"""End-to-end Live Narration-to-Cinematic-Audio pipeline runner.

Connects:
1. Real AudioHarness Layer 1 `harness.py` (run in isolated live-QA venv, never modified).
2. Real `faster-whisper` forced alignment & transcript validation (`alignment.py`).
3. Optional passive Voice Director metadata sidecar (`voice_director.py`).
4. Existing `intake_adapter.run_dialogue_intake` (zero duplicated ingestion logic).
5. Existing `cinematic_audio.engine.render_project` + broadcast loudness analysis.

Guarantees source narration WAV immutability (verified via SHA-256).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from .alignment import run_forced_alignment
from .engine import render_project
from .intake_adapter import run_dialogue_intake
from .schema import load_timeline, validate_timeline
from .voice_director import load_voice_director


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audio_harness_layer1(
    audio_path: str | Path,
    harness_script: str | Path,
    out_json: str | Path,
    python_executable: str | Path | None = None,
    timeout_sec: int = 300,
) -> Dict[str, Any]:
    """Execute the real unmodified AudioHarness `harness.py` in an isolated Python env.

    If `_bootstrap.py` is absent in the extracted AudioHarness archive, provides a
    read-only no-op shim directory strictly via `PYTHONPATH` without modifying the
    AudioHarness source repository.
    """
    wav = Path(audio_path)
    script = Path(harness_script)
    out = Path(out_json)

    if not wav.exists():
        raise FileNotFoundError(f"Audio file not found: {wav}")
    if not script.exists():
        raise FileNotFoundError(f"AudioHarness harness.py not found: {script}")

    py_bin = str(python_executable) if python_executable else os.environ.get("LIVE_QA_PYTHON", "python3")
    out.parent.mkdir(parents=True, exist_ok=True)

    analysis_dir = script.parent.resolve()
    layer1_dir = analysis_dir.parent.resolve()
    needs_shim = not (layer1_dir / "_bootstrap.py").exists() and not (analysis_dir / "_bootstrap.py").exists()

    with tempfile.TemporaryDirectory(prefix="live_qa_shim_") as shim_dir:
        env = os.environ.copy()
        py_paths = [str(analysis_dir)]
        if needs_shim:
            (Path(shim_dir) / "_bootstrap.py").write_text(
                "# Runtime no-op shim for missing _bootstrap.py in AudioHarness archive.\n",
                encoding="utf-8",
            )
            py_paths.insert(0, shim_dir)
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_paths)

        cmd = [py_bin, str(script.resolve()), str(wav.resolve()), "--json", str(out.resolve())]
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"AudioHarness Layer 1 failed (exit {proc.returncode}).\n"
                f"STDOUT: {proc.stdout[-1200:]}\nSTDERR: {proc.stderr[-1200:]}"
            )

    if not out.exists():
        raise RuntimeError(f"AudioHarness exited cleanly but did not write expected JSON: {out}")

    return json.loads(out.read_text(encoding="utf-8"))


def run_live_pipeline(
    dialogue_wav: str | Path,
    harness_script: str | Path,
    project_json: str | Path,
    out_dir: str | Path,
    python_executable: str | Path | None = None,
    reference_transcript_path: str | Path | None = None,
    voice_director_json: str | Path | None = None,
    whisper_model: str = "tiny.en",
    whisper_device: str = "cpu",
    whisper_compute_type: str = "int8",
    skip_render: bool = False,
) -> Dict[str, Any]:
    """Execute the full genuine narration-to-mastered-audio pipeline."""
    wav = Path(dialogue_wav).resolve()
    proj = Path(project_json).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not wav.exists():
        raise FileNotFoundError(f"Dialogue WAV not found: {wav}")
    if not proj.exists():
        raise FileNotFoundError(f"Project timeline JSON not found: {proj}")

    sha_before = _sha256_file(wav)
    proj_sha_before = _sha256_file(proj)

    qa_out = out / "layer1_harness_qa.json"
    align_out = out / "forced_alignment_words.json"
    intake_report_out = out / "dialogue_intake_report.json"
    augmented_timeline_out = out / "project.live_intake.json"
    rendered_wav_out = out / "master_cinematic_live.wav"
    stems_dir = out / "stems"

    # 1. Real AudioHarness Layer 1 analysis
    harness_data = run_audio_harness_layer1(
        audio_path=wav,
        harness_script=harness_script,
        out_json=qa_out,
        python_executable=python_executable,
    )
    duration_sec = float(harness_data.get("report", {}).get("duration_sec") or 0.0)

    # 2. Real forced alignment + transcript validation
    ref_text: Optional[str] = None
    if reference_transcript_path:
        ref_path = Path(reference_transcript_path)
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference transcript not found: {ref_path}")
        ref_text = ref_path.read_text(encoding="utf-8")

    alignment_data = run_forced_alignment(
        audio_path=wav,
        model_size=whisper_model,
        device=whisper_device,
        compute_type=whisper_compute_type,
        reference_transcript=ref_text,
        out_json=align_out,
    )

    # 3. Optional passive Voice Director metadata validation
    director_summary: Optional[Dict[str, Any]] = None
    if voice_director_json:
        director_summary = load_voice_director(
            path=voice_director_json,
            duration_sec=duration_sec or alignment_data["source_audio"]["duration_sec"],
        )

    # 4. Existing Dialogue Intake Adapter (no duplicated logic, no fabricated pauses)
    intake_res = run_dialogue_intake(
        dialogue_wav=wav,
        qa_path=qa_out,
        timestamps_path=align_out,
        project_path=proj,
        out_timeline_path=augmented_timeline_out,
        report_path=intake_report_out,
        apply_candidate_pauses=False,
    )

    # Inject passive voice_director & explicit boundary-layer summary into sidecar report only
    report_obj = json.loads(intake_report_out.read_text(encoding="utf-8"))
    aug_obj = json.loads(augmented_timeline_out.read_text(encoding="utf-8"))
    report_obj["boundary_layers"] = {
        "measured_speech_regions": len(report_obj.get("speech_regions", [])),
        "aligned_word_boundaries": len(alignment_data.get("words", [])),
        "editorial_sentences": len(aug_obj.get("dialogue", {}).get("sentences", [])),
        "human_authored_reveal_pauses": len(aug_obj.get("dialogue", {}).get("pauses", [])),
        "director_authored_pauses": len(director_summary["metadata"].get("deliberate_pauses", [])) if director_summary else 0,
    }
    report_obj["transcript_validation"] = alignment_data["transcript_validation"]
    if director_summary is not None:
        report_obj["voice_director"] = director_summary
    intake_report_out.write_text(json.dumps(report_obj, indent=2) + "\n", encoding="utf-8")

    # 5. Validate augmented timeline
    timeline_obj = load_timeline(augmented_timeline_out)
    timeline_warnings = validate_timeline(timeline_obj, base_dir=augmented_timeline_out.parent, check_assets=True)

    # 6. Render & analyze mastered cinematic audio
    render_summary: Optional[Dict[str, Any]] = None
    if not skip_render:
        res = render_project(
            str(augmented_timeline_out),
            output_wav=str(rendered_wav_out),
            stems_dir=str(stems_dir),
        )
        render_summary = {
            "wav": str(res.wav_path),
            "mp3": str(res.mp3_path) if res.mp3_path else None,
            "report": str(res.report_path),
            "stems_count": len(res.stems),
            "analysis": res.analysis.to_dict(),
        }

    sha_after = _sha256_file(wav)
    proj_sha_after = _sha256_file(proj)

    summary = {
        "status": "ok",
        "source_audio": {
            "path": str(wav),
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "immutable": sha_before == sha_after,
        },
        "source_project": {
            "path": str(proj),
            "sha256_before": proj_sha_before,
            "sha256_after": proj_sha_after,
            "immutable": proj_sha_before == proj_sha_after,
        },
        "artifacts": {
            "layer1_qa_json": str(qa_out),
            "forced_alignment_json": str(align_out),
            "dialogue_intake_report_json": str(intake_report_out),
            "augmented_timeline_json": str(augmented_timeline_out),
            "rendered_wav": render_summary["wav"] if render_summary else None,
            "rendered_mp3": render_summary["mp3"] if render_summary else None,
        },
        "alignment_quality": alignment_data["quality_summary"],
        "transcript_validation": alignment_data["transcript_validation"],
        "intake_warnings_count": len(intake_res.report.get("qa_warnings", [])),
        "timeline_warnings": timeline_warnings,
        "voice_director_loaded": director_summary is not None,
        "render": render_summary,
    }
    (out / "live_pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
