"""
CLI interface for cinematic_audio:
  python -m cinematic_audio validate project.json
  python -m cinematic_audio render project.json [--output out.wav] [--stems-dir stems/]
  python -m cinematic_audio analyze output.wav
  python -m cinematic_audio ingest-qa --dialogue narration.wav [--qa report.json] [--timestamps words.json] [--project project.json] [--out project.intake.json] [--report intake_report.json]
  python -m cinematic_audio align --dialogue narration.wav --out words.json [--transcript script.txt]
  python -m cinematic_audio live-run --dialogue narration.wav --harness path/to/harness.py --project project.json --out-dir outputs/live
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .alignment import run_forced_alignment
from .dsp import analyze_audio_file
from .engine import render_project
from .intake_adapter import run_dialogue_intake
from .live_pipeline import run_live_pipeline
from .schema import TimelineValidationError, load_timeline, validate_timeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m cinematic_audio",
        description="Deterministic multitrack cinematic documentary audio engine.",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Enable verbose stage logging.")
    sub = p.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate timeline schema and referenced assets.")
    p_val.add_argument("timeline", help="Path to project JSON or YAML file.")
    p_val.add_argument("--skip-assets", action="store_true", help="Validate schema only.")

    p_ren = sub.add_parser("render", help="Render timeline into mastered WAV, MP3, stems, and QA report.")
    p_ren.add_argument("timeline", help="Path to project JSON or YAML file.")
    p_ren.add_argument("-o", "--output", default=None, help="Output master WAV path.")
    p_ren.add_argument("--stems-dir", default=None, help="Directory for exported stems.")

    p_ana = sub.add_parser("analyze", help="Run EBU R128 loudness, true-peak, stereo, and clipping analysis.")
    p_ana.add_argument("audio", help="Path to WAV or MP3 file.")

    p_ing = sub.add_parser(
        "ingest-qa",
        help="Non-destructively ingest AudioHarness Layer 1 QA and optional word timestamps into a dialogue intake report and validated timeline.",
    )
    p_ing.add_argument("--dialogue", required=True, help="Path to required source dialogue WAV (never modified).")
    p_ing.add_argument("--qa", default=None, help="Optional path to AudioHarness Layer 1 report JSON.")
    p_ing.add_argument("--timestamps", default=None, help="Optional path to word-level timestamps JSON.")
    p_ing.add_argument("--project", default=None, help="Optional existing cinematic timeline JSON/YAML to augment into a new copy.")
    p_ing.add_argument("--out", default=None, help="Output path for augmented timeline JSON (never overwrites --project).")
    p_ing.add_argument("--report", default=None, help="Output path for standalone JSON dialogue intake report.")
    p_ing.add_argument("--converted", default=None, help="Optional future converted dialogue WAV (ignored unless --converted-qa-approved is set).")
    p_ing.add_argument("--converted-qa-approved", action="store_true", help="Explicit QA approval required before selecting --converted over --dialogue.")
    p_ing.add_argument("--apply-candidate-pauses", action="store_true", help="Insert word-aligned candidate pauses into augmented timeline when pauses[] is empty.")

    p_aln = sub.add_parser(
        "align",
        help="Run faster-whisper word-level transcription/alignment and transcript validation.",
    )
    p_aln.add_argument("--dialogue", required=True, help="Path to source dialogue WAV (never modified).")
    p_aln.add_argument("--out", required=True, help="Output path for word-alignment JSON.")
    p_aln.add_argument("--transcript", default=None, help="Optional reference transcript text file for WER validation.")
    p_aln.add_argument("--model", default="tiny.en", help="Whisper model size (default: tiny.en).")
    p_aln.add_argument("--device", default="cpu", help="Inference device (default: cpu).")
    p_aln.add_argument("--compute-type", default="int8", help="CTranslate2 compute type (default: int8).")

    p_live = sub.add_parser(
        "live-run",
        help="Run end-to-end live pipeline: AudioHarness Layer 1 -> forced alignment -> ingest-qa -> validate -> render.",
    )
    p_live.add_argument("--dialogue", required=True, help="Path to source dialogue WAV (never modified).")
    p_live.add_argument("--harness", required=True, help="Path to AudioHarness layer1_infogiving/analysis/harness.py.")
    p_live.add_argument("--project", required=True, help="Path to cinematic project timeline JSON/YAML (never overwritten).")
    p_live.add_argument("--out-dir", required=True, help="Output directory for real QA, alignment, intake, timeline, and master WAV.")
    p_live.add_argument("--qa-python", default=None, help="Optional Python executable for isolated AudioHarness Layer 1 venv.")
    p_live.add_argument("--transcript", default=None, help="Optional reference transcript text file.")
    p_live.add_argument("--voice-director", default=None, help="Optional passive Voice Director metadata JSON.")
    p_live.add_argument("--model", default="tiny.en", help="Whisper model size (default: tiny.en).")
    p_live.add_argument("--skip-render", action="store_true", help="Skip final cinematic audio rendering.")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.command == "validate":
            tl = Path(args.timeline).resolve()
            data = load_timeline(tl)
            warnings = validate_timeline(data, base_dir=tl.parent, check_assets=not args.skip_assets)
            print(json.dumps({"status": "valid", "timeline": str(tl), "warnings": warnings}, indent=2))
            return 0

        if args.command == "render":
            res = render_project(args.timeline, output_wav=args.output, stems_dir=args.stems_dir)
            print(
                json.dumps(
                    {
                        "status": "rendered",
                        "wav": str(res.wav_path),
                        "mp3": str(res.mp3_path) if res.mp3_path else None,
                        "report": str(res.report_path),
                        "stems_count": len(res.stems),
                        "analysis": res.analysis.to_dict(),
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "analyze":
            ana = analyze_audio_file(args.audio)
            print(json.dumps(ana.to_dict(), indent=2))
            return 0

        if args.command == "ingest-qa":
            rep_out = args.report or str(Path(args.dialogue).with_suffix(".intake_report.json"))
            res = run_dialogue_intake(
                dialogue_wav=args.dialogue,
                qa_path=args.qa,
                timestamps_path=args.timestamps,
                project_path=args.project,
                out_timeline_path=args.out,
                report_path=rep_out,
                converted_wav=args.converted,
                converted_qa_approved=args.converted_qa_approved,
                apply_candidate_pauses=args.apply_candidate_pauses,
            )
            print(
                json.dumps(
                    {
                        "status": "ok" if res.timeline_valid is not False else "report_written_timeline_failed",
                        "report": str(res.report_path),
                        "augmented_timeline": str(res.timeline_out_path) if res.timeline_out_path else None,
                        "warnings_count": len(res.report["qa_warnings"]),
                        "timeline_integration": res.report["timeline_integration"],
                    },
                    indent=2,
                )
            )
            return 0 if res.timeline_valid is not False else 2

        if args.command == "align":
            ref_text = Path(args.transcript).read_text(encoding="utf-8") if args.transcript else None
            res = run_forced_alignment(
                audio_path=args.dialogue,
                model_size=args.model,
                device=args.device,
                compute_type=args.compute_type,
                reference_transcript=ref_text,
                out_json=args.out,
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "out": str(Path(args.out).resolve()),
                        "word_count": res["quality_summary"]["word_count"],
                        "valid_intervals": res["quality_summary"]["valid"],
                        "mean_confidence": res["quality_summary"]["mean_confidence"],
                        "transcript_validation_status": res["transcript_validation"]["status"],
                    },
                    indent=2,
                )
            )
            return 0 if res["quality_summary"]["valid"] else 2

        if args.command == "live-run":
            summary = run_live_pipeline(
                dialogue_wav=args.dialogue,
                harness_script=args.harness,
                project_json=args.project,
                out_dir=args.out_dir,
                python_executable=args.qa_python,
                reference_transcript_path=args.transcript,
                voice_director_json=args.voice_director,
                whisper_model=args.model,
                skip_render=args.skip_render,
            )
            print(json.dumps(summary, indent=2))
            return 0

    except (TimelineValidationError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
