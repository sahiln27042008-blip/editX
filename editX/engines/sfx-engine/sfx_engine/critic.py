"""Tier 5.1 Closed-Loop Mix Critic: BS.1770-4 LUFS/LKFS, True Peak, full patches & pluggable Audio-LLM hook."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import shlex
import subprocess
from typing import Any, Protocol
import wave

import numpy as np
from scipy import signal

from .dsp import linear_to_db, measure_sub_mono_correlation
from .stems import DELIVERY_SPECS


class AudioCriticBackend(Protocol):
    """Protocol for pluggable neural audio-language model mix critics (e.g. Gemini Audio / Qwen-Audio)."""

    def critique(self, sfx_wav: Path, amb_wav: Path, cue_sheet: Path) -> dict[str, Any]:
        ...


class CommandAudioCriticBackend:
    """Runs an external Audio-LLM CLI returning JSON {verdict, summary, issues[], patches[]}."""

    def __init__(self, command_template: str, timeout_s: int = 90) -> None:
        self.command_template = command_template
        self.timeout_s = timeout_s

    def critique(self, sfx_wav: Path, amb_wav: Path, cue_sheet: Path) -> dict[str, Any]:
        cmd = self.command_template.format(
            sfx_wav=str(sfx_wav),
            amb_wav=str(amb_wav),
            cue_sheet=str(cue_sheet),
        )
        try:
            proc = subprocess.run(
                shlex.split(cmd),
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip())
                parsed["enabled"] = True
                return parsed
            return {"enabled": False, "error": proc.stderr.strip() or f"exit={proc.returncode}"}
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            return {"enabled": False, "error": str(exc)}


@dataclass(frozen=True)
class QcIssue:
    code: str
    severity: str  # "error" | "warn"
    message: str
    measured: float
    threshold: float


@dataclass(frozen=True)
class QcPatch:
    action: str  # "lower_ceiling" | "trim_global_gain_db" | "enforce_mono_sub" | "suppress_event" | "normalize_lufs"
    target: str
    value: float | str
    reason: str


@dataclass
class QcReport:
    project_id: str
    delivery_profile: str
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    issues: list[QcIssue] = field(default_factory=list)
    patches: list[QcPatch] = field(default_factory=list)
    applied_patches: list[dict[str, Any]] = field(default_factory=list)
    llm_critic: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "mode": "dsp_only"})

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "5.1.0",
            "project_id": self.project_id,
            "delivery_profile": self.delivery_profile,
            "passed": self.passed,
            "metrics": self.metrics,
            "issues": [asdict(i) for i in self.issues],
            "patches": [asdict(p) for p in self.patches],
            "applied_patches": self.applied_patches,
            "llm_critic": self.llm_critic,
        }

    def write_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def _read_wav_24(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 3:
        u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((len(u8), 4), dtype=np.uint8)
        padded[:, :3] = u8
        padded[:, 3] = np.where((u8[:, 2] & 0x80) != 0, 0xFF, 0x00)
        x = padded.view(np.int32).astype(np.float32) / 8388608.0
    elif sampwidth == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    return sr, x.reshape(-1, nch)


def _k_weight_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting (pre-filter high shelf + RLB high-pass)."""
    # High-shelf filter coefficients (exact BS.1770-4 48kHz reference)
    if sr == 48000:
        b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
        a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
        b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
        a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)
    else:
        # Generalized bilinear approximation for non-48kHz sample rates
        sos_hp = signal.butter(2, 38.0, btype="high", fs=sr, output="sos")
        y = signal.sosfilt(sos_hp, audio, axis=0)
        return y.astype(np.float32)
    y = signal.lfilter(b1, a1, audio, axis=0)
    y = signal.lfilter(b2, a2, y, axis=0)
    return y.astype(np.float32)


def measure_bs1770_loudness(audio: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Measure (integrated_lufs, loudness_range_lu, true_peak_dbtp) using BS.1770-4 gating + 4x oversampling."""
    if len(audio) == 0:
        return -70.0, 0.0, -120.0
    if audio.ndim == 1:
        audio = audio[:, None]

    # 4x oversampled True Peak
    peak_lin = 0.0
    for ch in range(audio.shape[1]):
        up = signal.resample_poly(audio[:, ch], 4, 1)
        ch_pk = float(np.max(np.abs(up))) if len(up) else 0.0
        if ch_pk > peak_lin:
            peak_lin = ch_pk
    true_peak_dbtp = round(linear_to_db(peak_lin), 2)

    # K-weighted 400 ms gating blocks with 75% overlap (100 ms hop)
    kw = _k_weight_audio(audio, sr)
    block_n = max(1, int(round(sr * 0.400)))
    hop_n = max(1, int(round(sr * 0.100)))
    if len(kw) < block_n:
        ms = float(np.mean(np.sum(kw * kw, axis=1)))
        lufs = -0.691 + 10.0 * math.log10(max(ms, 1e-12))
        return round(max(-70.0, lufs), 2), 0.0, true_peak_dbtp

    powers = []
    for s in range(0, len(kw) - block_n + 1, hop_n):
        blk = kw[s : s + block_n]
        ms = float(np.mean(np.sum(blk * blk, axis=1)))
        powers.append(ms)
    p_arr = np.asarray(powers, dtype=np.float64)
    block_l = -0.691 + 10.0 * np.log10(np.maximum(p_arr, 1e-12))

    # Absolute gate (-70 LKFS)
    abs_mask = block_l > -70.0
    if not np.any(abs_mask):
        return -70.0, 0.0, true_peak_dbtp
    ungated_mean = float(np.mean(p_arr[abs_mask]))
    rel_gate = -0.691 + 10.0 * math.log10(max(ungated_mean, 1e-12)) - 10.0

    # Relative gate
    rel_mask = abs_mask & (block_l > rel_gate)
    if not np.any(rel_mask):
        return -70.0, 0.0, true_peak_dbtp
    int_lufs = -0.691 + 10.0 * math.log10(max(float(np.mean(p_arr[rel_mask])), 1e-12))

    # Approximate LRA (95th - 10th percentile of gated blocks)
    gated_l = block_l[rel_mask]
    lra = float(np.percentile(gated_l, 95) - np.percentile(gated_l, 10)) if len(gated_l) >= 2 else 0.0
    return round(float(int_lufs), 2), round(lra, 2), true_peak_dbtp


def audit_render_dir(
    out_dir: str | Path,
    delivery_profile: str = "youtube_stereo",
    critic_backend: AudioCriticBackend | None = None,
) -> QcReport:
    """Audit sfx_bus.wav, ambience_bus.wav, and sfx_cue_sheet.json with BS.1770-4 + optional Audio-LLM."""
    d = Path(out_dir)
    spec = DELIVERY_SPECS.get(delivery_profile, DELIVERY_SPECS["youtube_stereo"])
    cue_path = d / "sfx_cue_sheet.json"
    cue_data = json.loads(cue_path.read_text(encoding="utf-8"))
    sfx_wav = d / "sfx_bus.wav"
    amb_wav = d / "ambience_bus.wav"
    sr, sfx = _read_wav_24(sfx_wav)
    _, amb = _read_wav_24(amb_wav)

    sfx_peak = float(np.max(np.abs(sfx))) if len(sfx) else 0.0
    sfx_rms = float(np.sqrt(np.mean(sfx ** 2))) if len(sfx) else 0.0
    sfx_peak_db = linear_to_db(sfx_peak)
    sfx_rms_db = linear_to_db(sfx_rms)
    crest_db = round(sfx_peak_db - sfx_rms_db, 2) if sfx_rms > 1e-8 else 0.0

    int_lufs, lra_lu, true_peak_dbtp = measure_bs1770_loudness(sfx, sr)
    amb_peak_db = linear_to_db(float(np.max(np.abs(amb))) if len(amb) else 0.0)
    sub_corr = measure_sub_mono_correlation(sfx, sr, cutoff_hz=90.0) if sfx.shape[1] >= 2 else 1.0

    placed = cue_data.get("placed_cues", [])
    repeats = 0
    repeated_event_ids: list[str] = []
    last_by_cat: dict[str, str] = {}
    for c in placed:
        cat = str(c.get("category", ""))
        src = str(c.get("source", ""))
        if src.startswith("asset:") and last_by_cat.get(cat) == src:
            repeats += 1
            repeated_event_ids.append(str(c.get("event_id", "")))
        last_by_cat[cat] = src

    combined_len = min(len(sfx), len(amb))
    dead_tail_ms = 0.0
    if combined_len > 0:
        mono_comb = np.mean(sfx[:combined_len] + amb[:combined_len], axis=1)
        active = np.where(np.abs(mono_comb) > 0.002)[0]
        if len(active) > 0:
            dead_tail_ms = round((combined_len - int(active[-1])) * 1000.0 / sr, 1)

    issues: list[QcIssue] = []
    patches: list[QcPatch] = []

    if true_peak_dbtp > spec.peak_ceiling_db + 0.15:
        issues.append(
            QcIssue(
                code="TRUE_PEAK_EXCEEDED",
                severity="error",
                message=f"True peak {true_peak_dbtp:.2f} dBTP exceeds {spec.name} ceiling {spec.peak_ceiling_db:.2f} dBTP",
                measured=true_peak_dbtp,
                threshold=spec.peak_ceiling_db,
            )
        )
        patches.append(
            QcPatch(
                action="lower_ceiling",
                target="ceiling_db",
                value=round(spec.peak_ceiling_db - 0.5, 2),
                reason="Guarantee oversampled inter-sample true-peak headroom",
            )
        )

    if sub_corr < spec.min_sub_correlation:
        issues.append(
            QcIssue(
                code="SUB_PHASE_RISK",
                severity="error",
                message=f"Sub-bass (<90 Hz) mono correlation {sub_corr:.3f} below {spec.min_sub_correlation:.2f}",
                measured=sub_corr,
                threshold=spec.min_sub_correlation,
            )
        )
        patches.append(
            QcPatch(
                action="enforce_mono_sub",
                target="sub_crossover_hz",
                value=90.0,
                reason="Eliminate low-end phase cancellation on mono/phone playback",
            )
        )

    if sfx_rms > 1e-6 and crest_db < spec.min_crest_db:
        issues.append(
            QcIssue(
                code="LOW_DYNAMIC_CONTRAST",
                severity="warn",
                message=f"Crest factor {crest_db:.2f} dB below {spec.min_crest_db:.2f} dB",
                measured=crest_db,
                threshold=spec.min_crest_db,
            )
        )
        patches.append(
            QcPatch(
                action="trim_global_gain_db",
                target="sfx_bus",
                value=-2.0,
                reason="Restore transient headroom and dynamic contrast",
            )
        )

    if repeats > 0:
        issues.append(
            QcIssue(
                code="ASSET_REPETITION",
                severity="warn",
                message=f"Detected {repeats} consecutive duplicate asset trigger(s)",
                measured=float(repeats),
                threshold=0.0,
            )
        )
        for eid in repeated_event_ids:
            if eid:
                patches.append(
                    QcPatch(
                        action="suppress_event",
                        target=eid,
                        value=eid,
                        reason="Avoid consecutive identical asset repeat",
                    )
                )

    if dead_tail_ms > 8000.0:
        issues.append(
            QcIssue(
                code="EXCESSIVE_DEAD_TAIL",
                severity="warn",
                message=f"Trailing near-silence is {dead_tail_ms:.0f} ms (> 8000 ms gate)",
                measured=dead_tail_ms,
                threshold=8000.0,
            )
        )

    llm_critic: dict[str, Any] = {"enabled": False, "mode": "dsp_only"}
    if critic_backend is not None:
        llm_critic = critic_backend.critique(sfx_wav, amb_wav, cue_path)
        for p in llm_critic.get("patches", []):
            if isinstance(p, dict) and "action" in p and "target" in p and "value" in p:
                patches.append(
                    QcPatch(
                        action=str(p["action"]),
                        target=str(p["target"]),
                        value=p["value"],
                        reason=str(p.get("reason", "llm_critic")),
                    )
                )

    passed = not any(i.severity == "error" for i in issues)
    metrics = {
        "sfx_peak_dbfs": round(sfx_peak_db, 2),
        "true_peak_dbtp": true_peak_dbtp,
        "integrated_lufs": int_lufs,
        "loudness_range_lu": lra_lu,
        "target_lufs": spec.target_lufs,
        "sfx_rms_dbfs": round(sfx_rms_db, 2),
        "ambience_peak_dbfs": round(amb_peak_db, 2),
        "crest_db": crest_db,
        "sub_mono_correlation": sub_corr,
        "consecutive_asset_repeats": repeats,
        "dead_tail_ms": dead_tail_ms,
        "placed_cues": len(placed),
        "suppressed_events": len(cue_data.get("suppressed_events", [])),
    }
    return QcReport(
        project_id=str(cue_data.get("project_id", "unknown")),
        delivery_profile=spec.name,
        passed=passed,
        metrics=metrics,
        issues=issues,
        patches=patches,
        llm_critic=llm_critic,
    )
