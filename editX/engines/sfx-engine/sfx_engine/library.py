"""Indexed SFX Library loader and automatic WAV metadata analyzer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

from .dsp import ensure_stereo, resample_audio
from .schema import AssetMeta, FreqBand


def read_wav_float32(path: str | Path, target_sr: int) -> np.ndarray:
    """Load a WAV file as stereo float32 normalized to [-1, 1] at target_sr."""
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float32) - 128.0) / 128.0
    else:
        x = data.astype(np.float32)
    stereo = ensure_stereo(x)
    return resample_audio(stereo, sr, target_sr)


def analyze_wav_metadata(
    wav_path: Path,
    category: str,
    rel_path: str,
    intensity: int = 3,
) -> AssetMeta:
    """Measure duration_ms, peak_offset_ms, freq_band, and tail_ms from a WAV file."""
    sr, data = wavfile.read(str(wav_path))
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    else:
        x = data.astype(np.float32)
    mono = np.mean(x, axis=1) if x.ndim == 2 else x

    duration_ms = float(len(mono) * 1000.0 / sr)
    if len(mono) == 0:
        return AssetMeta(
            id=wav_path.stem,
            path=rel_path,
            category=category,
            intensity=intensity,
            duration_ms=0.0,
            peak_offset_ms=0.0,
            freq_band="mid",
            tail_ms=0.0,
        )

    # Short-window RMS (8 ms) for perceptual transient peak
    win = max(1, int(sr * 0.008))
    env = np.sqrt(np.convolve(mono * mono, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-12)
    peak_idx = int(np.argmax(env))
    peak_val = float(env[peak_idx])
    peak_offset_ms = float(peak_idx * 1000.0 / sr)

    # Tail: time from peak until envelope drops below -30 dB relative to peak
    thresh = peak_val * (10.0 ** (-30.0 / 20.0))
    after_peak = env[peak_idx:]
    above = np.where(after_peak >= thresh)[0]
    tail_samples = int(above[-1]) if len(above) > 0 else 0
    tail_ms = float(tail_samples * 1000.0 / sr)

    # Spectral centroid for coarse frequency band classification
    mag = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    centroid = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-12))
    if centroid < 220.0:
        freq_band: FreqBand = "sub"
    elif centroid < 2600.0:
        freq_band = "mid"
    else:
        freq_band = "high"

    return AssetMeta(
        id=wav_path.stem,
        path=rel_path,
        category=category,
        intensity=intensity,
        duration_ms=round(duration_ms, 2),
        peak_offset_ms=round(peak_offset_ms, 2),
        freq_band=freq_band,
        tail_ms=round(tail_ms, 2),
    )


def index_wav_directory(wav_root: str | Path, output_index_path: str | Path) -> list[AssetMeta]:
    """Scan wav_root/<category>/*.wav and write an indexed assets JSON manifest."""
    root = Path(wav_root)
    out_path = Path(output_index_path)
    entries: list[AssetMeta] = []

    if root.exists():
        for wav_file in sorted(root.rglob("*.wav")):
            rel = wav_file.relative_to(out_path.parent) if out_path.parent in wav_file.parents else wav_file
            category = wav_file.parent.name if wav_file.parent != root else "misc"
            # Infer optional intensity suffix like "_i4" or "_5"
            intensity = 3
            stem_parts = wav_file.stem.lower().split("_")
            for part in reversed(stem_parts):
                if part.startswith("i") and len(part) == 2 and part[1].isdigit():
                    intensity = max(1, min(5, int(part[1])))
                    break
            entries.append(
                analyze_wav_metadata(wav_file, category=category, rel_path=str(rel).replace("\\", "/"), intensity=intensity)
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": 1,
        "assets": [e.to_dict() for e in entries],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return entries


class SfxLibrary:
    """In-memory indexed SFX library with WAV caching."""

    def __init__(self, index_path: str | Path | None = None) -> None:
        self.base_dir: Path = Path(index_path).parent if index_path else Path(".")
        self.by_category: dict[str, list[AssetMeta]] = {}
        self._audio_cache: dict[tuple[str, int], np.ndarray] = {}

        if index_path is not None and Path(index_path).exists():
            with open(index_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for item in raw.get("assets", []):
                meta = AssetMeta.from_dict(item)
                resolved = self.resolve_path(meta)
                if resolved.exists():
                    self.by_category.setdefault(meta.category, []).append(meta)

    def resolve_path(self, meta: AssetMeta) -> Path:
        p = Path(meta.path)
        return p if p.is_absolute() else (self.base_dir / p)

    def candidates(self, category: str, target_intensity: int) -> list[AssetMeta]:
        all_cat = self.by_category.get(category, [])
        if not all_cat:
            return []
        close = [a for a in all_cat if abs(a.intensity - target_intensity) <= 1]
        return close if close else list(all_cat)

    def load_audio(self, meta: AssetMeta, sample_rate: int) -> np.ndarray:
        key = (meta.id, sample_rate)
        if key not in self._audio_cache:
            self._audio_cache[key] = read_wav_float32(self.resolve_path(meta), sample_rate)
        return self._audio_cache[key].copy()
