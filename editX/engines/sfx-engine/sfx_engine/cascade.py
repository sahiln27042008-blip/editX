"""Tier 3 Hybrid Sound Cascade: Real WAV -> Procedural Synth -> Neural Foley Fallback + Auto-Cache."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex
import subprocess
from typing import Protocol

import numpy as np

from .generators import GeneratedClip, synthesize_procedural
from .library import SfxLibrary, analyze_wav_metadata
from .schema import AssetMeta
from .semantic import SemanticIndex, infer_category_from_query


class NeuralFoleyBackend(Protocol):
    """Protocol for pluggable GPU neural video-to-audio / text-to-audio generators."""

    def generate(self, prompt: str, duration_ms: float, sample_rate: int, out_wav: Path) -> bool:
        ...


class CommandNeuralFoleyBackend:
    """Invokes an external local GPU CLI (e.g. MMAudio / Stable Audio Open).

    Template placeholders supported: {prompt}, {duration_s}, {sr}, {out}
    """

    def __init__(self, command_template: str, timeout_s: int = 120) -> None:
        self.command_template = command_template
        self.timeout_s = timeout_s

    def generate(self, prompt: str, duration_ms: float, sample_rate: int, out_wav: Path) -> bool:
        cmd_str = self.command_template.format(
            prompt=prompt,
            duration_s=round(duration_ms / 1000.0, 2),
            sr=sample_rate,
            out=str(out_wav),
        )
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                shlex.split(cmd_str),
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            return proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 100
        except (OSError, subprocess.TimeoutExpired):
            return False


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "foley_clip"


@dataclass(frozen=True)
class CascadeResult:
    audio: np.ndarray
    peak_offset_ms: float
    freq_band: str
    source_label: str
    tier: str  # "asset" | "semantic_asset" | "procedural" | "neural_cached"


class HybridSoundCascade:
    """Resolves audio through 3 tiers: Curated/Semantic WAV -> Procedural DSP -> Neural Cache."""

    def __init__(
        self,
        library: SfxLibrary,
        cache_dir: str | Path | None = None,
        index_path: str | Path | None = None,
        neural_backend: NeuralFoleyBackend | None = None,
    ) -> None:
        self.library = library
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.index_path = Path(index_path) if index_path else None
        self.neural_backend = neural_backend
        all_assets = [a for group in library.by_category.values() for a in group]
        self.semantic_index = SemanticIndex(all_assets)

    def resolve_via_neural_or_fallback(
        self,
        query: str,
        fallback_category: str,
        intensity: int,
        duration_ms: float | None,
        sample_rate: int,
        rng: np.random.Generator,
    ) -> CascadeResult:
        """Resolve a free-text query across semantic WAV -> neural cache -> procedural DSP."""
        # 1. Semantic match inside indexed real WAV library
        matches = self.semantic_index.search(query, target_intensity=intensity, min_score=0.28)
        if matches:
            best = matches[0]
            audio = self.library.load_audio(best.asset, sample_rate)
            return CascadeResult(
                audio=audio,
                peak_offset_ms=best.asset.peak_offset_ms,
                freq_band=best.asset.freq_band,
                source_label=f"semantic:{best.asset.id}({best.score:.2f})",
                tier="semantic_asset",
            )

        # 2. Neural Foley backend (if configured) with automatic peak analysis & caching
        if self.neural_backend is not None and self.cache_dir is not None:
            slug = _slugify(f"{query}_i{intensity}")
            target_wav = self.cache_dir / f"{slug}.wav"
            if not target_wav.exists():
                ok = self.neural_backend.generate(
                    prompt=query,
                    duration_ms=duration_ms or 500.0,
                    sample_rate=sample_rate,
                    out_wav=target_wav,
                )
                if ok:
                    inferred = infer_category_from_query(query) or fallback_category
                    meta = self._register_cached_asset(target_wav, inferred, intensity)
                    audio = self.library.load_audio(meta, sample_rate)
                    return CascadeResult(
                        audio=audio,
                        peak_offset_ms=meta.peak_offset_ms,
                        freq_band=meta.freq_band,
                        source_label=f"neural_cached:{meta.id}",
                        tier="neural_cached",
                    )

        # 3. Deterministic procedural DSP synth fallback (zero missing files)
        recipe = infer_category_from_query(query) or fallback_category
        gen: GeneratedClip = synthesize_procedural(
            recipe=recipe,
            intensity=intensity,
            duration_ms=duration_ms,
            sample_rate=sample_rate,
            rng=rng,
        )
        return CascadeResult(
            audio=gen.audio,
            peak_offset_ms=gen.peak_offset_ms,
            freq_band=gen.freq_band,
            source_label=f"procedural:{recipe}",
            tier="procedural",
        )

    def _register_cached_asset(self, wav_path: Path, category: str, intensity: int) -> AssetMeta:
        rel = str(wav_path)
        if self.index_path is not None and self.index_path.parent in wav_path.parents:
            rel = str(wav_path.relative_to(self.index_path.parent)).replace("\\", "/")
        meta = analyze_wav_metadata(wav_path, category=category, rel_path=rel, intensity=intensity)
        self.library.by_category.setdefault(category, []).append(meta)
        self.semantic_index = SemanticIndex(
            [a for group in self.library.by_category.values() for a in group]
        )
        if self.index_path is not None and self.index_path.exists():
            with open(self.index_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            assets = raw.get("assets", [])
            if not any(a.get("id") == meta.id for a in assets):
                assets.append(meta.to_dict())
                raw["assets"] = assets
                with open(self.index_path, "w", encoding="utf-8") as f:
                    json.dump(raw, f, indent=2)
        return meta
