"""Stereo float32 bus accumulator (Tier 2): shared convolution reverb + spectral voice carving."""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np

from .dsp import (
    apply_air_pockets,
    apply_spectral_voice_carving,
    apply_voice_carving,
    linear_to_db,
    soft_peak_limiter,
)
from .reverb import ReverbEngine
from .scheduler import ScheduledClip
from .schema import SilenceWindow


def mix_sfx_bus(
    clips: list[ScheduledClip],
    duration_ms: float,
    sample_rate: int,
    voice_mono: np.ndarray | None = None,
    voice_env: np.ndarray | None = None,
    carve_mode: str = "spectral",
    reverb_engine: ReverbEngine | None = None,
    air_pockets: list[SilenceWindow] | None = None,
    ceiling_db: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Sum dry clips + shared per-scene convolution reverb + spectral voice carving."""
    total_samples = max(1, int(round(duration_ms * sample_rate / 1000.0)))
    dry_bus = np.zeros((total_samples, 2), dtype=np.float32)
    wet_bus = np.zeros((total_samples, 2), dtype=np.float32)

    for item in clips:
        s = item.start_sample
        if s >= total_samples:
            continue
        clip = item.audio
        e = min(total_samples, s + len(clip))
        copy_len = e - s
        if copy_len <= 0:
            continue
        dry_bus[s:e] += clip[:copy_len]

        # Tier 2 worldizing: skip sub-bass layer to keep low end tight & mono-safe
        if reverb_engine is not None and item.cue.freq_band != "sub":
            wet = reverb_engine.convolve_send(
                clip[:copy_len],
                profile_name=item.cue.acoustic_profile,
                send_db=item.cue.reverb_send_db,
            )
            we = min(total_samples, s + len(wet))
            wlen = we - s
            if wlen > 0:
                wet_bus[s:we] += wet[:wlen]

    # Mute pre-impact air pockets on wet tails so hits slam into clean air
    if air_pockets:
        wet_bus = apply_air_pockets(wet_bus, sample_rate, air_pockets)

    bus = dry_bus + wet_bus

    # Voice-aware carving
    mode = carve_mode.lower().strip()
    if mode == "spectral" and (voice_mono is not None or voice_env is not None):
        bus = apply_spectral_voice_carving(
            bus,
            sample_rate,
            voice_mono=voice_mono,
            voice_env=voice_env,
        )
    elif mode == "bell" and voice_env is not None:
        bus = apply_voice_carving(bus, sample_rate, voice_env)

    bus = soft_peak_limiter(bus, ceiling_db=ceiling_db)
    peak_dbfs = linear_to_db(float(np.max(np.abs(bus))) if len(bus) else 0.0)
    return bus, peak_dbfs


def write_wav_24bit(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write stereo float32 [-1, 1] audio to a 24-bit PCM WAV without extra dependencies."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clipped = np.clip(audio, -1.0, 1.0)
    scaled = np.round(clipped * 8388607.0).astype(np.int32)
    flat = scaled.reshape(-1)
    raw_u8 = flat.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_u8)


def write_wav_24bit_multichannel(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write N-channel (e.g. 6-ch 5.1) float32 [-1, 1] audio to 24-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_channels = arr.shape[1]
    clipped = np.clip(arr, -1.0, 1.0)
    scaled = np.round(clipped * 8388607.0).astype(np.int32)
    raw_u8 = scaled.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(3)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_u8)
