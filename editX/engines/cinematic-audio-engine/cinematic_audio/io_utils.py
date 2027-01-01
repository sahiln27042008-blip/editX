"""
Audio I/O utilities with explicit sample-rate conversion, stereo normalization,
deterministic WAV/MP3 encoding via SciPy + FFmpeg, and zero temporary-file leaks.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def linear_to_db(val: float, floor_db: float = -120.0) -> float:
    if val <= 1e-12:
        return floor_db
    return float(20.0 * np.log10(val))


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Convert (N,) or (N, 1) mono to (N, 2) stereo float64."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.shape[1] == 1:
        return np.column_stack([arr[:, 0], arr[:, 0]])
    if arr.shape[1] > 2:
        return arr[:, :2]
    return arr


def ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Convert (N,) or (N, C) audio to (N,) mono float64."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=1)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Deterministic polyphase sample-rate conversion."""
    if src_sr == dst_sr:
        return audio
    g = gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    if audio.ndim == 1:
        return resample_poly(audio, up, down).astype(np.float64)
    chans = [resample_poly(audio[:, c], up, down) for c in range(audio.shape[1])]
    min_len = min(len(c) for c in chans)
    return np.column_stack([c[:min_len] for c in chans]).astype(np.float64)


def read_audio(
    path: str | Path,
    target_sr: int = 48000,
    mono: bool = False,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> Tuple[np.ndarray, int]:
    """
    Read WAV (fast direct path) or any FFmpeg-supported format with explicit
    sample-rate conversion. Supports optional slice reading for long-form audio
    so large files do not need to be loaded fully into memory.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {p}")

    # Fast WAV path when reading full file
    if p.suffix.lower() == ".wav" and start_sec is None and duration_sec is None:
        try:
            sr, data = wavfile.read(str(p))
            if data.size == 0:
                raise ValueError(f"WAV file contains zero samples: {p}")
            if np.issubdtype(data.dtype, np.integer):
                max_val = float(np.iinfo(data.dtype).max)
                arr = data.astype(np.float64) / max_val
            else:
                arr = data.astype(np.float64)
            arr = resample_audio(arr, sr, target_sr)
            arr = ensure_mono(arr) if mono else ensure_stereo(arr)
            return arr, target_sr
        except Exception:
            # Fallback to FFmpeg for 24-bit WAV or non-PCM WAV
            pass

    # FFmpeg decoding path (supports 24-bit WAV, FLAC, MP3, OGG, sliced reads)
    cmd = ["ffmpeg", "-v", "error"]
    if start_sec is not None and start_sec > 0:
        cmd += ["-ss", f"{start_sec:.6f}"]
    cmd += ["-i", str(p)]
    if duration_sec is not None:
        cmd += ["-t", f"{duration_sec:.6f}"]
    channels = 1 if mono else 2
    cmd += ["-ac", str(channels), "-ar", str(target_sr), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"FFmpeg failed to decode '{p}': {err}")
    if not proc.stdout:
        raise ValueError(f"Decoded zero bytes from '{p}'")

    raw = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
    if mono:
        return raw, target_sr
    n_frames = len(raw) // 2
    return raw[: n_frames * 2].reshape(n_frames, 2), target_sr


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 48000, subtype: str = "PCM_24") -> Path:
    """Write deterministic PCM WAV (24-bit via FFmpeg or 16-bit via SciPy)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float64)
    arr = np.clip(arr, -1.0, 1.0)
    if arr.ndim == 1:
        channels = 1
    else:
        channels = arr.shape[1]

    if subtype == "PCM_16":
        pcm = np.round(arr * 32767.0).astype(np.int16)
        wavfile.write(str(p), int(sample_rate), pcm)
        return p

    # Deterministic 24-bit PCM WAV via FFmpeg (no metadata timestamp drift)
    f32 = np.ascontiguousarray(arr.astype(np.float32))
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels), "-i", "pipe:0",
        "-c:a", "pcm_s24le", "-fflags", "+bitexact", "-flags:a", "+bitexact",
        str(p),
    ]
    proc = subprocess.run(cmd, input=f32.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg WAV write failed: {proc.stderr.decode('utf-8', errors='replace')}")
    return p


def encode_mp3(wav_path: str | Path, mp3_path: str | Path, bitrate: str = "192k") -> Path:
    """Encode deterministic MP3 listening copy from a rendered WAV master."""
    mp3 = Path(mp3_path)
    mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(wav_path),
        "-c:a", "libmp3lame", "-b:a", bitrate,
        "-fflags", "+bitexact", "-flags:a", "+bitexact",
        "-write_xing", "0",
        str(mp3),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg MP3 encode failed: {proc.stderr.decode('utf-8', errors='replace')}")
    return mp3


def probe_audio(path: str | Path) -> dict:
    """Inspect duration, sample rate, channels, codec via ffprobe."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,sample_rate,channels,duration",
        "-of", "json",
        str(p),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise ValueError(f"ffprobe failed on '{p}': {proc.stderr.strip()}")
    import json
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    if not streams:
        raise ValueError(f"No audio stream found in '{p}'")
    st = streams[0]
    return {
        "codec": st.get("codec_name"),
        "sample_rate": int(st.get("sample_rate", 0)),
        "channels": int(st.get("channels", 0)),
        "duration": float(st.get("duration", 0.0)),
    }
