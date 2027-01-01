"""
Deterministic, fixed-seed procedural audio generators for:
  C. Per-scene room tones (server_room w/ 50 Hz Indian hum, rooftop_wind, office_ventilation,
     distant_traffic, industrial_ambience, indoor_room_tone, electrical_hum)
  D. Tactile micro-foley (paper_slide, relay_click, switch_toggle, keys_jingle,
     soft_impact, mechanical_move, distant_siren, wind_sweep)
  E. Sub-bass & atmospheric pressure drones (40–55 Hz + slow LFO + optional upper harmonics)
  F. Original procedural music stems (drone, pulse, sub_bass, motif, air_texture)

All procedural assets are explicitly labeled as procedural in the asset manifest.
"""

from __future__ import annotations

import numpy as np
from .dsp import bandpass_filter, highpass_filter, lowpass_filter


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Fast Voss-McCartney / spectral 1/f pink noise (deterministic)."""
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n)
    spec = np.fft.rfft(white)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * scale, n=n)
    peak = np.max(np.abs(pink))
    return pink / peak if peak > 1e-12 else pink


def _brown_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    brown = np.cumsum(white)
    brown -= np.mean(brown)
    peak = np.max(np.abs(brown))
    return brown / peak if peak > 1e-12 else brown


def _stereo_decorrelated(n: int, rng: np.random.Generator, fn) -> np.ndarray:
    l = fn(n, rng)
    r = fn(n, rng)
    return np.column_stack([l, r])


# ------------------------------------------------------------------
# C. Per-Scene Room-Tone Generators
# ------------------------------------------------------------------
def generate_room_tone(
    kind: str,
    duration_sec: float,
    sr: int = 48000,
    seed: int = 101,
    hum_hz: float | None = None,
) -> np.ndarray:
    """
    Generate deterministic stereo room tone normalized to ~-18 dBFS RMS
    (scene gain_db then places it accurately at e.g. -34 dB).
    Indian environments default to 50 Hz mains hum ONLY where electrically appropriate.
    """
    n = max(1, int(round(duration_sec * sr)))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / sr

    if kind == "server_room":
        # Dense low-mid cooling fan airflow + 50 Hz Indian mains hum + subtle fan blade harmonics
        air = _stereo_decorrelated(n, rng, _pink_noise)
        air = bandpass_filter(air, sr, 90.0, 2600.0, order=2)
        fan_mod = 1.0 + 0.05 * np.sin(2 * np.pi * 0.35 * t)
        mains = 50.0 if hum_hz is None else float(hum_hz)
        hum = (
            0.22 * np.sin(2 * np.pi * mains * t)
            + 0.11 * np.sin(2 * np.pi * (mains * 2.0) * t + 0.4)
            + 0.05 * np.sin(2 * np.pi * (mains * 3.0) * t + 1.1)
            + 0.04 * np.sin(2 * np.pi * 178.0 * t)  # subtle cooling-fan tonal whine
        )
        sig = air * 0.42 * fan_mod[:, None] + hum[:, None] * 0.25

    elif kind == "rooftop_wind":
        # Outdoor rooftop air + distant city traffic rumble (NO electrical hum)
        wind = _stereo_decorrelated(n, rng, _pink_noise)
        wind = bandpass_filter(wind, sr, 140.0, 1400.0, order=2)
        gust_l = 0.55 + 0.45 * np.sin(2 * np.pi * 0.14 * t + 0.2) * np.sin(2 * np.pi * 0.05 * t + 1.0)
        gust_r = 0.55 + 0.45 * np.sin(2 * np.pi * 0.13 * t + 1.6) * np.sin(2 * np.pi * 0.06 * t + 0.3)
        traffic = lowpass_filter(_stereo_decorrelated(n, rng, _brown_noise), sr, 130.0, order=2)
        sig = np.column_stack([wind[:, 0] * gust_l, wind[:, 1] * gust_r]) * 0.48 + traffic * 0.35

    elif kind == "distant_traffic":
        rumble = lowpass_filter(_stereo_decorrelated(n, rng, _brown_noise), sr, 180.0, order=2)
        wash = bandpass_filter(_stereo_decorrelated(n, rng, _pink_noise), sr, 220.0, 950.0, order=2)
        swell = 0.72 + 0.28 * np.sin(2 * np.pi * 0.09 * t + 0.8)
        sig = rumble * 0.55 + wash * 0.22 * swell[:, None]

    elif kind == "office_ventilation":
        # Sterile indoor HVAC + very subtle 50 Hz fluorescent ballast (optional)
        hvac = bandpass_filter(_stereo_decorrelated(n, rng, _pink_noise), sr, 75.0, 1600.0, order=2)
        mains = 50.0 if hum_hz is None else float(hum_hz)
        hum = (0.08 * np.sin(2 * np.pi * mains * t) + 0.04 * np.sin(2 * np.pi * (mains * 2.0) * t)) if mains > 0 else 0.0
        sig = hvac * 0.38 + (hum[:, None] if isinstance(hum, np.ndarray) else 0.0)

    elif kind == "industrial_ambience":
        machinery = bandpass_filter(_stereo_decorrelated(n, rng, _brown_noise), sr, 45.0, 620.0, order=2)
        mains = 50.0 if hum_hz is None else float(hum_hz)
        thrum = 0.18 * np.sin(2 * np.pi * mains * t) * (0.85 + 0.15 * np.sin(2 * np.pi * 0.7 * t))
        sig = machinery * 0.50 + thrum[:, None]

    elif kind == "electrical_hum":
        mains = 50.0 if hum_hz is None else float(hum_hz)
        base = (
            0.55 * np.sin(2 * np.pi * mains * t)
            + 0.28 * np.sin(2 * np.pi * mains * 2 * t + 0.3)
            + 0.12 * np.sin(2 * np.pi * mains * 3 * t + 0.9)
        )
        air = bandpass_filter(_stereo_decorrelated(n, rng, _pink_noise), sr, 100.0, 1800.0, order=2)
        sig = base[:, None] * 0.35 + air * 0.12

    else:  # indoor_room_tone (clean quiet room air, no hum)
        air = bandpass_filter(_stereo_decorrelated(n, rng, _pink_noise), sr, 60.0, 1200.0, order=2)
        sig = air * 0.30

    # Normalize to consistent -18 dBFS RMS reference so timeline gain_db is exact
    rms = float(np.sqrt(np.mean(sig ** 2)))
    if rms > 1e-12:
        sig *= (10.0 ** (-18.0 / 20.0)) / rms
    return np.clip(sig, -0.95, 0.95)


# ------------------------------------------------------------------
# D. Tactile Micro-Foley Generators
# ------------------------------------------------------------------
def generate_foley(
    kind: str,
    sr: int = 48000,
    seed: int = 202,
    duration_sec: float | None = None,
) -> np.ndarray:
    """
    Generate original procedural micro-foley (mono float64, normalized to -6 dBFS peak).
    Preserves crisp tactile transients above 5 kHz where physically realistic.
    """
    rng = np.random.default_rng(seed)

    if kind == "relay_click":
        dur = duration_sec or 0.14
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        # Sharp mechanical contact snap + tiny metallic chassis ring (1.8 kHz & 4.2 kHz)
        impulse = rng.standard_normal(n) * np.exp(-t / 0.0045)
        snap = highpass_filter(impulse, sr, 900.0, order=2)
        ring = (
            0.35 * np.sin(2 * np.pi * 1850 * t) * np.exp(-t / 0.018)
            + 0.22 * np.sin(2 * np.pi * 4300 * t) * np.exp(-t / 0.009)
        )
        # Subtle secondary bounce 14 ms later
        bounce_idx = int(0.014 * sr)
        bounce = np.zeros(n)
        if bounce_idx < n:
            tb = np.arange(n - bounce_idx) / sr
            bounce[bounce_idx:] = 0.28 * rng.standard_normal(n - bounce_idx) * np.exp(-tb / 0.003)
        sig = snap + ring + bounce

    elif kind == "paper_slide":
        dur = duration_sec or 0.42
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        tex = bandpass_filter(rng.standard_normal(n), sr, 1200.0, 8200.0, order=2)
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.4
        crinkle = 0.65 + 0.35 * np.abs(np.sin(2 * np.pi * 17.0 * t + 0.3))
        sig = tex * env * crinkle

    elif kind == "switch_toggle":
        dur = duration_sec or 0.12
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        sig = (
            bandpass_filter(rng.standard_normal(n), sr, 1600.0, 7500.0, order=2) * np.exp(-t / 0.0035)
            + 0.3 * np.sin(2 * np.pi * 2400 * t) * np.exp(-t / 0.012)
        )

    elif kind == "keys_jingle":
        dur = duration_sec or 0.55
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        sig = np.zeros(n)
        for offset, freq in [(0.02, 5400), (0.08, 6900), (0.14, 4800), (0.21, 7600)]:
            i0 = int(offset * sr)
            if i0 < n:
                tk = np.arange(n - i0) / sr
                sig[i0:] += 0.35 * np.sin(2 * np.pi * freq * tk) * np.exp(-tk / 0.045)
        sig += bandpass_filter(rng.standard_normal(n), sr, 3500.0, 9500.0, order=2) * np.exp(-t / 0.12) * 0.25

    elif kind == "soft_impact":
        dur = duration_sec or 0.55
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        # Pitch-dropping low thump (92 Hz -> 42 Hz) + muffled body
        freq_inst = 42.0 + 50.0 * np.exp(-t / 0.07)
        phase = 2 * np.pi * np.cumsum(freq_inst) / sr
        thump = np.sin(phase) * np.exp(-t / 0.14)
        body = lowpass_filter(rng.standard_normal(n), sr, 650.0, order=2) * np.exp(-t / 0.04) * 0.4
        sig = thump + body

    elif kind == "mechanical_move":
        dur = duration_sec or 0.65
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.1
        grit = bandpass_filter(rng.standard_normal(n), sr, 240.0, 2200.0, order=2)
        whir = 0.25 * np.sin(2 * np.pi * (140.0 + 35.0 * t / dur) * t)
        sig = (grit * 0.55 + whir) * env

    elif kind == "distant_siren":
        dur = duration_sec or 2.8
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.5
        f_sweep = 620.0 + 180.0 * np.sin(2 * np.pi * 0.55 * t)
        phase = 2 * np.pi * np.cumsum(f_sweep) / sr
        raw = np.sin(phase) + 0.25 * np.sin(2 * phase)
        sig = lowpass_filter(raw * env, sr, 1400.0, order=2)

    else:  # wind_sweep
        dur = duration_sec or 1.4
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.6
        sig = bandpass_filter(_pink_noise(n, rng), sr, 180.0, 1300.0, order=2) * env

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-12:
        sig *= (10.0 ** (-6.0 / 20.0)) / peak
    return sig


# ------------------------------------------------------------------
# E. Sub-Bass & Atmospheric Pressure Drone Generator
# ------------------------------------------------------------------
def generate_sub_bass(
    duration_sec: float,
    sr: int = 48000,
    frequency: float = 45.0,
    upper_harmonics: bool = True,
    fade_in_sec: float = 0.35,
    fade_out_sec: float = 0.65,
    max_amplitude: float = 0.55,
) -> np.ndarray:
    """
    Centered, mono-compatible 40–55 Hz sub-bass pressure drone.
    Includes optional gentle 2nd/3rd harmonics (90/135 Hz) so tension remains
    perceptible on laptops and phone speakers that roll off below 70 Hz.
    """
    n = max(1, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    # Slow breathing amplitude modulation (0.28 Hz)
    lfo = 0.88 + 0.12 * np.sin(2 * np.pi * 0.28 * t)
    sig = np.sin(2 * np.pi * frequency * t)
    if upper_harmonics:
        sig += 0.24 * np.sin(2 * np.pi * (frequency * 2.0) * t + 0.2)
        sig += 0.09 * np.sin(2 * np.pi * (frequency * 3.0) * t + 0.7)
    sig *= lfo

    # Smooth fade-in and fade-out
    fi = min(n // 2, max(1, int(round(fade_in_sec * sr))))
    fo = min(n // 2, max(1, int(round(fade_out_sec * sr))))
    env = np.ones(n, dtype=np.float64)
    env[:fi] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi)))
    env[-fo:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo)))
    sig *= env

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-12:
        sig *= min(max_amplitude, 0.85) / peak
    # Centered stereo (identical L/R -> pure mono compatibility)
    return np.column_stack([sig, sig])


# ------------------------------------------------------------------
# F. Procedural Multistem Documentary Music Generators
# ------------------------------------------------------------------
def generate_music_stem(
    stem_type: str,
    duration_sec: float,
    sr: int = 48000,
    seed: int = 303,
) -> np.ndarray:
    """
    Generate original, license-free procedural documentary music stems (stereo float64,
    normalized to -14 dBFS RMS) in D minor (D2=73.42 Hz, A2=110 Hz, F3=174.61 Hz).
    """
    n = max(1, int(round(duration_sec * sr)))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / sr

    if stem_type == "drone":
        # Wide dark D-minor atmospheric pad with slow detuned movement
        d2, a2, f3 = 73.416, 110.0, 174.614
        l = (
            0.45 * np.sin(2 * np.pi * d2 * t)
            + 0.30 * np.sin(2 * np.pi * (a2 * 0.9985) * t + 0.3)
            + 0.16 * np.sin(2 * np.pi * (f3 * 1.0012) * t + 1.1)
        )
        r = (
            0.45 * np.sin(2 * np.pi * (d2 * 1.001) * t + 0.2)
            + 0.30 * np.sin(2 * np.pi * (a2 * 1.0015) * t + 0.9)
            + 0.16 * np.sin(2 * np.pi * (f3 * 0.9988) * t + 1.7)
        )
        swell = 0.78 + 0.22 * np.sin(2 * np.pi * 0.08 * t)
        sig = lowpass_filter(np.column_stack([l, r]) * swell[:, None], sr, 680.0, order=2)

    elif stem_type == "pulse":
        # Investigative rhythmic ticking / muted bass pulse at 112 BPM (every 0.5357s)
        beat = 60.0 / 112.0
        mono = np.zeros(n, dtype=np.float64)
        idx = 0
        k = 0
        while idx < n:
            accent = 1.0 if (k % 4 == 0) else 0.55
            plen = min(int(0.18 * sr), n - idx)
            tp = np.arange(plen) / sr
            # Muted plucked bass tick + subtle wooden transient
            tick = (
                accent * np.sin(2 * np.pi * 146.83 * tp) * np.exp(-tp / 0.045)
                + 0.35 * accent * np.sin(2 * np.pi * 880.0 * tp) * np.exp(-tp / 0.008)
            )
            mono[idx : idx + plen] += tick
            k += 1
            idx = int(round(k * beat * sr))
        mono = lowpass_filter(mono, sr, 1800.0, order=2)
        # Slight stereo alternating bounce
        pan_lfo = 0.12 * np.sin(2 * np.pi * (1.0 / (beat * 4)) * t)
        sig = np.column_stack([mono * (1.0 - pan_lfo), mono * (1.0 + pan_lfo)])

    elif stem_type == "sub_bass":
        sig = generate_sub_bass(duration_sec, sr=sr, frequency=45.0, upper_harmonics=True, fade_in_sec=0.2, fade_out_sec=0.2)

    elif stem_type == "motif":
        # Sparse, restrained minor piano/bell motif (D4, F4, E4, A3) spaced every ~2.2s
        notes = [293.66, 349.23, 329.63, 220.00, 261.63, 293.66]
        l = np.zeros(n, dtype=np.float64)
        r = np.zeros(n, dtype=np.float64)
        step = 2.15
        k = 0
        while k * step < duration_sec:
            i0 = int(round(k * step * sr))
            freq = notes[k % len(notes)]
            nlen = min(int(2.4 * sr), n - i0)
            tn = np.arange(nlen) / sr
            tone = (
                0.70 * np.sin(2 * np.pi * freq * tn) * np.exp(-tn / 0.65)
                + 0.22 * np.sin(2 * np.pi * freq * 2.0 * tn) * np.exp(-tn / 0.25)
                + 0.08 * np.sin(2 * np.pi * freq * 3.0 * tn) * np.exp(-tn / 0.12)
            )
            # Subtle alternating stereo placement
            pan = -0.22 if (k % 2 == 0) else 0.22
            l[i0 : i0 + nlen] += tone * (0.5 - pan * 0.5)
            r[i0 : i0 + nlen] += tone * (0.5 + pan * 0.5)
            k += 1
        sig = lowpass_filter(np.column_stack([l, r]), sr, 2400.0, order=2)

    else:  # air_texture (high atmospheric shimmer)
        air = _stereo_decorrelated(n, rng, _pink_noise)
        air = bandpass_filter(air, sr, 2800.0, 7500.0, order=2)
        shimmer = 0.65 + 0.35 * np.sin(2 * np.pi * 0.11 * t + 0.5)
        sig = air * shimmer[:, None]

    rms = float(np.sqrt(np.mean(sig ** 2)))
    if rms > 1e-12:
        sig *= (10.0 ** (-14.0 / 20.0)) / rms
    return np.clip(sig, -0.95, 0.95)
