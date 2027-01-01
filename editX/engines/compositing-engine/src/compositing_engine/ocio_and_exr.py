"""Gap 5: OpenColorIO (OCIO v2) Cinema Camera-Log Pipeline, Multi-Channel AOV EXR & Cryptomatte.

- Exact mathematical camera-log EOTF/OETF curves for ARRI LogC3, ARRI LogC4,
  Sony S-Log3, Apple Log, and RED Log3G10 -> scene-linear ACEScg.
- Delegates automatically to PyOpenColorIO when installed with an OCIO config.
- Multi-channel AOV bundle writer/reader (beauty RGBA, depth Z, motion velocity.xy,
  surface normals N.xyz, cryptomatte ID layer) with sidecar Cryptomatte manifest
  so engines/lookdev-engine/ can isolate and grade individual objects without re-keying.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Literal

import numpy as np

from compositing_engine.aces_and_optics import linear_srgb_to_acescg, save_float32_plate

CameraLogSpace = Literal["arri_logc3", "arri_logc4", "sony_slog3", "apple_log", "red_log3g10"]


def camera_log_to_linear(
    img_log: np.ndarray,
    log_space: CameraLogSpace = "arri_logc3",
    *,
    ocio_config: str | Path | None = None,
) -> np.ndarray:
    """Convert Cinema Camera-Log float32 [0..1] (or uint8/uint16) to scene-linear float32."""
    x = np.asarray(img_log)
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    elif x.dtype == np.uint16:
        x = x.astype(np.float32) / 65535.0
    else:
        x = x.astype(np.float32, copy=False)

    # Delegate to PyOpenColorIO v2 if installed and config provided
    if ocio_config is not None:
        try:  # pragma: no cover - optional OCIO runtime
            import PyOpenColorIO as ocio  # type: ignore[import-not-found]

            cfg = ocio.Config.CreateFromFile(str(ocio_config))
            proc = cfg.getProcessor(log_space, "ACES - ACEScg")
            cpu = proc.getDefaultCPUProcessor()
            out = x.copy()
            cpu.applyRGB(out)
            return out.astype(np.float32, copy=False)
        except Exception:
            pass

    if log_space == "arri_logc3":
        # Official ARRI LogC3 (EI 800) inverse curve
        cut = 0.010591
        a, b, c, d, e, f = 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809
        lin = np.where(
            x > e * cut + f,
            (np.power(10.0, (x - d) / c) - b) / a,
            (x - f) / e,
        )
    elif log_space == "arri_logc4":
        # Official ARRI LogC4 inverse curve
        a = (2.0 ** 18 - 16.0) / 117.45
        b = (1023.0 - 95.0) / 1023.0
        c = 95.0 / 1023.0
        s = (7.0 * np.log(2.0) * (2.0 ** (7.0 - 14.0 * c / b))) / (a * b)
        t = (2.0 ** (14.0 * (-c / b) + 6.0) - 64.0) / a
        lin = np.where(
            x >= 0.0,
            (np.power(2.0, 14.0 * ((x - c) / b) + 6.0) - 64.0) / a,
            x * s + t,
        )
    elif log_space == "sony_slog3":
        # Official Sony S-Log3 inverse curve
        lin = np.where(
            x >= 171.2102946929 / 1023.0,
            np.power(10.0, ((x * 1023.0 - 420.0) / 261.5)) * (0.18 + 0.01) - 0.01,
            (x * 1023.0 - 95.0) * 0.01125000 / (171.2102946929 - 95.0),
        )
    elif log_space == "apple_log":
        # Official Apple Log inverse curve
        R_0, R_t = -0.05641088, 0.01
        c_val = 47.28711236
        beta = 0.00964052
        gamma = 0.08550479
        delta = 0.69336945
        P_t = c_val * ((R_t - R_0) ** 2)
        lin = np.where(
            x >= P_t,
            np.power(2.0, (x - delta) / gamma) - beta,
            np.where(x >= 0.0, np.sqrt(np.maximum(x / c_val, 0.0)) + R_0, R_0),
        )
    elif log_space == "red_log3g10":
        # Official RED Log3G10 inverse curve
        a, b, c, g = 0.224282, 155.975327, 0.01, 15.1927
        lin = np.where(
            x < 0.0,
            (x / g) - c,
            (np.power(10.0, x / a) - 1.0) / b - c,
        )
    else:
        raise ValueError(f"Unsupported camera log space: {log_space!r}")

    return np.maximum(lin, 0.0).astype(np.float32, copy=False)


def camera_log_to_acescg(
    img_log: np.ndarray,
    log_space: CameraLogSpace = "arri_logc3",
    *,
    ocio_config: str | Path | None = None,
) -> np.ndarray:
    """Convert Cinema Camera-Log directly to scene-linear ACEScg (AP1)."""
    lin = camera_log_to_linear(img_log, log_space=log_space, ocio_config=ocio_config)
    return linear_srgb_to_acescg(lin)


def cryptomatte_id_float(object_name: str) -> tuple[float, str]:
    """Encode an object name into a deterministic 32-bit float Cryptomatte ID + hex hash."""
    digest = hashlib.sha256(object_name.encode("utf-8")).digest()
    u32 = int.from_bytes(digest[:4], byteorder="little", signed=False)
    # Cryptomatte spec: keep exponent away from NaN/Inf (0xFF) and zero (0x00)
    exp = (u32 >> 23) & 0xFF
    if exp == 0 or exp == 0xFF:
        u32 = (u32 & ~(0xFF << 23)) | (0x40 << 23)
    id_float = struct.unpack("<f", struct.pack("<I", u32))[0]
    return float(id_float), f"{u32:08x}"


def build_cryptomatte_layer(
    object_masks: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, str]]:
    """Build a 2-rank Cryptomatte AOV layer (H, W, 4: id0, cov0, id1, cov1) + JSON manifest."""
    if not object_masks:
        raise ValueError("object_masks cannot be empty")
    first = next(iter(object_masks.values()))
    h, w = first.shape[:2]

    id0 = np.zeros((h, w), dtype=np.float32)
    cov0 = np.zeros((h, w), dtype=np.float32)
    id1 = np.zeros((h, w), dtype=np.float32)
    cov1 = np.zeros((h, w), dtype=np.float32)
    manifest: dict[str, str] = {}

    for name, mask in object_masks.items():
        id_val, hex_hash = cryptomatte_id_float(name)
        manifest[name] = hex_hash
        cov = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)

        # Insert into top-2 coverage ranks per pixel
        beat0 = cov > cov0
        beat1 = (~beat0) & (cov > cov1)

        id1 = np.where(beat0, id0, np.where(beat1, id_val, id1))
        cov1 = np.where(beat0, cov0, np.where(beat1, cov, cov1))
        id0 = np.where(beat0, id_val, id0)
        cov0 = np.where(beat0, cov, cov0)

    crypto_aov = np.stack([id0, cov0, id1, cov1], axis=-1).astype(np.float32)
    return crypto_aov, manifest


def extract_cryptomatte_mask(
    crypto_aov: np.ndarray,
    object_name: str,
) -> np.ndarray:
    """Extract an exact anti-aliased object matte from a Cryptomatte AOV without re-keying."""
    target_id, _ = cryptomatte_id_float(object_name)
    m0 = np.where(np.isclose(crypto_aov[..., 0], target_id, rtol=0.0, atol=0.0), crypto_aov[..., 1], 0.0)
    m1 = np.where(np.isclose(crypto_aov[..., 2], target_id, rtol=0.0, atol=0.0), crypto_aov[..., 3], 0.0)
    return np.clip(m0 + m1, 0.0, 1.0).astype(np.float32)


def write_multichannel_aov(
    out_dir: str | Path,
    *,
    beauty_rgba: np.ndarray,
    depth_z: np.ndarray | None = None,
    velocity_xy: np.ndarray | None = None,
    normals_xyz: np.ndarray | None = None,
    cryptomatte_aov: np.ndarray | None = None,
    cryptomatte_manifest: dict[str, str] | None = None,
    color_space: str = "ACEScg",
) -> Path:
    """Write a float32 multi-channel AOV bundle (beauty EXR/NPZ + AOV layers + manifest)."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    beauty_path = save_float32_plate(beauty_rgba, dest / "beauty.exr")
    aov_dict: dict[str, np.ndarray] = {"beauty_rgba": np.asarray(beauty_rgba, dtype=np.float32)}
    if depth_z is not None:
        aov_dict["Z"] = np.asarray(depth_z, dtype=np.float32)
    if velocity_xy is not None:
        aov_dict["velocity_xy"] = np.asarray(velocity_xy, dtype=np.float32)
    if normals_xyz is not None:
        aov_dict["N_xyz"] = np.asarray(normals_xyz, dtype=np.float32)
    if cryptomatte_aov is not None:
        aov_dict["crypto_object00"] = np.asarray(cryptomatte_aov, dtype=np.float32)

    bundle_path = dest / "multichannel_aov.npz"
    np.savez_compressed(str(bundle_path), **aov_dict)

    meta: dict[str, Any] = {
        "schema_version": "editx.compositing.multichannel_aov.v1",
        "color_space": color_space,
        "beauty_file": beauty_path.name,
        "aov_bundle": bundle_path.name,
        "channels": sorted(aov_dict.keys()),
        "cryptomatte_manifest": cryptomatte_manifest or {},
    }
    manifest_path = dest / "aov_manifest.json"
    manifest_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return manifest_path
