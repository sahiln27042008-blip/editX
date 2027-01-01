"""Module 1: Linear-Light Premultiplied Compositing Core.

Implements exact sRGB / Rec.709 transfer functions, premultiply / unpremultiply
utilities, and linear-light Porter-Duff & blend operators with verified alpha
conservation.
"""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np

TransferSpace = Literal["srgb", "rec709"]


def _as_float32(arr: np.ndarray) -> np.ndarray:
    """Convert uint8 [0, 255] or float array to float32 [0, 1] (or scene-linear)."""
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    return arr.astype(np.float32, copy=False)


def to_linear(img: np.ndarray, space: TransferSpace = "srgb") -> np.ndarray:
    """Convert display-referred sRGB or Rec.709 values to linear float32.

    Supports uint8 [0..255], uint16 [0..65535], or float [0..1].
    If an RGBA (4-channel) array is passed, alpha (channel 3) is preserved untouched.
    """
    x = _as_float32(img)
    if x.ndim == 3 and x.shape[2] == 4:
        rgb = to_linear(x[..., :3], space=space)
        return np.concatenate([rgb, x[..., 3:4]], axis=-1)

    c = np.clip(x, 0.0, 1.0)
    if space == "rec709":
        # ITU-R BT.709 inverse OETF
        out = np.where(c < 0.081, c / 4.5, np.power((c + 0.099) / 1.099, 1.0 / 0.45))
    elif space == "srgb":
        # IEC 61966-2-1 sRGB EOTF
        out = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    else:
        raise ValueError(f"Unsupported transfer space: {space!r}")
    return out.astype(np.float32, copy=False)


def to_rec709(img_linear: np.ndarray) -> np.ndarray:
    """Encode linear float32 values to Rec.709 OETF float32 [0, 1].

    If an RGBA (4-channel) array is passed, alpha (channel 3) is preserved untouched.
    """
    x = np.asarray(img_linear, dtype=np.float32)
    if x.ndim == 3 and x.shape[2] == 4:
        rgb = to_rec709(x[..., :3])
        return np.concatenate([rgb, np.clip(x[..., 3:4], 0.0, 1.0)], axis=-1)

    c = np.clip(x, 0.0, 1.0)
    out = np.where(c < 0.018, 4.5 * c, 1.099 * np.power(c, 0.45) - 0.099)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def to_srgb(img_linear: np.ndarray) -> np.ndarray:
    """Encode linear float32 values to sRGB OETF float32 [0, 1]."""
    x = np.asarray(img_linear, dtype=np.float32)
    if x.ndim == 3 and x.shape[2] == 4:
        rgb = to_srgb(x[..., :3])
        return np.concatenate([rgb, np.clip(x[..., 3:4], 0.0, 1.0)], axis=-1)

    c = np.clip(x, 0.0, 1.0)
    out = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def linear_to_uint8(img_linear: np.ndarray, space: TransferSpace = "srgb") -> np.ndarray:
    """Convert linear float32 RGB or RGBA to uint8 [0, 255]."""
    encoded = to_rec709(img_linear) if space == "rec709" else to_srgb(img_linear)
    return np.rint(np.clip(encoded, 0.0, 1.0) * 255.0).astype(np.uint8)


def _expand_alpha(alpha: np.ndarray) -> np.ndarray:
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 2:
        a = a[..., None]
    return np.clip(a, 0.0, 1.0)


def premultiply(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Return premultiplied RGBA float32 from straight RGB and alpha.

    RGB and alpha are multiplied in linear light so edges never darken.
    """
    rgb_f = np.asarray(rgb, dtype=np.float32)
    a = _expand_alpha(alpha)
    premult_rgb = rgb_f * a
    return np.concatenate([premult_rgb, a], axis=-1).astype(np.float32, copy=False)


def unpremultiply(rgb: np.ndarray, alpha: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Recover straight RGB float32 from premultiplied RGB and alpha safely.

    Pixels with alpha <= eps are zeroed to avoid division blow-up and NaNs.
    """
    rgb_f = np.asarray(rgb, dtype=np.float32)
    a = _expand_alpha(alpha)
    safe_a = np.where(a > eps, a, 1.0)
    straight = np.where(a > eps, rgb_f / safe_a, 0.0)
    return straight.astype(np.float32, copy=False)


def _split_premult(rgba: np.ndarray, *, allow_rgb: bool = False) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(rgba, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr[..., :3], np.clip(arr[..., 3:4], 0.0, 1.0)
    if allow_rgb and arr.ndim == 3 and arr.shape[2] == 3:
        ones = np.ones((*arr.shape[:2], 1), dtype=np.float32)
        return arr, ones
    expected = "premultiplied RGBA (H, W, 4) or linear RGB (H, W, 3)" if allow_rgb else "premultiplied RGBA (H, W, 4)"
    raise ValueError(f"Expected {expected}, got {arr.shape}")


def over(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Porter-Duff OVER in linear premultiplied space: fg + bg * (1 - fg_a).

    Accepts 4-channel premultiplied RGBA for ``fg`` and ``bg``; also
    auto-promotes a 3-channel linear RGB ``bg`` (with ``alpha=1.0``).
    """
    fg_rgb, fg_a = _split_premult(fg, allow_rgb=True)
    bg_rgb, bg_a = _split_premult(bg, allow_rgb=True)
    inv_fg_a = 1.0 - fg_a
    out_rgb = fg_rgb + bg_rgb * inv_fg_a
    out_a = fg_a + bg_a * inv_fg_a
    return np.concatenate([out_rgb, np.clip(out_a, 0.0, 1.0)], axis=-1)


def under(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Porter-Duff UNDER in linear premultiplied space: bg OVER fg."""
    return over(bg, fg)


def op_in(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Porter-Duff IN in linear premultiplied space: fg * bg_a."""
    fg_rgb, fg_a = _split_premult(fg)
    _, bg_a = _split_premult(bg)
    return np.concatenate([fg_rgb * bg_a, np.clip(fg_a * bg_a, 0.0, 1.0)], axis=-1)


def op_out(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Porter-Duff OUT in linear premultiplied space: fg * (1 - bg_a)."""
    fg_rgb, fg_a = _split_premult(fg)
    _, bg_a = _split_premult(bg)
    inv_bg_a = 1.0 - bg_a
    return np.concatenate([fg_rgb * inv_bg_a, np.clip(fg_a * inv_bg_a, 0.0, 1.0)], axis=-1)


def screen(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Linear premultiplied SCREEN with exact Porter-Duff alpha conservation."""
    fg_rgb, fg_a = _split_premult(fg)
    bg_rgb, bg_a = _split_premult(bg)
    out_rgb = fg_rgb + bg_rgb - fg_rgb * bg_rgb
    out_a = fg_a + bg_a * (1.0 - fg_a)
    return np.concatenate([out_rgb, np.clip(out_a, 0.0, 1.0)], axis=-1)


def add(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Linear premultiplied ADD (optical emission) with alpha conservation."""
    fg_rgb, fg_a = _split_premult(fg)
    bg_rgb, bg_a = _split_premult(bg)
    out_rgb = fg_rgb + bg_rgb
    out_a = fg_a + bg_a * (1.0 - fg_a)
    return np.concatenate([out_rgb, np.clip(out_a, 0.0, 1.0)], axis=-1)


def multiply(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Linear premultiplied MULTIPLY with exact Porter-Duff alpha conservation."""
    fg_rgb, fg_a = _split_premult(fg)
    bg_rgb, bg_a = _split_premult(bg)
    out_rgb = fg_rgb * bg_rgb + fg_rgb * (1.0 - bg_a) + bg_rgb * (1.0 - fg_a)
    out_a = fg_a + bg_a * (1.0 - fg_a)
    return np.concatenate([out_rgb, np.clip(out_a, 0.0, 1.0)], axis=-1)


def softlight(fg: np.ndarray, bg: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """W3C linear premultiplied SOFT-LIGHT with exact alpha conservation."""
    fg_rgb, fg_a = _split_premult(fg)
    bg_rgb, bg_a = _split_premult(bg)

    cs = np.clip(unpremultiply(fg_rgb, fg_a, eps=eps), 0.0, 1.0)
    cb = np.clip(unpremultiply(bg_rgb, bg_a, eps=eps), 0.0, 1.0)

    # W3C Compositing Level 1 Soft-Light B(cb, cs)
    d_cb = np.where(
        cb <= 0.25,
        ((16.0 * cb - 12.0) * cb + 4.0) * cb,
        np.sqrt(np.maximum(cb, 0.0)),
    )
    blended = np.where(
        cs <= 0.5,
        cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb),
        cb + (2.0 * cs - 1.0) * (d_cb - cb),
    )

    out_rgb = fg_a * bg_a * blended + fg_rgb * (1.0 - bg_a) + bg_rgb * (1.0 - fg_a)
    out_a = fg_a + bg_a * (1.0 - fg_a)
    return np.concatenate([out_rgb, np.clip(out_a, 0.0, 1.0)], axis=-1)


BlendMode = Literal["over", "under", "in", "out", "screen", "add", "multiply", "softlight"]

BLEND_OPS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "over": over,
    "under": under,
    "in": op_in,
    "out": op_out,
    "screen": screen,
    "add": add,
    "multiply": multiply,
    "softlight": softlight,
}


def composite(fg: np.ndarray, bg: np.ndarray, mode: BlendMode = "over") -> np.ndarray:
    """Apply a named linear-light premultiplied compositing operator."""
    if mode not in BLEND_OPS:
        raise ValueError(f"Unknown blend mode: {mode!r}. Expected one of {sorted(BLEND_OPS)}")
    return BLEND_OPS[mode](fg, bg)
