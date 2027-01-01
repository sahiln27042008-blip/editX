"""Module 3: Broadcast Vectorscope Skin-Tone Protection (Hybrid Semantic + Optical Flow).

Combines:
  - YCrCb chrominance box (`Cr: 133..173, Cb: 77..127`)
  - HSV I-line hue qualification (`hue: 8°..32°`, moderate saturation)
  - Optional OpenCV Haar face-region semantic prior (`use_face_prior=True`)
  - `TemporalSkinTracker`: optical-flow-warped matte propagation (Farneback)
    + EMA temporal smoothing so masks lock cleanly without frame-to-frame pop.
"""

from __future__ import annotations

import cv2
import numpy as np

_FACE_CASCADE = None


def _get_face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
            _FACE_CASCADE = False
            return None
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            det = cv2.CascadeClassifier(cascade_path)
            _FACE_CASCADE = det if not det.empty() else False
        except Exception:
            _FACE_CASCADE = False
    return _FACE_CASCADE if _FACE_CASCADE is not False else None


def _to_float01(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _smooth_band(x: np.ndarray, low: float, high: float, feather: float) -> np.ndarray:
    f = max(feather, 1e-4)
    rise = np.clip((x - (low - f)) / f, 0.0, 1.0)
    fall = np.clip(((high + f) - x) / f, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * np.minimum(rise, fall))).astype(np.float32)


def _build_face_prior_mask(u8_rgb: np.ndarray, expand: float = 1.65) -> np.ndarray | None:
    det = _get_face_cascade()
    if det is None or u8_rgb.shape[0] < 48 or u8_rgb.shape[1] < 48:
        return None
    gray = cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2GRAY)
    faces = det.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
    if len(faces) == 0:
        return None

    h, w = u8_rgb.shape[:2]
    prior = np.zeros((h, w), dtype=np.float32)
    for (x, y, fw, fh) in faces:
        cx = int(x + fw * 0.5)
        cy = int(y + fh * 0.55)
        rx = max(8, int(fw * 0.5 * expand))
        ry = max(8, int(fh * 0.62 * expand))
        cv2.ellipse(prior, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 1.0, -1)

    return cv2.GaussianBlur(prior, (0, 0), sigmaX=max(6.0, min(h, w) * 0.025))


def build_skin_matte(
    frame_rgb: np.ndarray,
    *,
    cr_range: tuple[float, float] = (133.0, 173.0),
    cb_range: tuple[float, float] = (77.0, 127.0),
    hue_range_deg: tuple[float, float] = (8.0, 32.0),
    sat_range: tuple[float, float] = (0.12, 0.72),
    val_min: float = 0.14,
    feather_sigma: float = 5.0,
    use_face_prior: bool = True,
) -> np.ndarray:
    """Build a soft float32 [0, 1] skin-tone qualification matte (H, W)."""
    f32 = _to_float01(frame_rgb)
    u8 = np.clip(np.round(f32 * 255.0), 0, 255).astype(np.uint8)

    ycrcb = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    m_ycrcb = _smooth_band(ycrcb[..., 1], cr_range[0], cr_range[1], feather=6.0) * _smooth_band(
        ycrcb[..., 2], cb_range[0], cb_range[1], feather=6.0
    )

    hsv = cv2.cvtColor(f32, cv2.COLOR_RGB2HSV)
    m_hue = _smooth_band(hsv[..., 0], hue_range_deg[0], hue_range_deg[1], feather=5.0)
    m_sat = _smooth_band(hsv[..., 1], sat_range[0], sat_range[1], feather=0.08)
    m_val = np.clip((hsv[..., 2] - val_min) / 0.10, 0.0, 1.0)
    matte = (m_ycrcb * m_hue * m_sat * m_val).astype(np.float32)

    if use_face_prior:
        prior = _build_face_prior_mask(u8)
        if prior is not None:
            matte = matte * (0.25 + 0.75 * prior)

    if matte.shape[0] >= 8 and matte.shape[1] >= 8:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        matte = cv2.morphologyEx(matte, cv2.MORPH_OPEN, kernel)
        matte = cv2.morphologyEx(matte, cv2.MORPH_CLOSE, kernel)

    if feather_sigma > 0.0:
        matte = cv2.GaussianBlur(matte, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
    return np.clip(matte, 0.0, 1.0).astype(np.float32)


class TemporalSkinTracker:
    """Optical-flow-propagated skin matte tracker for flicker-free sequences."""

    def __init__(self, ema_alpha: float = 0.65, use_face_prior: bool = True) -> None:
        self.ema_alpha = float(np.clip(ema_alpha, 0.1, 1.0))
        self.use_face_prior = bool(use_face_prior)
        self._prev_gray: np.ndarray | None = None
        self._prev_matte: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_matte = None

    def update(self, frame_rgb: np.ndarray) -> np.ndarray:
        f32 = _to_float01(frame_rgb)
        u8 = np.clip(np.round(f32 * 255.0), 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
        curr_matte = build_skin_matte(f32, use_face_prior=self.use_face_prior)

        if self._prev_gray is not None and self._prev_matte is not None and self._prev_gray.shape == gray.shape:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
            )
            h, w = gray.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            map_x = (xx - flow[..., 0]).astype(np.float32)
            map_y = (yy - flow[..., 1]).astype(np.float32)
            warped_prev = cv2.remap(
                self._prev_matte, map_x, map_y,
                interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            matte = self.ema_alpha * curr_matte + (1.0 - self.ema_alpha) * warped_prev
        else:
            matte = curr_matte

        self._prev_gray = gray
        self._prev_matte = np.clip(matte, 0.0, 1.0).astype(np.float32)
        return self._prev_matte


def protect_skin_tones(
    normalized_rgb: np.ndarray,
    graded_rgb: np.ndarray,
    skin_protection: float = 0.65,
    matte: np.ndarray | None = None,
    use_face_prior: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend graded frame back toward normalized skin tones using a soft matte."""
    norm_f = _to_float01(normalized_rgb)
    grad_f = _to_float01(graded_rgb)
    prot = float(np.clip(skin_protection, 0.0, 1.0))

    if matte is None:
        matte = build_skin_matte(norm_f, use_face_prior=use_face_prior)
    else:
        matte = np.clip(matte.astype(np.float32), 0.0, 1.0)

    if prot <= 0.0:
        return grad_f, matte

    weight = (matte * prot)[..., np.newaxis]
    out = grad_f * (1.0 - weight) + norm_f * weight
    return np.clip(out, 0.0, 1.0).astype(np.float32), matte
