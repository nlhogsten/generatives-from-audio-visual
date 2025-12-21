from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np


def _apply_hue_shift(bgr: np.ndarray, hue_shift: float) -> np.ndarray:
    if hue_shift == 0:
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    h = (h.astype(np.uint16) + int(hue_shift)) % 180
    h = h.astype(np.uint8)
    hsv = cv2.merge([h, s, v])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


essentially_zero = 1e-6


def _apply_contrast(bgr: np.ndarray, contrast: float) -> np.ndarray:
    if abs(contrast - 1.0) < essentially_zero:
        return bgr
    # alpha=contrast, beta=0
    return cv2.convertScaleAbs(bgr, alpha=float(contrast), beta=0)


def _apply_blur(bgr: np.ndarray, blur: float) -> np.ndarray:
    k = int(blur)
    if k <= 0:
        return bgr
    if k % 2 == 0:
        k += 1
    k = max(1, k)
    return cv2.GaussianBlur(bgr, (k, k), 0)


def apply_params(frame_bgr: np.ndarray, params: Dict[str, float], original_bgr: Optional[np.ndarray] = None) -> np.ndarray:
    out = frame_bgr
    if "hue_shift" in params:
        out = _apply_hue_shift(out, params["hue_shift"]) 
    if "contrast" in params:
        out = _apply_contrast(out, params["contrast"]) 
    if "blur" in params:
        out = _apply_blur(out, params["blur"]) 

    if "effect_mix" in params and original_bgr is not None:
        mix = float(params["effect_mix"])
        mix = min(max(mix, 0.0), 1.0)
        out = cv2.addWeighted(original_bgr, 1.0 - mix, out, mix, 0)
    return out
