from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np


class VideoAnalyzer:
    def __init__(self):
        self._prev_gray: Optional[np.ndarray] = None
        self._motion_peak_ema: float = 1e-6
        self._last_motion: float = 0.0
        self._last_brightness: float = 0.0

    def reset(self) -> None:
        self._prev_gray = None
        self._motion_peak_ema = 1e-6
        self._last_motion = 0.0
        self._last_brightness = 0.0

    def update(self, frame_bgr: np.ndarray) -> None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray) / 255.0)

        motion = 0.0
        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            motion = float(np.mean(diff) / 255.0)

        self._prev_gray = gray
        self._last_motion = motion
        self._last_brightness = brightness

        peak = self._motion_peak_ema
        if motion > peak:
            peak = motion
        else:
            peak = peak * 0.995 + motion * 0.005
        self._motion_peak_ema = max(1e-6, float(peak))

    def get_signals(self) -> Dict[str, float]:
        motion = float(self._last_motion)
        bright = float(self._last_brightness)
        peak = float(self._motion_peak_ema)
        motion_norm = motion / peak if peak > 0 else 0.0
        motion_norm = float(min(max(motion_norm, 0.0), 1.0))
        return {
            "video_motion_energy": motion,
            "video_motion_energy_norm": motion_norm,
            "video_brightness": bright,
        }
