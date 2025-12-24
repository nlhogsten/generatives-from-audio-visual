from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict

import numpy as np
import sounddevice as sd


@dataclass(frozen=True)
class AudioSignals:
    rms: float
    rms_norm: float


class AudioAnalyzer:
    def __init__(self):
        self._stream: Optional[sd.InputStream] = None
        self._device_index: int = -1
        self._rms: float = 0.0
        self._rms_peak_ema: float = 1e-6

    def start(self, device_index: int = -1):
        self.stop()
        self._device_index = int(device_index)

        def audio_callback(indata, frames, timeinfo, status):
            try:
                x = np.asarray(indata, dtype=np.float32)
                if x.ndim == 2:
                    x = x[:, 0]
                rms = float(np.sqrt(np.mean(np.square(x)) + 1e-12))
                self._rms = rms
                peak = self._rms_peak_ema
                if rms > peak:
                    peak = rms
                else:
                    peak = peak * 0.995 + rms * 0.005
                self._rms_peak_ema = max(1e-6, float(peak))
            except Exception:
                return

        try:
            if self._device_index == -1:
                self._stream = sd.InputStream(callback=audio_callback, channels=1)
            else:
                self._stream = sd.InputStream(callback=audio_callback, device=self._device_index, channels=1)
            self._stream.start()
        except Exception:
            self._stream = None
            raise

    def stop(self):
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        finally:
            self._stream = None

    def get_signals(self) -> Dict[str, float]:
        peak = float(self._rms_peak_ema)
        rms = float(self._rms)
        rms_norm = 0.0
        if peak > 0:
            rms_norm = rms / peak
        rms_norm = float(min(max(rms_norm, 0.0), 1.0))
        return {"audio_rms": rms, "audio_rms_norm": rms_norm}
