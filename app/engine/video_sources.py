from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Literal

import cv2
import numpy as np


VideoSourceKind = Literal["camera", "feedback"]


class BaseVideoSource:
    def start(self) -> None:
        raise NotImplementedError()

    def stop(self) -> None:
        raise NotImplementedError()

    def get_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        raise NotImplementedError()

    @property
    def fps(self) -> float:
        return 30.0


@dataclass
class CameraSource(BaseVideoSource):
    camera_id: int
    _cap: Optional[cv2.VideoCapture] = None
    _fps: float = 30.0

    def start(self) -> None:
        self.stop()
        self._cap = cv2.VideoCapture(int(self.camera_id))
        if not self._cap.isOpened():
            self.stop()
            raise RuntimeError("Failed to open camera")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        self._fps = fps

    def stop(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def get_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok:
            return False, None
        frame = cv2.flip(frame, 1)
        return True, frame

    @property
    def fps(self) -> float:
        return float(self._fps)


@dataclass
class FeedbackCanvasSource(BaseVideoSource):
    size: Tuple[int, int] = (640, 480)  # (w, h)
    background_bgr: Tuple[int, int, int] = (0, 0, 0)
    _frame: Optional[np.ndarray] = None

    def start(self) -> None:
        self.stop()
        w, h = int(self.size[0]), int(self.size[1])
        b, g, r = self.background_bgr
        self._frame = np.zeros((h, w, 3), dtype=np.uint8)
        self._frame[:, :] = (int(b), int(g), int(r))

    def stop(self) -> None:
        self._frame = None

    def get_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._frame is None:
            return False, None
        return True, self._frame.copy()

    def push_feedback(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr is None:
            return
        self._frame = frame_bgr.copy()
