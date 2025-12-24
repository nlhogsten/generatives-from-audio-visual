from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Literal

import cv2
import numpy as np

import visual_effects as fx
from face_utils import init_face_mesh, detect_smile, draw_face_mesh
from utils.smoothing import ExponentialSmoother
from app.renderer.apply import apply_params

from app.engine.video_sources import CameraSource, FeedbackCanvasSource, BaseVideoSource, VideoSourceKind
from app.signals.audio_analyzer import AudioAnalyzer


ModeName = Literal["video", "abstract", "edges"]


MODES: Tuple[ModeName, ...] = ("video", "abstract", "edges")


@dataclass
class StreamEngineConfig:
    video_source: VideoSourceKind = "camera"
    camera_id: int = 0
    feedback_size: Tuple[int, int] = (640, 480)

    audio_device_index: int = -1

    use_audio_influence: bool = True
    use_video_influence: bool = True


class StreamEngine:
    def __init__(self, config: StreamEngineConfig):
        self.config = config

        self._video: Optional[BaseVideoSource] = None
        self._audio = AudioAnalyzer()
        self._param_smoother = ExponentialSmoother(alpha=0.15)

        self._face_mesh, self._mp_drawing, self._mp_drawing_styles = init_face_mesh()
        self._drawing_specs = (self._mp_drawing, self._mp_drawing_styles)

    @property
    def fps(self) -> float:
        if self._video is None:
            return 30.0
        try:
            return float(self._video.fps)
        except Exception:
            return 30.0

    def configure(self, config: StreamEngineConfig) -> None:
        self.config = config

    def start(self) -> None:
        self.stop()

        if self.config.video_source == "camera":
            self._video = CameraSource(camera_id=int(self.config.camera_id))
        else:
            self._video = FeedbackCanvasSource(size=self.config.feedback_size)

        self._video.start()

        if self.config.use_audio_influence:
            self._audio.start(device_index=int(self.config.audio_device_index))

        self._param_smoother.reset()

    def stop(self) -> None:
        try:
            self._audio.stop()
        except Exception:
            pass

        try:
            if self._video is not None:
                self._video.stop()
        except Exception:
            pass
        finally:
            self._video = None

    def tick(self, mode_index: int, param_targets: Dict[str, float]) -> Optional[np.ndarray]:
        if self._video is None:
            return None

        ok, frame = self._video.get_frame()
        if not ok or frame is None:
            return None

        height, width = frame.shape[:2]
        orig = frame.copy()

        volume_like = 0
        if self.config.use_audio_influence:
            sig = self._audio.get_signals()
            volume_like = int(float(sig.get("audio_rms_norm", 0.0)) * 50.0)

        mode_index = int(mode_index) % len(MODES)
        mode = MODES[mode_index]

        if mode in ("video", "abstract") and self.config.use_video_influence:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._face_mesh.process(rgb)
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    draw_face_mesh(frame, face_landmarks, self._drawing_specs)
                    if detect_smile(face_landmarks.landmark, width, height):
                        cv2.putText(frame, "Smiling!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if mode == "abstract":
            frame = fx.apply_abstract_effect(frame, volume_like if self.config.use_audio_influence else 0, width, height)
        elif mode == "edges":
            frame = fx.apply_canny_edges(frame, threshold1=30, threshold2=100)

        smoothed = self._param_smoother.update(param_targets)
        frame = apply_params(frame, smoothed, original_bgr=orig)

        if isinstance(self._video, FeedbackCanvasSource):
            self._video.push_feedback(frame)

        return frame
