from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Literal, List, Any

import cv2
import numpy as np
import time

import visual_effects as fx
from face_utils import init_face_mesh, detect_smile, draw_face_mesh
from utils.smoothing import ExponentialSmoother
from app.renderer.apply import apply_params

from app.engine.video_sources import CameraSource, FeedbackCanvasSource, BaseVideoSource, VideoSourceKind
from app.signals.audio_analyzer import AudioAnalyzer
from app.signals.video_analyzer import VideoAnalyzer
from app.modulation.router import ModulationRouter, ModulationRoute
from app.renderer.backends.opengl_offscreen_backend import OpenGLOffscreenBackend
from app.renderer.backends.base import RenderContext


ModeName = Literal["video", "abstract", "edges"]
RendererBackendName = Literal["opencv", "opengl_offscreen"]


MODES: Tuple[ModeName, ...] = ("video", "abstract", "edges")


@dataclass
class StreamEngineConfig:
    video_source: VideoSourceKind = "camera"
    camera_id: int = 0
    feedback_size: Tuple[int, int] = (640, 480)

    renderer_backend: RendererBackendName = "opencv"

    audio_device_index: int = -1

    use_audio_influence: bool = True
    use_video_influence: bool = True


class StreamEngine:
    def __init__(self, config: StreamEngineConfig):
        self.config = config

        self._video: Optional[BaseVideoSource] = None
        self._audio = AudioAnalyzer()
        self._video_analyzer = VideoAnalyzer()
        self._router = ModulationRouter()
        self._param_smoother = ExponentialSmoother(alpha=0.15)

        self._gl_backend: Optional[OpenGLOffscreenBackend] = None
        self._gl_started: bool = False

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

        self._video_analyzer.reset()
        self._param_smoother.reset()

        self._gl_backend = None
        self._gl_started = False

        if self.config.renderer_backend == "opengl_offscreen":
            if not OpenGLOffscreenBackend.is_available():
                raise RuntimeError("OpenGL offscreen backend not available (missing moderngl)")
            self._gl_backend = OpenGLOffscreenBackend()

    def stop(self) -> None:
        try:
            self._audio.stop()
        except Exception:
            pass

        try:
            if self._gl_backend is not None:
                self._gl_backend.stop()
        except Exception:
            pass
        finally:
            self._gl_backend = None
            self._gl_started = False

        try:
            if self._video is not None:
                self._video.stop()
        except Exception:
            pass
        finally:
            self._video = None

    def tick(
        self,
        mode_index: int,
        base_params: Dict[str, float],
        routes: Optional[List[ModulationRoute]] = None,
        effect_state: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        if self._video is None:
            return None

        ok, frame = self._video.get_frame()
        if not ok or frame is None:
            return None

        height, width = frame.shape[:2]
        orig = frame.copy()

        signals: Dict[str, float] = {}
        if self.config.use_audio_influence:
            try:
                signals.update(self._audio.get_signals())
            except Exception:
                pass

        if self.config.use_video_influence:
            try:
                self._video_analyzer.update(frame)
                signals.update(self._video_analyzer.get_signals())
            except Exception:
                pass

        volume_like = 0
        if self.config.use_audio_influence:
            volume_like = int(float(signals.get("audio_rms_norm", 0.0)) * 50.0)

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
            st = effect_state or {}
            t1 = int(st.get("edges_threshold1", 30))
            t2 = int(st.get("edges_threshold2", 100))
            inv = bool(st.get("edges_invert", True))
            line_a = float(st.get("edges_line_alpha", 1.0))
            line_bgr = st.get("edges_line_bgr", (0, 0, 0))
            bg_bgr = st.get("edges_bg_bgr", (255, 255, 255))
            bg_mode = str(st.get("edges_bg_mode", "solid"))
            frame = fx.apply_canny_edges(
                frame,
                threshold1=t1,
                threshold2=t2,
                invert=inv,
                line_bgr=tuple(line_bgr),
                bg_bgr=tuple(bg_bgr),
                bg_mode=bg_mode,
                line_alpha=line_a,
            )

        resolved = self._router.resolve(base_params, signals, routes or [])
        smoothed = self._param_smoother.update(resolved)

        if self.config.renderer_backend == "opengl_offscreen" and self._gl_backend is not None:
            if not self._gl_started:
                self._gl_backend.start(RenderContext(width=int(width), height=int(height)))
                self._gl_started = True
            t = time.monotonic()
            frame = self._gl_backend.render(frame, smoothed, signals, t)

        frame = apply_params(frame, smoothed, original_bgr=orig)

        if isinstance(self._video, FeedbackCanvasSource):
            self._video.push_feedback(frame)

        return frame
