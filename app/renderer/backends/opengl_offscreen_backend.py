from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from app.renderer.backends.base import RenderBackend, RenderContext


@dataclass
class OpenGLOffscreenConfig:
    size: tuple[int, int] = (640, 480)


class OpenGLOffscreenBackend(RenderBackend):
    def __init__(self, config: OpenGLOffscreenConfig | None = None):
        self.config = config or OpenGLOffscreenConfig()
        self._ctx: Optional[RenderContext] = None
        self._gl = None

    @staticmethod
    def is_available() -> bool:
        try:
            import moderngl  # noqa: F401

            return True
        except Exception:
            return False

    def start(self, ctx: RenderContext) -> None:
        self._ctx = ctx
        try:
            import moderngl
        except Exception as e:
            raise RuntimeError(
                "OpenGL offscreen backend requires moderngl. Install it (e.g. `pip install moderngl`)."
            ) from e
        self._gl = moderngl.create_standalone_context()

    def stop(self) -> None:
        self._gl = None
        self._ctx = None

    def render(
        self,
        frame_bgr: Optional[np.ndarray],
        params: Dict[str, float],
        signals: Dict[str, float],
        time_seconds: float,
    ) -> np.ndarray:
        if self._ctx is None or self._gl is None:
            raise RuntimeError("OpenGLOffscreenBackend not started")
        w, h = int(self._ctx.width), int(self._ctx.height)
        out = np.zeros((h, w, 3), dtype=np.uint8)
        return out
