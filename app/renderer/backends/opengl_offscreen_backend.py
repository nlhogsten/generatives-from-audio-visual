from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import cv2

from app.renderer.backends.base import RenderBackend, RenderContext


@dataclass
class OpenGLOffscreenConfig:
    size: tuple[int, int] = (640, 480)


class OpenGLOffscreenBackend(RenderBackend):
    def __init__(self, config: Optional[OpenGLOffscreenConfig] = None):
        self.config = config or OpenGLOffscreenConfig()
        self._ctx: Optional[RenderContext] = None
        self._gl = None
        self._fbo = None
        self._out_tex = None
        self._video_tex = None
        self._prog = None
        self._vao = None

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
        w, h = int(ctx.width), int(ctx.height)
        self._out_tex = self._gl.texture((w, h), components=3, dtype="u1")
        self._out_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._fbo = self._gl.framebuffer(color_attachments=[self._out_tex])

        self._video_tex = self._gl.texture((w, h), components=3, dtype="u1")
        self._video_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        vs = """
        #version 330
        in vec2 in_pos;
        out vec2 v_uv;
        void main() {
            v_uv = (in_pos + 1.0) * 0.5;
            gl_Position = vec4(in_pos, 0.0, 1.0);
        }
        """

        fs = """
        #version 330
        uniform sampler2D u_video;
        uniform float u_time;
        uniform float u_audio;
        uniform float u_mix;
        in vec2 v_uv;
        out vec4 f_color;
        void main() {
            vec3 vid = texture(u_video, v_uv).rgb;
            float g = 0.5 + 0.5 * sin(u_time + v_uv.x * 6.2831 + u_audio * 4.0);
            vec3 proc = vec3(g, 0.2 + 0.8 * g, 1.0 - g);
            vec3 col = mix(vid, proc, clamp(u_mix, 0.0, 1.0));
            f_color = vec4(col, 1.0);
        }
        """

        self._prog = self._gl.program(vertex_shader=vs, fragment_shader=fs)
        vbo = self._gl.buffer(np.array([
            -1.0, -1.0,
             3.0, -1.0,
            -1.0,  3.0,
        ], dtype="f4").tobytes())
        self._vao = self._gl.simple_vertex_array(self._prog, vbo, "in_pos")

    def stop(self) -> None:
        self._vao = None
        self._prog = None
        self._video_tex = None
        self._out_tex = None
        self._fbo = None
        self._gl = None
        self._ctx = None

    def render(
        self,
        frame_bgr: Optional[np.ndarray],
        params: Dict[str, float],
        signals: Dict[str, float],
        time_seconds: float,
    ) -> np.ndarray:
        if self._ctx is None or self._gl is None or self._fbo is None or self._out_tex is None or self._video_tex is None or self._prog is None or self._vao is None:
            raise RuntimeError("OpenGLOffscreenBackend not started")
        w, h = int(self._ctx.width), int(self._ctx.height)

        if frame_bgr is None:
            src = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            src = frame_bgr
            if src.shape[0] != h or src.shape[1] != w:
                src = np.ascontiguousarray(src)
                src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)
            src = np.ascontiguousarray(src)

        # Upload as RGB texture
        rgb = src[:, :, ::-1]
        self._video_tex.write(rgb.tobytes())

        mix = float(params.get("effect_mix", 0.5))
        audio = float(signals.get("audio_rms_norm", 0.0))

        self._fbo.use()
        self._gl.disable(self._gl.DEPTH_TEST)
        self._video_tex.use(location=0)
        self._prog["u_video"].value = 0
        self._prog["u_time"].value = float(time_seconds)
        self._prog["u_audio"].value = float(audio)
        self._prog["u_mix"].value = float(mix)
        self._vao.render(mode=self._gl.TRIANGLES)

        data = self._fbo.read(components=3, alignment=1)
        img = np.frombuffer(data, dtype=np.uint8).reshape((h, w, 3))
        # moderngl read gives RGB
        bgr = img[:, :, ::-1].copy()
        return bgr
