import cv2
import os
from datetime import datetime


class VideoRecorder:
    def __init__(self, output_dir: str = "recordings", fps: int = 30):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.fps = fps
        self.writer = None
        self.path = None

    @property
    def is_recording(self) -> bool:
        return self.writer is not None

    def start(self, frame, fps: float = None):
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(self.output_dir, f"recording_{ts}.mp4")
        use_fps = float(self.fps)
        if fps is not None:
            try:
                use_fps = max(1.0, float(fps))
            except Exception:
                pass
        self.writer = cv2.VideoWriter(self.path, fourcc, use_fps, (w, h))

    def write(self, frame):
        if self.writer is not None:
            self.writer.write(frame)

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        p = self.path
        self.path = None
        return p
