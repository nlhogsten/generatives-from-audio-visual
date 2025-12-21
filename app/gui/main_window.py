from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import visual_effects as fx
from face_utils import init_face_mesh, detect_smile, draw_face_mesh
from utils.video_recorder import VideoRecorder
from utils.smoothing import ExponentialSmoother
from app.renderer.param_schema import PARAMS, ParamSpec
from app.renderer.apply import apply_params


MODES = ["video", "abstract", "edges"]


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, camera_id: int = 0, recordings_dir: str = "recordings"):
        super().__init__()
        self.setWindowTitle("Audio-Visual GUI")
        self.resize(1100, 720)

        # State
        self.camera_id = camera_id
        self.cap = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.fps = 30
        self.recorder = VideoRecorder(output_dir=recordings_dir, fps=self.fps)
        self.mode_index = 0
        self.current_volume = 0
        self.face_mesh, self.mp_drawing, self.mp_drawing_styles = init_face_mesh()
        self.drawing_specs = (self.mp_drawing, self.mp_drawing_styles)

        # Audio input (simple RMS callback)
        import sounddevice as sd

        def audio_callback(indata, frames, timeinfo, status):
            vol = float(np.linalg.norm(indata) * 10.0)
            self.current_volume = int(vol)

        self.audio_stream = sd.InputStream(callback=audio_callback)
        self.audio_stream.start()

        # Smoother for params
        self.smoother = ExponentialSmoother(alpha=0.15)
        self.param_targets: Dict[str, float] = {name: spec.default for name, spec in PARAMS.items()}

        # UI
        self._build_ui()

    # UI building
    def _build_ui(self):
        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        self.setCentralWidget(central)

        # Left: video preview
        left = QtWidgets.QVBoxLayout()
        self.video_label = QtWidgets.QLabel("Camera preview")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        left.addWidget(self.video_label, 1)

        # Controls row
        controls = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton("Start")
        self.start_btn.clicked.connect(self._on_start)
        controls.addWidget(self.start_btn)

        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.clicked.connect(self._on_stop)
        self.stop_btn.setEnabled(False)
        controls.addWidget(self.stop_btn)

        self.rec_btn = QtWidgets.QPushButton()
        self.rec_btn.setCheckable(True)
        self.rec_btn.setFixedSize(40, 40)
        self.rec_btn.setStyleSheet("""
            QPushButton {
                background-color: #ff4444;
                border: 2px solid #cc0000;
                border-radius: 20px;
            }
            QPushButton:checked {
                background-color: #ff0000;
                border: 2px solid #ffffff;
            }
        """)
        self.rec_btn.clicked.connect(self._on_record_toggled)
        controls.addWidget(self.rec_btn)

        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(MODES)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        controls.addWidget(QtWidgets.QLabel("Mode:"))
        controls.addWidget(self.mode_combo)

        left.addLayout(controls)

        # Right: sliders
        right = QtWidgets.QVBoxLayout()
        right.addWidget(QtWidgets.QLabel("Parameters"))

        self.sliders: Dict[str, QtWidgets.QSlider] = {}
        self.readouts: Dict[str, QtWidgets.QLabel] = {}
        for name, spec in PARAMS.items():
            row = QtWidgets.QHBoxLayout()
            label = QtWidgets.QLabel(name)
            row.addWidget(label)

            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            steps = int(round((spec.max - spec.min) / spec.step))
            slider.setMinimum(0)
            slider.setMaximum(steps)
            slider.setValue(int(round((spec.default - spec.min) / spec.step)))
            slider.valueChanged.connect(lambda v, n=name, s=spec: self._on_slider_changed(n, s, v))
            row.addWidget(slider, 1)
            self.sliders[name] = slider

            readout = QtWidgets.QLabel("0")
            row.addWidget(readout)
            self.readouts[name] = readout

            right.addLayout(row)

        right.addStretch(1)

        layout.addLayout(left, 2)
        layout.addLayout(right, 1)

    # Handlers
    def _on_start(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                QtWidgets.QMessageBox.critical(self, "Error", "Failed to open camera")
                self.cap.release()
                self.cap = None
                return
            fps = int(self.cap.get(cv2.CAP_PROP_FPS) or 30)
            self.fps = fps
            self.recorder.fps = fps
        self.timer.start(int(1000 / max(1, self.fps)))
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def _on_stop(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.recorder.is_recording:
            path = self.recorder.stop()
            if path:
                print(f"Saved recording to {path}")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _on_record_toggled(self, checked: bool):
        if checked:
            if self.cap is None:
                self._on_start()
            ret, frame = self._grab_frame()
            if ret:
                self.recorder.start(frame)
                self.rec_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #ff0000;
                        border: 2px solid #ffffff;
                        border-radius: 10px;
                    }
                """)
        else:
            path = self.recorder.stop()
            self.rec_btn.setStyleSheet("""
                QPushButton {
                    background-color: #ff4444;
                    border: 2px solid #cc0000;
                    border-radius: 20px;
                }
            """)
            if path:
                print(f"Saved recording to {path}")

    def _on_mode_changed(self, idx: int):
        self.mode_index = int(idx)

    def _on_slider_changed(self, name: str, spec: ParamSpec, slider_value: int):
        val = spec.min + spec.step * float(slider_value)
        # clamp
        val = min(max(val, spec.min), spec.max)
        self.param_targets[name] = float(val)
        self.readouts[name].setText(f"{val:.2f}")

    # Tick & rendering
    def _grab_frame(self):
        if self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if not ok:
            return False, None
        frame = cv2.flip(frame, 1)
        return True, frame

    def _on_tick(self):
        ok, frame = self._grab_frame()
        if not ok:
            return

        height, width = frame.shape[:2]
        orig = frame.copy()

        # Modes and overlays
        if MODES[self.mode_index] in ("video", "abstract"):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    draw_face_mesh(frame, face_landmarks, self.drawing_specs)
                    if detect_smile(face_landmarks.landmark, width, height):
                        cv2.putText(frame, "Smiling!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if MODES[self.mode_index] == "abstract":
                frame = fx.apply_abstract_effect(frame, self.current_volume, width, height)
        elif MODES[self.mode_index] == "edges":
            frame = fx.apply_canny_edges(frame, threshold1=30, threshold2=100)

        # Smooth params and apply
        smoothed = self.smoother.update(self.param_targets)
        frame = apply_params(frame, smoothed, original_bgr=orig)

        # Recording overlay and write
        if self.recorder.is_recording:
            cv2.putText(frame, "REC", (width - 80, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            self.recorder.write(frame)

        # Display
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        self.video_label.setPixmap(pix)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        try:
            self.timer.stop()
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            if self.recorder.is_recording:
                self.recorder.stop()
            self.audio_stream.stop()
            self.audio_stream.close()
        finally:
            return super().closeEvent(event)
