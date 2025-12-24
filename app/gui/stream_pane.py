from __future__ import annotations

from typing import Dict, Optional, List, Tuple

import cv2
import numpy as np
import time
from PySide6 import QtCore, QtGui, QtWidgets
import sounddevice as sd
from utils.video_recorder import VideoRecorder
from app.renderer.param_schema import PARAMS, ParamSpec
from app.engine.stream_engine import StreamEngine, StreamEngineConfig

# Reduce OpenCV log noise
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

MODES = ["video", "abstract", "edges"]


def list_video_devices(max_devices: int = 10) -> List[Tuple[int, str]]:
    devices: List[Tuple[int, str]] = []
    consecutive_failures = 0
    for i in range(max_devices):
        cap = cv2.VideoCapture(i)
        if cap is not None and cap.isOpened():
            devices.append((i, f"Camera {i}"))
            cap.release()
            consecutive_failures = 0
        else:
            if cap is not None:
                cap.release()
            consecutive_failures += 1
            if consecutive_failures >= 2:
                break
    return devices


def list_audio_input_devices() -> List[Tuple[int, str]]:
    result: List[Tuple[int, str]] = []
    try:
        info = sd.query_devices()
        for idx, dev in enumerate(info):
            try:
                if dev.get("max_input_channels", 0) > 0:
                    name = dev.get("name", f"Device {idx}")
                    result.append((idx, name))
            except Exception:
                continue
    except Exception:
        pass
    return result


class StreamPane(QtWidgets.QWidget):
    def __init__(self, initial_camera_id: int = 0, recordings_dir: str = "recordings"):
        super().__init__()
        self.camera_id = int(initial_camera_id)
        self.audio_device_index: int = -1  # -1 means default
        self.source_kind: str = "camera"  # "camera" | "feedback"
        self.use_audio_influence: bool = True
        self.use_video_influence: bool = True

        self.engine: Optional[StreamEngine] = None

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.fps = 30
        self.recorder = VideoRecorder(output_dir=recordings_dir, fps=self.fps)
        self.mode_index = 0
        self.view_mode = "Fit"  # or "1:1"
        self.last_frame: Optional[np.ndarray] = None
        self._avg_fps: float = 30.0
        self._last_tick_time: Optional[float] = None

        self.param_targets: Dict[str, float] = {name: spec.default for name, spec in PARAMS.items()}

        self._build_ui()

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)

        # Device selectors and controls
        top_controls = QtWidgets.QHBoxLayout()

        self.stream_btn = QtWidgets.QPushButton("Stream")
        self.stream_btn.setCheckable(True)
        self.stream_btn.toggled.connect(self._on_stream_toggled)
        top_controls.addWidget(self.stream_btn)

        self.rec_btn = QtWidgets.QPushButton()
        self.rec_btn.setCheckable(True)
        self.rec_btn.setFixedSize(40, 40)
        self.rec_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #ff4444;
                border: 2px solid #cc0000;
                border-radius: 20px;
            }
            QPushButton:checked {
                background-color: #ff0000;
                border: 2px solid #ffffff;
            }
            """
        )
        self.rec_btn.clicked.connect(self._on_record_toggled)
        top_controls.addWidget(self.rec_btn)

        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(MODES)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top_controls.addWidget(QtWidgets.QLabel("Mode:"))
        top_controls.addWidget(self.mode_combo)

        self.audio_influence_chk = QtWidgets.QCheckBox("Audio")
        self.audio_influence_chk.setChecked(True)
        self.audio_influence_chk.toggled.connect(self._on_influence_toggled)
        top_controls.addWidget(QtWidgets.QLabel("Influence:"))
        top_controls.addWidget(self.audio_influence_chk)

        self.video_influence_chk = QtWidgets.QCheckBox("Video")
        self.video_influence_chk.setChecked(True)
        self.video_influence_chk.toggled.connect(self._on_influence_toggled)
        top_controls.addWidget(self.video_influence_chk)

        self.view_combo = QtWidgets.QComboBox()
        self.view_combo.addItems(["Fit", "1:1"])
        self.view_combo.currentTextChanged.connect(self._on_view_changed)
        top_controls.addWidget(QtWidgets.QLabel("View:"))
        top_controls.addWidget(self.view_combo)

        self.toggle_controls_btn = QtWidgets.QPushButton("Hide Controls")
        self.toggle_controls_btn.setCheckable(True)
        self.toggle_controls_btn.toggled.connect(self._toggle_controls)
        top_controls.addWidget(self.toggle_controls_btn)

        top_controls.addStretch(1)
        root.addLayout(top_controls)

        # Device rows
        device_row = QtWidgets.QHBoxLayout()

        self.video_combo = QtWidgets.QComboBox()
        self._video_devices = list_video_devices()
        for vid, label in self._video_devices:
            self.video_combo.addItem(f"{label}", vid)
        # Select current if available, else first
        sel_idx = 0
        for i in range(self.video_combo.count()):
            if self.video_combo.itemData(i) == self.camera_id:
                sel_idx = i
                break
        self.video_combo.setCurrentIndex(sel_idx)
        self.video_combo.currentIndexChanged.connect(self._on_video_device_changed)
        device_row.addWidget(QtWidgets.QLabel("Video:"))
        device_row.addWidget(self.video_combo)

        self.audio_combo = QtWidgets.QComboBox()
        self.audio_combo.addItem("Default", -1)
        self._audio_devices = list_audio_input_devices()
        for aid, name in self._audio_devices:
            self.audio_combo.addItem(name, aid)
        self.audio_combo.currentIndexChanged.connect(self._on_audio_device_changed)
        device_row.addWidget(QtWidgets.QLabel("Audio:"))
        device_row.addWidget(self.audio_combo)

        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.addItem("Camera", "camera")
        self.source_combo.addItem("Feedback Canvas", "feedback")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        device_row.addWidget(QtWidgets.QLabel("Source:"))
        device_row.addWidget(self.source_combo)

        device_row.addStretch(1)
        root.addLayout(device_row)

        # Splitter with video on left and sliders on right
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        # Left side (video)
        left_container = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_container)
        self.video_label = QtWidgets.QLabel("Camera preview")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        size_policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.video_label.setSizePolicy(size_policy)
        left_layout.addWidget(self.video_label, 1)

        # Right side (sliders)
        right_container = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_container)
        right_layout.addWidget(QtWidgets.QLabel("Parameters"))

        self.sliders: Dict[str, QtWidgets.QSlider] = {}
        self.readouts: Dict[str, QtWidgets.QLabel] = {}
        for name, spec in PARAMS.items():
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel(name))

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

            right_layout.addLayout(row)

        right_layout.addStretch(1)

        self.splitter.addWidget(left_container)
        self.splitter.addWidget(right_container)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self._right_container = right_container

        root.addWidget(self.splitter, 1)

    # UI handlers
    def _on_stream_toggled(self, checked: bool):
        if checked:
            self.stream_btn.setText("Stop")
            self._start_stream()
        else:
            self.stream_btn.setText("Stream")
            self._stop_stream()

    def _on_record_toggled(self, checked: bool):
        if checked:
            if not self.timer.isActive():
                self.stream_btn.setChecked(True)
                if not self.timer.isActive():
                    self.rec_btn.setChecked(False)
                    return

            frame = self.last_frame
            if frame is None and self.engine is not None:
                frame = self.engine.tick(self.mode_index, self.param_targets)
            if frame is not None:
                # Use measured FPS to avoid sped-up recordings
                fps_to_use = self._avg_fps if self._avg_fps and self._avg_fps > 0 else self.fps
                fps_to_use = max(5.0, min(60.0, float(fps_to_use)))
                self.recorder.start(frame, fps=fps_to_use)
                self.rec_btn.setStyleSheet(
                    """
                    QPushButton {
                        background-color: #ff0000;
                        border: 2px solid #ffffff;
                        border-radius: 10px;
                    }
                    """
                )
        else:
            path = self.recorder.stop()
            self.rec_btn.setStyleSheet(
                """
                QPushButton {
                    background-color: #ff4444;
                    border: 2px solid #cc0000;
                    border-radius: 20px;
                }
                """
            )
            if path:
                print(f"Saved recording to {path}")

    def _on_mode_changed(self, idx: int):
        self.mode_index = int(idx)

    def _on_view_changed(self, text: str):
        self.view_mode = text
        if self.last_frame is not None:
            self._display_frame(self.last_frame)

    def _toggle_controls(self, checked: bool):
        if checked:
            self.toggle_controls_btn.setText("Show Controls")
            self._right_container.setVisible(False)
            self.splitter.setSizes([1, 0])
        else:
            self.toggle_controls_btn.setText("Hide Controls")
            self._right_container.setVisible(True)
            self.splitter.setSizes([3, 1])

    def _on_source_changed(self, _idx: int):
        kind = str(self.source_combo.currentData())
        if kind not in ("camera", "feedback"):
            kind = "camera"
        self.source_kind = kind
        self.video_combo.setEnabled(self.source_kind == "camera")
        if self.timer.isActive():
            self._restart_engine()

    def _on_influence_toggled(self, _checked: bool):
        self.use_audio_influence = bool(self.audio_influence_chk.isChecked())
        self.use_video_influence = bool(self.video_influence_chk.isChecked())
        if self.timer.isActive():
            self._restart_engine()

    def _on_video_device_changed(self, _idx: int):
        vid = int(self.video_combo.currentData())
        if vid != self.camera_id:
            self.camera_id = vid
            if self.timer.isActive() and self.source_kind == "camera":
                self._restart_engine()

    def _on_audio_device_changed(self, _idx: int):
        aid = int(self.audio_combo.currentData())
        if aid != self.audio_device_index:
            self.audio_device_index = aid
            if self.timer.isActive():
                self._restart_engine()

    # Streaming management
    def _start_stream(self):
        cfg = StreamEngineConfig(
            video_source="camera" if self.source_kind == "camera" else "feedback",
            camera_id=int(self.camera_id),
            feedback_size=(640, 480),
            audio_device_index=int(self.audio_device_index),
            use_audio_influence=bool(self.use_audio_influence),
            use_video_influence=bool(self.use_video_influence),
        )
        if self.engine is None:
            self.engine = StreamEngine(cfg)
        else:
            self.engine.configure(cfg)
        try:
            self.engine.start()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", str(e))
            self.engine = None
            self.stream_btn.setChecked(False)
            return

        fps = float(self.engine.fps) if self.engine is not None else 30.0
        fps = max(1.0, float(fps))
        self.fps = int(round(fps))
        self.recorder.fps = self.fps
        self.timer.start(int(1000 / max(1.0, fps)))

    def _stop_stream(self):
        self.timer.stop()
        if self.recorder.is_recording:
            path = self.recorder.stop()
            if path:
                print(f"Saved recording to {path}")

        if self.engine is not None:
            try:
                self.engine.stop()
            except Exception:
                pass
            self.engine = None

        if self.last_frame is not None:
            overlay = self.last_frame.copy()
            try:
                gray = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
                overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                dark = np.zeros_like(overlay) + 40
                overlay = cv2.addWeighted(overlay, 0.6, dark, 0.4, 0)
                h, w = overlay.shape[:2]
                msg = "Stream stopped"
                (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
                cv2.putText(
                    overlay,
                    msg,
                    (max(10, (w - tw) // 2), max(40, (h + th) // 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                )
            except Exception:
                pass
            self._display_frame(overlay)

    def _restart_engine(self):
        was_active = self.timer.isActive()
        if was_active:
            self.timer.stop()
        if self.engine is not None:
            try:
                self.engine.stop()
            except Exception:
                pass
            self.engine = None
        if was_active:
            self._start_stream()

    def _display_frame(self, frame_bgr: np.ndarray):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        if self.view_mode == "Fit":
            pix = pix.scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    def _on_tick(self):
        # Update FPS estimate based on timer cadence
        now = time.monotonic()
        if self._last_tick_time is not None:
            dt = now - self._last_tick_time
            if 0.005 < dt < 1.0:
                inst = 1.0 / dt
                self._avg_fps = 0.2 * inst + 0.8 * self._avg_fps
        self._last_tick_time = now

        if self.engine is None:
            return

        frame = self.engine.tick(self.mode_index, self.param_targets)
        if frame is None:
            return

        height, width = frame.shape[:2]

        if self.recorder.is_recording:
            cv2.putText(frame, "REC", (width - 80, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            self.recorder.write(frame)

        self.last_frame = frame.copy()
        self._display_frame(frame)

    def _on_slider_changed(self, name: str, spec: ParamSpec, slider_value: int):
        val = spec.min + spec.step * float(slider_value)
        val = min(max(val, spec.min), spec.max)
        self.param_targets[name] = float(val)
        self.readouts[name].setText(f"{val:.2f}")

    def shutdown(self):
        try:
            self.timer.stop()
            if self.recorder.is_recording:
                self.recorder.stop()
            if self.engine is not None:
                try:
                    self.engine.stop()
                except Exception:
                    pass
                self.engine = None
        except Exception:
            pass
