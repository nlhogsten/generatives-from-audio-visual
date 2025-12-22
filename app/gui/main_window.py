from __future__ import annotations

from typing import Dict, Optional, List, Tuple

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import sounddevice as sd

import visual_effects as fx
from face_utils import init_face_mesh, detect_smile, draw_face_mesh
from utils.video_recorder import VideoRecorder
from utils.smoothing import ExponentialSmoother
from app.renderer.param_schema import PARAMS, ParamSpec
from app.renderer.apply import apply_params


MODES = ["video", "abstract", "edges"]


def list_video_devices(max_devices: int = 10) -> List[Tuple[int, str]]:
    devices: List[Tuple[int, str]] = []
    for i in range(max_devices):
        cap = cv2.VideoCapture(i)
        if cap is not None and cap.isOpened():
            devices.append((i, f"Camera {i}"))
            cap.release()
        else:
            if cap is not None:
                cap.release()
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
        self.cap: Optional[cv2.VideoCapture] = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.fps = 30
        self.recorder = VideoRecorder(output_dir=recordings_dir, fps=self.fps)
        self.mode_index = 0
        self.current_volume = 0
        self.face_mesh, self.mp_drawing, self.mp_drawing_styles = init_face_mesh()
        self.drawing_specs = (self.mp_drawing, self.mp_drawing_styles)
        self.view_mode = "Fit"  # or "1:1"
        self.last_frame: Optional[np.ndarray] = None

        self.smoother = ExponentialSmoother(alpha=0.15)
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
            if self.cap is None:
                self.stream_btn.setChecked(True)
                return
            ret, frame = self._grab_frame()
            if ret:
                self.recorder.start(frame)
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

    def _on_video_device_changed(self, _idx: int):
        vid = int(self.video_combo.currentData())
        if vid != self.camera_id:
            self.camera_id = vid
            if self.cap is not None:
                self._restart_camera()

    def _on_audio_device_changed(self, _idx: int):
        aid = int(self.audio_combo.currentData())
        if aid != self.audio_device_index:
            self.audio_device_index = aid
            if self.timer.isActive():
                self._restart_audio()

    # Streaming management
    def _start_stream(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                QtWidgets.QMessageBox.critical(self, "Error", "Failed to open camera")
                self.cap.release()
                self.cap = None
                self.stream_btn.setChecked(False)
                return
            fps = int(self.cap.get(cv2.CAP_PROP_FPS) or 30)
            self.fps = fps
            self.recorder.fps = fps

        self._start_audio()
        self.timer.start(int(1000 / max(1, self.fps)))

    def _stop_stream(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.recorder.is_recording:
            path = self.recorder.stop()
            if path:
                print(f"Saved recording to {path}")
        self._stop_audio()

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

    def _restart_camera(self):
        was_active = self.timer.isActive()
        if was_active:
            self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            QtWidgets.QMessageBox.critical(self, "Error", "Failed to open camera")
            self.cap.release()
            self.cap = None
            self.stream_btn.setChecked(False)
            return
        fps = int(self.cap.get(cv2.CAP_PROP_FPS) or 30)
        self.fps = fps
        self.recorder.fps = fps
        if was_active:
            self.timer.start(int(1000 / max(1, self.fps)))

    def _start_audio(self):
        def audio_callback(indata, frames, timeinfo, status):
            vol = float(np.linalg.norm(indata) * 10.0)
            self.current_volume = int(vol)

        try:
            if self.audio_device_index == -1:
                self.audio_stream = sd.InputStream(callback=audio_callback)
            else:
                self.audio_stream = sd.InputStream(callback=audio_callback, device=self.audio_device_index)
            self.audio_stream.start()
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Audio", f"Failed to open audio input: {e}")

    def _stop_audio(self):
        try:
            if hasattr(self, "audio_stream") and self.audio_stream:
                self.audio_stream.stop()
                self.audio_stream.close()
        except Exception:
            pass

    def _restart_audio(self):
        self._stop_audio()
        self._start_audio()

    # Frame processing
    def _grab_frame(self):
        if self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if not ok:
            return False, None
        frame = cv2.flip(frame, 1)
        return True, frame

    def _display_frame(self, frame_bgr: np.ndarray):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        if self.view_mode == "Fit":
            pix = pix.scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    def _on_tick(self):
        ok, frame = self._grab_frame()
        if not ok:
            return

        height, width = frame.shape[:2]
        orig = frame.copy()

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

        smoothed = self.smoother.update(self.param_targets)
        frame = apply_params(frame, smoothed, original_bgr=orig)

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
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            if self.recorder.is_recording:
                self.recorder.stop()
            self._stop_audio()
        except Exception:
            pass


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, camera_id: int = 0, recordings_dir: str = "recordings"):
        super().__init__()
        self.setWindowTitle("Audio-Visual GUI")
        self.resize(1200, 800)

        self._recordings_dir = recordings_dir
        self._default_camera_id = int(camera_id)

        central = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(central)
        self.setCentralWidget(central)

        toolbar_row = QtWidgets.QHBoxLayout()
        self.add_tab_btn = QtWidgets.QPushButton("Add Stream")
        self.add_tab_btn.clicked.connect(self._add_stream_tab)
        toolbar_row.addWidget(self.add_tab_btn)
        toolbar_row.addStretch(1)
        root.addLayout(toolbar_row)

        self.tabs = QtWidgets.QTabWidget()
        root.addWidget(self.tabs, 1)

        # Corner + button
        plus_btn = QtWidgets.QToolButton()
        plus_btn.setText("+")
        plus_btn.clicked.connect(self._add_stream_tab)
        self.tabs.setCornerWidget(plus_btn, QtCore.Qt.TopRightCorner)

        self._add_stream_tab()  # initial tab

    def _add_stream_tab(self):
        idx = self.tabs.count() + 1
        pane = StreamPane(initial_camera_id=self._default_camera_id, recordings_dir=self._recordings_dir)
        self.tabs.addTab(pane, f"Stream {idx}")


    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        try:
            for i in range(self.tabs.count()):
                w = self.tabs.widget(i)
                if isinstance(w, StreamPane):
                    w.shutdown()
        finally:
            return super().closeEvent(event)
