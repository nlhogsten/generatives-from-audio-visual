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
from app.modulation.router import ModulationRoute
from app.renderer.backends.opengl_offscreen_backend import OpenGLOffscreenBackend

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

        self.renderer_backend: str = "opencv"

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

        self._signal_sources: List[str] = [
            "audio_rms_norm",
            "audio_rms",
            "video_motion_energy_norm",
            "video_motion_energy",
            "video_brightness",
        ]

        self._curve_names: List[str] = ["linear", "square", "sqrt", "smoothstep", "abs"]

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

        self.backend_combo = QtWidgets.QComboBox()
        self.backend_combo.addItem("OpenCV", "opencv")
        self.backend_combo.addItem("OpenGL (Offscreen)", "opengl_offscreen")
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        top_controls.addWidget(QtWidgets.QLabel("Renderer:"))
        top_controls.addWidget(self.backend_combo)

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

        self.effect_group = QtWidgets.QGroupBox("Effect Controls")
        eff_layout = QtWidgets.QVBoxLayout(self.effect_group)
        self.effect_stack = QtWidgets.QStackedWidget()
        eff_layout.addWidget(self.effect_stack)

        self.effect_stack.addWidget(QtWidgets.QWidget())
        self.effect_stack.addWidget(QtWidgets.QWidget())

        edges_page = QtWidgets.QWidget()
        edges_layout = QtWidgets.QVBoxLayout(edges_page)

        t_row = QtWidgets.QHBoxLayout()
        self.edges_t1 = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.edges_t1.setMinimum(0)
        self.edges_t1.setMaximum(255)
        self.edges_t1.setValue(30)
        self.edges_t1_readout = QtWidgets.QLabel("30")
        self.edges_t1.valueChanged.connect(lambda v: self.edges_t1_readout.setText(str(int(v))))
        t_row.addWidget(QtWidgets.QLabel("Threshold1"))
        t_row.addWidget(self.edges_t1, 1)
        t_row.addWidget(self.edges_t1_readout)
        edges_layout.addLayout(t_row)

        t2_row = QtWidgets.QHBoxLayout()
        self.edges_t2 = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.edges_t2.setMinimum(0)
        self.edges_t2.setMaximum(255)
        self.edges_t2.setValue(100)
        self.edges_t2_readout = QtWidgets.QLabel("100")
        self.edges_t2.valueChanged.connect(lambda v: self.edges_t2_readout.setText(str(int(v))))
        t2_row.addWidget(QtWidgets.QLabel("Threshold2"))
        t2_row.addWidget(self.edges_t2, 1)
        t2_row.addWidget(self.edges_t2_readout)
        edges_layout.addLayout(t2_row)

        inv_row = QtWidgets.QHBoxLayout()
        self.edges_invert = QtWidgets.QCheckBox("Invert")
        self.edges_invert.setChecked(True)
        inv_row.addWidget(self.edges_invert)
        inv_row.addStretch(1)
        edges_layout.addLayout(inv_row)

        bgm_row = QtWidgets.QHBoxLayout()
        self.edges_bg_mode = QtWidgets.QComboBox()
        self.edges_bg_mode.addItem("Solid", "solid")
        self.edges_bg_mode.addItem("Original", "original")
        bgm_row.addWidget(QtWidgets.QLabel("Background"))
        bgm_row.addWidget(self.edges_bg_mode)
        bgm_row.addStretch(1)
        edges_layout.addLayout(bgm_row)

        a_row = QtWidgets.QHBoxLayout()
        self.edges_alpha = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.edges_alpha.setMinimum(0)
        self.edges_alpha.setMaximum(100)
        self.edges_alpha.setValue(100)
        self.edges_alpha_readout = QtWidgets.QLabel("1.00")
        self.edges_alpha.valueChanged.connect(lambda v: self.edges_alpha_readout.setText(f"{float(v)/100.0:.2f}"))
        a_row.addWidget(QtWidgets.QLabel("Line Alpha"))
        a_row.addWidget(self.edges_alpha, 1)
        a_row.addWidget(self.edges_alpha_readout)
        edges_layout.addLayout(a_row)

        edges_layout.addWidget(QtWidgets.QLabel("Line Color (BGR)"))
        self.edges_line_b = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.edges_line_g = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.edges_line_r = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        for s in (self.edges_line_b, self.edges_line_g, self.edges_line_r):
            s.setMinimum(0)
            s.setMaximum(255)
        self.edges_line_b.setValue(0)
        self.edges_line_g.setValue(0)
        self.edges_line_r.setValue(0)
        edges_layout.addWidget(self.edges_line_b)
        edges_layout.addWidget(self.edges_line_g)
        edges_layout.addWidget(self.edges_line_r)

        edges_layout.addWidget(QtWidgets.QLabel("Background Color (BGR)"))
        self.edges_bg_b = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.edges_bg_g = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.edges_bg_r = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        for s in (self.edges_bg_b, self.edges_bg_g, self.edges_bg_r):
            s.setMinimum(0)
            s.setMaximum(255)
        self.edges_bg_b.setValue(255)
        self.edges_bg_g.setValue(255)
        self.edges_bg_r.setValue(255)
        edges_layout.addWidget(self.edges_bg_b)
        edges_layout.addWidget(self.edges_bg_g)
        edges_layout.addWidget(self.edges_bg_r)

        edges_layout.addStretch(1)
        self.effect_stack.addWidget(edges_page)

        right_layout.addWidget(self.effect_group)

        self.mod_group = QtWidgets.QGroupBox("Modulation Matrix")
        mod_layout = QtWidgets.QVBoxLayout(self.mod_group)
        self.mod_table = QtWidgets.QTableWidget(0, 5)
        self.mod_table.setHorizontalHeaderLabels(["On", "Source", "Target", "Amount", "Curve"])
        self.mod_table.horizontalHeader().setStretchLastSection(True)
        self.mod_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.mod_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        mod_layout.addWidget(self.mod_table)

        mod_btns = QtWidgets.QHBoxLayout()
        self.mod_add_btn = QtWidgets.QPushButton("Add Route")
        self.mod_add_btn.clicked.connect(self._add_mod_route_row)
        mod_btns.addWidget(self.mod_add_btn)
        self.mod_remove_btn = QtWidgets.QPushButton("Remove Selected")
        self.mod_remove_btn.clicked.connect(self._remove_selected_mod_route)
        mod_btns.addWidget(self.mod_remove_btn)
        mod_btns.addStretch(1)
        mod_layout.addLayout(mod_btns)

        right_layout.addWidget(self.mod_group)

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
                frame = self.engine.tick(
                    self.mode_index,
                    self.param_targets,
                    routes=self._get_mod_routes(),
                    effect_state=self._get_effect_state(),
                )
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
        try:
            self.effect_stack.setCurrentIndex(self.mode_index)
        except Exception:
            pass

    def _on_backend_changed(self, _idx: int):
        backend = str(self.backend_combo.currentData())
        if backend == "opengl_offscreen":
            try:
                if not OpenGLOffscreenBackend.is_available():
                    QtWidgets.QMessageBox.warning(self, "OpenGL", "moderngl is not installed; falling back to OpenCV")
                    self.backend_combo.setCurrentIndex(0)
                    backend = "opencv"
            except Exception:
                self.backend_combo.setCurrentIndex(0)
                backend = "opencv"
        self.renderer_backend = backend
        if self.timer.isActive():
            self._restart_engine()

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
            renderer_backend=str(self.renderer_backend),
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

        frame = self.engine.tick(
            self.mode_index,
            self.param_targets,
            routes=self._get_mod_routes(),
            effect_state=self._get_effect_state(),
        )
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

    def _add_mod_route_row(self):
        row = int(self.mod_table.rowCount())
        self.mod_table.insertRow(row)

        on_item = QtWidgets.QTableWidgetItem("")
        on_item.setFlags(on_item.flags() | QtCore.Qt.ItemIsUserCheckable)
        on_item.setCheckState(QtCore.Qt.Checked)
        self.mod_table.setItem(row, 0, on_item)

        src = QtWidgets.QComboBox()
        for s in self._signal_sources:
            src.addItem(s, s)
        self.mod_table.setCellWidget(row, 1, src)

        tgt = QtWidgets.QComboBox()
        for k in PARAMS.keys():
            tgt.addItem(k, k)
        self.mod_table.setCellWidget(row, 2, tgt)

        amt = QtWidgets.QDoubleSpinBox()
        amt.setDecimals(3)
        amt.setMinimum(-5.0)
        amt.setMaximum(5.0)
        amt.setSingleStep(0.05)
        amt.setValue(0.25)
        self.mod_table.setCellWidget(row, 3, amt)

        curve = QtWidgets.QComboBox()
        for c in self._curve_names:
            curve.addItem(c, c)
        self.mod_table.setCellWidget(row, 4, curve)

    def _remove_selected_mod_route(self):
        sel = self.mod_table.selectionModel().selectedRows()
        if not sel:
            return
        r = int(sel[0].row())
        self.mod_table.removeRow(r)

    def _get_mod_routes(self) -> List[ModulationRoute]:
        routes: List[ModulationRoute] = []
        for row in range(int(self.mod_table.rowCount())):
            on_item = self.mod_table.item(row, 0)
            enabled = True
            if on_item is not None:
                enabled = on_item.checkState() == QtCore.Qt.Checked

            src_w = self.mod_table.cellWidget(row, 1)
            tgt_w = self.mod_table.cellWidget(row, 2)
            amt_w = self.mod_table.cellWidget(row, 3)
            cur_w = self.mod_table.cellWidget(row, 4)

            if not isinstance(src_w, QtWidgets.QComboBox):
                continue
            if not isinstance(tgt_w, QtWidgets.QComboBox):
                continue
            if not isinstance(amt_w, QtWidgets.QDoubleSpinBox):
                continue
            if not isinstance(cur_w, QtWidgets.QComboBox):
                continue

            routes.append(
                ModulationRoute(
                    enabled=bool(enabled),
                    source=str(src_w.currentData()),
                    target=str(tgt_w.currentData()),
                    amount=float(amt_w.value()),
                    curve=str(cur_w.currentData()),
                )
            )
        return routes

    def _get_effect_state(self) -> Dict[str, object]:
        if MODES[int(self.mode_index)] != "edges":
            return {}
        return {
            "edges_threshold1": int(self.edges_t1.value()),
            "edges_threshold2": int(self.edges_t2.value()),
            "edges_invert": bool(self.edges_invert.isChecked()),
            "edges_bg_mode": str(self.edges_bg_mode.currentData()),
            "edges_line_alpha": float(self.edges_alpha.value()) / 100.0,
            "edges_line_bgr": (
                int(self.edges_line_b.value()),
                int(self.edges_line_g.value()),
                int(self.edges_line_r.value()),
            ),
            "edges_bg_bgr": (
                int(self.edges_bg_b.value()),
                int(self.edges_bg_g.value()),
                int(self.edges_bg_r.value()),
            ),
        }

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
