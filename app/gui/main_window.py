from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets
from app.gui.stream_pane import StreamPane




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

        # Allow closing tabs, enforce minimum one
        self.tabs.setTabsClosable(True)
        self.tabs.tabCloseRequested.connect(self._on_tab_close)

        self._add_stream_tab()  # initial tab

    def _add_stream_tab(self):
        idx = self.tabs.count() + 1
        pane = StreamPane(initial_camera_id=self._default_camera_id, recordings_dir=self._recordings_dir)
        self.tabs.addTab(pane, f"Stream {idx}")

    def _on_tab_close(self, index: int):
        if self.tabs.count() <= 1:
            QtWidgets.QMessageBox.information(self, "Streams", "At least one stream must remain.")
            return
        w = self.tabs.widget(index)
        if isinstance(w, StreamPane):
            w.shutdown()
        self.tabs.removeTab(index)


    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        try:
            for i in range(self.tabs.count()):
                w = self.tabs.widget(i)
                if isinstance(w, StreamPane):
                    w.shutdown()
        finally:
            return super().closeEvent(event)
