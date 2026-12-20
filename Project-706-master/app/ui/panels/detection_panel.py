from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.models.types import Detection


class DetectionPanel(QWidget):
    export_requested = pyqtSignal(str)
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(300)
        self.setMaximumWidth(500)

        title = QLabel("DETECTIONS")
        title.setObjectName("sectionHeader")
        self._source_label = QLabel("no active stream")
        self._source_label.setStyleSheet("color:#5c7291;")

        self._detections_table = self._make_table(
            ["Track", "Class", "Conf"], stretch_column=1
        )
        self._detections_table.setColumnWidth(0, 62)
        self._detections_table.setColumnWidth(2, 56)

        self._counts_table = self._make_table(["Class", "Count"], stretch_column=0)
        self._counts_table.setColumnWidth(1, 70)

        current_group = QGroupBox("CURRENT FRAME")
        current_layout = QVBoxLayout(current_group)
        current_layout.addWidget(self._detections_table)

        counts_group = QGroupBox("SESSION COUNTS")
        counts_layout = QVBoxLayout(counts_group)
        counts_layout.addWidget(self._counts_table)

        self._totals = QLabel("unique vehicles: 0   processed: 0   skipped: 0")
        self._totals.setStyleSheet("color:#55677a;")
        self._rate = QLabel("")
        self._rate.setStyleSheet("color:#55677a;")

        export_row = QHBoxLayout()
        export_row.setSpacing(6)
        self._export_csv_btn = QPushButton("Export CSV")
        self._export_csv_btn.setToolTip("Export logged detections to CSV")
        self._export_csv_btn.clicked.connect(lambda: self.export_requested.emit("csv"))
        self._export_json_btn = QPushButton("Export JSON")
        self._export_json_btn.setToolTip("Export logged detections to JSON")
        self._export_json_btn.clicked.connect(lambda: self.export_requested.emit("json"))
        export_row.addWidget(self._export_csv_btn)
        export_row.addWidget(self._export_json_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addWidget(title)
        layout.addWidget(self._source_label)
        layout.addWidget(current_group, 3)
        layout.addWidget(counts_group, 2)
        layout.addWidget(self._totals)
        layout.addWidget(self._rate)
        layout.addLayout(export_row)

    def _make_table(self, headers: list[str], stretch_column: int) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(False)
        table.setShowGrid(False)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.setFocusPolicy(Qt.NoFocus)
        table.setAlternatingRowColors(False)
        header = table.horizontalHeader()
        header.setSectionResizeMode(stretch_column, QHeaderView.Stretch)
        header.setHighlightSections(False)
        table.setMinimumHeight(120)
        return table

    def reset(self, source_name: str = "") -> None:
        self._detections_table.setRowCount(0)
        self._counts_table.setRowCount(0)
        self._source_label.setText(source_name or "no active stream")
        self._totals.setText("unique vehicles: 0   processed: 0   skipped: 0")
        self._rate.setText("")

    def update_frame(self, detections: list[Detection], stats: dict) -> None:
        self._source_label.setText(str(stats.get("source_name", "")))

        rows = sorted(
            detections, key=lambda det: (det.track_id is None, -det.confidence)
        )
        table = self._detections_table
        table.setRowCount(len(rows))
        for row, detection in enumerate(rows):
            track = f"#{detection.track_id}" if detection.track_id is not None else "-"
            table.setItem(row, 0, QTableWidgetItem(track))
            table.setItem(row, 1, QTableWidgetItem(detection.class_name))
            table.setItem(row, 2, QTableWidgetItem(f"{detection.confidence:.2f}"))

        counts = stats.get("class_counts") or {}
        items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        counts_table = self._counts_table
        counts_table.setRowCount(len(items))
        for row, (name, count) in enumerate(items):
            counts_table.setItem(row, 0, QTableWidgetItem(str(name)))
            counts_table.setItem(row, 1, QTableWidgetItem(str(count)))

        self._totals.setText(
            f"unique vehicles: {stats.get('unique_total', 0)}   "
            f"processed: {stats.get('processed', 0)}   "
            f"skipped: {stats.get('skipped', 0)}"
        )
        self._rate.setText(
            f"analysis {stats.get('analysis_fps', 0.0):.1f} fps   "
            f"infer {stats.get('infer_ms', 0.0):.0f} ms   "
            f"{stats.get('model', '')}"
        )
