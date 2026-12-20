from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.core.models.types import ModelInfo


class ModelsDialog(QDialog):
    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model Manager")
        self.resize(940, 440)
        self._controller = controller
        self._models: list[ModelInfo] = []

        title = QLabel("AI MODELS")
        title.setObjectName("sectionHeader")
        hint = QLabel(
            "Register .pt (Ultralytics / RT-DETR) or .onnx models. Class names are read "
            "from the model file automatically."
        )
        hint.setStyleSheet("color:#5c7291;")
        hint.setWordWrap(True)

        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(["Name", "Format", "Architecture", "Classes", "Path"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.Stretch)

        add_button = QPushButton("Add Model...")
        add_button.setObjectName("primary")
        rescan_button = QPushButton("Rescan Folders")
        default_button = QPushButton("Set as Default")
        remove_button = QPushButton("Remove")
        close_button = QPushButton("Close")

        add_button.clicked.connect(self._add_models)
        rescan_button.clicked.connect(self._rescan)
        default_button.clicked.connect(self._set_default)
        remove_button.clicked.connect(self._remove)
        close_button.clicked.connect(self.accept)

        buttons = QHBoxLayout()
        buttons.addWidget(add_button)
        buttons.addWidget(rescan_button)
        buttons.addStretch(1)
        buttons.addWidget(default_button)
        buttons.addWidget(remove_button)
        buttons.addWidget(close_button)

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(hint)
        layout.addWidget(self._table, 1)
        layout.addLayout(buttons)

        self._refresh()

    def _refresh(self) -> None:
        self._models = self._controller.list_models()
        default_id = self._controller.cfg.default_model_id
        table = self._table
        table.setRowCount(len(self._models))
        for row, model in enumerate(self._models):
            name = model.name + ("   (default)" if model.id == default_id else "")
            values = [
                name,
                model.format.upper(),
                model.arch or "-",
                str(model.nc),
                model.path,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 3:
                    item.setTextAlignment(Qt.AlignCenter)
                if column == 4:
                    item.setToolTip(model.path)
                    if model.scan_error:
                        item.setToolTip(f"{model.path}\nerror: {model.scan_error}")
                table.setItem(row, column, item)

    def _selected(self) -> Optional[ModelInfo]:
        row = self._table.currentRow()
        if 0 <= row < len(self._models):
            return self._models[row]
        return None

    def _add_models(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add models", "", "Model files (*.pt *.onnx);;All files (*)"
        )
        if not paths:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            _added, errors = self._controller.add_model_files(paths)
        finally:
            QApplication.restoreOverrideCursor()
        if errors:
            QMessageBox.warning(
                self, "Some models failed", "\n\n".join(errors[:6])
            )
        self._refresh()

    def _rescan(self) -> None:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._controller.rescan_models()
        finally:
            QApplication.restoreOverrideCursor()
        self._refresh()

    def _set_default(self) -> None:
        model = self._selected()
        if model is None:
            return
        self._controller.set_default_model(model.id)
        self._refresh()

    def _remove(self) -> None:
        model = self._selected()
        if model is None:
            return
        confirm = QMessageBox.question(
            self,
            "Remove model",
            f"Remove '{model.name}' from the registry?\nThe model file is not deleted.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm == QMessageBox.Yes:
            self._controller.remove_model(model.id)
            self._refresh()
