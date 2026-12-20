from __future__ import annotations

from dataclasses import replace
from typing import Optional

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
)

from app.core.models.types import ModelInfo
from app.infra.config import AppConfig

IMAGE_SIZES = (1280, 960, 640, 576, 512, 480)


class SettingsDialog(QDialog):
    def __init__(self, cfg: AppConfig, models: list[ModelInfo], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(490)
        self._cfg = replace(cfg)
        self._models = models

        self._model_combo = QComboBox()
        for model in models:
            self._model_combo.addItem(model.label, model.id)
        if cfg.default_model_id is not None:
            index = self._model_combo.findData(cfg.default_model_id)
            if index >= 0:
                self._model_combo.setCurrentIndex(index)
        if not models:
            self._model_combo.addItem("No models registered", None)

        self._device_combo = QComboBox()
        for label, value in (
            ("Auto (GPU first)", "auto"),
            ("GPU (CUDA)", "cuda"),
            ("CPU", "cpu"),
        ):
            self._device_combo.addItem(label, value)
        self._select_data(self._device_combo, cfg.device)

        self._conf = QDoubleSpinBox()
        self._conf.setRange(0.01, 0.99)
        self._conf.setSingleStep(0.01)
        self._conf.setDecimals(2)
        self._conf.setValue(cfg.conf)

        self._iou = QDoubleSpinBox()
        self._iou.setRange(0.01, 0.99)
        self._iou.setSingleStep(0.01)
        self._iou.setDecimals(2)
        self._iou.setValue(cfg.iou)

        self._imgsz = QComboBox()
        for size in IMAGE_SIZES:
            self._imgsz.addItem(str(size), size)
        self._select_data(self._imgsz, cfg.imgsz if cfg.imgsz in IMAGE_SIZES else 640)

        self._max_det = QSpinBox()
        self._max_det.setRange(1, 2000)
        self._max_det.setValue(cfg.max_det)

        self._analysis = QDoubleSpinBox()
        self._analysis.setRange(0.5, 60.0)
        self._analysis.setSingleStep(0.5)
        self._analysis.setValue(cfg.analysis_fps)

        self._mode = QComboBox()
        self._mode.addItem("Realtime (sample frames)", "realtime")
        self._mode.addItem("Analyze every frame (slow motion)", "all")
        self._select_data(self._mode, cfg.playback_mode)

        self._loop = QCheckBox("Loop video at the end")
        self._loop.setChecked(cfg.loop)

        form = QFormLayout()
        form.addRow("Model", self._model_combo)
        form.addRow("Device", self._device_combo)
        form.addRow("Confidence threshold", self._conf)
        form.addRow("IoU threshold (NMS)", self._iou)
        form.addRow("Inference size", self._imgsz)
        form.addRow("Max detections", self._max_det)
        form.addRow("Analysis rate cap (fps)", self._analysis)
        form.addRow("Playback mode", self._mode)
        form.addRow("", self._loop)

        hint = QLabel("Settings are applied when the next playback starts.")
        hint.setStyleSheet("color:#5c7291;")

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(buttons)

        self._model_combo.currentIndexChanged.connect(self._update_model_hint)
        self._update_model_hint()

    @staticmethod
    def _select_data(combo: QComboBox, value) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _selected_model(self) -> Optional[ModelInfo]:
        model_id = self._model_combo.currentData()
        return next((model for model in self._models if model.id == model_id), None)

    def _update_model_hint(self) -> None:
        model = self._selected_model()
        if model is not None and model.is_nms_free:
            self._iou.setEnabled(False)
            self._iou.setToolTip(
                "RT-DETR is NMS-free: IoU does not affect detection. "
                "It is still used for tracking association."
            )
        else:
            self._iou.setEnabled(True)
            self._iou.setToolTip("")

    def value(self) -> AppConfig:
        return replace(
            self._cfg,
            default_model_id=self._model_combo.currentData(),
            device=self._device_combo.currentData(),
            conf=float(self._conf.value()),
            iou=float(self._iou.value()),
            imgsz=int(self._imgsz.currentData() or 640),
            max_det=int(self._max_det.value()),
            analysis_fps=float(self._analysis.value()),
            playback_mode=str(self._mode.currentData()),
            loop=self._loop.isChecked(),
        )
