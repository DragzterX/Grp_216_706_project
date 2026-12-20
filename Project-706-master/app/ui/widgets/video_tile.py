from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget

DEFAULT_PLACEHOLDER = "No video loaded\n\nAdd a recorded video from the left panel to begin"
IDLE_PLACEHOLDER = "Empty slot\n\nDouble-click a source to start streaming"


class VideoTile(QWidget):
    clicked = pyqtSignal()
    double_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._active = False
        self._placeholder = DEFAULT_PLACEHOLDER

        self._label = QLabel(DEFAULT_PLACEHOLDER, self)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setMinimumSize(240, 140)
        self._apply_label_style()

        self._overlay = QLabel(self._label)
        self._overlay.setStyleSheet(
            "background: rgba(255, 255, 255, 235); color:#1f2a37; padding:6px 9px;"
            "border-radius:4px; font-size:12px; border:1px solid #d7dee7;"
        )
        self._overlay.move(10, 10)
        self._overlay.hide()

        self._badge = QLabel(self._label)
        self._badge.setStyleSheet(
            "background: rgba(255, 255, 255, 235); color:#1259b8; padding:4px 8px;"
            "border-radius:4px; font-size:10px; font-weight:600; border:1px solid #c9d4e0;"
        )
        self._badge.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._label)

    def set_frame(self, image: QImage) -> None:
        self._image = image
        self._rescale()

    def set_overlay(self, text: str) -> None:
        if not text:
            self._overlay.hide()
            return
        self._overlay.setText(text)
        self._overlay.adjustSize()
        self._overlay.move(10, 10)
        self._overlay.show()
        self._overlay.raise_()

    def set_badge(self, text: str) -> None:
        if not text:
            self._badge.hide()
            return
        self._badge.setText(text)
        self._badge.adjustSize()
        self._badge.move(
            max(10, self._label.width() - self._badge.width() - 10), 10
        )
        self._badge.show()
        self._badge.raise_()

    def set_active(self, active: bool) -> None:
        if self._active == bool(active):
            return
        self._active = bool(active)
        self._apply_label_style()

    def clear(self, message: str = IDLE_PLACEHOLDER) -> None:
        self._image = None
        self._placeholder = message
        self._label.setPixmap(QPixmap())
        self._label.setText(message)
        self._overlay.hide()
        self._badge.hide()

    def set_placeholder(self, message: str) -> None:
        self.clear(message)

    def _apply_label_style(self) -> None:
        border = "#1a73e8" if self._active else "#c9d4e0"
        self._label.setStyleSheet(
            "background:#e8edf2; color:#73869a;"
            f"border:2px solid {border}; font-size:13px;"
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._rescale()
        if self._badge.isVisible():
            self._badge.move(
                max(10, self._label.width() - self._badge.width() - 10), 10
            )

    def _rescale(self) -> None:
        if self._image is None or self._image.isNull():
            return
        pixmap = QPixmap.fromImage(self._image)
        if pixmap.isNull():
            return
        scaled = pixmap.scaled(
            self._label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._label.setPixmap(scaled)
