from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.infra.db.repos import SourceRow
from app.infra.security import redact_rtsp_url


class SourcePanel(QWidget):
    add_requested = pyqtSignal()
    add_rtsp_requested = pyqtSignal()
    remove_requested = pyqtSignal(int)
    activated = pyqtSignal(int)
    selection_changed = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(250)
        self.setMaximumWidth(430)
        self._playing_ids: set[int] = set()

        header = QLabel("SOURCES")
        header.setObjectName("sectionHeader")
        self._count = QLabel("0")
        self._count.setStyleSheet("color:#5c7291;")

        top = QHBoxLayout()
        top.addWidget(header)
        top.addStretch(1)
        top.addWidget(self._count)

        section = QLabel("VIDEOS & RTSP CAMERAS")
        section.setObjectName("sectionHeader")

        self._list = QListWidget()
        self._list.itemDoubleClicked.connect(self._on_activated)
        self._list.itemActivated.connect(self._on_activated)
        self._list.itemSelectionChanged.connect(self._on_selection_changed)

        self._add_button = QPushButton("+  Add Video")
        self._add_button.setObjectName("primary")
        self._add_rtsp_button = QPushButton("+  RTSP")
        self._remove_button = QPushButton("Remove")
        self._remove_button.setEnabled(False)
        self._add_button.clicked.connect(self.add_requested.emit)
        self._add_rtsp_button.clicked.connect(self.add_rtsp_requested.emit)
        self._remove_button.clicked.connect(self._remove_selected)

        buttons = QHBoxLayout()
        buttons.addWidget(self._add_button)
        buttons.addWidget(self._add_rtsp_button)
        buttons.addWidget(self._remove_button)

        note = QLabel("Double-click a video or RTSP camera to start")
        note.setWordWrap(True)
        note.setStyleSheet("color:#6b7c8f; padding:8px 2px;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addLayout(top)
        layout.addWidget(section)
        layout.addWidget(self._list, 1)
        layout.addLayout(buttons)
        layout.addWidget(note)

    def set_sources(self, sources: list[SourceRow], current_id: Optional[int] = None) -> None:
        selected = current_id if current_id is not None else self.selected_source_id()
        self._playing_ids &= {source.id for source in sources}
        self._list.blockSignals(True)
        self._list.clear()
        for source in sources:
            display = f"[RTSP] {source.name}" if source.kind == "rtsp" else source.name
            item = QListWidgetItem(display)
            item.setData(Qt.UserRole, source.id)
            item.setData(Qt.UserRole + 1, display)
            if source.kind == "rtsp":
                safe_url = redact_rtsp_url(source.url or "")
                user_part = f" (user: {source.username})" if source.username else ""
                item.setToolTip(f"{safe_url}{user_part} [{(source.transport or 'tcp').upper()}]")
            else:
                item.setToolTip(source.path or "")
            self._list.addItem(item)
        self._list.blockSignals(False)
        self._count.setText(str(len(sources)))
        self._render_playing()

        target = selected if selected is not None else (sources[0].id if sources else None)
        if target is not None:
            self.select_source(target)
        self._on_selection_changed()

    def selected_source_id(self) -> Optional[int]:
        item = self._list.currentItem()
        if item is None:
            return None
        value = item.data(Qt.UserRole)
        return int(value) if value is not None else None

    def select_source(self, source_id: int) -> None:
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item.data(Qt.UserRole) == source_id:
                self._list.setCurrentItem(item)
                self._list.scrollToItem(item)
                return

    def set_playing(self, source_id: int, playing: bool) -> None:
        if playing:
            self._playing_ids.add(source_id)
        else:
            self._playing_ids.discard(source_id)
        self._render_playing()

    def _render_playing(self) -> None:
        for row in range(self._list.count()):
            item = self._list.item(row)
            name = item.data(Qt.UserRole + 1) or item.text()
            suffix = "  [playing]" if item.data(Qt.UserRole) in self._playing_ids else ""
            item.setText(f"{name}{suffix}")

    def set_playing_ids(self, source_ids: list[int]) -> None:
        self._playing_ids = set(int(source_id) for source_id in source_ids)
        self._render_playing()

    def _on_activated(self, item: QListWidgetItem) -> None:
        source_id = item.data(Qt.UserRole)
        if source_id is not None:
            self.activated.emit(int(source_id))

    def _on_selection_changed(self) -> None:
        has_selection = self._list.currentItem() is not None
        self._remove_button.setEnabled(has_selection)
        self.selection_changed.emit(self.selected_source_id())

    def _remove_selected(self) -> None:
        source_id = self.selected_source_id()
        if source_id is not None:
            self.remove_requested.emit(source_id)
