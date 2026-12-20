from __future__ import annotations

from functools import partial
from typing import Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QGridLayout, QStackedLayout, QVBoxLayout, QWidget

from app.ui.widgets.video_tile import VideoTile

SLOT_HINT = "Double-click a source to start streaming"


class StreamGrid(QWidget):
    tile_clicked = pyqtSignal(int)
    tile_double_clicked = pyqtSignal(int)
    expanded_double_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._expanded = False

        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)

        grid_page = QWidget()
        grid_layout = QGridLayout(grid_page)
        grid_layout.setContentsMargins(6, 6, 6, 0)
        grid_layout.setSpacing(6)

        self._tiles: dict[int, VideoTile] = {}
        for slot in range(1, 5):
            tile = VideoTile()
            tile.set_placeholder(f"Slot {slot}\n\n{SLOT_HINT}")
            tile.clicked.connect(partial(self.tile_clicked.emit, slot))
            tile.double_clicked.connect(partial(self.tile_double_clicked.emit, slot))
            row, col = divmod(slot - 1, 2)
            grid_layout.addWidget(tile, row, col)
            self._tiles[slot] = tile

        expanded_page = QWidget()
        expanded_layout = QVBoxLayout(expanded_page)
        expanded_layout.setContentsMargins(6, 6, 6, 0)
        self.expanded_tile = VideoTile()
        self.expanded_tile.set_active(True)
        self.expanded_tile.double_clicked.connect(self.expanded_double_clicked.emit)
        expanded_layout.addWidget(self.expanded_tile)

        self._stack.addWidget(grid_page)
        self._stack.addWidget(expanded_page)

    @property
    def expanded(self) -> bool:
        return self._expanded

    def tile(self, slot: int) -> Optional[VideoTile]:
        return self._tiles.get(slot)

    def tiles(self) -> dict[int, VideoTile]:
        return dict(self._tiles)

    def set_expanded(self, expanded: bool, placeholder: str = "") -> None:
        self._expanded = bool(expanded)
        self._stack.setCurrentIndex(1 if expanded else 0)
        if expanded and placeholder:
            self.expanded_tile.clear(placeholder)

    def set_active_slot(self, slot: Optional[int]) -> None:
        for index, tile in self._tiles.items():
            tile.set_active(index == slot)

    def reset_slot(self, slot: int) -> None:
        tile = self._tiles.get(slot)
        if tile is not None:
            tile.clear(f"Slot {slot}\n\n{SLOT_HINT}")

    def clear_all(self) -> None:
        for slot in self._tiles:
            self.reset_slot(slot)
        self.expanded_tile.clear()
