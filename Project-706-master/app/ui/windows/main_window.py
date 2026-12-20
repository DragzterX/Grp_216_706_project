from __future__ import annotations

import platform
from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import (
    QAction,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSlider,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.controllers.app_controller import AppController
from app.ui.dialogs.models_dialog import ModelsDialog
from app.ui.dialogs.rtsp_dialog import RtspDialog
from app.ui.dialogs.settings_dialog import SettingsDialog
from app.ui.panels.detection_panel import DetectionPanel
from app.ui.panels.source_panel import SourcePanel
from app.ui.widgets.stream_grid import StreamGrid


def _fmt_time(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class MainWindow(QMainWindow):
    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.setWindowTitle("Vehicle Detection and Classification System")
        self.resize(1480, 900)

        self.controller = controller
        self._fps = 25.0
        self._total_frames = 0
        self._profiling_window = None
        self._expanded_id: Optional[int] = None
        self._slot_sources: dict[int, int] = {}
        self._names_by_source: dict[int, str] = {}
        self._media_by_source: dict[int, dict] = {}
        self._stats_by_source: dict[int, tuple[list, dict]] = {}
        self._progress_by_source: dict[int, tuple[int, float]] = {}
        self._image_by_source: dict[int, QImage] = {}

        self._build_actions()
        self._build_menu()
        self._build_toolbar()
        self._build_central()
        self._build_status_bar()
        self._connect_signals()

        self._refresh_sources()
        self._refresh_model_labels()
        self._sync_controls_from_config()
        self._on_slots_changed()
        self._sync_active_stream()

    # ----- construction ---------------------------------------------------------
    def _build_actions(self) -> None:
        self.act_add = QAction("Add Video", self)
        self.act_add.setShortcut("Ctrl+O")
        self.act_add.triggered.connect(self._add_videos)

        self.act_add_rtsp = QAction("Add RTSP Camera", self)
        self.act_add_rtsp.triggered.connect(self._add_rtsp)

        self.act_play = QAction("Play", self)
        self.act_play.triggered.connect(self._on_play_clicked)

        self.act_stop = QAction("Stop", self)
        self.act_stop.triggered.connect(self._on_stop_clicked)

        self.act_models = QAction("Models", self)
        self.act_models.triggered.connect(self._open_models)

        self.act_settings = QAction("Settings", self)
        self.act_settings.triggered.connect(self._open_settings)

        self.act_dashboard = QAction("Dashboard", self)
        self.act_dashboard.triggered.connect(self._open_dashboard)

        self.act_quit = QAction("Quit", self)
        self.act_quit.setShortcut("Ctrl+Q")
        self.act_quit.triggered.connect(self.close)

        self.act_about = QAction("About", self)
        self.act_about.triggered.connect(self._show_about)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction(self.act_add)
        file_menu.addAction(self.act_add_rtsp)
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        tools_menu = self.menuBar().addMenu("Tools")
        tools_menu.addAction(self.act_models)
        tools_menu.addAction(self.act_settings)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_dashboard)

        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction(self.act_about)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Main", self)
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(Qt.TopToolBarArea, toolbar)
        toolbar.addAction(self.act_add)
        toolbar.addSeparator()
        toolbar.addAction(self.act_play)
        toolbar.addAction(self.act_stop)
        toolbar.addSeparator()
        toolbar.addAction(self.act_models)
        toolbar.addAction(self.act_settings)
        toolbar.addAction(self.act_dashboard)

    def _build_central(self) -> None:
        self.source_panel = SourcePanel()
        self.stream_grid = StreamGrid()
        self.detection_panel = DetectionPanel()

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self.stream_grid, 1)

        controls = QWidget()
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(12, 8, 12, 8)
        controls_layout.setSpacing(8)

        self.play_button = QToolButton()
        self.play_button.setDefaultAction(self.act_play)
        self.play_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.play_button.setMinimumWidth(76)

        self.stop_button = QToolButton()
        self.stop_button.setDefaultAction(self.act_stop)
        self.stop_button.setToolButtonStyle(Qt.ToolButtonTextOnly)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_slider_moved)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setMinimumWidth(110)
        self.time_label.setAlignment(Qt.AlignCenter)
        self.time_label.setStyleSheet("color:#5c7291;")

        mode_label = QLabel("Mode:")
        mode_label.setStyleSheet("color:#5c7291;")
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Realtime (sample frames)", "realtime")
        self.mode_combo.addItem("Analyze every frame (slow motion)", "all")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.loop_check = QCheckBox("Loop")
        self.loop_check.toggled.connect(self._on_loop_toggled)

        controls_layout.addWidget(self.play_button)
        controls_layout.addWidget(self.stop_button)
        controls_layout.addWidget(self.slider, 1)
        controls_layout.addWidget(self.time_label)
        controls_layout.addSpacing(8)
        controls_layout.addWidget(mode_label)
        controls_layout.addWidget(self.mode_combo)
        controls_layout.addWidget(self.loop_check)
        center_layout.addWidget(controls)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.source_panel)
        splitter.addWidget(center)
        splitter.addWidget(self.detection_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([280, 900, 340])
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)

    def _build_status_bar(self) -> None:
        self._lbl_model = QLabel("Model: -")
        self._lbl_state = QLabel("idle")
        self._lbl_stats = QLabel("")
        for label in (self._lbl_model, self._lbl_state, self._lbl_stats):
            label.setStyleSheet("color:#55677a; padding:0 8px;")
        self.statusBar().addPermanentWidget(self._lbl_model)
        self.statusBar().addPermanentWidget(self._lbl_state)
        self.statusBar().addPermanentWidget(self._lbl_stats)
        self.statusBar().showMessage("Ready")

    def _connect_signals(self) -> None:
        c = self.controller
        c.sources_changed.connect(self._refresh_sources)
        c.models_changed.connect(self._refresh_model_labels)
        c.config_changed.connect(self._on_config_changed)
        c.media_ready.connect(self._on_media_ready)
        c.frame_ready.connect(self._on_frame)
        c.progress.connect(self._on_progress)
        c.status_changed.connect(self._on_status)
        c.failed.connect(self._on_failed)
        c.source_state.connect(self._on_source_state)
        c.slots_changed.connect(self._on_slots_changed)
        c.active_changed.connect(self._on_active_changed)
        c.session_finished.connect(self._on_session_finished)

        self.source_panel.add_requested.connect(self._add_videos)
        self.source_panel.add_rtsp_requested.connect(self._add_rtsp)
        self.source_panel.remove_requested.connect(self._remove_source)
        self.source_panel.activated.connect(self._on_source_activated)

        self.stream_grid.tile_clicked.connect(self._on_tile_clicked)
        self.stream_grid.tile_double_clicked.connect(self._on_tile_double_clicked)
        self.stream_grid.expanded_double_clicked.connect(self._collapse)

        self.detection_panel.export_requested.connect(self._export_detections)

    # ----- sources ----------------------------------------------------------------
    def _refresh_sources(self, select_id: Optional[int] = None) -> None:
        sources = self.controller.list_sources()
        current = select_id if select_id is not None else self.source_panel.selected_source_id()
        self.source_panel.set_sources(sources, current)
        self.source_panel.set_playing_ids(
            [source.id for _, source in self.controller.slot_assignments()]
        )

    def _add_videos(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add recorded video",
            "",
            "Video files (*.mp4 *.avi *.mkv *.mov *.m4v);;All files (*)",
        )
        if not paths:
            return
        ids = self.controller.add_files(paths)
        skipped = len(paths) - len(ids)
        if ids:
            self.source_panel.select_source(ids[-1])
        if skipped:
            self.statusBar().showMessage(f"{skipped} file(s) skipped (unsupported or missing)", 6000)

    def _add_rtsp(self) -> None:
        dialog = RtspDialog(self)
        if dialog.exec_() != QDialog.Accepted:
            return
        payload = dialog.value()
        try:
            source_id = self.controller.add_rtsp(
                name=payload["name"],
                url=payload["url"],
                username=payload["username"],
                password=payload["password"],
                transport=payload["transport"],
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not add RTSP camera", str(exc))
            return
        self.source_panel.select_source(source_id)
        self.statusBar().showMessage(f"Added RTSP camera: {payload['name']}", 5000)

    def _remove_source(self, source_id: int) -> None:
        sources = self.controller.list_sources()
        name = next((s.name for s in sources if s.id == source_id), "this source")
        confirm = QMessageBox.question(
            self,
            "Remove source",
            f"Remove '{name}' from the list?\nThe video file is not deleted.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return
        if self._expanded_id == source_id:
            self._collapse()
        self.controller.remove_source(source_id)
        self._forget_source(source_id)
        self._refresh_sources()
        self._sync_active_stream()

    def _on_source_activated(self, source_id: int) -> None:
        self.source_panel.select_source(source_id)
        self._open_source(source_id)

    def _open_source(self, source_id: int) -> None:
        if self.controller.is_running(source_id):
            if self.stream_grid.expanded and self._expanded_id == source_id:
                self._collapse()
                return
            self.controller.set_active(source_id)
            if not self.stream_grid.expanded:
                self._expand_source(source_id)
            return

        if self._start_source(source_id, expand=True):
            return

    # ----- playback ----------------------------------------------------------------
    def start_video(self, path: str, start_frame: int = 0) -> bool:
        ids = self.controller.add_files([path])
        if not ids:
            return False
        source_id = ids[-1]
        self.source_panel.select_source(source_id)
        if not self._start_source(source_id, start_frame=start_frame, expand=True):
            return False
        return True

    def _start_source(
        self, source_id: int, start_frame: Optional[int] = None, expand: bool = False
    ) -> bool:
        if self.controller.is_running(source_id):
            self.controller.set_active(source_id)
            if expand:
                self._expand_source(source_id)
            return True

        start = 0 if start_frame is None else max(0, int(start_frame))
        if not self.controller.start_stream(source_id, start_frame=start):
            return False
        self.source_panel.select_source(source_id)
        if expand:
            self._expand_source(source_id)
        self._sync_active_stream()
        return True

    def _on_play_clicked(self) -> None:
        active = self.controller.active_source_id
        if active is None:
            source_id = self.source_panel.selected_source_id()
            if source_id is None:
                source_id = self.controller.first_source_id()
            if source_id is None:
                QMessageBox.information(
                    self,
                    "No source",
                    "Add a recorded video first (Add Video).",
                )
                return
            self._start_source(source_id, expand=True)
            return

        state = self.controller.state
        if state == "playing":
            self.controller.set_paused(True)
            self._apply_state("paused")
        elif state == "paused":
            self.controller.set_paused(False)
            self._apply_state("playing")
        self._refresh_badges()

    def _on_stop_clicked(self) -> None:
        active = self.controller.active_source_id
        if active is None:
            return
        self.controller.stop_active(wait=False)
        self._collapse()
        self._sync_active_stream()
        self.statusBar().showMessage("Stopped active stream", 4000)

    def _apply_state(self, state: str) -> None:
        text = {"playing": "Pause", "paused": "Resume"}.get(state, "Play")
        self.act_play.setText(text)
        has_active = self.controller.active_source_id is not None
        self.act_stop.setEnabled(has_active)
        self.act_play.setEnabled(True)
        self.mode_combo.setEnabled(self.controller.running_count == 0)
        self.slider.setEnabled(self.slider.maximum() > 0)
        self._lbl_state.setText(
            f"{state} | {self.controller.running_count} stream(s)"
        )

    # ----- grid / expansion -----------------------------------------------------
    def _on_slots_changed(self) -> None:
        assignments = self.controller.slot_assignments()
        self._names_by_source = {source.id: source.name for _, source in assignments}
        new_map = {slot: source.id for slot, source in assignments}

        for slot in range(1, 5):
            tile = self.stream_grid.tile(slot)
            if tile is None:
                continue
            new_source = new_map.get(slot)
            old_source = self._slot_sources.get(slot)
            if new_source is None:
                if old_source is not None:
                    self.stream_grid.reset_slot(slot)
            elif new_source != old_source:
                tile.clear(
                    f"Slot {slot} · {self._names_by_source[new_source]}\n\nStarting stream..."
                )

        self._slot_sources = new_map
        self.source_panel.set_playing_ids(list(new_map.values()))
        self._refresh_badges()

    def _on_tile_clicked(self, slot: int) -> None:
        source_id = self._slot_sources.get(slot)
        if source_id is None or source_id == self.controller.active_source_id:
            return
        self.controller.set_active(source_id)

    def _on_tile_double_clicked(self, slot: int) -> None:
        source_id = self._slot_sources.get(slot)
        if source_id is None:
            self.statusBar().showMessage(
                f"Slot {slot} is empty - double-click a source in the left panel", 4000
            )
            return
        self._open_source(source_id)

    def _on_active_changed(self, source_id: int) -> None:
        if self.stream_grid.expanded:
            if source_id:
                self._expanded_id = int(source_id)
                self._expand_source(int(source_id), refit=False)
            else:
                self._collapse()
        self._sync_active_stream()
        self._refresh_badges()

    def _expand_source(self, source_id: int, refit: bool = True) -> None:
        slot = self.controller.slot_of(source_id)
        name = self._names_by_source.get(source_id) or self._source_name(source_id)
        self._expanded_id = source_id
        if refit or not self.stream_grid.expanded:
            self.stream_grid.set_expanded(
                True, f"Slot {slot or '-'} · {name}\n\nStarting stream..."
            )
        expanded = self.stream_grid.expanded_tile
        if source_id in self._image_by_source:
            expanded.set_frame(self._image_by_source[source_id])
        else:
            expanded.clear(f"Slot {slot or '-'} · {name}\n\nStarting stream...")
        entry = self._stats_by_source.get(source_id)
        if entry is not None:
            _detections, stats = entry
            expanded.set_overlay(self._overlay_text(stats))
        else:
            expanded.set_overlay("")
        expanded.set_badge(self._badge_for(source_id))
        self._sync_active_stream()

    def _collapse(self) -> None:
        self._expanded_id = None
        self.stream_grid.set_expanded(False)
        self._sync_active_stream()
        self._refresh_badges()

    def show_grid(self) -> None:
        """Collapse the expanded stream back into its 2x2 grid slot."""
        self._collapse()

    def _source_name(self, source_id: int) -> str:
        for source in self.controller.list_sources():
            if source.id == source_id:
                return source.name
        return ""

    # ----- worker signals ------------------------------------------------------------
    def _on_media_ready(self, info: dict) -> None:
        source_id = int(info.get("source_id") or 0)
        if not source_id:
            return
        self._media_by_source[source_id] = info
        if source_id != self.controller.active_source_id:
            return

        self._sync_active_stream()
        self.statusBar().showMessage(
            f"{info.get('name', '')} - {info.get('width', 0)}x{info.get('height', 0)} "
            f"@ {float(info.get('fps') or 25.0):.2f} fps - {info.get('model', '')}",
            8000,
        )

    def _on_frame(self, image: QImage, detections: list, stats: dict) -> None:
        source_id = int(stats.get("source_id") or 0)
        slot = int(stats.get("slot") or 0)
        if not source_id or not slot:
            return

        self._image_by_source[source_id] = image
        self._stats_by_source[source_id] = (detections, stats)

        tile = self.stream_grid.tile(slot)
        if tile is not None:
            tile.set_frame(image)
            tile.set_overlay(self._overlay_text(stats))
            tile.set_badge(self._badge_for(source_id))

        if source_id != self.controller.active_source_id:
            return

        if self.stream_grid.expanded and self._expanded_id == source_id:
            expanded = self.stream_grid.expanded_tile
            expanded.set_frame(image)
            expanded.set_overlay(self._overlay_text(stats))
            expanded.set_badge(self._badge_for(source_id))

        self.detection_panel.update_frame(detections, stats)
        self._update_stats_label(stats)

    def _on_progress(self, frame_index: int, seconds: float, info: dict) -> None:
        source_id = int(info.get("source_id") or 0)
        if not source_id:
            return
        self._progress_by_source[source_id] = (int(frame_index), float(seconds))
        if source_id != self.controller.active_source_id or self.slider.isSliderDown():
            return
        self.slider.blockSignals(True)
        self.slider.setValue(int(frame_index))
        self.slider.blockSignals(False)
        self._update_time_label(frame_index)

    def _on_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)

    def _on_session_finished(self, source_id: int) -> None:
        if self._expanded_id == source_id:
            self._collapse()
        self._forget_source(source_id)
        self.statusBar().showMessage("Playback finished", 8000)

    def _on_failed(self, message: str) -> None:
        self._sync_active_stream()
        self._refresh_badges()
        QMessageBox.critical(self, "Playback error", message)

    def _on_source_state(self, source_id: int, state: str) -> None:
        self.source_panel.set_playing(source_id, state != "idle")
        self._refresh_badges()
        if state == "idle":
            self._forget_source(source_id)
            if self._expanded_id == source_id and not self.controller.is_running(source_id):
                self._collapse()
        if source_id == self.controller.active_source_id:
            self._apply_state(state if state != "idle" else self.controller.state)

    def _badge_for(self, source_id: int) -> str:
        state = self.controller.stream_state(source_id)
        if state == "idle":
            return ""
        if state == "paused":
            return "PAUSED"
        if source_id == self.controller.active_source_id:
            return "ACTIVE"
        return "ANALYZING"

    def _refresh_badges(self) -> None:
        for slot, source_id in self._slot_sources.items():
            tile = self.stream_grid.tile(slot)
            if tile is not None:
                tile.set_badge(self._badge_for(source_id))
        if self._expanded_id is not None:
            self.stream_grid.expanded_tile.set_badge(self._badge_for(self._expanded_id))

    @staticmethod
    def _overlay_text(stats: dict) -> str:
        base = (
            f"slot {stats.get('slot', '-')} · {stats.get('source_name', '')}\n"
            f"frame {stats.get('frame_index', 0)}/{stats.get('total_frames', 0)}"
        )
        execution = stats.get("execution") or {}
        execution_line = ""
        if execution:
            cores = ", ".join(str(core) for core in (execution.get("cores") or []))
            execution_line = (
                f"\n{execution.get('mode', 'isolated')} · "
                f"cores {cores or '-'} · workers {execution.get('workers', 1)}"
            )
        if stats.get("detecting"):
            return (
                base
                + f"\nanalysis {stats.get('analysis_fps', 0.0):.1f} fps · "
                f"{stats.get('infer_ms', 0.0):.0f} ms\n{stats.get('model', '')}"
                + execution_line
            )
        return base + "\nanalysis idle"

    def _update_stats_label(self, stats: dict) -> None:
        self._lbl_stats.setText(
            f"analysis {stats.get('analysis_fps', 0.0):.1f} fps  |  "
            f"infer {stats.get('infer_ms', 0.0):.0f} ms  |  "
            f"vehicles {stats.get('unique_total', 0)}  |  "
            f"{self.controller.running_count}/{self.controller.MAX_SLOTS} slots"
        )

    def _forget_source(self, source_id: int) -> None:
        if self.controller.is_running(source_id):
            return
        self._media_by_source.pop(source_id, None)
        self._stats_by_source.pop(source_id, None)
        self._progress_by_source.pop(source_id, None)
        self._image_by_source.pop(source_id, None)

    def _sync_active_stream(self) -> None:
        source_id = self.controller.active_source_id
        slot = self.controller.slot_of(source_id) if source_id is not None else None
        self.stream_grid.set_active_slot(slot)

        if source_id is None:
            self._fps = 25.0
            self._total_frames = 0
            self.slider.blockSignals(True)
            self.slider.setRange(0, 0)
            self.slider.setValue(0)
            self.slider.blockSignals(False)
            self._update_time_label(0)
            self.detection_panel.reset()
            self._lbl_stats.setText("")
            self._apply_state("idle")
            return

        media = self._media_by_source.get(source_id) or {}
        self._fps = float(media.get("fps") or 25.0)
        self._total_frames = int(media.get("total_frames") or 0)
        frame_index = self._progress_by_source.get(source_id, (0, 0.0))[0]

        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self._total_frames - 1))
        self.slider.setValue(int(frame_index))
        self.slider.blockSignals(False)
        self._update_time_label(frame_index)

        entry = self._stats_by_source.get(source_id)
        if entry is not None:
            detections, stats = entry
            self.detection_panel.update_frame(detections, stats)
            self._update_stats_label(stats)
        else:
            self.detection_panel.reset(
                str(media.get("name") or self._names_by_source.get(source_id, ""))
            )
            self._lbl_stats.setText("")

        self._apply_state(self.controller.state)

    # ----- slider ------------------------------------------------------------------
    def _on_slider_moved(self, value: int) -> None:
        self._update_time_label(value)

    def _on_slider_released(self) -> None:
        if self.controller.active_source_id is not None and self.controller.state in (
            "playing",
            "paused",
        ):
            self.controller.seek(self.slider.value())
        else:
            self._update_time_label(self.slider.value())

    def _update_time_label(self, frame_index: int) -> None:
        total = self._total_frames / self._fps if self._fps else 0.0
        current = frame_index / self._fps if self._fps else 0.0
        self.time_label.setText(f"{_fmt_time(current)} / {_fmt_time(total)}")

    # ----- settings / dialogs ----------------------------------------------------------
    def _on_mode_changed(self, index: int) -> None:
        mode = self.mode_combo.itemData(index)
        if mode:
            self.controller.set_playback_mode(str(mode))

    def _on_loop_toggled(self, checked: bool) -> None:
        self.controller.set_loop(bool(checked))

    def _sync_controls_from_config(self) -> None:
        cfg = self.controller.cfg

        self.mode_combo.blockSignals(True)
        index = self.mode_combo.findData(cfg.playback_mode)
        if index >= 0:
            self.mode_combo.setCurrentIndex(index)
        self.mode_combo.blockSignals(False)

        self.loop_check.blockSignals(True)
        self.loop_check.setChecked(bool(cfg.loop))
        self.loop_check.blockSignals(False)

    def _on_config_changed(self) -> None:
        self._refresh_model_labels()
        if self.controller.running_count == 0:
            self._sync_controls_from_config()

    def _refresh_model_labels(self) -> None:
        model = self.controller.default_model()
        device = self.controller.cfg.device.upper()
        self._lbl_model.setText(f"Model: {model.label if model else 'none'}  |  Device: {device}")

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.controller.cfg, self.controller.list_models(), self)
        if dialog.exec_() == QDialog.Accepted:
            self.controller.apply_config(dialog.value())
            self._sync_controls_from_config()
            self.statusBar().showMessage(
                "Settings saved. Changes apply on the next stream.", 6000
            )

    def _open_models(self) -> None:
        dialog = ModelsDialog(self.controller, self)
        dialog.exec_()
        self._refresh_model_labels()
        if self.controller.default_model() is None and not self.controller.list_sources():
            self.stream_grid.clear_all()

    def _open_dashboard(self) -> None:
        if self._profiling_window is not None and self._profiling_window.isVisible():
            self._profiling_window.raise_()
            self._profiling_window.activateWindow()
            return

        from app.ui.windows.profiling_window import ProfilingWindow

        self._profiling_window = ProfilingWindow(self.controller, self)
        self._profiling_window.setAttribute(Qt.WA_DeleteOnClose, True)
        self._profiling_window.destroyed.connect(self._on_dashboard_destroyed)
        self._profiling_window.show()

    def _export_detections(self, fmt: str = "csv") -> None:
        safe_fmt = "json" if str(fmt).lower() == "json" else "csv"
        file_filter = (
            "JSON files (*.json);;All files (*)"
            if safe_fmt == "json"
            else "CSV files (*.csv);;All files (*)"
        )
        default_name = f"detections.{safe_fmt}"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            f"Export detections as {safe_fmt.upper()}",
            default_name,
            file_filter,
        )
        if not dest:
            return
        try:
            count = self.controller.export_detections(dest, fmt=safe_fmt)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", f"Could not export detections:\n{exc}")
            return
        self.statusBar().showMessage(
            f"Exported {count} detection(s) to {dest}", 8000
        )

    def _on_dashboard_destroyed(self, *_args) -> None:
        self._profiling_window = None

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About",
            "Vehicle Detection and Classification System\n\n"
            "Recorded-video milestone: 2x2 multi-stream grid, playback, detection, "
            "classification and multi-object tracking.\n"
            "Double-click a source to start it in a slot and expand it; double-click "
            "again to collapse it back to the grid.\n"
            "Every running stream runs detection in parallel; the active slot drives "
            "the transport bar and detections panel. Live profiling telemetry is "
            "available from Tools > Dashboard.\n\n"
            f"Python {platform.python_version()}",
        )

    # ----- lifecycle ----------------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._profiling_window is not None:
            try:
                self._profiling_window.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.controller.shutdown()
        except Exception:  # noqa: BLE001
            pass
        super().closeEvent(event)
