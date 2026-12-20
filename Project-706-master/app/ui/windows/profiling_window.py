from __future__ import annotations

import importlib.metadata
import platform
import time
from collections import deque

import pyqtgraph as pg
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

ACCENT = "#1a73e8"
WARN = "#c77700"
GOOD = "#1e8e4e"
BAD = "#d93025"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001
        return ""


def _machine_lines(gpu_name: str, gpu_driver: str = "") -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []

    cpu_name = ""
    try:
        import cpuinfo

        cpu_name = str(cpuinfo.get_cpu_info().get("brand_raw", "")).strip()
    except Exception:  # noqa: BLE001
        pass
    if not cpu_name:
        cpu_name = platform.processor() or "Unknown CPU"

    cores = ""
    memory = ""
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or 0
        logical = psutil.cpu_count(logical=True) or 0
        cores = f"{physical}C / {logical}T"
        memory = f"{psutil.virtual_memory().total / 1024**3:.1f} GB"
    except Exception:  # noqa: BLE001
        pass

    lines.append(("CPU", cpu_name))
    lines.append(("Cores", cores or "n/a"))
    lines.append(("RAM", memory or "n/a"))
    gpu_text = gpu_name or "not detected"
    if gpu_name and gpu_driver:
        gpu_text = f"{gpu_name} (driver {gpu_driver})"
    lines.append(("GPU", gpu_text))
    lines.append(("Python", platform.python_version()))

    runtime_parts = []
    for package, label in (
        ("PyQt5", "Qt"),
        ("onnxruntime-gpu", "ORT"),
        ("torch", "torch"),
        ("opencv-python", "cv2"),
    ):
        version = _package_version(package)
        if version:
            runtime_parts.append(f"{label} {version}")
    lines.append(("Runtime", "  |  ".join(runtime_parts) or "n/a"))
    return lines


class _GpuProbe:
    def __init__(self) -> None:
        self.available = False
        self.name = ""
        self.driver = ""
        self._nvml = None
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self.name = name.decode("utf-8", "ignore") if isinstance(name, bytes) else str(name)
            driver = pynvml.nvmlSystemGetDriverVersion()
            self.driver = (
                driver.decode("utf-8", "ignore") if isinstance(driver, bytes) else str(driver)
            )
            self.available = True
        except Exception:  # noqa: BLE001
            self.available = False

    def sample(self) -> dict:
        if not self.available or self._nvml is None:
            return {}
        try:
            utilization = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            temperature = self._nvml.nvmlDeviceGetTemperature(
                self._handle, self._nvml.NVML_TEMPERATURE_GPU
            )
            power = self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            try:
                power_limit = self._nvml.nvmlDeviceGetEnforcedPowerLimit(self._handle) / 1000.0
            except Exception:  # noqa: BLE001
                power_limit = 0.0
            return {
                "gpu": float(utilization.gpu),
                "vram_used": memory.used / 1024**2,
                "vram_total": memory.total / 1024**2,
                "temp": float(temperature),
                "power": power,
                "power_limit": power_limit,
            }
        except Exception:  # noqa: BLE001
            return {}

    def shutdown(self) -> None:
        if self.available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
        self.available = False


class _IoRateProbe:
    """Tracks disk (MB/s) and network (Mbps) throughput via psutil counter deltas."""

    def __init__(self) -> None:
        self._last_ts: float | None = None
        self._last_disk: tuple[int, int] | None = None
        self._last_net: tuple[int, int] | None = None

    @staticmethod
    def _read_counters() -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        disk: tuple[int, int] | None = None
        net: tuple[int, int] | None = None
        try:
            import psutil

            d = psutil.disk_io_counters()
            if d is not None:
                disk = (int(d.read_bytes), int(d.write_bytes))
        except Exception:  # noqa: BLE001
            disk = None
        try:
            import psutil

            n = psutil.net_io_counters()
            if n is not None:
                net = (int(n.bytes_recv), int(n.bytes_sent))
        except Exception:  # noqa: BLE001
            net = None
        return disk, net

    def prime(self, now: float | None = None) -> None:
        self._last_ts = time.monotonic() if now is None else float(now)
        self._last_disk, self._last_net = self._read_counters()

    def sample(self, now: float | None = None) -> dict[str, float | None]:
        ts = time.monotonic() if now is None else float(now)
        disk, net = self._read_counters()
        prev_ts = self._last_ts
        prev_disk = self._last_disk
        prev_net = self._last_net

        self._last_ts = ts
        self._last_disk = disk
        self._last_net = net

        result: dict[str, float | None] = {
            "disk_read_mbs": None,
            "disk_write_mbs": None,
            "net_recv_mbps": None,
            "net_sent_mbps": None,
        }
        if prev_ts is None:
            return result
        dt = ts - prev_ts
        if dt <= 0.0:
            return result

        if disk is not None and prev_disk is not None:
            result["disk_read_mbs"] = max(0.0, (disk[0] - prev_disk[0]) / 1024**2 / dt)
            result["disk_write_mbs"] = max(0.0, (disk[1] - prev_disk[1]) / 1024**2 / dt)
        if net is not None and prev_net is not None:
            result["net_recv_mbps"] = max(0.0, (net[0] - prev_net[0]) * 8.0 / 1_000_000.0 / dt)
            result["net_sent_mbps"] = max(0.0, (net[1] - prev_net[1]) * 8.0 / 1_000_000.0 / dt)
        return result


class ProfilingWindow(QMainWindow):
    def __init__(self, controller=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Profiling & Parallelism")
        self.resize(1280, 940)
        self.setMinimumSize(1040, 760)

        self.controller = controller
        self._gpu = _GpuProbe()
        self._io_probe = _IoRateProbe()

        self._fps_history: deque[float] = deque(maxlen=180)
        self._infer_history: deque[float] = deque(maxlen=180)
        self._disk_read_history: deque[float] = deque(maxlen=180)
        self._disk_write_history: deque[float] = deque(maxlen=180)
        self._net_recv_history: deque[float] = deque(maxlen=180)
        self._net_sent_history: deque[float] = deque(maxlen=180)
        self._sample_index = 0
        self._io_sample_index = 0
        self._last_chart = 0.0
        self._last_poll_ms = 0.0
        self._profiler_enabled = True
        self._exec_checks: list[tuple[QCheckBox, int]] = []
        self._bench_checks: list[tuple[QCheckBox, int]] = []
        self._bench_busy = False

        pg.setConfigOptions(antialias=True, background="#ffffff", foreground="#55677a")
        self._build_ui()
        self._prime_counters()
        self._refresh_benchmark_sources()
        if controller is not None:
            self._bench_frames.setValue(max(5, int(controller.cfg.benchmark_frames)))
            self._bench_repeats.setValue(max(1, int(controller.cfg.benchmark_repeats)))
            self._bench_workers.setValue(
                max(1, int(controller.cfg.pool_workers or 1))
            )
        self._load_benchmark_results()
        self._sync_execution_controls()

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._poll_system)
        self._timer.start()

        if controller is not None:
            controller.frame_ready.connect(self._on_frame)
            controller.media_ready.connect(self._on_media)
            controller.active_changed.connect(self._on_active_changed)
            controller.sources_changed.connect(self._refresh_benchmark_sources)
            controller.execution_changed.connect(self._on_execution_changed)
            controller.benchmark_started.connect(self._on_benchmark_started)
            controller.benchmark_progress.connect(self._on_benchmark_progress)
            controller.benchmark_done.connect(self._on_benchmark_done)
            controller.benchmark_failed.connect(self._on_benchmark_failed)
            controller.benchmark_stopped.connect(self._on_benchmark_stopped)

        self._poll_system()

    # ----- construction -----------------------------------------------------------
    def _build_ui(self) -> None:
        title = QLabel("PROFILING & PARALLELISM")
        title.setObjectName("sectionHeader")
        headline = QLabel("Live system and stream telemetry")
        headline.setStyleSheet("font-size:16px; font-weight:600; color:#16202c;")
        self._state_label = QLabel("idle")
        self._state_label.setStyleSheet("color:#55677a;")
        self._profiler_toggle = QCheckBox("Telemetry ON")
        self._profiler_toggle.setChecked(True)
        self._profiler_toggle.setToolTip(
            "Toggle live CPU/GPU/Disk/Net polling to measure profiler overhead (Exp E6)"
        )
        self._profiler_toggle.toggled.connect(self._on_profiler_toggled)

        header = QHBoxLayout()
        header.addWidget(title)
        header.addSpacing(10)
        header.addWidget(headline)
        header.addStretch(1)
        header.addWidget(self._profiler_toggle)
        header.addSpacing(10)
        header.addWidget(QLabel("state:"))
        header.addWidget(self._state_label)

        machine_group = QGroupBox("MACHINE")
        machine_grid = QGridLayout(machine_group)
        machine_grid.setHorizontalSpacing(18)
        machine_grid.setVerticalSpacing(4)
        lines = _machine_lines(self._gpu.name, self._gpu.driver)
        for index, (label, value) in enumerate(lines):
            row, column = divmod(index, 3)
            caption = QLabel(label.upper())
            caption.setStyleSheet("color:#6b7c8f; font-size:10px; letter-spacing:1px;")
            text = QLabel(value)
            text.setStyleSheet("color:#22303f;")
            text.setWordWrap(True)
            machine_grid.addWidget(caption, row * 2, column)
            machine_grid.addWidget(text, row * 2 + 1, column)

        system_group = QGroupBox("SYSTEM")
        system_layout = QGridLayout(system_group)
        system_layout.setHorizontalSpacing(14)
        system_layout.setVerticalSpacing(10)
        self._cpu_tile, self._cpu_value = self._make_tile("CPU")
        self._ram_tile, self._ram_value = self._make_tile("RAM")
        self._gpu_tile, self._gpu_value = self._make_tile("GPU")
        self._vram_tile, self._vram_value = self._make_tile("VRAM")
        self._temp_tile, self._temp_value = self._make_tile("GPU TEMP")
        self._power_tile, self._power_value = self._make_tile("GPU POWER")
        self._disk_tile, self._disk_value = self._make_tile("DISK R / W")
        self._net_tile, self._net_value = self._make_tile("NET R / S")
        self._profiler_tile, self._profiler_value = self._make_tile("PROFILER")
        self._profiler_value.setText("ON")
        for index, tile in enumerate(
            (
                self._cpu_tile,
                self._ram_tile,
                self._gpu_tile,
                self._vram_tile,
                self._temp_tile,
                self._power_tile,
                self._disk_tile,
                self._net_tile,
                self._profiler_tile,
            )
        ):
            system_layout.addWidget(tile, index // 3, index % 3)

        cores_group = QGroupBox("CPU CORES")
        cores_layout = QGridLayout(cores_group)
        cores_layout.setHorizontalSpacing(10)
        cores_layout.setVerticalSpacing(6)
        self._core_rows: list[tuple[QProgressBar, QLabel]] = []
        try:
            import psutil

            core_count = psutil.cpu_count(logical=True) or 0
        except Exception:  # noqa: BLE001
            core_count = 0
        columns = 6 if core_count > 8 else 4
        for index in range(core_count):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(2)
            top = QHBoxLayout()
            top.setContentsMargins(0, 0, 0, 0)
            name = QLabel(f"C{index}")
            name.setStyleSheet("color:#6b7c8f; font-size:10px;")
            value = QLabel("0%")
            value.setStyleSheet("color:#55677a; font-size:10px;")
            value.setAlignment(Qt.AlignRight)
            top.addWidget(name)
            top.addWidget(value)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            cell_layout.addLayout(top)
            cell_layout.addWidget(bar)
            cores_layout.addWidget(cell, index // columns, index % columns)
            self._core_rows.append((bar, value))

        live_layout = QHBoxLayout()
        live_layout.addWidget(system_group, 3)
        live_layout.addWidget(cores_group, 4)

        stream_group = QGroupBox("CURRENT STREAM")
        stream_layout = QGridLayout(stream_group)
        stream_layout.setHorizontalSpacing(22)
        stream_layout.setVerticalSpacing(6)
        self._stream_source = QLabel("no active stream")
        self._stream_source.setStyleSheet("color:#16202c; font-weight:600;")
        self._stream_model = QLabel("model: -")
        self._stream_device = QLabel("device: -")
        for label in (self._stream_model, self._stream_device):
            label.setStyleSheet("color:#55677a;")
        self._stat_src_fps = self._stat_label("source fps")
        self._stat_analysis_fps = self._stat_label("analysis fps")
        self._stat_infer = self._stat_label("infer ms")
        self._stat_processed = self._stat_label("processed")
        self._stat_skipped = self._stat_label("sampled out")
        self._stat_unique = self._stat_label("vehicles")
        stream_layout.addWidget(self._stream_source, 0, 0, 1, 2)
        stream_layout.addWidget(self._stream_model, 0, 2)
        stream_layout.addWidget(self._stream_device, 0, 3)
        for index, (caption, value) in enumerate(
            (
                ("source fps", self._stat_src_fps),
                ("analysis fps", self._stat_analysis_fps),
                ("infer ms", self._stat_infer),
                ("processed", self._stat_processed),
                ("sampled out", self._stat_skipped),
                ("vehicles", self._stat_unique),
            )
        ):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(1)
            caption_label = QLabel(caption.upper())
            caption_label.setStyleSheet("color:#6b7c8f; font-size:10px; letter-spacing:1px;")
            value.setStyleSheet("color:#22303f; font-size:16px; font-weight:600;")
            cell_layout.addWidget(caption_label)
            cell_layout.addWidget(value)
            stream_layout.addWidget(cell, 1 + index // 3, index % 3)

        execution_group = QGroupBox("STREAM EXECUTION")
        execution_layout = QGridLayout(execution_group)
        execution_layout.setHorizontalSpacing(12)
        execution_layout.setVerticalSpacing(6)
        self._exec_mode = QComboBox()
        self._exec_mode.addItem("Isolated (1 core/stream)", "isolated")
        self._exec_mode.addItem("Pooled (multi-core)", "pooled")
        self._exec_mode.addItem("Batched GPU (Mode C)", "batched")
        self._exec_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLength)
        self._exec_mode.setMinimumContentsLength(10)
        self._exec_mode.currentIndexChanged.connect(self._on_exec_mode_changed)
        self._exec_workers = QSpinBox()
        self._exec_workers.setRange(1, 16)
        self._exec_workers.setToolTip("Number of inference worker processes for pooled mode")
        self._exec_apply = QPushButton("Apply")
        self._exec_apply.setToolTip("Apply this execution plan to the active stream")
        self._exec_apply.clicked.connect(self._apply_execution)
        self._exec_status = QLabel("no active stream")
        self._exec_status.setStyleSheet("color:#55677a;")
        self._exec_status.setWordWrap(True)

        execution_layout.addWidget(QLabel("MODE"), 0, 0)
        execution_layout.addWidget(self._exec_mode, 0, 1, 1, 2)
        execution_layout.addWidget(QLabel("WORKERS"), 0, 3)
        execution_layout.addWidget(self._exec_workers, 0, 4)
        core_caption = QLabel("CORES")
        core_caption.setStyleSheet("color:#6b7c8f; font-size:10px; letter-spacing:1px;")
        execution_layout.addWidget(core_caption, 1, 0)
        self._exec_checks = self._make_core_checks(execution_layout, row=1, start_column=1)
        execution_layout.addWidget(self._exec_apply, 2, 0, 1, 2)
        execution_layout.addWidget(self._exec_status, 2, 2, 1, 3)
        execution_layout.setColumnStretch(4, 1)

        benchmark_group = QGroupBox("BENCHMARK")
        benchmark_layout = QGridLayout(benchmark_group)
        benchmark_layout.setHorizontalSpacing(10)
        benchmark_layout.setVerticalSpacing(6)
        self._bench_source = QComboBox()
        self._bench_source.setMinimumWidth(180)
        self._bench_mode = QComboBox()
        self._bench_mode.addItem("Isolated (1 core)", "isolated")
        self._bench_mode.addItem("Pooled (selected cores)", "pooled")
        self._bench_mode.addItem("Batched GPU (Mode C)", "batched")
        self._bench_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLength)
        self._bench_mode.setMinimumContentsLength(10)
        self._bench_mode.currentIndexChanged.connect(self._on_bench_mode_changed)
        self._bench_workers = QSpinBox()
        self._bench_workers.setRange(1, 16)
        self._bench_frames = QSpinBox()
        self._bench_frames.setRange(5, 10000)
        self._bench_frames.setValue(60)
        self._bench_repeats = QSpinBox()
        self._bench_repeats.setRange(1, 20)
        self._bench_repeats.setValue(1)
        self._bench_baseline = QPushButton("Baseline (1 core)")
        self._bench_baseline.setToolTip("Benchmark the selected source on one core")
        self._bench_baseline.clicked.connect(self._run_benchmark_baseline)
        self._bench_run = QPushButton("Run selected")
        self._bench_run.setToolTip("Benchmark the selected source and execution plan")
        self._bench_run.clicked.connect(self._run_benchmark_selected)
        self._bench_stop = QPushButton("Stop")
        self._bench_stop.setEnabled(False)
        self._bench_stop.clicked.connect(self._stop_benchmark)
        self._bench_progress = QProgressBar()
        self._bench_progress.setRange(0, 100)
        self._bench_progress.setValue(0)
        self._bench_status = QLabel("Idle. Run a baseline first for speedup and efficiency.")
        self._bench_status.setStyleSheet("color:#55677a;")
        self._bench_status.setWordWrap(True)

        benchmark_layout.addWidget(QLabel("SOURCE"), 0, 0)
        benchmark_layout.addWidget(self._bench_source, 0, 1, 1, 2)
        benchmark_layout.addWidget(QLabel("MODE"), 0, 3)
        benchmark_layout.addWidget(self._bench_mode, 0, 4, 1, 2)
        benchmark_layout.addWidget(QLabel("WORKERS"), 1, 0)
        benchmark_layout.addWidget(self._bench_workers, 1, 1)
        benchmark_layout.addWidget(QLabel("FRAMES"), 1, 2)
        benchmark_layout.addWidget(self._bench_frames, 1, 3)
        benchmark_layout.addWidget(QLabel("REPEATS"), 1, 4)
        benchmark_layout.addWidget(self._bench_repeats, 1, 5)
        bench_core_caption = QLabel("CORES")
        bench_core_caption.setStyleSheet("color:#6b7c8f; font-size:10px; letter-spacing:1px;")
        benchmark_layout.addWidget(bench_core_caption, 2, 0)
        self._bench_checks = self._make_core_checks(benchmark_layout, row=2, start_column=1)
        button_row = QHBoxLayout()
        button_row.addWidget(self._bench_baseline)
        button_row.addWidget(self._bench_run)
        button_row.addWidget(self._bench_stop)
        benchmark_layout.addLayout(button_row, 3, 0, 1, 6)
        progress_row = QHBoxLayout()
        progress_row.addWidget(self._bench_progress, 2)
        progress_row.addWidget(self._bench_status, 3)
        benchmark_layout.addLayout(progress_row, 4, 0, 1, 6)
        benchmark_layout.setColumnStretch(2, 1)
        benchmark_layout.setColumnStretch(4, 1)
        self._bench_table = QTableWidget(0, 8)
        self._bench_table.setHorizontalHeaderLabels(
            [
                "Source",
                "Mode",
                "Cores",
                "Workers",
                "FPS",
                "Infer ms",
                "Speedup",
                "Eff.",
            ]
        )
        self._bench_table.verticalHeader().setVisible(False)
        self._bench_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._bench_table.setSelectionMode(QAbstractItemView.NoSelection)
        self._bench_table.setFocusPolicy(Qt.NoFocus)
        self._bench_table.setWordWrap(False)
        self._bench_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        self._bench_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self._bench_table.setMinimumHeight(140)
        self._bench_table.setMaximumHeight(170)
        benchmark_layout.addWidget(self._bench_table, 5, 0, 1, 6)

        self._fps_plot, self._fps_curve = self._make_plot("analysis fps", ACCENT)
        self._infer_plot, self._infer_curve = self._make_plot("infer ms", WARN)
        plots_layout = QHBoxLayout()
        plots_layout.addWidget(self._fps_plot, 1)
        plots_layout.addWidget(self._infer_plot, 1)

        self._disk_plot, self._disk_read_curve, self._disk_write_curve = self._make_dual_plot(
            "disk MB/s", "read", ACCENT, "write", WARN
        )
        self._net_plot, self._net_recv_curve, self._net_sent_curve = self._make_dual_plot(
            "net Mbps", "recv", GOOD, "sent", "#6d4aff"
        )
        io_plots_layout = QHBoxLayout()
        io_plots_layout.addWidget(self._disk_plot, 1)
        io_plots_layout.addWidget(self._net_plot, 1)

        stream_column = QVBoxLayout()
        stream_column.setSpacing(10)
        stream_column.addWidget(stream_group)
        stream_column.addLayout(plots_layout, 1)
        stream_column.addLayout(io_plots_layout, 1)

        control_column = QVBoxLayout()
        control_column.setSpacing(10)
        control_column.addWidget(execution_group)
        control_column.addWidget(benchmark_group, 1)

        lower_layout = QHBoxLayout()
        lower_layout.setSpacing(10)
        lower_layout.addLayout(stream_column, 3)
        lower_layout.addLayout(control_column, 2)

        footer = QLabel(
            "Mode A runs one stream on one core. Mode B keeps one stream in order "
            "and shares frame inference across selected cores. Mode C shares a single "
            "GPU model copy across streams using dynamic micro-batching. Benchmarks "
            "exclude display, use fixed frame runs, and report speedup against the "
            "latest matching 1-core baseline."
        )
        footer.setWordWrap(True)
        footer.setStyleSheet("color:#6b7c8f;")

        layout = QVBoxLayout()
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addLayout(header)
        layout.addWidget(machine_group)
        layout.addLayout(live_layout)
        layout.addLayout(lower_layout, 1)
        layout.addWidget(footer)

        container = QWidget()
        container.setLayout(layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(container)
        self.setCentralWidget(scroll)

    @staticmethod
    def _make_tile(caption: str) -> tuple[QWidget, QLabel]:
        tile = QWidget()
        tile_layout = QVBoxLayout(tile)
        tile_layout.setContentsMargins(0, 0, 0, 0)
        tile_layout.setSpacing(1)
        caption_label = QLabel(caption)
        caption_label.setStyleSheet("color:#6b7c8f; font-size:10px; letter-spacing:1px;")
        value = QLabel("n/a")
        value.setStyleSheet("color:#22303f; font-size:18px; font-weight:600;")
        tile_layout.addWidget(caption_label)
        tile_layout.addWidget(value)
        return tile, value

    @staticmethod
    def _stat_label(_caption: str) -> QLabel:
        label = QLabel("-")
        return label

    @staticmethod
    def _make_plot(title: str, color: str) -> tuple[pg.PlotWidget, pg.PlotDataItem]:
        plot = pg.PlotWidget()
        plot.setBackground("#ffffff")
        plot.showGrid(x=True, y=True, alpha=0.12)
        plot.setLabel("left", title)
        plot.setLabel("bottom", "samples")
        plot.setMinimumHeight(140)
        plot.getAxis("left").setTextPen(pg.mkPen("#55677a"))
        plot.getAxis("bottom").setTextPen(pg.mkPen("#55677a"))
        curve = plot.plot(pen=pg.mkPen(color, width=2))
        return plot, curve

    @staticmethod
    def _make_dual_plot(
        title: str,
        label_a: str,
        color_a: str,
        label_b: str,
        color_b: str,
    ) -> tuple[pg.PlotWidget, pg.PlotDataItem, pg.PlotDataItem]:
        plot = pg.PlotWidget()
        plot.setBackground("#ffffff")
        plot.showGrid(x=True, y=True, alpha=0.12)
        plot.setLabel("left", title)
        plot.setLabel("bottom", "samples")
        plot.setMinimumHeight(140)
        plot.getAxis("left").setTextPen(pg.mkPen("#55677a"))
        plot.getAxis("bottom").setTextPen(pg.mkPen("#55677a"))
        plot.addLegend(offset=(8, 8))
        curve_a = plot.plot(name=label_a, pen=pg.mkPen(color_a, width=2))
        curve_b = plot.plot(name=label_b, pen=pg.mkPen(color_b, width=2))
        return plot, curve_a, curve_b

    def _prime_counters(self) -> None:
        try:
            import psutil

            psutil.cpu_percent()
            psutil.cpu_percent(percpu=True)
        except Exception:  # noqa: BLE001
            pass
        self._io_probe.prime()

    def set_profiler_enabled(self, enabled: bool) -> None:
        """Enable or disable live system telemetry polling (for Exp E6 overhead tests)."""
        self._profiler_toggle.setChecked(bool(enabled))

    def _on_profiler_toggled(self, enabled: bool) -> None:
        self._profiler_enabled = bool(enabled)
        self._profiler_toggle.setText("Telemetry ON" if enabled else "Telemetry OFF")
        if enabled:
            self._prime_counters()
            if self.isVisible() and not self._timer.isActive():
                self._timer.start()
            self._poll_system()
        else:
            self._timer.stop()
            self._last_poll_ms = 0.0
            self._profiler_value.setText("OFF")

    def _make_core_checks(
        self, layout: QGridLayout, row: int, start_column: int
    ) -> list[tuple[QCheckBox, int]]:
        checks: list[tuple[QCheckBox, int]] = []
        cores = self.controller.available_cores() if self.controller is not None else []
        if not cores:
            try:
                import psutil

                count = psutil.cpu_count(logical=False) or 1
            except Exception:  # noqa: BLE001
                count = 1
            cores = [{"index": index, "label": f"C{index}", "logical": [index]} for index in range(count)]
        for offset, core in enumerate(cores):
            index = int(core.get("index", offset))
            logical = core.get("logical") or [index]
            label = str(core.get("label", f"C{index}"))
            check = QCheckBox(label.split(" ", 1)[0])
            check.setToolTip(
                f"{label} | logical CPU(s): {', '.join(str(value) for value in logical)}"
            )
            layout.addWidget(check, row, start_column + offset)
            checks.append((check, index))
        if checks:
            checks[0][0].setChecked(True)
        return checks

    @staticmethod
    def _selected_cores(checks: list[tuple[QCheckBox, int]]) -> list[int]:
        return sorted(index for check, index in checks if check.isChecked())

    def _sync_execution_controls(self) -> None:
        has_source = (
            self.controller is not None
            and self.controller.active_source_id is not None
        )
        for widget in (self._exec_mode, self._exec_workers, self._exec_apply):
            widget.setEnabled(has_source)
        if not has_source:
            self._exec_status.setText("no active stream")
            return
        source_id = self.controller.active_source_id
        info = self.controller.stream_execution(source_id)
        mode = str(info.get("mode") or "isolated")
        index = self._exec_mode.findData(mode)
        self._exec_mode.blockSignals(True)
        if index >= 0:
            self._exec_mode.setCurrentIndex(index)
        self._exec_mode.blockSignals(False)
        selected = {int(core) for core in (info.get("cores") or [])}
        for check, core in self._exec_checks:
            check.setChecked(core in selected)
        if not any(check.isChecked() for check, _core in self._exec_checks):
            for check, _core in self._exec_checks[:1]:
                check.setChecked(True)
        workers = max(1, int(info.get("pool_workers") or 1))
        self._exec_workers.setValue(workers)
        self._exec_workers.setEnabled(mode == "pooled")
        cores = self._selected_cores(self._exec_checks)
        self._exec_status.setText(
            f"{mode} | cores {', '.join(str(core) for core in cores) or '-'}"
            f" | workers {workers}"
            + (" | applying..." if info.get("pending") else "")
        )

    def _on_exec_mode_changed(self, _index: int) -> None:
        mode = self._exec_mode.currentData()
        selected = self._exec_checks
        checked = [(check, core) for check, core in selected if check.isChecked()]
        if mode in ("isolated", "batched"):
            for check, _core in checked[1:]:
                check.setChecked(False)
            self._exec_workers.setValue(1)
        self._exec_workers.setEnabled(mode == "pooled")

    def _apply_execution(self) -> None:
        if self.controller is None or self.controller.active_source_id is None:
            self._exec_status.setText("start a stream before assigning cores")
            return
        mode = str(self._exec_mode.currentData())
        cores = self._selected_cores(self._exec_checks)
        if not cores:
            self._exec_status.setText("select at least one core")
            return
        workers = int(self._exec_workers.value())
        if self.controller.set_stream_execution(
            self.controller.active_source_id, mode, cores, workers
        ):
            self._sync_execution_controls()

    def _on_execution_changed(self, source_id: int, info: dict) -> None:
        if self.controller is None or source_id != self.controller.active_source_id:
            return
        mode = str(info.get("mode") or "isolated")
        cores = ", ".join(str(core) for core in (info.get("cores") or [])) or "-"
        workers = int(info.get("workers") or info.get("pool_workers") or 1)
        pids = ", ".join(str(pid) for pid in (info.get("pids") or []))
        self._exec_status.setText(
            f"live {mode} | cores {cores} | workers {workers}"
            + (f" | pid {pids}" if pids else "")
        )
        self._sync_execution_controls()

    # ----- benchmarks ----------------------------------------------------------------
    def _refresh_benchmark_sources(self) -> None:
        if self.controller is None or not hasattr(self, "_bench_source"):
            return
        current = self._bench_source.currentData()
        sources = self.controller.list_sources()
        self._bench_source.blockSignals(True)
        self._bench_source.clear()
        for source in sources:
            self._bench_source.addItem(f"{source.name} (#{source.id})", source.id)
        if current is not None:
            index = self._bench_source.findData(current)
            if index >= 0:
                self._bench_source.setCurrentIndex(index)
        elif self.controller.active_source_id is not None:
            index = self._bench_source.findData(self.controller.active_source_id)
            if index >= 0:
                self._bench_source.setCurrentIndex(index)
        self._bench_source.blockSignals(False)

    def _on_bench_mode_changed(self, _index: int) -> None:
        pooled = self._bench_mode.currentData() == "pooled"
        self._bench_workers.setEnabled(pooled and not self._bench_busy)

    def _run_benchmark_baseline(self) -> None:
        self._start_benchmark(True)

    def _run_benchmark_selected(self) -> None:
        self._start_benchmark(False)

    def _start_benchmark(self, baseline: bool) -> None:
        if self.controller is None or self._bench_busy:
            return
        source_id = self._bench_source.currentData()
        if source_id is None:
            self._bench_status.setText("add and select a source first")
            return
        mode = "isolated" if baseline else str(self._bench_mode.currentData())
        cores = self._selected_cores(self._bench_checks)
        if not cores:
            cores = [0]
        if mode in ("isolated", "batched"):
            cores = cores[:1]
            workers = 1
        else:
            workers = int(self._bench_workers.value())
        if not self.controller.start_benchmark(
            int(source_id),
            mode,
            cores,
            workers,
            frames=int(self._bench_frames.value()),
            repeats=int(self._bench_repeats.value()),
        ):
            return
        self._set_benchmark_busy(True)

    def _set_benchmark_busy(self, busy: bool) -> None:
        self._bench_busy = busy
        for widget in (
            self._bench_source,
            self._bench_mode,
            self._bench_frames,
            self._bench_repeats,
            self._bench_baseline,
            self._bench_run,
        ):
            widget.setEnabled(not busy)
        self._bench_workers.setEnabled(
            not busy and self._bench_mode.currentData() == "pooled"
        )
        for check, _core in self._bench_checks:
            check.setEnabled(not busy)
        self._bench_stop.setEnabled(busy)

    def _stop_benchmark(self) -> None:
        if self.controller is not None:
            self.controller.stop_benchmark()
        self._bench_status.setText("stopping benchmark...")

    def _on_benchmark_started(self, payload: dict) -> None:
        frames = int(payload.get("frames") or 1)
        repeats = int(payload.get("repeats") or 1)
        self._bench_frames.setValue(frames)
        self._bench_repeats.setValue(repeats)
        self._bench_progress.setRange(0, max(1, frames * repeats))
        self._bench_progress.setValue(0)
        self._bench_status.setText(
            f"running {payload.get('mode')} on core(s) "
            f"{', '.join(str(core) for core in (payload.get('cores') or []))}"
        )
        self._set_benchmark_busy(True)

    def _on_benchmark_progress(self, payload: dict) -> None:
        frames = int(payload.get("frames") or self._bench_frames.value())
        repeat = int(payload.get("repeat") or 1)
        repeats = int(payload.get("repeats") or 1)
        processed = int(payload.get("processed") or 0)
        self._bench_progress.setRange(0, max(1, frames * repeats))
        self._bench_progress.setValue(max(0, (repeat - 1) * frames + processed))
        self._bench_status.setText(
            f"repeat {repeat}/{repeats}: {processed}/{frames} frames"
        )

    def _on_benchmark_done(self, payload: dict) -> None:
        self._set_benchmark_busy(False)
        self._bench_progress.setValue(self._bench_progress.maximum())
        speedup = payload.get("speedup")
        efficiency = payload.get("efficiency")
        text = (
            f"run #{payload.get('run_id')}: "
            f"{float(payload.get('throughput_fps') or 0.0):.2f} fps | "
            f"{float(payload.get('avg_infer_ms') or 0.0):.1f} ms/frame"
        )
        if speedup is not None:
            text += f" | speedup {float(speedup):.2f}x | efficiency {float(efficiency or 0):.2f}"
        else:
            text += " | run a matching 1-core baseline for speedup"
        self._bench_status.setText(text)
        self._load_benchmark_results()

    def _on_benchmark_failed(self, message: str) -> None:
        self._set_benchmark_busy(False)
        self._bench_status.setText(message)
        QMessageBox.warning(self, "Benchmark failed", message)

    def _on_benchmark_stopped(self) -> None:
        self._set_benchmark_busy(False)
        self._bench_progress.setValue(0)
        self._bench_status.setText("benchmark stopped")
        self._load_benchmark_results()

    def _load_benchmark_results(self) -> None:
        if self.controller is None or not hasattr(self, "_bench_table"):
            return
        runs = self.controller.list_benchmark_runs(30)
        table = self._bench_table
        table.setRowCount(len(runs))
        for row, run in enumerate(runs):
            values = [
                run.source_name,
                run.mode,
                ",".join(str(core) for core in run.cores),
                str(run.workers),
                f"{run.throughput_fps:.2f}",
                f"{run.avg_infer_ms:.1f}",
                "-" if run.speedup is None else f"{run.speedup:.2f}x",
                "-" if run.efficiency is None else f"{run.efficiency:.2f}",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setToolTip(
                        f"run #{run.id} | {run.frames} frames x {run.repeats} repeats"
                    )
                table.setItem(row, column, item)
        table.resizeColumnsToContents()
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    # ----- telemetry ----------------------------------------------------------------
    def _poll_system(self) -> None:
        if not self._profiler_enabled:
            return
        t0 = time.perf_counter()
        try:
            import psutil

            overall = psutil.cpu_percent()
            per_core = psutil.cpu_percent(percpu=True)
            memory = psutil.virtual_memory()
            self._cpu_value.setText(f"{overall:.0f}%")
            self._ram_value.setText(
                f"{memory.used / 1024**3:.1f} / {memory.total / 1024**3:.1f} GB"
            )
            for index, (bar, value) in enumerate(self._core_rows):
                percent = per_core[index] if index < len(per_core) else 0.0
                bar.setValue(int(percent))
                value.setText(f"{percent:3.0f}%")
                color = GOOD if percent < 55 else WARN if percent < 85 else BAD
                bar.setStyleSheet(
                    "QProgressBar { background:#e4eaf1; border:none; border-radius:3px; }"
                    f" QProgressBar::chunk {{ background:{color}; border-radius:3px; }}"
                )
        except Exception:  # noqa: BLE001
            pass

        io = self._io_probe.sample()
        has_io = False
        dr = io.get("disk_read_mbs")
        dw = io.get("disk_write_mbs")
        if dr is not None and dw is not None:
            self._disk_value.setText(f"{dr:.1f} / {dw:.1f} MB/s")
            self._disk_read_history.append(dr)
            self._disk_write_history.append(dw)
            has_io = True
        elif self._disk_value.text() == "n/a":
            self._disk_value.setText("-")

        nr = io.get("net_recv_mbps")
        ns = io.get("net_sent_mbps")
        if nr is not None and ns is not None:
            self._net_value.setText(f"{nr:.1f} / {ns:.1f} Mbps")
            self._net_recv_history.append(nr)
            self._net_sent_history.append(ns)
            has_io = True
        elif self._net_value.text() == "n/a":
            self._net_value.setText("-")

        if has_io:
            self._io_sample_index += 1
            if self._disk_read_history:
                d_start = self._io_sample_index - len(self._disk_read_history) + 1
                d_xs = list(range(d_start, self._io_sample_index + 1))
                self._disk_read_curve.setData(d_xs, list(self._disk_read_history))
                self._disk_write_curve.setData(d_xs, list(self._disk_write_history))
            if self._net_recv_history:
                n_start = self._io_sample_index - len(self._net_recv_history) + 1
                n_xs = list(range(n_start, self._io_sample_index + 1))
                self._net_recv_curve.setData(n_xs, list(self._net_recv_history))
                self._net_sent_curve.setData(n_xs, list(self._net_sent_history))

        sample = self._gpu.sample()
        if sample:
            self._gpu_value.setText(f"{sample['gpu']:.0f}%")
            self._vram_value.setText(
                f"{sample['vram_used']:.0f} / {sample['vram_total']:.0f} MB"
            )
            self._temp_value.setText(f"{sample['temp']:.0f} C")
            if sample["power_limit"]:
                self._power_value.setText(
                    f"{sample['power']:.0f} / {sample['power_limit']:.0f} W"
                )
            else:
                self._power_value.setText(f"{sample['power']:.0f} W")
        else:
            for label in (
                self._gpu_value,
                self._vram_value,
                self._temp_value,
                self._power_value,
            ):
                if label.text() == "n/a":
                    label.setText("-")

        if self.controller is not None:
            self._state_label.setText(
                f"{self.controller.state} | {self.controller.running_count} stream(s)"
            )
            self._stream_device.setText(f"device: {self.controller.cfg.device.upper()}")

        self._last_poll_ms = (time.perf_counter() - t0) * 1000.0
        self._profiler_value.setText(f"ON ({self._last_poll_ms:.1f} ms)")

    def _on_active_changed(self, _source_id: int) -> None:
        self._fps_history.clear()
        self._infer_history.clear()
        self._sample_index = 0
        self._fps_curve.setData([], [])
        self._infer_curve.setData([], [])
        if self.controller is None:
            return
        source = self.controller.current_source
        self._stream_source.setText(source.name if source is not None else "")
        self._sync_execution_controls()

    def _on_media(self, info: dict) -> None:
        if self.controller is not None and int(info.get("source_id") or 0) != (
            self.controller.active_source_id or 0
        ):
            return
        self._fps_history.clear()
        self._infer_history.clear()
        self._sample_index = 0
        self._fps_curve.setData([], [])
        self._infer_curve.setData([], [])
        self._stream_source.setText(str(info.get("name", "")))
        self._stream_model.setText(f"model: {info.get('model', '-')}")
        self._stream_device.setText(
            f"device: {self.controller.cfg.device.upper()}" if self.controller else "device: -"
        )
        self._sync_execution_controls()

    def _on_frame(self, _image, _detections, stats: dict) -> None:
        if self.controller is not None and int(stats.get("source_id") or 0) != (
            self.controller.active_source_id or 0
        ):
            return
        self._stream_source.setText(str(stats.get("source_name", "")))
        self._stat_src_fps.setText(f"{stats.get('source_fps', 0.0):.1f}")
        self._stat_analysis_fps.setText(f"{stats.get('analysis_fps', 0.0):.1f}")
        self._stat_infer.setText(f"{stats.get('infer_ms', 0.0):.0f}")
        self._stat_processed.setText(str(stats.get("processed", 0)))
        self._stat_skipped.setText(str(stats.get("skipped", 0)))
        self._stat_unique.setText(str(stats.get("unique_total", 0)))
        execution = stats.get("execution") or {}
        if execution:
            mode = str(execution.get("mode") or "isolated")
            cores = ", ".join(str(core) for core in (execution.get("cores") or [])) or "-"
            workers = int(execution.get("workers") or 1)
            self._exec_status.setText(
                f"live {mode} | cores {cores} | workers {workers}"
            )

        if not self._profiler_enabled:
            return
        now = time.perf_counter()
        if now - self._last_chart < 0.5:
            return
        self._last_chart = now
        self._sample_index += 1
        self._fps_history.append(float(stats.get("analysis_fps", 0.0)))
        self._infer_history.append(float(stats.get("infer_ms", 0.0)))
        start = self._sample_index - len(self._fps_history) + 1
        xs = list(range(start, self._sample_index + 1))
        self._fps_curve.setData(xs, list(self._fps_history))
        self._infer_curve.setData(xs, list(self._infer_history))

    # ----- lifecycle ----------------------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if self._profiler_enabled:
            if not self._timer.isActive():
                self._timer.start()
            self._poll_system()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._timer.stop()
        if self.controller is not None:
            try:
                self.controller.frame_ready.disconnect(self._on_frame)
                self.controller.media_ready.disconnect(self._on_media)
                self.controller.active_changed.disconnect(self._on_active_changed)
                self.controller.sources_changed.disconnect(self._refresh_benchmark_sources)
                self.controller.execution_changed.disconnect(self._on_execution_changed)
                self.controller.benchmark_started.disconnect(self._on_benchmark_started)
                self.controller.benchmark_progress.disconnect(self._on_benchmark_progress)
                self.controller.benchmark_done.disconnect(self._on_benchmark_done)
                self.controller.benchmark_failed.disconnect(self._on_benchmark_failed)
                self.controller.benchmark_stopped.disconnect(self._on_benchmark_stopped)
            except Exception:  # noqa: BLE001
                pass
        self._gpu.shutdown()
        super().closeEvent(event)
