from __future__ import annotations

import importlib
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

importlib.import_module("onnxruntime")  # must be imported before PyQt5

import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_profiling_window_telemetry(qapp):
    from app.ui.windows.profiling_window import ProfilingWindow

    window = ProfilingWindow(None)
    try:
        window._poll_system()
        assert window._cpu_value.text().endswith("%")
        assert "GB" in window._ram_value.text()
        assert window._core_rows

        stats = {
            "source_name": "clip.mp4",
            "source_fps": 20.0,
            "analysis_fps": 9.5,
            "infer_ms": 42.0,
            "processed": 10,
            "skipped": 10,
            "unique_total": 3,
        }
        window._last_chart = 0.0
        window._on_frame(None, [], stats)
        window._last_chart = 0.0
        window._on_frame(None, [], stats)

        assert window._stream_source.text() == "clip.mp4"
        assert window._stat_analysis_fps.text() == "9.5"
        assert window._stat_infer.text() == "42"
        assert window._stat_unique.text() == "3"
        assert len(window._fps_history) == 2
        xs, _ys = window._fps_curve.getData()
        assert xs is not None and len(xs) == 2
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_io_rate_probe_deltas(monkeypatch):
    from types import SimpleNamespace

    import psutil

    from app.ui.windows.profiling_window import _IoRateProbe

    disk_values = iter([
        SimpleNamespace(read_bytes=10 * 1024**2, write_bytes=5 * 1024**2),
        SimpleNamespace(read_bytes=14 * 1024**2, write_bytes=7 * 1024**2),
        # Simulate counter reset (smaller than previous) -> clamped to 0.0
        SimpleNamespace(read_bytes=1 * 1024**2, write_bytes=1 * 1024**2),
    ])
    net_values = iter([
        SimpleNamespace(bytes_recv=1_000_000, bytes_sent=500_000),
        SimpleNamespace(bytes_recv=2_000_000, bytes_sent=1_000_000),
        SimpleNamespace(bytes_recv=100, bytes_sent=50),
    ])

    monkeypatch.setattr(psutil, "disk_io_counters", lambda: next(disk_values))
    monkeypatch.setattr(psutil, "net_io_counters", lambda: next(net_values))

    probe = _IoRateProbe()
    probe.prime(now=10.0)
    rates = probe.sample(now=12.0)  # dt = 2.0 s
    assert rates["disk_read_mbs"] == pytest.approx(2.0)   # 4 MiB / 2 s
    assert rates["disk_write_mbs"] == pytest.approx(1.0)  # 2 MiB / 2 s
    assert rates["net_recv_mbps"] == pytest.approx(4.0)   # 1 MB * 8 / 2 s
    assert rates["net_sent_mbps"] == pytest.approx(2.0)   # 0.5 MB * 8 / 2 s

    reset_rates = probe.sample(now=14.0)
    assert reset_rates["disk_read_mbs"] == 0.0
    assert reset_rates["disk_write_mbs"] == 0.0
    assert reset_rates["net_recv_mbps"] == 0.0
    assert reset_rates["net_sent_mbps"] == 0.0


def test_profiling_window_io_and_toggle(qapp):
    from app.ui.windows.profiling_window import ProfilingWindow

    window = ProfilingWindow(None)
    try:
        # First poll after prime yields a valid delta (or "-" if OS counters unavailable).
        window._poll_system()
        assert window._profiler_value.text().startswith("ON (")
        assert window._disk_value.text() != "n/a"
        assert window._net_value.text() != "n/a"
        if "MB/s" in window._disk_value.text():
            assert len(window._disk_read_history) >= 1
            d_xs, _d_ys = window._disk_read_curve.getData()
            assert d_xs is not None and len(d_xs) >= 1
        if "Mbps" in window._net_value.text():
            assert len(window._net_recv_history) >= 1
            n_xs, _n_ys = window._net_recv_curve.getData()
            assert n_xs is not None and len(n_xs) >= 1

        # Turning telemetry OFF stops the timer and skips chart updates (Exp E6).
        window._fps_history.clear()
        window.set_profiler_enabled(False)
        assert not window._timer.isActive()
        assert window._profiler_value.text() == "OFF"
        window._last_chart = 0.0
        window._on_frame(
            None,
            [],
            {"source_name": "clip.mp4", "analysis_fps": 12.0, "infer_ms": 30.0},
        )
        assert len(window._fps_history) == 0

        # Turning telemetry back ON resumes polling.
        window.set_profiler_enabled(True)
        assert window._profiler_value.text().startswith("ON (")
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_profiling_window_execution_and_benchmark_controls(qapp, tmp_path):
    from app.controllers.app_controller import AppController
    from app.core.models.registry import ModelRegistry
    from app.infra.config import ConfigStore
    from app.infra.db.connection import Database
    from app.ui.windows.profiling_window import ProfilingWindow

    db = Database(tmp_path / "dashboard.db")
    controller = AppController(db, ModelRegistry(db), ConfigStore(db))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    source_id = controller.add_files([str(clip)])[0]
    window = ProfilingWindow(controller)
    try:
        assert window._exec_mode.count() == 3
        assert window._exec_mode.findData("batched") >= 0
        assert window._bench_mode.count() == 3
        assert window._bench_mode.findData("batched") >= 0
        assert window._exec_checks
        assert window._bench_checks
        assert window._bench_table.columnCount() == 8
        assert window._bench_source.findData(source_id) >= 0
        assert window._bench_stop.isEnabled() is False

        window._set_benchmark_busy(True)
        assert window._bench_run.isEnabled() is False
        window._on_benchmark_stopped()
        assert window._bench_run.isEnabled() is True
        assert window._bench_stop.isEnabled() is False
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()
        controller.shutdown()
