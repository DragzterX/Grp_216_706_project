from __future__ import annotations

import importlib
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

importlib.import_module("onnxruntime")  # must be imported before PyQt5

import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from app.controllers.app_controller import AppController  # noqa: E402
from app.core.models.registry import ModelRegistry  # noqa: E402
from app.infra.config import AppConfig, ConfigStore  # noqa: E402
from app.infra.db.connection import Database  # noqa: E402

from app.infra.paths import DATA_DIR, MODELS_DIR

ONNX_MODEL = Path(os.environ.get("VDS_TEST_ONNX_MODEL", MODELS_DIR / "best.onnx"))
VIDEO = Path(os.environ.get("VDS_TEST_VIDEO1", DATA_DIR / "samples" / "sample1.mp4"))
VIDEO2 = Path(os.environ.get("VDS_TEST_VIDEO2", DATA_DIR / "samples" / "sample2.mp4"))

pytestmark = pytest.mark.skipif(
    not (ONNX_MODEL.exists() and VIDEO.exists() and VIDEO2.exists()),
    reason="onnx model or test video not present",
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _wait(app: QApplication, predicate, timeout: float) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate()


def _make_controller(tmp_path) -> AppController:
    db = Database(tmp_path / "pipeline.db")
    registry = ModelRegistry(db)
    registry.register_file(ONNX_MODEL)
    controller = AppController(db, registry, ConfigStore(db))
    controller.apply_config(
        AppConfig(device="cpu", conf=0.3, analysis_fps=10.0, display_max_width=480)
    )
    return controller


def test_playback_pause_seek_stop(qapp, tmp_path):
    controller = _make_controller(tmp_path)

    frames: list[int] = []
    controller.frame_ready.connect(
        lambda _image, _dets, stats: frames.append(int(stats["frame_index"]))
    )

    source_id = controller.add_files([str(VIDEO)])[0]
    try:
        assert controller.start_stream(source_id, start_frame=20000) is True
        assert controller.state == "playing"
        assert controller.active_source_id == source_id
        assert controller.slot_of(source_id) == 1

        assert _wait(qapp, lambda: len(frames) >= 3, 60), "no frames were delivered"

        controller.set_paused(True)
        assert _wait(qapp, lambda: True, 0.5)
        baseline = len(frames)
        time.sleep(0.8)
        qapp.processEvents()
        assert len(frames) <= baseline + 1, "frames kept arriving while paused"

        controller.set_paused(False)
        controller.seek(21000)
        assert _wait(
            qapp, lambda: any(index >= 21000 for index in frames), 60
        ), "seek was not applied"

        controller.stop_stream(source_id)
        assert controller.state == "idle"
        assert controller.slot_assignments() == []
    finally:
        controller.shutdown()

    assert controller.state == "idle"


def test_multi_stream_slots_and_active_detection(qapp, tmp_path):
    controller = _make_controller(tmp_path)

    latest_by_source: dict[int, bool] = {}
    counts: dict[int, int] = defaultdict(int)

    def _on_frame(_image, _dets, stats: dict) -> None:
        source_id = int(stats["source_id"])
        latest_by_source[source_id] = bool(stats.get("detecting"))
        counts[source_id] += 1

    controller.frame_ready.connect(_on_frame)

    first, second = controller.add_files([str(VIDEO), str(VIDEO2)])
    try:
        assert controller.start_stream(first, start_frame=20000) is True
        assert controller.start_stream(second, start_frame=20000) is True
        assert {slot for slot, _ in controller.slot_assignments()} == {1, 2}
        assert controller.active_source_id == second
        assert controller.stream_state(first) == "playing"
        assert controller.stream_state(second) == "playing"

        assert _wait(
            qapp,
            lambda: counts[first] >= 2 and counts[second] >= 2,
            90,
        ), "both streams should deliver frames"
        assert latest_by_source[first] is True, "every running slot should analyze frames"
        assert latest_by_source[second] is True, "every running slot should analyze frames"

        controller.set_active(first)
        counts.clear()
        assert _wait(
            qapp, lambda: counts[first] >= 2 and counts[second] >= 2, 90
        ), "streams should keep delivering frames after the active switch"
        assert latest_by_source[first] is True, "active slot should keep analyzing"
        assert latest_by_source[second] is True, "inactive slot should keep analyzing"

        controller.stop_stream(first)
        assert controller.slot_of(first) is None
        assert controller.is_running(second) is True
        assert controller.active_source_id == second
        remaining = controller.slot_assignments()
        assert len(remaining) == 1 and remaining[0][1].id == second

        assert controller.start_stream(first, start_frame=20000) is True
        assert controller.slot_of(first) == 1, "freed slot should be reused first"
    finally:
        controller.shutdown()

    assert controller.state == "idle"
