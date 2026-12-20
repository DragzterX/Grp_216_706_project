from __future__ import annotations

import importlib
import multiprocessing as mp

import numpy as np

importlib.import_module("onnxruntime")

from app.core.models.types import Detection, ModelInfo
from app.core.runtime.affinity import core_count, cores_for_indices, topology
from app.core.runtime.protocol import (
    config_from_payload,
    config_to_payload,
    detection_from_dict,
    detection_to_dict,
    model_from_payload,
    model_to_payload,
)
from app.core.runtime.shm import SharedFramePool, SharedFrameReader
from app.infra.config import AppConfig


def test_controller_execution_plan(tmp_path):
    from app.controllers.app_controller import AppController
    from app.core.models.registry import ModelRegistry
    from app.infra.config import ConfigStore
    from app.infra.db.connection import Database

    db = Database(tmp_path / "plan.db")
    controller = AppController(db, ModelRegistry(db), ConfigStore(db))
    try:
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"")
        source_id = controller.add_files([str(clip)])[0]
        default = controller.source_execution(source_id)
        assert default["mode"] == "isolated"
        assert len(default["cores"]) == 1

        available = [core["index"] for core in controller.available_cores()]
        selected = available[:2] if len(available) >= 2 else available[:1]
        assert controller.set_stream_execution(source_id, "pooled", selected, len(selected))
        pooled = controller.source_execution(source_id)
        assert pooled["mode"] == "pooled"
        assert pooled["cores"] == selected
        assert pooled["pool_workers"] == len(selected)

        assert controller.set_stream_execution(source_id, "isolated", list(reversed(selected)), 4)
        isolated = controller.source_execution(source_id)
        assert isolated["mode"] == "isolated"
        assert isolated["cores"] == [selected[-1]]
        assert isolated["pool_workers"] == 1
    finally:
        controller.shutdown()


def test_topology_is_stable_and_maps_physical_cores():
    cores = topology()
    assert len(cores) == core_count()
    assert len({core.index for core in cores}) == len(cores)
    for core in cores:
        assert cores_for_indices([core.index]) == sorted(core.logical)


def test_shared_frame_pool_roundtrip():
    frame = np.arange(4 * 5 * 3, dtype=np.uint8).reshape((4, 5, 3))
    pool = SharedFramePool(2, int(frame.nbytes), mp.get_context("spawn"))
    reader = SharedFrameReader(pool.names, int(frame.nbytes))
    try:
        index = pool.acquire()
        metadata = pool.write(index, frame)
        restored = reader.read(index, metadata["shape"], metadata["dtype"]).copy()
        assert np.array_equal(restored, frame)
        pool.release(index)
        assert pool.acquire(timeout=1.0) in range(pool.count)
    finally:
        reader.close()
        pool.close()


def test_detection_and_model_payload_roundtrip():
    detection = Detection(
        xyxy=(1.0, 2.0, 3.0, 4.0),
        confidence=0.75,
        class_id=2,
        class_name="truck",
        track_id=9,
    )
    restored = detection_from_dict(detection_to_dict(detection))
    assert restored == detection

    model = ModelInfo(
        id=3,
        name="survey",
        path=r"C:\models\survey.pt",
        format="pt",
        arch="RTDETRDetectionModel",
        nc=2,
        names={0: "car", 1: "bus"},
        imgsz=(640, 640),
    )
    assert model_from_payload(model_to_payload(model)) == model


def test_config_payload_roundtrip():
    cfg = AppConfig(
        device="cpu",
        execution_mode="pooled",
        pool_workers=3,
        cpu_threads=1,
        benchmark_frames=12,
    )
    assert config_from_payload(config_to_payload(cfg)) == cfg
