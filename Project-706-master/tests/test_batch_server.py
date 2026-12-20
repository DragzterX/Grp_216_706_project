from __future__ import annotations

import queue
import time

import numpy as np

from app.core.models.types import ModelInfo
from app.core.runtime.batch_server import BatchedServerHandle, collect_micro_batch
from app.core.runtime.executor import BatchedExecutor
from app.infra.config import AppConfig, ConfigStore
from app.infra.db.connection import Database


def test_collect_micro_batch_fills_up_to_max_size() -> None:
    q: queue.Queue = queue.Queue()
    first = {"type": "infer", "frame_id": 1}
    for fid in (2, 3, 4, 5):
        q.put({"type": "infer", "frame_id": fid})

    batch, stop = collect_micro_batch(q, first, max_batch_size=3, max_wait_ms=50.0)
    assert not stop
    assert [item["frame_id"] for item in batch] == [1, 2, 3]
    # Remaining items stay queued for the next micro-batch.
    assert q.qsize() == 2


def test_collect_micro_batch_respects_timeout() -> None:
    q: queue.Queue = queue.Queue()
    first = {"type": "infer", "frame_id": 1}
    t0 = time.monotonic()
    batch, stop = collect_micro_batch(q, first, max_batch_size=4, max_wait_ms=25.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert not stop
    assert len(batch) == 1
    assert batch[0]["frame_id"] == 1
    assert elapsed_ms >= 15.0


def test_collect_micro_batch_handles_stop_sentinel() -> None:
    q: queue.Queue = queue.Queue()
    first = {"type": "infer", "frame_id": 1}
    q.put({"type": "infer", "frame_id": 2})
    q.put({"type": "stop"})

    batch, stop = collect_micro_batch(q, first, max_batch_size=4, max_wait_ms=50.0)
    assert stop is True
    assert [item["frame_id"] for item in batch] == [1, 2]


def test_batched_executor_submit_poll_and_close() -> None:
    req_q: queue.Queue = queue.Queue()
    resp_q: queue.Queue = queue.Queue()
    executor = BatchedExecutor(
        req_q,
        resp_q,
        client_id=2,
        server_info={
            "pid": 1234,
            "device": "cuda",
            "describe": "ONNX/RT-DETR - CUDA - 640x640",
            "max_batch_size": 8,
            "batch_wait_ms": 15.0,
        },
        max_in_flight=4,
    )
    executor.start()

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    executor.submit(frame_id=7, frame=frame, generation=3)
    msg = req_q.get_nowait()
    assert msg["type"] == "infer"
    assert msg["client_id"] == 2
    assert msg["frame_id"] == 7
    assert msg["generation"] == 3
    assert msg["frame"].shape == (16, 16, 3)

    resp_q.put(
        {
            "type": "result",
            "generation": 3,
            "frame_id": 7,
            "batch_size": 4,
            "queue_wait_ms": 6.5,
            "infer_ms": 12.0,
            "detections": [],
        }
    )
    polled = executor.poll()
    assert len(polled) == 1
    assert executor.last_batch_size == 4
    assert executor.last_queue_wait_ms == 6.5
    info = executor.info()
    assert info["kind"] == "batched"
    assert info["pids"] == [1234]
    assert "[batched]" in info["describe"]

    executor.close()
    # Shared queues remain usable after client executor closes.
    req_q.put({"type": "infer"})
    assert req_q.get_nowait()["type"] == "infer"


def test_config_store_persists_batched_mode(tmp_path) -> None:
    db = Database(tmp_path / "test.db")
    try:
        store = ConfigStore(db)
        cfg = AppConfig(
            execution_mode="batched",
            batch_max_size=6,
            batch_wait_ms=20.0,
        )
        store.save(cfg)
        loaded = store.load()
        assert loaded.execution_mode == "batched"
        assert loaded.batch_max_size == 6
        assert loaded.batch_wait_ms == 20.0
    finally:
        db.close()


def test_batched_server_handle_client_slots() -> None:
    model = ModelInfo(
        id=1,
        name="dummy",
        path="dummy.pt",
        format="pt",
        arch="YOLO",
        task="detect",
        nc=13,
        names={},
        imgsz=(640, 640),
    )
    cfg = AppConfig(execution_mode="batched", batch_max_size=4, batch_wait_ms=10.0)
    handle = BatchedServerHandle(model, cfg, max_clients=2)
    try:
        c0 = handle.acquire_client()
        c1 = handle.acquire_client()
        assert c0["client_id"] != c1["client_id"]
        assert handle.active_clients == 2
        handle.release_client(c0["client_id"])
        assert handle.active_clients == 1
        c2 = handle.acquire_client()
        assert c2["client_id"] == c0["client_id"]
    finally:
        handle.close()
