from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import time
from typing import Any

import numpy as np

from app.core.models.backends import create_backend
from app.core.models.types import Detection, ModelInfo
from app.core.runtime.inference_worker import inference_worker_main
from app.core.runtime.shm import SharedFramePool
from app.infra.config import AppConfig

log = logging.getLogger(__name__)


class LocalExecutor:
    kind = "isolated"

    def __init__(self, model: ModelInfo, cfg: AppConfig) -> None:
        self.model = model
        self.cfg = cfg
        self._backend = None
        self._info: dict[str, Any] = {}

    def start(self) -> None:
        self._backend = create_backend(self.model, self.cfg)
        self._backend.load()
        self._info = {
            "kind": self.kind,
            "workers": 1,
            "pids": [os.getpid()],
            "cores": [],
            "describe": self._backend.describe(),
            "device": getattr(self._backend, "device", "cpu"),
        }

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        if self._backend is None:
            raise RuntimeError("Local executor is not started")
        started = time.perf_counter()
        detections = self._backend.detect([frame])[0]
        infer_ms = (time.perf_counter() - started) * 1000.0
        return detections, infer_ms

    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def close(self) -> None:
        if self._backend is not None:
            try:
                self._backend.close()
            except Exception:  # noqa: BLE001
                log.exception("Could not close local backend")
            self._backend = None


class PoolExecutor:
    kind = "pooled"

    def __init__(
        self,
        model: ModelInfo,
        cfg: AppConfig,
        worker_cores: list[list[int]],
        frame_shape: tuple[int, int, int],
        ctx=None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.worker_cores = [list(cores) for cores in worker_cores]
        self.ctx = ctx or mp.get_context("spawn")
        self.frame_shape = tuple(int(value) for value in frame_shape)
        self.frame_bytes = int(
            self.frame_shape[0] * self.frame_shape[1] * self.frame_shape[2]
        )
        self.buffer_count = max(2, len(self.worker_cores) + 1)
        self._pool = SharedFramePool(self.buffer_count, self.frame_bytes, self.ctx)
        self._task_queue = self.ctx.Queue()
        self._result_queue = self.ctx.Queue()
        self._processes: list[mp.Process] = []
        self._workers: list[dict[str, Any]] = []
        self._closed = False

    def start(self, timeout: float = 300.0) -> None:
        from app.core.runtime.protocol import config_to_payload, model_to_payload

        model_payload = model_to_payload(self.model)
        cfg_payload = config_to_payload(self.cfg)
        try:
            for index, cores in enumerate(self.worker_cores):
                process = self.ctx.Process(
                    target=inference_worker_main,
                    args=(
                        self._task_queue,
                        self._result_queue,
                        self._pool.free_queue,
                        self._pool.names,
                        self.frame_bytes,
                        model_payload,
                        cfg_payload,
                        index,
                        cores,
                    ),
                    daemon=True,
                )
                process.start()
                self._processes.append(process)

            deadline = time.monotonic() + timeout
            while len(self._workers) < len(self._processes):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for inference workers")
                try:
                    message = self._result_queue.get(timeout=min(0.5, remaining))
                except queue.Empty:
                    for process in self._processes:
                        if not process.is_alive() and process.exitcode not in (None, 0):
                            raise RuntimeError(
                                f"Inference worker exited with code {process.exitcode}"
                            )
                    continue
                if message.get("type") == "ready":
                    self._workers.append(message)
                elif message.get("type") == "error":
                    raise RuntimeError(message.get("message", "Inference worker failed"))
        except Exception:
            self.close()
            raise

        self._workers.sort(key=lambda item: item.get("worker_index", 0))

    def submit(self, frame_id: int, frame: np.ndarray, generation: int) -> None:
        if self._closed:
            raise RuntimeError("Pool executor is closed")
        buffer_index = self._pool.acquire(timeout=60.0)
        try:
            metadata = self._pool.write(buffer_index, frame)
            self._task_queue.put(
                {
                    "buffer": int(buffer_index),
                    "frame_id": int(frame_id),
                    "generation": int(generation),
                    **metadata,
                }
            )
        except Exception:
            try:
                self._pool.release(buffer_index)
            except Exception:  # noqa: BLE001
                pass
            raise

    def poll(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        while True:
            try:
                message = self._result_queue.get_nowait()
            except queue.Empty:
                break
            if message.get("type") in ("result", "task_error"):
                messages.append(message)
        return messages

    @property
    def max_in_flight(self) -> int:
        return self.buffer_count

    def info(self) -> dict[str, Any]:
        workers = [
            {
                "index": int(item.get("worker_index", index)),
                "pid": int(item.get("pid", 0)),
                "cores": list(item.get("cores", [])),
                "affinity": item.get("affinity", {}),
                "device": item.get("device", "cpu"),
                "describe": item.get("describe", ""),
            }
            for index, item in enumerate(self._workers)
        ]
        return {
            "kind": self.kind,
            "workers": len(workers),
            "pids": [worker["pid"] for worker in workers],
            "cores": [core for worker in workers for core in worker["cores"]],
            "worker_details": workers,
            "describe": workers[0]["describe"] if workers else "",
            "device": workers[0]["device"] if workers else "cpu",
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _ in self._processes:
            try:
                self._task_queue.put(None)
            except Exception:  # noqa: BLE001
                pass
        for process in self._processes:
            process.join(timeout=10.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)
        self._processes = []
        self._pool.close()
        for channel in (self._task_queue, self._result_queue):
            try:
                channel.close()
                channel.join_thread()
            except Exception:  # noqa: BLE001
                pass


class BatchedExecutor:
    """Client executor that submits frames to the shared Mode C GPU batch server."""

    kind = "batched"

    def __init__(
        self,
        request_queue,
        response_queue,
        client_id: int,
        server_info: dict[str, Any] | None = None,
        max_in_flight: int = 4,
    ) -> None:
        self._request_queue = request_queue
        self._response_queue = response_queue
        self._client_id = int(client_id)
        self._server_info = dict(server_info or {})
        self._max_in_flight = max(1, int(max_in_flight))
        self._last_batch_size = 1
        self._last_queue_wait_ms = 0.0
        self._closed = False

    def start(self) -> None:
        # Drain any stale results for this client slot.
        while True:
            try:
                self._response_queue.get_nowait()
            except (queue.Empty, EOFError, OSError):
                break

    def submit(self, frame_id: int, frame: np.ndarray, generation: int) -> None:
        if self._closed:
            raise RuntimeError("Batched executor is closed")
        self._request_queue.put(
            {
                "type": "infer",
                "client_id": self._client_id,
                "frame_id": int(frame_id),
                "generation": int(generation),
                "frame": frame,
                "enqueued_ts": time.perf_counter(),
            }
        )

    def poll(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        while True:
            try:
                message = self._response_queue.get_nowait()
            except (queue.Empty, EOFError, OSError):
                break
            if message.get("type") in ("result", "task_error"):
                if "batch_size" in message:
                    self._last_batch_size = int(message["batch_size"])
                if "queue_wait_ms" in message:
                    self._last_queue_wait_ms = float(message["queue_wait_ms"])
                messages.append(message)
        return messages

    @property
    def max_in_flight(self) -> int:
        return self._max_in_flight

    @property
    def last_batch_size(self) -> int:
        return self._last_batch_size

    @property
    def last_queue_wait_ms(self) -> float:
        return self._last_queue_wait_ms

    def info(self) -> dict[str, Any]:
        pid = int(self._server_info.get("pid", 0) or 0)
        device = str(self._server_info.get("device", "cuda"))
        describe = str(self._server_info.get("describe", ""))
        return {
            "kind": self.kind,
            "workers": 1,
            "pids": [pid] if pid else [],
            "cores": [],
            "describe": f"{describe} [batched]" if describe else "Batched GPU Server",
            "device": device,
            "max_batch_size": int(self._server_info.get("max_batch_size", 8) or 8),
            "batch_wait_ms": float(self._server_info.get("batch_wait_ms", 15.0) or 15.0),
            "client_id": self._client_id,
        }

    def close(self) -> None:
        # Queues are owned by BatchedServerHandle; do not close them here.
        self._closed = True
