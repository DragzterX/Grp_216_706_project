from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import time
from typing import Any, Callable, Optional

from app.core.models.types import ModelInfo
from app.infra.config import AppConfig

log = logging.getLogger(__name__)

MAX_BATCH_CLIENTS = 6


def collect_micro_batch(
    request_queue,
    first_item: dict[str, Any],
    max_batch_size: int,
    max_wait_ms: float,
    now_fn: Callable[[], float] = time.monotonic,
) -> tuple[list[dict[str, Any]], bool]:
    """Accumulate up to ``max_batch_size`` inference requests within ``max_wait_ms``.

    Returns ``(batch, stop_requested)``. Non-infer / stop sentinel messages are
    handled cleanly without dropping already-collected inference items.
    """
    max_batch = max(1, int(max_batch_size))
    wait_s = max(0.0, float(max_wait_ms) / 1000.0)
    batch: list[dict[str, Any]] = [first_item]
    stop_requested = False

    if max_batch <= 1 or wait_s <= 0.0:
        return batch, stop_requested

    deadline = now_fn() + wait_s
    while len(batch) < max_batch:
        remaining = deadline - now_fn()
        if remaining <= 0.0:
            break
        try:
            item = request_queue.get(timeout=remaining)
        except queue.Empty:
            break
        except (EOFError, OSError):
            stop_requested = True
            break
        if item is None or item.get("type") == "stop":
            stop_requested = True
            break
        if item.get("type") == "infer":
            batch.append(item)

    return batch, stop_requested


def batched_server_main(
    request_queue,
    response_queues: list[Any],
    status_queue,
    model_payload: dict[str, Any],
    cfg_payload: dict[str, Any],
    max_batch_size: int,
    batch_wait_ms: float,
) -> None:
    """Single-process dynamic micro-batching GPU inference server (Mode C).

    Loads exactly one model copy into VRAM (or CPU if CUDA is unavailable) and
    serves up to ``len(response_queues)`` concurrent streams by coalescing
    incoming frames into micro-batches bounded by ``max_batch_size`` and
    ``batch_wait_ms``.
    """
    from app.core.models.backends import create_backend
    from app.core.runtime.affinity import configure_worker_threads
    from app.core.runtime.protocol import (
        config_from_payload,
        detection_to_dict,
        model_from_payload,
    )

    configure_worker_threads()
    model = model_from_payload(model_payload)
    cfg = config_from_payload(cfg_payload)

    backend = None
    pid = os.getpid()
    try:
        backend = create_backend(model, cfg)
        backend.load()
        status_queue.put(
            {
                "type": "ready",
                "pid": pid,
                "device": str(getattr(backend, "device", "cpu")),
                "describe": backend.describe(),
                "model_id": int(model.id),
                "max_batch_size": max(1, int(max_batch_size)),
                "batch_wait_ms": float(batch_wait_ms),
            }
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("Batched inference server failed to start")
        status_queue.put(
            {
                "type": "error",
                "pid": pid,
                "message": f"{type(exc).__name__}: {exc}",
            }
        )
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass
        return

    total_requests = 0
    total_batches = 0
    max_batch_seen = 0

    try:
        while True:
            try:
                first = request_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                break

            if first is None or first.get("type") == "stop":
                break
            if first.get("type") != "infer":
                continue

            batch, stop_after = collect_micro_batch(
                request_queue,
                first,
                max_batch_size=max_batch_size,
                max_wait_ms=batch_wait_ms,
            )

            batch_size = len(batch)
            total_batches += 1
            total_requests += batch_size
            if batch_size > max_batch_seen:
                max_batch_seen = batch_size

            dispatch_ts = time.perf_counter()
            frames = [item["frame"] for item in batch]

            try:
                t0 = time.perf_counter()
                batch_detections = backend.detect(frames)
                batch_infer_ms = (time.perf_counter() - t0) * 1000.0
                per_frame_infer_ms = batch_infer_ms / max(1, batch_size)

                for item, detections in zip(batch, batch_detections):
                    client_id = int(item["client_id"])
                    if not (0 <= client_id < len(response_queues)):
                        continue
                    enqueued_ts = float(item.get("enqueued_ts", dispatch_ts))
                    queue_wait_ms = max(0.0, (dispatch_ts - enqueued_ts) * 1000.0)
                    response_queues[client_id].put(
                        {
                            "type": "result",
                            "generation": int(item.get("generation", 0)),
                            "frame_id": int(item["frame_id"]),
                            "worker_index": 0,
                            "worker_pid": pid,
                            "detections": [
                                detection_to_dict(det) for det in detections
                            ],
                            "infer_ms": float(per_frame_infer_ms),
                            "batch_infer_ms": float(batch_infer_ms),
                            "batch_size": int(batch_size),
                            "queue_wait_ms": float(queue_wait_ms),
                            "server_batches": int(total_batches),
                            "server_requests": int(total_requests),
                            "server_max_batch": int(max_batch_seen),
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                log.exception("Batched inference failed (batch_size=%s)", batch_size)
                err_msg = f"{type(exc).__name__}: {exc}"
                for item in batch:
                    client_id = int(item["client_id"])
                    if not (0 <= client_id < len(response_queues)):
                        continue
                    try:
                        response_queues[client_id].put(
                            {
                                "type": "task_error",
                                "generation": int(item.get("generation", 0)),
                                "frame_id": int(item["frame_id"]),
                                "worker_index": 0,
                                "worker_pid": pid,
                                "batch_size": int(batch_size),
                                "message": err_msg,
                            }
                        )
                    except Exception:  # noqa: BLE001
                        pass

            if stop_after:
                break
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            status_queue.put(
                {
                    "type": "stopped",
                    "pid": pid,
                    "total_requests": total_requests,
                    "total_batches": total_batches,
                    "max_batch_seen": max_batch_seen,
                }
            )
        except Exception:  # noqa: BLE001
            pass


class BatchedServerHandle:
    """Lifecycle manager for the shared Mode C batched inference server process.

    Pre-allocates ``max_clients`` response queues before spawning so that child
    stream processes on Windows (``spawn``) can inherit their queues directly as
    process arguments without ever sending an ``mp.Queue`` through another queue.
    """

    def __init__(
        self,
        model: ModelInfo,
        cfg: AppConfig,
        *,
        max_batch_size: Optional[int] = None,
        batch_wait_ms: Optional[float] = None,
        max_clients: int = MAX_BATCH_CLIENTS,
        ctx=None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.max_batch_size = max(
            1, int(max_batch_size if max_batch_size is not None else getattr(cfg, "batch_max_size", 8))
        )
        self.batch_wait_ms = max(
            0.0,
            float(batch_wait_ms if batch_wait_ms is not None else getattr(cfg, "batch_wait_ms", 15.0)),
        )
        self.max_clients = max(1, int(max_clients))
        self.ctx = ctx or mp.get_context("spawn")
        self._request_queue = self.ctx.Queue()
        self._response_queues = [self.ctx.Queue() for _ in range(self.max_clients)]
        self._status_queue = self.ctx.Queue()
        self._process: Optional[mp.Process] = None
        self._free_clients: set[int] = set(range(self.max_clients))
        self._info: dict[str, Any] = {}
        self._closed = False

    @property
    def is_running(self) -> bool:
        return (
            not self._closed
            and self._process is not None
            and self._process.is_alive()
        )

    @property
    def active_clients(self) -> int:
        return self.max_clients - len(self._free_clients)

    @property
    def model_id(self) -> int:
        return int(self.model.id)

    def start(self, timeout: float = 300.0) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Batched server handle is closed")
        if self.is_running:
            return dict(self._info)

        from app.core.runtime.protocol import config_to_payload, model_to_payload

        self._process = self.ctx.Process(
            target=batched_server_main,
            args=(
                self._request_queue,
                self._response_queues,
                self._status_queue,
                model_to_payload(self.model),
                config_to_payload(self.cfg),
                self.max_batch_size,
                self.batch_wait_ms,
            ),
            daemon=True,
        )
        self._process.start()

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise TimeoutError("Timed out waiting for batched inference server")
            try:
                message = self._status_queue.get(timeout=min(0.5, remaining))
            except queue.Empty:
                if not self._process.is_alive():
                    code = self._process.exitcode
                    self.close()
                    raise RuntimeError(
                        f"Batched inference server exited early with code {code}"
                    )
                continue
            if message.get("type") == "ready":
                self._info = dict(message)
                return dict(self._info)
            if message.get("type") == "error":
                self.close()
                raise RuntimeError(
                    message.get("message", "Batched inference server failed")
                )

    def acquire_client(self) -> dict[str, Any]:
        if not self._free_clients:
            raise RuntimeError(
                f"All {self.max_clients} batched server client slots are in use"
            )
        client_id = min(self._free_clients)
        self._free_clients.remove(client_id)
        # Drain any stale messages left over from a previous occupant.
        resp_q = self._response_queues[client_id]
        while True:
            try:
                resp_q.get_nowait()
            except (queue.Empty, EOFError, OSError):
                break
        return {
            "request_queue": self._request_queue,
            "response_queue": resp_q,
            "client_id": int(client_id),
            "server_info": dict(self._info),
        }

    def release_client(self, client_id: Optional[int]) -> None:
        if client_id is None:
            return
        cid = int(client_id)
        if 0 <= cid < self.max_clients:
            self._free_clients.add(cid)

    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process is not None and self._process.is_alive():
            try:
                self._request_queue.put({"type": "stop"})
            except Exception:  # noqa: BLE001
                pass
            self._process.join(timeout=10.0)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2.0)
        self._process = None
        for channel in (self._request_queue, self._status_queue, *self._response_queues):
            try:
                channel.close()
                channel.join_thread()
            except Exception:  # noqa: BLE001
                pass
