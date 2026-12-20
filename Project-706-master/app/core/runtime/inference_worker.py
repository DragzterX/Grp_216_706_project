from __future__ import annotations

import logging
import os
import time
from typing import Any

from app.core.runtime.affinity import affinity_info, apply_affinity, configure_worker_threads

log = logging.getLogger(__name__)


def inference_worker_main(
    task_queue,
    result_queue,
    free_queue,
    shm_names: list[str],
    frame_bytes: int,
    model_payload: dict[str, Any],
    cfg_payload: dict[str, Any],
    worker_index: int,
    core_indices: list[int],
) -> None:
    configure_worker_threads()
    apply_affinity(core_indices)

    cpu_threads = max(1, int(cfg_payload.get("cpu_threads", 1) or 1))
    import cv2

    cv2.setNumThreads(cpu_threads)

    from app.core.models.backends import create_backend
    from app.core.runtime.protocol import config_from_payload, model_from_payload
    from app.core.runtime.shm import SharedFrameReader

    model = model_from_payload(model_payload)
    cfg = config_from_payload(cfg_payload)

    backend = None
    reader = None
    try:
        reader = SharedFrameReader(shm_names, frame_bytes)
        backend = create_backend(model, cfg)
        backend.load()
        result_queue.put(
            {
                "type": "ready",
                "worker_index": int(worker_index),
                "pid": os.getpid(),
                "cores": core_indices,
                "affinity": affinity_info(core_indices),
                "device": getattr(backend, "device", "cpu"),
                "describe": backend.describe(),
            }
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("Inference worker %s failed to start", worker_index)
        result_queue.put(
            {
                "type": "error",
                "worker_index": int(worker_index),
                "pid": os.getpid(),
                "message": f"{type(exc).__name__}: {exc}",
            }
        )
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass
        return

    try:
        while True:
            try:
                task = task_queue.get()
            except (EOFError, OSError):
                break
            if task is None:
                break

            buffer_index = int(task["buffer"])
            frame_id = int(task["frame_id"])
            generation = int(task.get("generation", 0))
            try:
                frame = reader.read(
                    buffer_index, task["shape"], task["dtype"]
                )
                started = time.perf_counter()
                detections = backend.detect([frame])[0]
                infer_ms = (time.perf_counter() - started) * 1000.0
                from app.core.runtime.protocol import detection_to_dict

                result_queue.put(
                    {
                        "type": "result",
                        "generation": generation,
                        "frame_id": frame_id,
                        "worker_index": int(worker_index),
                        "worker_pid": os.getpid(),
                        "detections": [detection_to_dict(det) for det in detections],
                        "infer_ms": float(infer_ms),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("Inference task failed in worker %s", worker_index)
                result_queue.put(
                    {
                        "type": "task_error",
                        "generation": generation,
                        "frame_id": frame_id,
                        "worker_index": int(worker_index),
                        "worker_pid": os.getpid(),
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                )
            finally:
                try:
                    free_queue.put(buffer_index)
                except Exception:  # noqa: BLE001
                    pass
    finally:
        if reader is not None:
            reader.close()
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass
