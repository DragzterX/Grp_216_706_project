from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import threading
import time
from typing import Any, Optional

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from app.core.models.types import ModelInfo
from app.core.runtime.protocol import (
    config_to_payload,
    detection_from_dict,
    model_to_payload,
)
from app.core.runtime.stream_process import stream_main
from app.infra.config import AppConfig

log = logging.getLogger(__name__)


class ProcessSession(QThread):
    media_ready = pyqtSignal(dict)
    frame_ready = pyqtSignal(QImage, list, dict)
    progress = pyqtSignal(int, float)
    status_changed = pyqtSignal(str)
    failed = pyqtSignal(str)
    finished_playback = pyqtSignal()
    execution_changed = pyqtSignal(dict)
    benchmark_progress = pyqtSignal(dict)
    benchmark_done = pyqtSignal(dict)

    def __init__(
        self,
        source: dict[str, Any],
        model: ModelInfo,
        cfg: AppConfig,
        start_frame: int = 0,
        slot_id: int = 1,
        mode: str = "isolated",
        cores: Optional[list[int]] = None,
        pool_workers: int = 1,
        benchmark: Optional[dict[str, Any]] = None,
        batch_channels: Optional[dict[str, Any]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._ctx = mp.get_context("spawn")
        self._source = dict(source)
        self._source_id = int(source.get("id", 0))
        self._model = model
        self._cfg = cfg
        self._start_frame = max(0, int(start_frame))
        self._slot_id = int(slot_id)
        self._mode = mode if mode in ("isolated", "pooled", "batched") else "isolated"
        self._cores = [int(core) for core in (cores or [0])]
        self._pool_workers = max(1, int(pool_workers or 1))
        self._benchmark = dict(benchmark or {})
        self._batch_channels = dict(batch_channels) if batch_channels else None

        self._control_queue = self._ctx.Queue()
        self._result_queue = self._ctx.Queue()
        self._stop_event = threading.Event()
        self._process: Optional[mp.Process] = None
        self._execution: dict[str, Any] = {}
        self._finished_message = False

    @property
    def source_id(self) -> int:
        return self._source_id

    @property
    def slot_id(self) -> int:
        return self._slot_id

    @property
    def execution_info(self) -> dict[str, Any]:
        return dict(self._execution)

    def set_paused(self, paused: bool) -> None:
        self._send({"cmd": "pause" if paused else "resume"})

    def set_loop(self, loop: bool) -> None:
        self._send({"cmd": "loop", "value": bool(loop)})

    def request_seek(self, frame_index: int) -> None:
        self._send({"cmd": "seek", "frame": max(0, int(frame_index))})

    def request_stop(self) -> None:
        self._stop_event.set()
        self._send({"cmd": "stop"})

    def force_stop(self) -> None:
        self._stop_event.set()
        process = self._process
        if process is not None and process.is_alive():
            try:
                self._terminate_tree(process)
                process.join(timeout=3.0)
            except Exception:  # noqa: BLE001
                log.exception("Could not terminate stream process")

    @staticmethod
    def _terminate_tree(process) -> None:
        try:
            import psutil

            parent = psutil.Process(process.pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.terminate()
                except psutil.Error:
                    pass
            if children:
                psutil.wait_procs(children, timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        process.terminate()

    def set_execution(
        self, mode: str, cores: list[int], pool_workers: int | None = None
    ) -> None:
        self._mode = mode
        self._cores = [int(core) for core in cores]
        if pool_workers is not None:
            self._pool_workers = max(1, int(pool_workers))
        self._send(
            {
                "cmd": "set_execution",
                "mode": self._mode,
                "cores": self._cores,
                "pool_workers": self._pool_workers,
            }
        )

    def set_detecting(self, _enabled: bool) -> None:
        return

    def _send(self, message: dict[str, Any]) -> None:
        try:
            self._control_queue.put(message)
        except Exception:  # noqa: BLE001
            log.debug("Could not send control message", exc_info=True)

    def run(self) -> None:
        self._process = self._ctx.Process(
            target=stream_main,
            args=(
                self._control_queue,
                self._result_queue,
                self._source,
                model_to_payload(self._model),
                config_to_payload(self._cfg),
                self._start_frame,
                self._mode,
                self._cores,
                self._pool_workers,
                self._slot_id,
                self._benchmark or None,
                self._batch_channels,
            ),
            daemon=False,
        )
        try:
            self._process.start()
            self._consume()
        except Exception as exc:  # noqa: BLE001
            log.exception("Stream process failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self._finish_process()
            self._close_queues()
            self.finished_playback.emit()

    def _consume(self) -> None:
        process = self._process
        if process is None:
            return
        stop_deadline = 0.0
        while True:
            if self._stop_event.is_set() and stop_deadline <= 0:
                stop_deadline = time.monotonic() + 15.0
            try:
                message = self._result_queue.get(timeout=0.1)
            except queue.Empty:
                message = None
            except (EOFError, OSError):
                message = None
            if message is not None:
                self._handle_message(message)
                continue

            alive = process.is_alive()
            if not alive:
                self._drain_results()
                break
            if stop_deadline > 0 and time.monotonic() > stop_deadline:
                log.warning("Stream process did not stop in time, terminating")
                self._terminate_tree(process)
                process.join(timeout=3.0)
                break

    def _drain_results(self) -> None:
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            try:
                message = self._result_queue.get(timeout=0.1)
            except queue.Empty:
                time.sleep(0.02)
                continue
            except (EOFError, OSError):
                return
            self._handle_message(message)

    def _handle_message(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "frame":
            image = QImage.fromData(message.get("jpeg") or b"", "JPG")
            if image.isNull():
                return
            detections = [
                detection_from_dict(payload)
                for payload in (message.get("detections") or [])
            ]
            self.frame_ready.emit(image.copy(), detections, message.get("stats") or {})
        elif kind == "media":
            self.media_ready.emit(message.get("info") or {})
        elif kind == "progress":
            self.progress.emit(
                int(message.get("frame", 0)),
                float(message.get("seconds", 0.0)),
            )
        elif kind == "status":
            self.status_changed.emit(str(message.get("message", "")))
        elif kind == "execution":
            self._execution = dict(message.get("info") or {})
            self.execution_changed.emit(self.execution_info)
        elif kind == "benchmark_progress":
            self.benchmark_progress.emit(dict(message))
        elif kind == "benchmark_done":
            self.benchmark_done.emit(dict(message))
        elif kind == "failed":
            self.failed.emit(str(message.get("message", "Stream process failed")))
        elif kind == "finished":
            self._finished_message = True

    def _finish_process(self) -> None:
        process = self._process
        if process is None:
            return
        try:
            if process.is_alive():
                process.join(timeout=5.0)
            if process.is_alive():
                log.warning("Terminating stream process %s", process.pid)
                self._terminate_tree(process)
                process.join(timeout=3.0)
        except (AssertionError, ValueError):
            pass
        self._process = None

    def _close_queues(self) -> None:
        for channel in (self._control_queue, self._result_queue):
            try:
                channel.close()
                channel.join_thread()
            except Exception:  # noqa: BLE001
                pass
