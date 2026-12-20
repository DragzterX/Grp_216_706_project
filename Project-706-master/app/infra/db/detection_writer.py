from __future__ import annotations

import logging
import queue
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from app.core.models.types import Detection
from app.infra.db.repos import DetectionsRepo

log = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


class AsyncDetectionWriter:
    """Non-blocking batched SQLite writer for per-frame detections.

    Producers call ``enqueue_frame(...)`` which returns immediately without
    touching SQLite. A background daemon thread batches rows and commits them
    via ``DetectionsRepo.insert_batch`` on the DB's single writer thread.
    """

    def __init__(
        self,
        repo: DetectionsRepo,
        *,
        batch_size: int = 200,
        flush_interval_s: float = 0.5,
        max_queue_size: int = 20000,
    ) -> None:
        self._repo = repo
        self._batch_size = max(1, int(batch_size))
        self._flush_interval_s = max(0.05, float(flush_interval_s))
        self._queue: queue.Queue[Optional[tuple[Any, ...]]] = queue.Queue(
            maxsize=max(1, int(max_queue_size))
        )
        self._stop_event = threading.Event()
        self._flush_event = threading.Event()
        self._flush_done = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._written_count = 0
        self._dropped_count = 0

        self._thread = threading.Thread(
            target=self._loop, name="detection-writer", daemon=True
        )
        self._thread.start()

    @property
    def written_count(self) -> int:
        with self._lock:
            return self._written_count

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    def enqueue_frame(
        self,
        *,
        session_id: str,
        source_id: Optional[int],
        frame_index: int,
        detections: Sequence[Detection],
        model_id: Optional[int] = None,
        worker_pid: Optional[int] = None,
        ts: Optional[str] = None,
    ) -> int:
        """Queue all detections for a single frame without blocking.

        Returns the number of rows accepted into the queue.
        """
        if self._closed or not detections:
            return 0
        timestamp = ts or _utc_now_iso()
        accepted = 0
        dropped = 0
        for det in detections:
            x1, y1, x2, y2 = det.xyxy
            row = (
                str(session_id),
                None if source_id is None else int(source_id),
                int(frame_index),
                timestamp,
                None if det.track_id is None else int(det.track_id),
                int(det.class_id),
                str(det.class_name),
                float(det.confidence),
                float(x1),
                float(y1),
                float(x2),
                float(y2),
                None if model_id is None else int(model_id),
                None if worker_pid is None else int(worker_pid),
            )
            try:
                self._queue.put_nowait(row)
                accepted += 1
            except queue.Full:
                dropped += 1
        if dropped:
            with self._lock:
                self._dropped_count += dropped
            log.warning("Detection queue full; dropped %d rows", dropped)
        return accepted

    def flush(self, timeout: float = 10.0) -> bool:
        """Block until all currently queued rows have been committed."""
        if self._closed:
            return True
        self._flush_done.clear()
        self._flush_event.set()
        return self._flush_done.wait(timeout)

    def close(self, timeout: float = 10.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout)

    def _commit(self, batch: list[tuple[Any, ...]]) -> None:
        if not batch:
            return
        try:
            self._repo.insert_batch(batch)
            with self._lock:
                self._written_count += len(batch)
        except Exception:  # noqa: BLE001 - never crash background writer
            log.exception("Failed to write detection batch of %d rows", len(batch))
        finally:
            batch.clear()

    def _loop(self) -> None:
        batch: list[tuple[Any, ...]] = []
        last_flush = time.monotonic()

        while True:
            remaining = max(0.01, self._flush_interval_s - (time.monotonic() - last_flush))
            try:
                item = self._queue.get(timeout=remaining)
            except queue.Empty:
                item = None

            if item is not None:
                batch.append(item)
                # Drain any immediately available items up to batch_size
                while len(batch) < self._batch_size:
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._stop_event.set()
                        break
                    batch.append(nxt)
            elif self._stop_event.is_set() and self._queue.empty():
                if batch:
                    self._commit(batch)
                self._flush_done.set()
                break

            now = time.monotonic()
            should_flush = (
                len(batch) >= self._batch_size
                or (batch and (now - last_flush) >= self._flush_interval_s)
                or self._flush_event.is_set()
                or self._stop_event.is_set()
            )
            if should_flush:
                if self._flush_event.is_set():
                    while True:
                        try:
                            nxt = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            self._stop_event.set()
                            break
                        batch.append(nxt)
                if batch:
                    self._commit(batch)
                last_flush = time.monotonic()
                if self._flush_event.is_set():
                    self._flush_event.clear()
                    self._flush_done.set()

            if self._stop_event.is_set() and self._queue.empty() and not batch:
                self._flush_done.set()
                break
