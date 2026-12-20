from __future__ import annotations

import logging
import queue
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

from app.infra.db.schema import migrate

log = logging.getLogger(__name__)


def _configure(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")


class _WriteJob:
    __slots__ = ("fn", "done", "result", "error")

    def __init__(self, fn: Callable[[sqlite3.Connection], Any]) -> None:
        self.fn = fn
        self.done = threading.Event()
        self.result: Any = None
        self.error: Exception | None = None


class Database:
    """SQLite access with a single writer thread and per-thread readers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self._local = threading.local()
        self._writer_connection = sqlite3.connect(str(self.path), check_same_thread=False)
        self._writer_connection.row_factory = sqlite3.Row
        _configure(self._writer_connection)
        migrate(self._writer_connection)

        self._jobs: queue.Queue[_WriteJob | None] = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._writer_loop, name="sqlite-writer", daemon=True)
        self._thread.start()

    def _writer_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                break
            try:
                job.result = job.fn(self._writer_connection)
                self._writer_connection.commit()
            except Exception as exc:  # noqa: BLE001 - propagate to caller
                job.error = exc
                try:
                    self._writer_connection.rollback()
                except Exception:  # noqa: BLE001
                    pass
            finally:
                job.done.set()

    def _reader(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(str(self.path))
            connection.row_factory = sqlite3.Row
            _configure(connection)
            self._local.connection = connection
        return connection

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return self._reader().execute(sql, params).fetchall()

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        return self._reader().execute(sql, params).fetchone()

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        def job(connection: sqlite3.Connection) -> int:
            cursor = connection.execute(sql, params)
            return int(cursor.lastrowid or 0)

        return self._run(job)

    def execute_many(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        def job(connection: sqlite3.Connection) -> None:
            connection.executemany(sql, rows)

        self._run(job)

    def _run(self, fn: Callable[[sqlite3.Connection], Any], timeout: float = 10.0) -> Any:
        if self._closed:
            raise RuntimeError("Database is closed")
        job = _WriteJob(fn)
        self._jobs.put(job)
        if not job.done.wait(timeout):
            raise TimeoutError("Database write timed out")
        if job.error is not None:
            raise job.error
        return job.result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._jobs.put(None)
        self._thread.join(timeout=5.0)
        try:
            self._writer_connection.close()
        except Exception:  # noqa: BLE001
            log.exception("Failed to close writer connection")
