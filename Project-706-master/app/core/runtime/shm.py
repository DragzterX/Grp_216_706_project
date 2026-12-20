from __future__ import annotations

import logging
import multiprocessing as mp
import queue
from multiprocessing import shared_memory
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class SharedFramePool:
    def __init__(self, buffer_count: int, frame_bytes: int, ctx=None) -> None:
        self.count = max(1, int(buffer_count))
        self.frame_bytes = max(1, int(frame_bytes))
        self._ctx = ctx or mp.get_context("spawn")
        self._blocks = [
            shared_memory.SharedMemory(create=True, size=self.frame_bytes)
            for _ in range(self.count)
        ]
        self.names = [block.name for block in self._blocks]
        self._free = self._ctx.Queue()
        for index in range(self.count):
            self._free.put(index)

    def acquire(self, timeout: float | None = 30.0) -> int:
        try:
            return int(self._free.get(timeout=timeout))
        except queue.Empty:
            raise TimeoutError("Timed out waiting for a shared frame buffer")

    @property
    def free_queue(self):
        return self._free

    def release(self, index: int) -> None:
        self._free.put(int(index))

    def write(self, index: int, frame: np.ndarray) -> dict[str, Any]:
        size = int(frame.nbytes)
        if size > self.frame_bytes:
            raise ValueError(
                f"Frame needs {size} bytes but shared buffers hold {self.frame_bytes}"
            )
        view = np.ndarray(frame.shape, dtype=frame.dtype, buffer=self._blocks[index].buf)
        view[...] = frame
        return {"shape": list(frame.shape), "dtype": frame.dtype.name}

    def close(self) -> None:
        for block in self._blocks:
            try:
                block.close()
                block.unlink()
            except Exception:  # noqa: BLE001
                log.debug("Could not release shared memory block", exc_info=True)
        self._blocks = []
        try:
            self._free.close()
            self._free.join_thread()
        except Exception:  # noqa: BLE001
            pass


class SharedFrameReader:
    def __init__(self, names: list[str], frame_bytes: int) -> None:
        self.frame_bytes = int(frame_bytes)
        self._blocks = [shared_memory.SharedMemory(name=name) for name in names]

    def read(self, index: int, shape: list[int], dtype: str) -> np.ndarray:
        return np.ndarray(
            tuple(int(value) for value in shape),
            dtype=np.dtype(dtype),
            buffer=self._blocks[index].buf,
        )

    def close(self) -> None:
        for block in self._blocks:
            try:
                block.close()
            except Exception:  # noqa: BLE001
                pass
        self._blocks = []
