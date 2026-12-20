from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass

import psutil

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CoreInfo:
    index: int
    logical: tuple[int, ...]
    label: str

    @property
    def affinity(self) -> list[int]:
        return list(self.logical)


_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def configure_worker_threads() -> None:
    for key, value in _THREAD_ENV.items():
        os.environ[key] = value
    if sys.platform == "win32":
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")


def logical_cores() -> list[int]:
    count = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    return list(range(int(count)))


def topology() -> list[CoreInfo]:
    logical = logical_cores()
    physical = psutil.cpu_count(logical=False) or len(logical)
    grouped: list[CoreInfo] = []
    if physical and physical < len(logical):
        per_core = len(logical) / physical
        for index in range(physical):
            start = int(round(index * per_core))
            end = int(round((index + 1) * per_core))
            members = tuple(logical[start:end])
            if members:
                label = f"C{index} ({','.join(str(c) for c in members)})"
                grouped.append(CoreInfo(index=index, logical=members, label=label))
        if grouped:
            return grouped
    return [
        CoreInfo(index=index, logical=(core,), label=f"C{core}")
        for index, core in enumerate(logical)
    ]


def core_count() -> int:
    return len(topology())


def core_for_index(index: int) -> CoreInfo:
    cores = topology()
    if not cores:
        return CoreInfo(index=0, logical=(0,), label="C0")
    return cores[max(0, min(int(index), len(cores) - 1))]


def cores_for_indices(indices: list[int]) -> list[int]:
    cores = topology()
    selected: list[int] = []
    for value in indices:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= index < len(cores):
            selected.extend(cores[index].logical)
    return sorted(set(selected))


def apply_affinity(indices: list[int]) -> list[int]:
    targets = cores_for_indices(indices)
    if not targets:
        return []
    try:
        process = psutil.Process()
        process.cpu_affinity(targets)
        return targets
    except Exception:  # noqa: BLE001
        log.exception("Could not apply CPU affinity %s", targets)
        return []


def affinity_info(indices: list[int]) -> dict:
    requested = cores_for_indices(indices)
    applied: list[int] = []
    try:
        applied = [int(core) for core in psutil.Process().cpu_affinity()]
    except Exception:  # noqa: BLE001
        pass
    return {
        "requested": requested,
        "applied": applied,
        "pid": os.getpid(),
    }
