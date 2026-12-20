"""Headless E1-E6 benchmark matrix runner for CSE706 Group 16.

Runs reproducible experiments covering:
    E1: Core scaling (CPU, 1 stream: isolated 1c vs pooled 2/4/6 workers)
    E2: Multi-stream concurrency (CPU, 1/2/4 streams: isolated vs pooled)
    E3: Runtime comparison (.pt vs .onnx, CPU & CUDA)
    E4: Architecture trade-off (YOLO26x vs RT-DETR-L, CUDA 640 & 1280 .pt)
    E5: GPU batching (N isolated GPU processes vs Mode C batched server)
    E6: Overhead isolation (SharedMemory vs Queue pickle; Profiler ON vs OFF)

Results are persisted to SQLite `benchmark_runs`, exported to CSV, plotted via
matplotlib, and summarized in `benchmark_report.md`.

Usage:
    python scripts/run_benchmarks.py --dry-run
    python scripts/run_benchmarks.py --experiments E1,E2,E3,E4,E5,E6 --frames 20
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.models.backends import create_backend  # noqa: E402
from app.core.models.registry import extract_model_metadata  # noqa: E402
from app.core.models.types import ModelInfo  # noqa: E402
from app.core.runtime.affinity import core_count  # noqa: E402
from app.core.runtime.batch_server import BatchedServerHandle  # noqa: E402
from app.core.runtime.executor import BatchedExecutor, PoolExecutor  # noqa: E402
from app.core.runtime.shm import SharedFramePool  # noqa: E402
from app.infra.config import AppConfig  # noqa: E402
from app.infra.db.connection import Database  # noqa: E402
from app.infra.db.repos import BenchmarkRepo  # noqa: E402
from app.infra.paths import DB_PATH, MODELS_DIR  # noqa: E402
from scripts.plot_benchmarks import generate_plots, load_runs_from_csv  # noqa: E402

SYNTHETIC_SAMPLES = {"sample1.mp4", "sample2.mp4"}


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def _query_gpu_vram_mb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if not out:
            return None
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _query_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        return out.splitlines()[0].strip() if out else "N/A"
    except Exception:
        return "N/A"


class _VramMonitor:
    """Polls total GPU memory used (MB) in a background thread."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.baseline_mb: float = 0.0
        self.peak_mb: float = 0.0

    def start(self) -> None:
        base = _query_gpu_vram_mb()
        self.baseline_mb = base if base is not None else 0.0
        self.peak_mb = self.baseline_mb
        if base is None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            val = _query_gpu_vram_mb()
            if val is not None and val > self.peak_mb:
                self.peak_mb = val
            self._stop.wait(self._interval)

    def stop(self) -> tuple[float, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        val = _query_gpu_vram_mb()
        if val is not None and val > self.peak_mb:
            self.peak_mb = val
        return self.peak_mb, max(0.0, self.peak_mb - self.baseline_mb)


def _load_model_info(path: Path) -> ModelInfo:
    meta = extract_model_metadata(path)
    return ModelInfo(
        id=0,
        name=path.stem,
        path=str(path.resolve()),
        format=path.suffix.lstrip(".").lower(),
        arch=meta.get("arch"),
        task=meta.get("task"),
        nc=int(meta.get("nc", 0)),
        names=meta.get("names", {}),
        imgsz=meta.get("imgsz", (640, 640)),
    )


def _load_frames(video_path: Path, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while len(frames) < max(1, count):
            ok, frame = cap.read()
            if not ok:
                if not frames:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No readable frames in video: {video_path}")
    return frames


def _gpu_stream_worker(
    model_payload: dict[str, Any],
    cfg_payload: dict[str, Any],
    video_path_str: str,
    warmup: int,
    frames: int,
    barrier,
    result_queue,
) -> None:
    """Isolated GPU stream process used by E5."""
    from app.core.runtime.protocol import config_from_payload, model_from_payload

    model = model_from_payload(model_payload)
    cfg = config_from_payload(cfg_payload)
    backend = create_backend(model, cfg)
    try:
        backend.load()
        data = _load_frames(Path(video_path_str), max(warmup, frames))
        for i in range(warmup):
            backend.detect([data[i % len(data)]])
        barrier.wait(timeout=120)
        latencies_ms: list[float] = []
        started = time.perf_counter()
        for i in range(frames):
            t0 = time.perf_counter()
            backend.detect([data[i % len(data)]])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        wall = time.perf_counter() - started
        result_queue.put({"ok": True, "wall_s": wall, "latencies_ms": latencies_ms})
    except Exception as exc:  # noqa: BLE001
        result_queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        backend.close()


def _cpu_stream_worker(
    model_payload: dict[str, Any],
    cfg_payload: dict[str, Any],
    video_path_str: str,
    warmup: int,
    frames: int,
    cores: list[int],
    barrier,
    result_queue,
) -> None:
    """Isolated CPU stream process used by E2."""
    from app.core.runtime.affinity import apply_affinity, configure_worker_threads
    from app.core.runtime.protocol import config_from_payload, model_from_payload

    configure_worker_threads()
    if cores:
        apply_affinity(cores)
    model = model_from_payload(model_payload)
    cfg = config_from_payload(cfg_payload)
    backend = create_backend(model, cfg)
    try:
        backend.load()
        data = _load_frames(Path(video_path_str), max(warmup, frames))
        for i in range(warmup):
            backend.detect([data[i % len(data)]])
        barrier.wait(timeout=120)
        latencies_ms: list[float] = []
        started = time.perf_counter()
        for i in range(frames):
            t0 = time.perf_counter()
            backend.detect([data[i % len(data)]])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        wall = time.perf_counter() - started
        result_queue.put({"ok": True, "wall_s": wall, "latencies_ms": latencies_ms})
    except Exception as exc:  # noqa: BLE001
        result_queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        backend.close()


def _ipc_queue_echo(in_q, out_q, count: int) -> None:
    for _ in range(count):
        frame = in_q.get()
        out_q.put(frame.shape)


def _ipc_shm_echo(names: list[str], frame_bytes: int, shape: tuple[int, int, int], task_q, free_q, out_q, count: int) -> None:
    from multiprocessing import shared_memory

    shms = [shared_memory.SharedMemory(name=n) for n in names]
    try:
        for _ in range(count):
            idx = task_q.get()
            buf = np.frombuffer(shms[idx].buf, dtype=np.uint8, count=frame_bytes).reshape(shape)
            out_shape = buf.shape
            del buf
            out_q.put(out_shape)
            free_q.put(idx)
    finally:
        for s in shms:
            s.close()


@dataclass
class BenchRecord:
    source_name: str
    model: str
    mode: str
    workers: int
    cores: list[int]
    frames: int
    repeats: int
    wall_time_s: float
    throughput_fps: float
    avg_infer_ms: float
    avg_latency_ms: float
    speedup: Optional[float]
    efficiency: Optional[float]
    config: dict[str, Any]


def _bench_single_local(
    model_info: ModelInfo,
    cfg: AppConfig,
    frames_data: list[np.ndarray],
    warmup: int,
    num_frames: int,
    cores: list[int] | None = None,
) -> tuple[float, float, float, float, float]:
    """Return (wall_s, fps, avg_infer_ms, p95_ms, peak_vram_mb)."""
    if cores and cfg.device == "cpu":
        from app.core.runtime.affinity import apply_affinity

        apply_affinity(cores)
    mon = _VramMonitor()
    if cfg.device == "cuda":
        mon.start()
    backend = create_backend(model_info, cfg)
    try:
        backend.load()
        for i in range(warmup):
            backend.detect([frames_data[i % len(frames_data)]])
        latencies: list[float] = []
        started = time.perf_counter()
        for i in range(num_frames):
            t0 = time.perf_counter()
            backend.detect([frames_data[i % len(frames_data)]])
            latencies.append((time.perf_counter() - t0) * 1000.0)
        wall = max(1e-9, time.perf_counter() - started)
    finally:
        backend.close()
        peak_vram, _ = mon.stop() if cfg.device == "cuda" else (0.0, 0.0)
    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    return wall, num_frames / wall, avg_ms, _percentile(latencies, 95), peak_vram


def _bench_pool(
    model_info: ModelInfo,
    cfg: AppConfig,
    frames_data: list[np.ndarray],
    worker_cores: list[list[int]],
    warmup: int,
    num_frames: int,
) -> tuple[float, float, float, float]:
    """Return (wall_s, fps, avg_infer_ms, avg_latency_ms)."""
    pool = PoolExecutor(
        model=model_info,
        cfg=cfg,
        worker_cores=worker_cores,
        frame_shape=frames_data[0].shape,
    )
    try:
        pool.start(timeout=180.0)
        # Warmup
        w_sent = 0
        w_done = 0
        while w_done < warmup:
            while w_sent < warmup and (w_sent - w_done) < pool.max_in_flight:
                pool.submit(w_sent, frames_data[w_sent % len(frames_data)], generation=0)
                w_sent += 1
            results = pool.poll()
            if results:
                w_done += len(results)
            else:
                time.sleep(0.005)

        infer_ms: list[float] = []
        lat_ms: list[float] = []
        submitted = 0
        received = 0
        send_ts: dict[int, float] = {}
        started = time.perf_counter()
        while received < num_frames:
            while submitted < num_frames and (submitted - received) < pool.max_in_flight:
                send_ts[submitted] = time.perf_counter()
                pool.submit(submitted, frames_data[submitted % len(frames_data)], generation=1)
                submitted += 1
            results = pool.poll()
            if not results:
                time.sleep(0.002)
                continue
            now = time.perf_counter()
            for res in results:
                fid = int(res.get("frame_id", received))
                received += 1
                inf = float(res.get("infer_ms", 0.0))
                infer_ms.append(inf)
                lat_ms.append((now - send_ts.pop(fid, now)) * 1000.0 if fid in send_ts else inf)
        wall = max(1e-9, time.perf_counter() - started)
    finally:
        pool.close()
    return (
        wall,
        num_frames / wall,
        float(np.mean(infer_ms)) if infer_ms else 0.0,
        float(np.mean(lat_ms)) if lat_ms else 0.0,
    )


def run_e1(
    video_path: Path,
    frames_data: list[np.ndarray],
    model_info: ModelInfo,
    num_frames: int,
    warmup: int,
    synthetic: bool,
) -> list[BenchRecord]:
    print("\n=== E1: Core Scaling (CPU) ===")
    records: list[BenchRecord] = []
    cfg = AppConfig(device="cpu", imgsz=640, conf=0.35, iou=0.45, execution_mode="isolated")
    all_cores = list(range(core_count()))

    # Baseline: isolated 1 core
    wall, fps, avg_ms, p95_ms, _ = _bench_single_local(
        model_info, cfg, frames_data, warmup, num_frames, cores=[all_cores[0]]
    )
    base_fps = fps
    print(f"  isolated 1w: {fps:.2f} FPS, avg={avg_ms:.1f} ms")
    records.append(
        BenchRecord(
            source_name=video_path.name,
            model=model_info.name,
            mode="isolated",
            workers=1,
            cores=[all_cores[0]],
            frames=num_frames,
            repeats=1,
            wall_time_s=wall,
            throughput_fps=fps,
            avg_infer_ms=avg_ms,
            avg_latency_ms=avg_ms,
            speedup=1.0,
            efficiency=1.0,
            config={
                "experiment": "E1",
                "device": "cpu",
                "format": model_info.format,
                "imgsz": 640,
                "p95_latency_ms": round(p95_ms, 2),
                "synthetic_video": synthetic,
            },
        )
    )

    for w in (2, 4, 6):
        if len(all_cores) < w:
            break
        worker_cores = [[all_cores[i]] for i in range(w)]
        pool_cfg = AppConfig(device="cpu", imgsz=640, conf=0.35, iou=0.45, execution_mode="pooled")
        wall, fps, avg_ms, avg_lat = _bench_pool(
            model_info, pool_cfg, frames_data, worker_cores, warmup=min(warmup, w), num_frames=num_frames
        )
        speedup = fps / base_fps if base_fps > 0 else 0.0
        eff = speedup / w
        print(f"  pooled   {w}w: {fps:.2f} FPS, speedup={speedup:.2f}x, eff={eff*100:.0f}%")
        records.append(
            BenchRecord(
                source_name=video_path.name,
                model=model_info.name,
                mode="pooled",
                workers=w,
                cores=[c[0] for c in worker_cores],
                frames=num_frames,
                repeats=1,
                wall_time_s=wall,
                throughput_fps=fps,
                avg_infer_ms=avg_ms,
                avg_latency_ms=avg_lat,
                speedup=round(speedup, 3),
                efficiency=round(eff, 3),
                config={
                    "experiment": "E1",
                    "device": "cpu",
                    "format": model_info.format,
                    "imgsz": 640,
                    "synthetic_video": synthetic,
                },
            )
        )
    return records


def run_e2(
    video_path: Path,
    frames_data: list[np.ndarray],
    model_info: ModelInfo,
    num_frames: int,
    warmup: int,
    synthetic: bool,
) -> list[BenchRecord]:
    from app.core.runtime.protocol import config_to_payload, model_to_payload

    print("\n=== E2: Multi-Stream Concurrency (CPU) ===")
    records: list[BenchRecord] = []
    ctx = mp.get_context("spawn")
    all_cores = list(range(core_count()))
    per_stream_frames = max(6, num_frames // 2)

    for streams in (1, 2, 4):
        # Isolated: N separate CPU processes
        cfg_iso = AppConfig(device="cpu", imgsz=640, conf=0.35, iou=0.45, execution_mode="isolated")
        barrier = ctx.Barrier(streams)
        res_q = ctx.Queue()
        procs: list[mp.Process] = []
        started_all = time.perf_counter()
        for i in range(streams):
            core_slice = [all_cores[i % len(all_cores)]]
            p = ctx.Process(
                target=_cpu_stream_worker,
                args=(
                    model_to_payload(model_info),
                    config_to_payload(cfg_iso),
                    str(video_path),
                    min(warmup, 3),
                    per_stream_frames,
                    core_slice,
                    barrier,
                    res_q,
                ),
                daemon=True,
            )
            p.start()
            procs.append(p)
        results = [res_q.get(timeout=180) for _ in range(streams)]
        for p in procs:
            p.join(timeout=10)
        ok_res = [r for r in results if r.get("ok")]
        if len(ok_res) == streams:
            wall = max(r["wall_s"] for r in ok_res)
            all_lat = [x for r in ok_res for x in r["latencies_ms"]]
            agg_fps = (streams * per_stream_frames) / max(1e-9, wall)
            avg_lat = float(np.mean(all_lat))
            print(f"  isolated {streams} stream(s): {agg_fps:.2f} agg FPS, avg_lat={avg_lat:.1f} ms")
            records.append(
                BenchRecord(
                    source_name=video_path.name,
                    model=model_info.name,
                    mode="isolated",
                    workers=streams,
                    cores=all_cores[:streams],
                    frames=streams * per_stream_frames,
                    repeats=1,
                    wall_time_s=wall,
                    throughput_fps=agg_fps,
                    avg_infer_ms=avg_lat,
                    avg_latency_ms=avg_lat,
                    speedup=None,
                    efficiency=None,
                    config={
                        "experiment": "E2",
                        "device": "cpu",
                        "streams": streams,
                        "p95_latency_ms": round(_percentile(all_lat, 95), 2),
                        "synthetic_video": synthetic,
                    },
                )
            )
        else:
            print(f"  isolated {streams} stream(s): FAILED ({results})")

        # Pooled: single shared worker pool serving N concurrent stream threads
        pool_workers = min(4, max(2, len(all_cores) // 2))
        worker_cores = [[all_cores[i]] for i in range(pool_workers)]
        cfg_pool = AppConfig(device="cpu", imgsz=640, conf=0.35, iou=0.45, execution_mode="pooled")
        wall, agg_fps, avg_ms, avg_lat = _bench_pool(
            model_info,
            cfg_pool,
            frames_data,
            worker_cores,
            warmup=min(warmup, 3),
            num_frames=streams * per_stream_frames,
        )
        print(f"  pooled({pool_workers}w) {streams} stream(s): {agg_fps:.2f} agg FPS, avg_lat={avg_lat:.1f} ms")
        records.append(
            BenchRecord(
                source_name=video_path.name,
                model=model_info.name,
                mode="pooled",
                workers=pool_workers,
                cores=[c[0] for c in worker_cores],
                frames=streams * per_stream_frames,
                repeats=1,
                wall_time_s=wall,
                throughput_fps=agg_fps,
                avg_infer_ms=avg_ms,
                avg_latency_ms=avg_lat,
                speedup=None,
                efficiency=None,
                config={
                    "experiment": "E2",
                    "device": "cpu",
                    "streams": streams,
                    "pool_workers": pool_workers,
                    "synthetic_video": synthetic,
                },
            )
        )
    return records


def run_e3(
    video_path: Path,
    frames_data: list[np.ndarray],
    models: dict[str, ModelInfo],
    num_frames: int,
    warmup: int,
    synthetic: bool,
) -> list[BenchRecord]:
    print("\n=== E3: Runtime Comparison (.pt vs .onnx, CPU & CUDA) ===")
    records: list[BenchRecord] = []
    for key in ("v5_pt", "v5_onnx", "v421_pt", "v421_onnx"):
        info = models.get(key)
        if info is None:
            continue
        for device in ("cpu", "cuda"):
            frames_here = num_frames if device == "cuda" else max(6, num_frames // 2)
            cfg = AppConfig(device=device, imgsz=640, conf=0.35, iou=0.45)
            wall, fps, avg_ms, p95_ms, peak_vram = _bench_single_local(
                info, cfg, frames_data, min(warmup, 5), frames_here
            )
            print(f"  {info.name:24s} {info.format:4s} {device:4s}: {fps:6.2f} FPS, avg={avg_ms:6.1f} ms")
            records.append(
                BenchRecord(
                    source_name=video_path.name,
                    model=info.name,
                    mode=f"{info.format}_{device}",
                    workers=1,
                    cores=[],
                    frames=frames_here,
                    repeats=1,
                    wall_time_s=wall,
                    throughput_fps=fps,
                    avg_infer_ms=avg_ms,
                    avg_latency_ms=avg_ms,
                    speedup=None,
                    efficiency=None,
                    config={
                        "experiment": "E3",
                        "device": device,
                        "format": info.format,
                        "imgsz": 640,
                        "p95_latency_ms": round(p95_ms, 2),
                        "peak_vram_mb": round(peak_vram, 1),
                        "synthetic_video": synthetic,
                    },
                )
            )
    return records


def run_e4(
    video_path: Path,
    frames_data: list[np.ndarray],
    models: dict[str, ModelInfo],
    num_frames: int,
    warmup: int,
    synthetic: bool,
) -> list[BenchRecord]:
    print("\n=== E4: Architecture Trade-off (YOLO26x vs RT-DETR-L, CUDA) ===")
    records: list[BenchRecord] = []
    cases = [
        ("v5_pt", "RT-DETR-L (.pt)", 640),
        ("v5_pt", "RT-DETR-L (.pt)", 1280),
        ("v421_pt", "YOLO26x (.pt)", 640),
        ("v421_pt", "YOLO26x (.pt)", 1280),
        ("v5_onnx", "RT-DETR-L (.onnx)", 640),
        ("v421_onnx", "YOLO26x (.onnx)", 640),
    ]
    for key, arch_label, imgsz in cases:
        info = models.get(key)
        if info is None:
            continue
        cfg = AppConfig(device="cuda", imgsz=imgsz, conf=0.35, iou=0.45)
        wall, fps, avg_ms, p95_ms, peak_vram = _bench_single_local(
            info, cfg, frames_data, warmup, num_frames
        )
        print(f"  {arch_label:20s} {imgsz:4d}px: {fps:6.2f} FPS, avg={avg_ms:6.1f} ms, p95={p95_ms:6.1f} ms")
        records.append(
            BenchRecord(
                source_name=video_path.name,
                model=info.name,
                mode=f"cuda_{imgsz}",
                workers=1,
                cores=[],
                frames=num_frames,
                repeats=1,
                wall_time_s=wall,
                throughput_fps=fps,
                avg_infer_ms=avg_ms,
                avg_latency_ms=avg_ms,
                speedup=None,
                efficiency=None,
                config={
                    "experiment": "E4",
                    "device": "cuda",
                    "format": info.format,
                    "arch": arch_label,
                    "imgsz": imgsz,
                    "p95_latency_ms": round(p95_ms, 2),
                    "peak_vram_mb": round(peak_vram, 1),
                    "synthetic_video": synthetic,
                },
            )
        )
    return records


def run_e5(
    video_path: Path,
    frames_data: list[np.ndarray],
    model_info: ModelInfo,
    num_frames: int,
    warmup: int,
    synthetic: bool,
) -> list[BenchRecord]:
    from app.core.runtime.protocol import config_to_payload, model_to_payload

    print("\n=== E5: GPU Batching (N Isolated GPU vs Mode C Batched Server) ===")
    records: list[BenchRecord] = []
    ctx = mp.get_context("spawn")
    per_stream_frames = max(12, num_frames)

    for streams in (1, 2, 4):
        # 1) N isolated GPU processes
        cfg_iso = AppConfig(device="cuda", imgsz=640, conf=0.35, iou=0.45, execution_mode="isolated")
        mon = _VramMonitor()
        mon.start()
        barrier = ctx.Barrier(streams)
        res_q = ctx.Queue()
        procs: list[mp.Process] = []
        for _ in range(streams):
            p = ctx.Process(
                target=_gpu_stream_worker,
                args=(
                    model_to_payload(model_info),
                    config_to_payload(cfg_iso),
                    str(video_path),
                    min(warmup, 5),
                    per_stream_frames,
                    barrier,
                    res_q,
                ),
                daemon=True,
            )
            p.start()
            procs.append(p)
        results = [res_q.get(timeout=180) for _ in range(streams)]
        for p in procs:
            p.join(timeout=10)
        peak_vram, delta_vram = mon.stop()
        ok_res = [r for r in results if r.get("ok")]
        if len(ok_res) == streams:
            wall = max(r["wall_s"] for r in ok_res)
            all_lat = [x for r in ok_res for x in r["latencies_ms"]]
            agg_fps = (streams * per_stream_frames) / max(1e-9, wall)
            avg_lat = float(np.mean(all_lat))
            p95_lat = _percentile(all_lat, 95)
            print(
                f"  isolated_gpu {streams} stream(s): {agg_fps:6.2f} agg FPS, "
                f"p95={p95_lat:5.1f} ms, delta_VRAM={delta_vram:6.0f} MB"
            )
            records.append(
                BenchRecord(
                    source_name=video_path.name,
                    model=model_info.name,
                    mode="isolated_gpu",
                    workers=streams,
                    cores=[],
                    frames=streams * per_stream_frames,
                    repeats=1,
                    wall_time_s=wall,
                    throughput_fps=agg_fps,
                    avg_infer_ms=avg_lat,
                    avg_latency_ms=avg_lat,
                    speedup=None,
                    efficiency=None,
                    config={
                        "experiment": "E5",
                        "device": "cuda",
                        "streams": streams,
                        "p95_latency_ms": round(p95_lat, 2),
                        "peak_vram_mb": round(delta_vram, 1),
                        "total_vram_mb": round(peak_vram, 1),
                        "synthetic_video": synthetic,
                    },
                )
            )
        else:
            print(f"  isolated_gpu {streams} stream(s): FAILED ({results})")

        # 2) Mode C dynamic GPU batched server
        cfg_batch = AppConfig(
            device="cuda",
            imgsz=640,
            conf=0.35,
            iou=0.45,
            execution_mode="batched",
            batch_max_size=8,
            batch_wait_ms=15.0,
        )
        mon = _VramMonitor()
        mon.start()
        handle = BatchedServerHandle(
            model=model_info,
            cfg=cfg_batch,
            max_batch_size=8,
            batch_wait_ms=15.0,
            ctx=ctx,
        )
        try:
            handle.start(timeout=180.0)
            channels = [handle.acquire_client() for _ in range(streams)]
            client_execs = [
                BatchedExecutor(
                    ch["request_queue"],
                    ch["response_queue"],
                    ch["client_id"],
                    ch["server_info"],
                )
                for ch in channels
            ]
            for ex in client_execs:
                ex.start()
            sync_barrier = threading.Barrier(streams)
            thread_results: list[dict[str, Any]] = [{} for _ in range(streams)]

            def _run_client(idx: int) -> None:
                ex = client_execs[idx]
                w_count = min(warmup, 4)
                for i in range(w_count):
                    ex.submit(i, frames_data[i % len(frames_data)], generation=0)
                    while not ex.poll():
                        time.sleep(0.002)
                sync_barrier.wait(timeout=60)
                lats: list[float] = []
                submitted = 0
                received = 0
                send_ts: dict[int, float] = {}
                t0 = time.perf_counter()
                while received < per_stream_frames:
                    if submitted < per_stream_frames and (submitted - received) < ex.max_in_flight:
                        send_ts[submitted] = time.perf_counter()
                        ex.submit(submitted, frames_data[submitted % len(frames_data)], generation=1)
                        submitted += 1
                    results = ex.poll()
                    if not results:
                        time.sleep(0.002)
                        continue
                    now = time.perf_counter()
                    for res in results:
                        fid = int(res.get("frame_id", received))
                        received += 1
                        lats.append(
                            (now - send_ts.pop(fid, now)) * 1000.0
                            if fid in send_ts
                            else float(res.get("infer_ms", 0.0))
                        )
                thread_results[idx] = {
                    "wall_s": time.perf_counter() - t0,
                    "latencies_ms": lats,
                }

            with ThreadPoolExecutor(max_workers=streams) as pool:
                futs = [pool.submit(_run_client, i) for i in range(streams)]
                for f in futs:
                    f.result(timeout=180)
        finally:
            handle.close()
            peak_vram, delta_vram = mon.stop()

        wall = max(r["wall_s"] for r in thread_results)
        all_lat = [x for r in thread_results for x in r["latencies_ms"]]
        agg_fps = (streams * per_stream_frames) / max(1e-9, wall)
        avg_lat = float(np.mean(all_lat))
        p95_lat = _percentile(all_lat, 95)
        print(
            f"  batched      {streams} stream(s): {agg_fps:6.2f} agg FPS, "
            f"p95={p95_lat:5.1f} ms, delta_VRAM={delta_vram:6.0f} MB"
        )
        records.append(
            BenchRecord(
                source_name=video_path.name,
                model=model_info.name,
                mode="batched",
                workers=1,
                cores=[],
                frames=streams * per_stream_frames,
                repeats=1,
                wall_time_s=wall,
                throughput_fps=agg_fps,
                avg_infer_ms=avg_lat,
                avg_latency_ms=avg_lat,
                speedup=None,
                efficiency=None,
                config={
                    "experiment": "E5",
                    "device": "cuda",
                    "streams": streams,
                    "p95_latency_ms": round(p95_lat, 2),
                    "peak_vram_mb": round(delta_vram, 1),
                    "total_vram_mb": round(peak_vram, 1),
                    "batch_max_size": 8,
                    "batch_wait_ms": 15.0,
                    "synthetic_video": synthetic,
                },
            )
        )
    return records


def bench_ipc_overhead(frame: np.ndarray, iterations: int = 80) -> tuple[dict[str, float], dict[str, float]]:
    """Measure Queue pickle vs SharedFramePool round-trip latency."""
    ctx = mp.get_context("spawn")
    # Queue pickle
    in_q, out_q = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=_ipc_queue_echo, args=(in_q, out_q, iterations), daemon=True)
    p.start()
    lats_q: list[float] = []
    t_all = time.perf_counter()
    for _ in range(iterations):
        t0 = time.perf_counter()
        in_q.put(frame)
        out_q.get()
        lats_q.append((time.perf_counter() - t0) * 1000.0)
    wall_q = time.perf_counter() - t_all
    p.join(timeout=5)

    # SharedMemory
    pool = SharedFramePool(2, frame.nbytes, ctx)
    task_q, out_shm_q = ctx.Queue(), ctx.Queue()
    p2 = ctx.Process(
        target=_ipc_shm_echo,
        args=(pool.names, frame.nbytes, frame.shape, task_q, pool.free_queue, out_shm_q, iterations),
        daemon=True,
    )
    p2.start()
    lats_s: list[float] = []
    t_all2 = time.perf_counter()
    try:
        for _ in range(iterations):
            t0 = time.perf_counter()
            idx = pool.acquire(timeout=5.0)
            pool.write(idx, frame)
            task_q.put(idx)
            out_shm_q.get()
            lats_s.append((time.perf_counter() - t0) * 1000.0)
        wall_s = time.perf_counter() - t_all2
    finally:
        p2.join(timeout=5)
        pool.close()

    return (
        {"wall_s": wall_q, "avg_ms": float(np.mean(lats_q)), "p95_ms": _percentile(lats_q, 95)},
        {"wall_s": wall_s, "avg_ms": float(np.mean(lats_s)), "p95_ms": _percentile(lats_s, 95)},
    )


def bench_profiler_overhead(iterations: int = 200) -> tuple[dict[str, float], dict[str, float]]:
    """Measure cost of telemetry polling ON vs OFF."""
    lats_off: list[float] = []
    t0 = time.perf_counter()
    for _ in range(iterations):
        s = time.perf_counter()
        _ = 1 + 1
        lats_off.append((time.perf_counter() - s) * 1000.0)
    wall_off = time.perf_counter() - t0

    lats_on: list[float] = []
    psutil.cpu_percent(interval=None)
    t1 = time.perf_counter()
    for _ in range(iterations):
        s = time.perf_counter()
        _ = psutil.cpu_percent(interval=None)
        _ = psutil.virtual_memory().percent
        _ = psutil.disk_io_counters()
        _ = psutil.net_io_counters()
        lats_on.append((time.perf_counter() - s) * 1000.0)
    wall_on = time.perf_counter() - t1
    return (
        {"wall_s": wall_off, "avg_ms": float(np.mean(lats_off))},
        {"wall_s": wall_on, "avg_ms": float(np.mean(lats_on))},
    )


def run_e6(frames_data: list[np.ndarray], video_path: Path, synthetic: bool) -> list[BenchRecord]:
    print("\n=== E6: Overhead Isolation (IPC & Profiler) ===")
    records: list[BenchRecord] = []
    q_stats, s_stats = bench_ipc_overhead(frames_data[0], iterations=80)
    print(f"  IPC Queue pickle : avg={q_stats['avg_ms']:.3f} ms, p95={q_stats['p95_ms']:.3f} ms")
    print(f"  IPC SharedMemory : avg={s_stats['avg_ms']:.3f} ms, p95={s_stats['p95_ms']:.3f} ms")
    for mode, label, st in (
        ("queue_pickle", "Queue (pickle)", q_stats),
        ("shared_memory", "SharedMemory", s_stats),
    ):
        records.append(
            BenchRecord(
                source_name=video_path.name,
                model="ipc",
                mode=mode,
                workers=1,
                cores=[],
                frames=80,
                repeats=1,
                wall_time_s=st["wall_s"],
                throughput_fps=80 / max(1e-9, st["wall_s"]),
                avg_infer_ms=st["avg_ms"],
                avg_latency_ms=st["avg_ms"],
                speedup=None,
                efficiency=None,
                config={
                    "experiment": "E6",
                    "subtest": "ipc",
                    "label": label,
                    "p95_latency_ms": round(st["p95_ms"], 3),
                    "synthetic_video": synthetic,
                },
            )
        )

    off_st, on_st = bench_profiler_overhead(iterations=200)
    print(f"  Profiler OFF     : avg={off_st['avg_ms']:.4f} ms/iter")
    print(f"  Profiler ON      : avg={on_st['avg_ms']:.4f} ms/iter")
    for mode, label, st in (
        ("profiler_off", "Profiler OFF", off_st),
        ("profiler_on", "Profiler ON", on_st),
    ):
        records.append(
            BenchRecord(
                source_name=video_path.name,
                model="profiler",
                mode=mode,
                workers=1,
                cores=[],
                frames=200,
                repeats=1,
                wall_time_s=st["wall_s"],
                throughput_fps=200 / max(1e-9, st["wall_s"]),
                avg_infer_ms=st["avg_ms"],
                avg_latency_ms=st["avg_ms"],
                speedup=None,
                efficiency=None,
                config={
                    "experiment": "E6",
                    "subtest": "profiler",
                    "label": label,
                    "synthetic_video": synthetic,
                },
            )
        )
    return records


def _write_markdown_report(
    out_dir: Path,
    video_path: Path,
    synthetic: bool,
    rows: list[dict[str, Any]],
    plots: list[Path],
) -> Path:
    report_path = out_dir / "benchmark_report.md"
    lines = [
        "# CSE706 Group 16 — E1–E6 Benchmark Report",
        "",
        f"- **Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Hardware:** CPU `{platform.processor()}` ({psutil.cpu_count(logical=False)}C/{psutil.cpu_count(logical=True)}T), RAM `{psutil.virtual_memory().total / (1024**3):.1f} GB`, GPU `{_query_gpu_name()}`",
        f"- **Video:** `{video_path.name}`"
        + (" *(synthetic placeholder — re-run with real Bangladeshi traffic clips for final report!)*" if synthetic else ""),
        f"- **Rows:** `{len(rows)}`",
        "",
    ]
    for exp in ("E1", "E2", "E3", "E4", "E5", "E6"):
        sub = [r for r in rows if r["config"].get("experiment") == exp]
        if not sub:
            continue
        lines.extend(
            [
                f"## {exp}",
                "",
                "| Model | Mode | Workers | Frames | FPS | Avg Infer (ms) | Avg Lat (ms) | Speedup | Extra |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for r in sub:
            sp = f"{r['speedup']:.2f}x" if r["speedup"] is not None else "—"
            extra_parts = []
            cfg = r["config"]
            if "streams" in cfg:
                extra_parts.append(f"streams={cfg['streams']}")
            if "imgsz" in cfg:
                extra_parts.append(f"imgsz={cfg['imgsz']}")
            if "p95_latency_ms" in cfg:
                extra_parts.append(f"p95={cfg['p95_latency_ms']}ms")
            if cfg.get("peak_vram_mb"):
                extra_parts.append(f"vram={cfg['peak_vram_mb']}MB")
            lines.append(
                f"| `{r['model']}` | `{r['mode']}` | {r['workers']} | {r['frames']} | "
                f"{r['throughput_fps']:.2f} | {r['avg_infer_ms']:.2f} | {r['avg_latency_ms']:.2f} | "
                f"{sp} | {', '.join(extra_parts) or '—'} |"
            )
        lines.append("")

    if plots:
        lines.extend(["## Figures", ""])
        for p in plots:
            lines.append(f"- `{p.name}`")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _discover_models(models_dir: Path) -> dict[str, ModelInfo]:
    mapping = {
        "v5_pt": "rtdetr-l.pt",
        "v5_onnx": "rtdetr-l.onnx",
        "v421_pt": "yolo26x.pt",
        "v421_onnx": "yolo26x.onnx",
    }
    found: dict[str, ModelInfo] = {}
    for key, fname in mapping.items():
        path = models_dir / fname
        if path.exists():
            found[key] = _load_model_info(path)
    return found


def build_plan(experiments: list[str], models: dict[str, ModelInfo]) -> list[str]:
    plan: list[str] = []
    if "E1" in experiments:
        plan.append("E1: Core scaling (CPU, isolated 1w vs pooled 2/4/6w)")
    if "E2" in experiments:
        plan.append("E2: Multi-stream concurrency (CPU, 1/2/4 streams: isolated vs pooled)")
    if "E3" in experiments:
        plan.append(f"E3: Runtime comparison (.pt vs .onnx, CPU & CUDA) across {len(models)} models")
    if "E4" in experiments:
        plan.append("E4: Architecture trade-off (YOLO26x vs RT-DETR-L, CUDA 640 & 1280 .pt)")
    if "E5" in experiments:
        plan.append("E5: GPU batching (1/2/4 streams: N isolated GPU vs Mode C batched server)")
    if "E6" in experiments:
        plan.append("E6: Overhead isolation (SharedMemory vs Queue pickle; Profiler ON vs OFF)")
    return plan


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CSE706 E1-E6 headless benchmark matrix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--experiments",
        default="E1,E2,E3,E4,E5,E6",
        help="Comma-separated experiments to run (or 'all')",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=ROOT / "data" / "samples" / "sample1.mp4",
        help="Video file used for benchmark frames",
    )
    parser.add_argument("--frames", type=int, default=24, help="Measured frames per run")
    parser.add_argument("--warmup", type=int, default=4, help="Warmup frames before timing")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB path")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "reports" / "benchmarks",
        help="Directory for CSV, Markdown report, and PNG plots",
    )
    parser.add_argument("--no-db", action="store_true", help="Do not write rows to SQLite")
    parser.add_argument("--skip-plots", action="store_true", help="Skip matplotlib PNG generation")
    parser.add_argument("--dry-run", action="store_true", help="Print experiment plan and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(argv if argv is not None else sys.argv[1:]))
    raw_exps = args.experiments.strip().upper()
    experiments = (
        ["E1", "E2", "E3", "E4", "E5", "E6"]
        if raw_exps == "ALL"
        else [e.strip() for e in raw_exps.split(",") if e.strip()]
    )

    models = _discover_models(MODELS_DIR)
    plan = build_plan(experiments, models)
    print("BENCHMARK PLAN:")
    for item in plan:
        print(f"  - {item}")
    if args.dry_run:
        return 0

    video_path = args.video.resolve()
    if not video_path.exists():
        print(f"ERROR: video not found: {video_path}", file=sys.stderr)
        return 2
    synthetic = video_path.name.lower() in SYNTHETIC_SAMPLES
    if synthetic:
        print(f"NOTE: {video_path.name} is a synthetic sample clip; report will mark it clearly.")

    frames_data = _load_frames(video_path, max(args.frames, args.warmup, 2))
    print(f"VIDEO: {video_path.name} ({frames_data[0].shape[1]}x{frames_data[0].shape[0]}), loaded {len(frames_data)} frames")

    records: list[BenchRecord] = []
    primary_cpu_model = models.get("v5_onnx") or models.get("v5_pt") or next(iter(models.values()))
    primary_gpu_model = models.get("v5_pt") or models.get("v5_onnx") or next(iter(models.values()))

    if "E1" in experiments:
        records.extend(run_e1(video_path, frames_data, primary_cpu_model, args.frames, args.warmup, synthetic))
    if "E2" in experiments:
        records.extend(run_e2(video_path, frames_data, primary_cpu_model, args.frames, args.warmup, synthetic))
    if "E3" in experiments:
        records.extend(run_e3(video_path, frames_data, models, args.frames, args.warmup, synthetic))
    if "E4" in experiments:
        records.extend(run_e4(video_path, frames_data, models, args.frames, args.warmup, synthetic))
    if "E5" in experiments:
        records.extend(run_e5(video_path, frames_data, primary_gpu_model, args.frames, args.warmup, synthetic))
    if "E6" in experiments:
        records.extend(run_e6(frames_data, video_path, synthetic))

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_runs.csv"

    if not args.no_db:
        db = Database(args.db.resolve())
        try:
            repo = BenchmarkRepo(db)
            for rec in records:
                repo.add(
                    source_name=rec.source_name,
                    model=rec.model,
                    mode=rec.mode,
                    workers=rec.workers,
                    cores=rec.cores,
                    frames=rec.frames,
                    repeats=rec.repeats,
                    wall_time_s=rec.wall_time_s,
                    throughput_fps=rec.throughput_fps,
                    avg_infer_ms=rec.avg_infer_ms,
                    avg_latency_ms=rec.avg_latency_ms,
                    speedup=rec.speedup,
                    efficiency=rec.efficiency,
                    config=rec.config,
                )
            exported = repo.export_csv(csv_path)
            print(f"\nDB + CSV: saved {len(records)} runs to {args.db}; exported {exported} total rows -> {csv_path}")
        finally:
            db.close()
        rows_for_report = load_runs_from_csv(csv_path)
    else:
        rows_for_report = [
            {
                "model": r.model,
                "mode": r.mode,
                "workers": r.workers,
                "frames": r.frames,
                "throughput_fps": r.throughput_fps,
                "avg_infer_ms": r.avg_infer_ms,
                "avg_latency_ms": r.avg_latency_ms,
                "speedup": r.speedup,
                "config": r.config,
            }
            for r in records
        ]

    plots: list[Path] = []
    if not args.skip_plots:
        plots = generate_plots(rows_for_report, out_dir)
        for p in plots:
            print(f"PLOT: {p}")

    report_path = _write_markdown_report(out_dir, video_path, synthetic, rows_for_report, plots)
    print(f"REPORT: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
