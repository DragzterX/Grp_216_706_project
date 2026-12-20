from __future__ import annotations

import logging
import os
import queue
import time
from collections import deque
from typing import Any

from app.core.models.types import Detection
from app.core.runtime.affinity import (
    affinity_info,
    apply_affinity,
    configure_worker_threads,
    core_count,
)
from app.core.runtime.protocol import (
    config_from_payload,
    detection_from_dict,
    detection_to_dict,
    model_from_payload,
)
from app.infra.security import (
    normalize_transport,
    opencv_rtsp_options,
    redact_rtsp_url,
)

log = logging.getLogger(__name__)


class StreamRuntime:
    def __init__(
        self,
        control_queue,
        result_queue,
        source: dict[str, Any],
        model_payload: dict[str, Any],
        cfg_payload: dict[str, Any],
        start_frame: int,
        mode: str,
        cores: list[int],
        pool_workers: int,
        slot_id: int,
        benchmark: dict[str, Any] | None = None,
        batch_channels: dict[str, Any] | None = None,
    ) -> None:
        self.control_queue = control_queue
        self.result_queue = result_queue
        self.source = dict(source)
        self.source_id = int(source.get("id", 0))
        self.source_name = str(source.get("name", ""))
        self.kind = str(source.get("kind") or "file").lower()
        self.is_rtsp = self.kind == "rtsp"
        self.path = str(source.get("path") or "")
        self.rtsp_url = str(source.get("url") or "")
        self.display_url = redact_rtsp_url(self.rtsp_url) if self.is_rtsp else self.path
        self.transport = normalize_transport(source.get("transport", "tcp"))
        self.max_reconnect_attempts = max(
            1, int(source.get("max_reconnect_attempts", 5))
        )
        self.reconnect_backoff_s = float(source.get("reconnect_backoff_s", 1.0))
        self.model = model_from_payload(model_payload)
        self.cfg = config_from_payload(cfg_payload)
        self.start_frame = max(0, int(start_frame))
        self.slot_id = int(slot_id)
        self.mode = mode if mode in ("isolated", "pooled", "batched") else "isolated"
        self.batch_channels = dict(batch_channels) if batch_channels else None
        self.core_indices = [int(core) for core in (cores or [0])]
        self.pool_workers = max(1, int(pool_workers or 1))
        self.controller_core = self.core_indices[0]
        self.benchmark = dict(benchmark or {})
        self.is_benchmark = bool(self.benchmark)
        self.benchmark_frames = max(1, int(self.benchmark.get("frames", 60)))
        self.benchmark_warmup = max(0, int(self.benchmark.get("warmup", 5)))

        self.cv2 = None
        self.draw = None
        self.tracker = None
        self.executor = None
        self._tracker_cls = None

        self.capture = None
        self.media: dict[str, Any] = {}
        self.source_fps = 25.0
        self.total_frames = 0
        self.width = 0
        self.height = 0

        self._stop = False
        self._paused = False
        self._loop = bool(self.cfg.loop)
        self._seek: int | None = None
        self._exec_request: dict[str, Any] | None = None
        self._capture_done = False
        self._frame_index = self.start_frame
        self._processed = 0
        self._skipped = 0
        self._generation = 0
        self._order: deque[int] = deque()
        self._pending: dict[int, dict[str, Any]] = {}
        self._frames: dict[int, tuple[Any, float, float]] = {}
        self._seen: dict[int, str] = {}
        self._counts: dict[str, int] = {}
        self._infer_ema = 0.0
        self._latency_ema = 0.0
        self._analysis_ema = 0.0
        self._last_finalize_ts = 0.0
        self._last_emit = 0.0
        self._last_stats = 0.0
        self._clock_origin = time.perf_counter()
        self._clock_base = 0
        self._execution: dict[str, Any] = {}
        self._max_in_flight = 1
        self._bench_start = 0.0
        self._bench_processed = 0
        self._bench_infer_total = 0.0
        self._bench_latency_total = 0.0
        self._bench_done = False
        self._bench_sent = False

    def run(self) -> None:
        configure_worker_threads()
        import cv2

        from app.core.runtime import draw
        from app.core.runtime.executor import BatchedExecutor, LocalExecutor, PoolExecutor
        from app.core.tracking.byte_tracker import ByteTracker

        self.cv2 = cv2
        self.draw = draw
        self._tracker_cls = ByteTracker
        self._LocalExecutor = LocalExecutor
        self._PoolExecutor = PoolExecutor
        self._BatchedExecutor = BatchedExecutor
        cv2.setNumThreads(max(1, int(self.cfg.cpu_threads or 1)))

        try:
            if not self._open_capture():
                return
            self.tracker = self._tracker_cls(frame_rate=int(round(self.source_fps)))
            self._create_executor()
            if self.is_benchmark:
                self._prepare_benchmark()
            self._main_loop()
        except Exception as exc:  # noqa: BLE001
            log.exception("Stream pipeline failed")
            self._send(
                {
                    "type": "failed",
                    "source_id": self.source_id,
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            self._shutdown()

    def _open_rtsp_capture(self):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opencv_rtsp_options(self.transport)
        capture = self.cv2.VideoCapture(self.rtsp_url, self.cv2.CAP_FFMPEG)
        if not capture.isOpened():
            capture.release()
            capture = self.cv2.VideoCapture(self.rtsp_url)
        if capture.isOpened():
            try:
                capture.set(self.cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:  # noqa: BLE001
                pass
        return capture

    def _open_capture(self) -> bool:
        if self.is_rtsp:
            capture = self._open_rtsp_capture()
            if not capture.isOpened():
                self._send(
                    {
                        "type": "failed",
                        "source_id": self.source_id,
                        "message": f"Cannot open RTSP stream:\n{self.display_url}",
                    }
                )
                return False
        else:
            capture = self.cv2.VideoCapture(self.path)
            if not capture.isOpened():
                self._send(
                    {
                        "type": "failed",
                        "source_id": self.source_id,
                        "message": f"Cannot open video file:\n{self.path}",
                    }
                )
                return False
        self.capture = capture
        fps = float(capture.get(self.cv2.CAP_PROP_FPS) or 0.0)
        if not (1.0 <= fps <= 240.0):
            fps = 25.0
        self.source_fps = fps
        self.total_frames = 0 if self.is_rtsp else int(
            capture.get(self.cv2.CAP_PROP_FRAME_COUNT) or 0
        )
        self.width = int(capture.get(self.cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(capture.get(self.cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        location_name = (
            self.display_url if self.is_rtsp else os.path.basename(self.path)
        )
        self.media = {
            "name": self.source_name or location_name,
            "path": self.display_url,
            "kind": self.kind,
            "transport": self.transport if self.is_rtsp else None,
            "fps": fps,
            "total_frames": self.total_frames,
            "width": self.width,
            "height": self.height,
            "duration_s": (self.total_frames / fps) if self.total_frames else 0.0,
            "model": self.model.label,
            "slot": self.slot_id,
            "source_id": self.source_id,
        }
        self._send({"type": "media", "info": self.media})

        if self.is_rtsp:
            self._frame_index = 0
        else:
            start = self.start_frame
            if self.total_frames:
                start = min(start, max(0, self.total_frames - 1))
            if start > 0:
                capture.set(self.cv2.CAP_PROP_POS_FRAMES, start)
            self._frame_index = start
        return True

    def _reconnect_rtsp(self) -> bool:
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:  # noqa: BLE001
                pass
            self.capture = None

        for attempt in range(1, self.max_reconnect_attempts + 1):
            if self._stop:
                return False
            delay = min(15.0, self.reconnect_backoff_s * (2 ** (attempt - 1)))
            self._send(
                {
                    "type": "status",
                    "source_id": self.source_id,
                    "message": (
                        f"RTSP lost ({self.source_name or self.display_url}); "
                        f"reconnecting ({attempt}/{self.max_reconnect_attempts}) "
                        f"in {delay:.0f}s..."
                    ),
                }
            )
            deadline = time.monotonic() + delay
            while time.monotonic() < deadline:
                self._drain_controls()
                if self._stop:
                    return False
                time.sleep(0.1)

            capture = self._open_rtsp_capture()
            if capture.isOpened():
                self.capture = capture
                self._reset_clock()
                self._send(
                    {
                        "type": "status",
                        "source_id": self.source_id,
                        "message": f"Reconnected to {self.source_name or self.display_url}",
                    }
                )
                return True
            try:
                capture.release()
            except Exception:  # noqa: BLE001
                pass

        self._send(
            {
                "type": "failed",
                "source_id": self.source_id,
                "message": (
                    f"RTSP stream disconnected after {self.max_reconnect_attempts} "
                    f"reconnect attempts:\n{self.display_url}"
                ),
            }
        )
        return False

    def _create_executor(self) -> None:
        self._close_executor()
        if self.mode == "pooled":
            workers = max(1, min(self.pool_workers, len(self.core_indices)))
            worker_cores = [
                [self.core_indices[index % len(self.core_indices)]] for index in range(workers)
            ]
            frame_shape = (max(1, self.height), max(1, self.width), 3)
            apply_affinity(list(range(core_count())))
            executor = self._PoolExecutor(
                self.model, self.cfg, worker_cores, frame_shape
            )
            executor.start()
            apply_affinity([self.controller_core])
            self.executor = executor
            self._max_in_flight = max(2, executor.max_in_flight)
            self._execution = {
                **executor.info(),
                "mode": self.mode,
                "cores": self.core_indices,
                "pool_workers": workers,
                "controller_core": self.controller_core,
                "controller_pid": os.getpid(),
                "controller_affinity": affinity_info([self.controller_core]),
            }
        elif self.mode == "batched":
            if not self.batch_channels:
                raise RuntimeError(
                    "Batched mode requires a running BatchedServerHandle client slot"
                )
            apply_affinity([self.controller_core])
            executor = self._BatchedExecutor(
                self.batch_channels["request_queue"],
                self.batch_channels["response_queue"],
                self.batch_channels["client_id"],
                self.batch_channels.get("server_info"),
            )
            executor.start()
            self.executor = executor
            self._max_in_flight = max(2, executor.max_in_flight)
            self._execution = {
                **executor.info(),
                "mode": self.mode,
                "cores": self.core_indices[:1],
                "pool_workers": 1,
                "controller_core": self.controller_core,
                "controller_pid": os.getpid(),
                "controller_affinity": affinity_info([self.controller_core]),
            }
        else:
            apply_affinity([self.controller_core])
            executor = self._LocalExecutor(self.model, self.cfg)
            executor.start()
            self.executor = executor
            self._max_in_flight = 1
            self._execution = {
                **executor.info(),
                "mode": self.mode,
                "cores": self.core_indices[:1],
                "pool_workers": 1,
                "controller_core": self.controller_core,
                "controller_pid": os.getpid(),
                "controller_affinity": affinity_info([self.controller_core]),
            }
        self._send({"type": "execution", "info": self._execution})

    def _close_executor(self) -> None:
        if self.executor is not None:
            try:
                self.executor.close()
            except Exception:  # noqa: BLE001
                log.exception("Could not close executor")
            self.executor = None

    def _main_loop(self) -> None:
        self._reset_clock()
        while not self._stop:
            self._drain_controls()
            if self._stop:
                break
            if self._exec_request is not None:
                self._switch_execution()
                continue
            if self._apply_pending_seek():
                continue
            if self._paused:
                self._collect_pool()
                time.sleep(0.01)
                continue
            if self.mode == "isolated":
                if not self._step_local():
                    break
            else:
                if not self._step_pooled():
                    break

    def _step_local(self) -> bool:
        if self._capture_done:
            if self._loop and not self.is_benchmark:
                self._restart_loop()
                return True
            return False
        ok, frame = self._read_frame()
        if not ok:
            if self.is_rtsp:
                if self._reconnect_rtsp():
                    return True
                return False
            self._capture_done = True
            if self._loop and not self.is_benchmark:
                self._restart_loop()
                return True
            return False
        self._frame_index += 1
        if not self._should_process():
            self._skipped += 1
            return True
        self._pace()
        submitted = time.perf_counter()
        detections, infer_ms = self.executor.detect(frame)
        self._finalize_local(frame, detections, infer_ms, submitted)
        if self.is_benchmark and self._bench_done:
            return False
        return True

    def _step_pooled(self) -> bool:
        if self._capture_done and not self._order:
            if self._loop and not self.is_benchmark:
                self._restart_loop()
                return True
            return False

        while len(self._order) < self._max_in_flight and not self._capture_done:
            ok, frame = self._read_frame()
            if not ok:
                if self.is_rtsp:
                    if self._reconnect_rtsp():
                        continue
                    return False
                self._capture_done = True
                break
            self._frame_index += 1
            if not self._should_process():
                self._skipped += 1
                continue
            self._pace()
            self._submit_frame(frame)
            if self.is_benchmark and self._bench_done:
                return False

        self._collect_pool()
        if self.is_benchmark and self._bench_done:
            return False
        if self._capture_done and not self._order:
            if self._loop and not self.is_benchmark:
                self._restart_loop()
                return True
            return False
        if not self._order:
            time.sleep(0.001)
        return True

    def _read_frame(self):
        ok, frame = self.capture.read()
        if not ok:
            return False, None
        if frame.ndim == 2:
            frame = self.cv2.cvtColor(frame, self.cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = self.cv2.cvtColor(frame, self.cv2.COLOR_BGRA2BGR)
        return True, frame

    def _should_process(self) -> bool:
        if self.is_benchmark:
            return True
        if str(self.cfg.playback_mode).lower() != "realtime":
            return True
        cap_rate = max(0.5, float(self.cfg.analysis_fps or 1.0))
        stride = max(1, int(round(self.source_fps / cap_rate)))
        return (self._frame_index - 1) % stride == 0

    def _pace(self) -> None:
        if self.is_benchmark or str(self.cfg.playback_mode).lower() != "realtime":
            return
        target = self._clock_origin + (
            self._frame_index - 1 - self._clock_base
        ) / self.source_fps
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(min(0.05, delay))

    def _submit_frame(self, frame) -> None:
        frame_id = self._frame_index
        display_frame = None
        scale = 1.0
        if not self.is_benchmark and self.draw is not None:
            display_frame, scale = self.draw.resize_for_display(
                frame, int(self.cfg.display_max_width or 1280)
            )
        submitted = time.perf_counter()
        self.executor.submit(frame_id, frame, self._generation)
        self._order.append(frame_id)
        self._frames[frame_id] = (display_frame, scale, submitted)
        if self.is_benchmark and self._bench_start <= 0:
            self._bench_start = submitted

    def _collect_pool(self) -> None:
        if self.executor is None:
            return
        for message in self.executor.poll():
            if int(message.get("generation", -1)) != self._generation:
                continue
            frame_id = int(message.get("frame_id", 0))
            self._pending[frame_id] = message
        while self._order and self._order[0] in self._pending:
            frame_id = self._order.popleft()
            message = self._pending.pop(frame_id)
            entry = self._frames.pop(frame_id, None)
            if message.get("type") == "task_error":
                if self.is_benchmark:
                    raise RuntimeError(message.get("message", "Inference task failed"))
                self._skipped += 1
                continue
            detections = [
                detection_from_dict(payload)
                for payload in (message.get("detections") or [])
            ]
            infer_ms = float(message.get("infer_ms", 0.0))
            submitted = entry[2] if entry is not None else time.perf_counter()
            latency_ms = (time.perf_counter() - submitted) * 1000.0
            if self.is_benchmark:
                self._record_benchmark_frame(detections, infer_ms, latency_ms)
            elif entry is not None:
                self._finalize_frame(
                    entry[0], entry[1], detections, infer_ms, latency_ms
                )

    def _finalize_local(
        self,
        frame,
        detections: list[Detection],
        infer_ms: float,
        submitted: float | None = None,
    ) -> None:
        if submitted is None:
            submitted = time.perf_counter()
        display_frame, scale = (None, 1.0)
        if not self.is_benchmark:
            display_frame, scale = self.draw.resize_for_display(
                frame, int(self.cfg.display_max_width or 1280)
            )
        latency_ms = (time.perf_counter() - submitted) * 1000.0
        if self.is_benchmark:
            self._record_benchmark_frame(detections, infer_ms, latency_ms)
        else:
            self._finalize_frame(display_frame, scale, detections, infer_ms, latency_ms)

    def _finalize_frame(
        self,
        display_frame,
        scale: float,
        detections: list[Detection],
        infer_ms: float,
        latency_ms: float,
    ) -> None:
        tracked = self.tracker.update(detections)
        self._processed += 1
        for detection in tracked:
            if (
                detection.track_id is not None
                and detection.track_id not in self._seen
            ):
                self._seen[detection.track_id] = detection.class_name
                self._counts[detection.class_name] = (
                    self._counts.get(detection.class_name, 0) + 1
                )

        now = time.perf_counter()
        self._update_metrics(infer_ms, latency_ms, now)
        stats = self._stats(tracked, infer_ms, latency_ms, now)
        display_cap = 30.0
        if now - self._last_emit >= 1.0 / display_cap:
            self._last_emit = now
            annotated = self.draw.annotate(display_frame, tracked, scale)
            payload = self.draw.encode_jpeg(annotated)
            if payload:
                self._send(
                    {
                        "type": "frame",
                        "jpeg": payload,
                        "detections": [detection_to_dict(det) for det in tracked],
                        "stats": stats,
                    }
                )
                self._send(
                    {
                        "type": "progress",
                        "frame": int(self._frame_index),
                        "seconds": float(self._frame_index / self.source_fps),
                        "source_id": self.source_id,
                        "slot": self.slot_id,
                    }
                )

    def _record_benchmark_frame(
        self, detections: list[Detection], infer_ms: float, latency_ms: float
    ) -> None:
        self._bench_processed += 1
        self._bench_infer_total += infer_ms
        self._bench_latency_total += latency_ms
        self._processed += 1
        self._update_metrics(infer_ms, latency_ms, time.perf_counter())
        if self._bench_processed % 10 == 0:
            self._send(
                {
                    "type": "benchmark_progress",
                    "processed": self._bench_processed,
                    "frames": self.benchmark_frames,
                    "source_id": self.source_id,
                    "slot": self.slot_id,
                }
            )
        if self._bench_processed >= self.benchmark_frames:
            self._finish_benchmark()

    def _update_metrics(self, infer_ms: float, latency_ms: float, now: float) -> None:
        if self._infer_ema == 0.0:
            self._infer_ema = infer_ms
        else:
            self._infer_ema = self._infer_ema * 0.85 + infer_ms * 0.15
        if self._latency_ema == 0.0:
            self._latency_ema = latency_ms
        else:
            self._latency_ema = self._latency_ema * 0.85 + latency_ms * 0.15
        if self._last_finalize_ts:
            instant = 1.0 / max(1e-6, now - self._last_finalize_ts)
            if self._analysis_ema == 0.0:
                self._analysis_ema = instant
            else:
                self._analysis_ema = self._analysis_ema * 0.85 + instant * 0.15
        self._last_finalize_ts = now

    def _stats(
        self,
        detections: list[Detection],
        infer_ms: float,
        latency_ms: float,
        now: float,
    ) -> dict[str, Any]:
        return {
            "frame_index": int(self._frame_index),
            "total_frames": int(self.total_frames),
            "source_fps": float(self.source_fps),
            "analysis_fps": float(self._analysis_ema),
            "infer_ms": float(self._infer_ema),
            "latency_ms": float(self._latency_ema),
            "processed": int(self._processed),
            "skipped": int(self._skipped),
            "unique_total": len(self._seen),
            "class_counts": dict(self._counts),
            "model": self._execution.get("describe", self.model.label),
            "model_id": self.model.id,
            "mode": self.mode,
            "execution": self._execution,
            "source_name": self.source_name or os.path.basename(self.path),
            "detecting": True,
            "slot": int(self.slot_id),
            "source_id": int(self.source_id),
            "controller_pid": os.getpid(),
            "controller_core": int(self.controller_core),
            "worker_pids": self._execution.get("pids", []),
            "queue_depth": len(self._order),
            "pending_results": len(self._pending),
            "current_detections": len(detections),
            "batch_size": int(getattr(self.executor, "last_batch_size", 1)),
            "queue_wait_ms": float(getattr(self.executor, "last_queue_wait_ms", 0.0)),
        }

    def _drain_controls(self) -> None:
        while True:
            try:
                message = self.control_queue.get_nowait()
            except queue.Empty:
                return
            except (EOFError, OSError):
                self._stop = True
                return
            command = message.get("cmd")
            if command == "stop":
                self._stop = True
            elif command == "pause":
                self._paused = True
            elif command == "resume":
                self._paused = False
            elif command == "loop":
                self._loop = bool(message.get("value", False))
            elif command == "seek":
                self._seek = max(0, int(message.get("frame", 0)))
            elif command == "set_execution":
                self._exec_request = {
                    "mode": message.get("mode", self.mode),
                    "cores": message.get("cores", self.core_indices),
                    "pool_workers": message.get("pool_workers", self.pool_workers),
                }

    def _switch_execution(self) -> None:
        request = self._exec_request or {}
        self._exec_request = None
        new_mode = request.get("mode", self.mode)
        if new_mode not in ("isolated", "pooled", "batched"):
            return
        new_cores = [int(core) for core in (request.get("cores") or self.core_indices)]
        if not new_cores:
            new_cores = self.core_indices
        new_workers = max(1, int(request.get("pool_workers", self.pool_workers) or 1))
        if new_mode in ("isolated", "batched"):
            new_cores = new_cores[:1]
            new_workers = 1

        self._drain_in_flight(60.0)
        self._close_executor()
        self.mode = new_mode
        self.core_indices = new_cores
        self.pool_workers = new_workers
        self.controller_core = new_cores[0]
        try:
            self._create_executor()
        except Exception as exc:  # noqa: BLE001
            log.exception("Execution switch failed")
            self._send(
                {
                    "type": "status",
                    "source_id": self.source_id,
                    "message": f"Execution switch failed: {exc}",
                }
            )
            self.mode = "isolated"
            self.core_indices = [self.controller_core]
            self.pool_workers = 1
            self._create_executor()
        self._generation += 1
        self._send(
            {
                "type": "status",
                "source_id": self.source_id,
                "message": (
                    f"Execution set to {self.mode} on cores "
                    f"{', '.join(str(core) for core in self.core_indices)}"
                ),
            }
        )

    def _drain_in_flight(self, timeout: float) -> None:
        if self.mode not in ("pooled", "batched") or self.executor is None:
            return
        deadline = time.monotonic() + timeout
        while (self._order or self._pending) and time.monotonic() < deadline:
            self._collect_pool()
            if self._order and not self._pending:
                time.sleep(0.01)
        self._order.clear()
        self._pending.clear()
        self._frames.clear()

    def _apply_pending_seek(self) -> bool:
        if self._seek is None:
            return False
        target = self._seek
        self._seek = None
        if self.is_rtsp or self.capture is None:
            return True
        if self.total_frames:
            target = max(0, min(int(target), self.total_frames - 1))
        self.capture.set(self.cv2.CAP_PROP_POS_FRAMES, target)
        self._frame_index = target
        self._capture_done = False
        self._reset_session()
        self._reset_clock()
        if self._paused:
            self._preview_one()
        return True

    def _preview_one(self) -> None:
        ok, frame = self._read_frame()
        if not ok:
            return
        self._frame_index += 1
        if self.mode == "isolated":
            submitted = time.perf_counter()
            detections, infer_ms = self.executor.detect(frame)
            self._finalize_local(frame, detections, infer_ms, submitted)
            return
        self._submit_frame(frame)
        deadline = time.monotonic() + 60.0
        while self._order and time.monotonic() < deadline:
            self._collect_pool()
            if self._order:
                time.sleep(0.01)

    def _reset_session(self) -> None:
        self._generation += 1
        self._order.clear()
        self._pending.clear()
        self._frames.clear()
        self._seen.clear()
        self._counts.clear()
        self._processed = 0
        self._skipped = 0
        self._infer_ema = 0.0
        self._latency_ema = 0.0
        self._analysis_ema = 0.0
        self._last_finalize_ts = 0.0
        self._last_emit = 0.0
        if self.tracker is not None:
            self.tracker.reset()

    def _reset_clock(self) -> None:
        self._clock_origin = time.perf_counter()
        self._clock_base = self._frame_index

    def _restart_loop(self) -> None:
        self.capture.set(self.cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_index = 0
        self._capture_done = False
        self._reset_session()
        self._reset_clock()

    def _prepare_benchmark(self) -> None:
        start = int(self.benchmark.get("start_frame", self.start_frame) or 0)
        if self.total_frames:
            start = max(0, min(start, self.total_frames - 1))
        self.start_frame = start
        self._frame_index = start
        self.capture.set(self.cv2.CAP_PROP_POS_FRAMES, start)
        self._run_warmup()
        self.capture.set(self.cv2.CAP_PROP_POS_FRAMES, start)
        self._frame_index = start
        self._reset_session()
        self._bench_start = time.perf_counter()
        self._send(
            {
                "type": "status",
                "source_id": self.source_id,
                "message": (
                    f"Benchmark: {self.benchmark_frames} frames, "
                    f"{self.mode}, {self.pool_workers} worker(s)"
                ),
            }
        )

    def _run_warmup(self) -> None:
        for index in range(self.benchmark_warmup):
            ok, frame = self._read_frame()
            if not ok:
                break
            if self.mode == "isolated":
                self.executor.detect(frame)
                continue
            frame_id = -(index + 1)
            self.executor.submit(frame_id, frame, self._generation)
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                messages = self.executor.poll()
                if any(int(msg.get("frame_id", 0)) == frame_id for msg in messages):
                    break
                time.sleep(0.005)

    def _finish_benchmark(self) -> None:
        if self._bench_done:
            return
        wall = max(1e-6, time.perf_counter() - self._bench_start)
        frames = max(1, self._bench_processed)
        payload = {
            "type": "benchmark_done",
            "source_id": self.source_id,
            "slot": self.slot_id,
            "source_name": self.source_name or os.path.basename(self.path),
            "model": self._execution.get("describe", self.model.label),
            "model_id": self.model.id,
            "mode": self.mode,
            "cores": list(self.core_indices),
            "pool_workers": int(self.pool_workers),
            "controller_core": int(self.controller_core),
            "controller_pid": os.getpid(),
            "worker_pids": self._execution.get("pids", []),
            "frames": int(self._bench_processed),
            "wall_time_s": float(wall),
            "throughput_fps": float(frames / wall),
            "avg_infer_ms": float(self._bench_infer_total / frames),
            "avg_latency_ms": float(self._bench_latency_total / frames),
            "source_fps": float(self.source_fps),
        }
        self._bench_done = True
        self._bench_sent = True
        self._send(payload)

    def _send(self, message: dict[str, Any]) -> None:
        try:
            self.result_queue.put(message)
        except Exception:  # noqa: BLE001
            log.debug("Could not send runtime message", exc_info=True)

    def _shutdown(self) -> None:
        self._close_executor()
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:  # noqa: BLE001
                pass
            self.capture = None
        self._send({"type": "finished", "source_id": self.source_id})


def stream_main(
    control_queue,
    result_queue,
    source: dict[str, Any],
    model_payload: dict[str, Any],
    cfg_payload: dict[str, Any],
    start_frame: int,
    mode: str,
    cores: list[int],
    pool_workers: int,
    slot_id: int,
    benchmark: dict[str, Any] | None = None,
    batch_channels: dict[str, Any] | None = None,
) -> None:
    configure_worker_threads()
    runtime = StreamRuntime(
        control_queue,
        result_queue,
        source,
        model_payload,
        cfg_payload,
        start_frame,
        mode,
        cores,
        pool_workers,
        slot_id,
        benchmark,
        batch_channels,
    )
    runtime.run()
