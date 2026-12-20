from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QObject, QThread, pyqtSignal
from PyQt5.QtGui import QImage

from app.core.models.registry import ModelRegistry, ScanResult
from app.core.models.types import ModelInfo
from app.core.runtime.affinity import core_count, topology
from app.core.runtime.batch_server import BatchedServerHandle
from app.core.runtime.session import ProcessSession
from app.infra.config import AppConfig, ConfigStore
from app.infra.db.detection_writer import AsyncDetectionWriter
from app.infra.db.repos import BenchmarkRepo, DetectionsRepo, SourceRow, SourcesRepo
from app.infra.paths import VIDEO_EXTENSIONS
from app.infra.security import (
    build_rtsp_url,
    decrypt_secret,
    encrypt_secret,
    normalize_transport,
    validate_rtsp_url,
)

log = logging.getLogger(__name__)


class RegistryScanThread(QThread):
    finished_scan = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, registry: ModelRegistry, parent=None) -> None:
        super().__init__(parent)
        self._registry = registry

    def run(self) -> None:
        try:
            self.finished_scan.emit(self._registry.scan())
        except Exception as exc:  # noqa: BLE001
            log.exception("Model scan thread failed")
            self.failed.emit(str(exc))


@dataclass
class _Session:
    source: SourceRow
    slot: int
    worker: ProcessSession
    session_id: str
    state: str = "playing"


class AppController(QObject):
    sources_changed = pyqtSignal()
    models_changed = pyqtSignal()
    config_changed = pyqtSignal()
    media_ready = pyqtSignal(dict)
    frame_ready = pyqtSignal(QImage, list, dict)
    progress = pyqtSignal(int, float, dict)
    status_changed = pyqtSignal(str)
    failed = pyqtSignal(str)
    source_state = pyqtSignal(int, str)
    slots_changed = pyqtSignal()
    active_changed = pyqtSignal(int)
    session_finished = pyqtSignal(int)
    execution_changed = pyqtSignal(int, dict)
    benchmark_started = pyqtSignal(dict)
    benchmark_progress = pyqtSignal(dict)
    benchmark_done = pyqtSignal(dict)
    benchmark_failed = pyqtSignal(str)
    benchmark_stopped = pyqtSignal()

    MAX_SLOTS = 4

    def __init__(self, db, registry: ModelRegistry, store: ConfigStore) -> None:
        super().__init__()
        self.db = db
        self.registry = registry
        self._store = store
        self.cfg: AppConfig = store.load()
        self.sources_repo = SourcesRepo(db)
        self.benchmarks_repo = BenchmarkRepo(db)
        self.detections_repo = DetectionsRepo(db)
        self.detection_writer = AsyncDetectionWriter(self.detections_repo)

        self._sessions: dict[int, _Session] = {}
        self._active_id: Optional[int] = None
        self._retired: list[ProcessSession] = []
        self._scan_thread: Optional[RegistryScanThread] = None
        self._benchmark_worker: Optional[ProcessSession] = None
        self._benchmark_state: Optional[dict] = None
        self._batch_server: Optional[BatchedServerHandle] = None
        self._batch_clients: dict[int, int] = {}
        self._bench_batch_client_id: Optional[int] = None

    # ----- state -----------------------------------------------------------------
    @property
    def state(self) -> str:
        session = self.active_session
        return session.state if session is not None else "idle"

    @property
    def current_source(self) -> Optional[SourceRow]:
        session = self.active_session
        return session.source if session is not None else None

    @property
    def active_source_id(self) -> Optional[int]:
        return self._active_id

    @property
    def active_session(self) -> Optional[_Session]:
        if self._active_id is None:
            return None
        return self._sessions.get(self._active_id)

    @property
    def running_count(self) -> int:
        return len(self._sessions)

    def is_running(self, source_id: int) -> bool:
        return source_id in self._sessions

    def stream_state(self, source_id: int) -> str:
        session = self._sessions.get(source_id)
        return session.state if session is not None else "idle"

    def slot_assignments(self) -> list[tuple[int, SourceRow]]:
        return sorted(
            ((s.slot, s.source) for s in self._sessions.values()),
            key=lambda pair: pair[0],
        )

    def slot_of(self, source_id: int) -> Optional[int]:
        session = self._sessions.get(source_id)
        return session.slot if session is not None else None

    @property
    def benchmark_running(self) -> bool:
        return self._benchmark_worker is not None

    def available_cores(self) -> list[dict]:
        return [
            {"index": core.index, "label": core.label, "logical": list(core.logical)}
            for core in topology()
        ]

    def _running_cores(self, exclude_source_id: Optional[int] = None) -> set[int]:
        used: set[int] = set()
        for source_id, session in self._sessions.items():
            if source_id == exclude_source_id:
                continue
            info = session.worker.execution_info
            raw = info.get("cores") or session.source.cores
            used.update(int(core) for core in raw)
        return used

    def _auto_cores(self, mode: str, exclude_source_id: Optional[int] = None) -> list[int]:
        total = core_count()
        if total <= 0:
            return [0]
        free = [
            index
            for index in range(total)
            if index not in self._running_cores(exclude_source_id)
        ]
        if mode in ("isolated", "batched"):
            return [free[0] if free else 0]
        workers = int(self.cfg.pool_workers or 0)
        if workers <= 0:
            workers = max(2, min(total, total // 2 or 2))
        workers = max(1, min(workers, total))
        chosen = free[:workers]
        if len(chosen) < workers:
            chosen = list(range(workers))
        return chosen

    def _resolve_execution(self, source: SourceRow) -> tuple[str, list[int], int]:
        total = core_count()
        mode = (
            source.execution_mode
            if source.execution_mode in ("isolated", "pooled", "batched")
            else "isolated"
        )
        cores = [int(core) for core in source.cores if 0 <= int(core) < total]
        if not cores:
            if self.cfg.execution_mode in ("isolated", "pooled", "batched"):
                mode = self.cfg.execution_mode
            cores = self._auto_cores(mode, source.id)
        if mode in ("isolated", "batched"):
            cores = cores[:1] or [0]
            return mode, cores, 1
        workers = int(self.cfg.pool_workers or 0) or len(cores)
        workers = max(1, min(workers, len(cores)))
        return mode, cores, workers

    def _ensure_batch_server(self, model: ModelInfo) -> BatchedServerHandle:
        if self._batch_server is not None and self._batch_server.is_running:
            if self._batch_server.model_id == int(model.id):
                return self._batch_server
            if self._batch_server.active_clients > 0:
                raise RuntimeError(
                    "Batched GPU server is already running with a different model. "
                    "Stop active batched streams before changing models."
                )
            self._batch_server.close()
            self._batch_server = None
        handle = BatchedServerHandle(
            model,
            self.cfg,
            max_batch_size=self.cfg.batch_max_size,
            batch_wait_ms=self.cfg.batch_wait_ms,
        )
        handle.start()
        self._batch_server = handle
        return handle

    def _release_batch_client(self, source_id: int) -> None:
        client_id = self._batch_clients.pop(source_id, None)
        if client_id is not None and self._batch_server is not None:
            self._batch_server.release_client(client_id)

    def _release_bench_batch_client(self) -> None:
        if self._bench_batch_client_id is not None and self._batch_server is not None:
            self._batch_server.release_client(self._bench_batch_client_id)
        self._bench_batch_client_id = None

    def batch_server_info(self) -> dict:
        if self._batch_server is None or not self._batch_server.is_running:
            return {}
        return {
            **self._batch_server.info(),
            "active_clients": self._batch_server.active_clients,
        }

    def source_execution(self, source_id: int) -> dict:
        source = self.sources_repo.get(source_id)
        if source is None:
            return {}
        mode, cores, workers = self._resolve_execution(source)
        return {
            "mode": mode,
            "cores": cores,
            "pool_workers": workers,
        }

    def stream_execution(self, source_id: int) -> dict:
        session = self._sessions.get(source_id)
        if session is not None:
            info = session.worker.execution_info
            if info:
                return info
            return {
                "mode": session.source.execution_mode,
                "cores": list(session.source.cores),
                "pool_workers": 1,
            }
        return self.source_execution(source_id)

    def set_stream_execution(
        self,
        source_id: int,
        mode: str,
        cores: list[int],
        pool_workers: Optional[int] = None,
    ) -> bool:
        if mode not in ("isolated", "pooled", "batched"):
            return False
        source = self.sources_repo.get(source_id)
        if source is None:
            return False
        total = core_count()
        selected: list[int] = []
        for core in cores:
            try:
                value = int(core)
            except (TypeError, ValueError):
                continue
            if 0 <= value < total and value not in selected:
                selected.append(value)
        if not selected:
            selected = self._auto_cores(mode, source_id)
        if mode in ("isolated", "batched"):
            selected = selected[:1]
            workers = 1
        else:
            workers = int(pool_workers or self.cfg.pool_workers or 0) or len(selected)
            workers = max(1, min(workers, len(selected)))

        source.execution_mode = mode
        source.cores = selected
        self.sources_repo.set_execution(source_id, mode, selected)
        session = self._sessions.get(source_id)
        if session is not None:
            if mode == "batched" and source_id not in self._batch_clients:
                self.status_changed.emit(
                    "Saved Mode C (batched). Stop and restart this stream to attach "
                    "to the shared GPU batched server."
                )
                self.execution_changed.emit(
                    source_id,
                    {
                        "mode": mode,
                        "cores": selected,
                        "pool_workers": workers,
                        "restart_required": True,
                    },
                )
                return True
            session.source.execution_mode = mode
            session.source.cores = selected
            session.worker.set_execution(mode, selected, workers)
            self.status_changed.emit(
                f"Applying {mode} execution on core(s) "
                f"{', '.join(str(core) for core in selected)}..."
            )
            self.execution_changed.emit(
                source_id,
                {
                    "mode": mode,
                    "cores": selected,
                    "pool_workers": workers,
                    "pending": True,
                },
            )
        return True

    def list_benchmark_runs(self, limit: int = 50):
        return self.benchmarks_repo.list_runs(limit)

    def active_session_id(self) -> Optional[str]:
        session = self.active_session
        return session.session_id if session is not None else None

    def detection_count(
        self,
        *,
        session_id: Optional[str] = None,
        source_id: Optional[int] = None,
    ) -> int:
        return self.detections_repo.count(session_id=session_id, source_id=source_id)

    def export_detections(
        self,
        dest_path: str | Path,
        fmt: str = "csv",
        *,
        session_id: Optional[str] = None,
        source_id: Optional[int] = None,
    ) -> int:
        self.detection_writer.flush(timeout=10.0)
        if str(fmt).lower() == "json":
            return self.detections_repo.export_json(
                dest_path, session_id=session_id, source_id=source_id
            )
        return self.detections_repo.export_csv(
            dest_path, session_id=session_id, source_id=source_id
        )

    # ----- models ----------------------------------------------------------------
    def list_models(self) -> list[ModelInfo]:
        return self.registry.list_models()

    def default_model(self) -> Optional[ModelInfo]:
        model = self.registry.get(self.cfg.default_model_id) if self.cfg.default_model_id else None
        if model is not None and Path(model.path).exists():
            return model
        models = [m for m in self.registry.list_models() if Path(m.path).exists()]
        if not models:
            return None
        preferred = next((m for m in models if m.format.lower() == "pt"), models[0])
        return preferred

    def model_label(self) -> str:
        model = self.default_model()
        return model.label if model is not None else "no model registered"

    def ensure_default_model(self) -> bool:
        models = [m for m in self.registry.list_models() if Path(m.path).exists()]
        if not models:
            if self.cfg.default_model_id is not None:
                self.cfg.default_model_id = None
                self._store.save(self.cfg)
                return True
            return False
        valid_ids = {m.id for m in models}
        if self.cfg.default_model_id in valid_ids:
            return False
        preferred = next((m for m in models if m.format.lower() == "pt"), models[0])
        self.cfg.default_model_id = preferred.id
        self._store.save(self.cfg)
        return True

    def add_model_files(self, paths: list[str]) -> tuple[int, list[str]]:
        added = 0
        errors: list[str] = []
        for path in paths:
            try:
                if self.registry.register_file(path, force=True):
                    added += 1
            except Exception as exc:  # noqa: BLE001
                log.exception("Failed to register model %s", path)
                errors.append(f"{Path(path).name}: {exc}")
        if self.ensure_default_model():
            self.config_changed.emit()
        self.models_changed.emit()
        return added, errors

    def rescan_models(self) -> ScanResult:
        result = self.registry.scan()
        self._on_scan_done(result)
        return result

    def remove_model(self, model_id: int) -> None:
        self.registry.remove(model_id)
        if self.cfg.default_model_id == model_id:
            self.cfg.default_model_id = None
            self._store.save(self.cfg)
        self.ensure_default_model()
        self.models_changed.emit()
        self.config_changed.emit()

    def set_default_model(self, model_id: int) -> None:
        self.cfg.default_model_id = model_id
        self._store.save(self.cfg)
        self.models_changed.emit()
        self.config_changed.emit()

    def start_model_scan(self) -> None:
        if self._scan_thread is not None and self._scan_thread.isRunning():
            return
        self._scan_thread = RegistryScanThread(self.registry, parent=self)
        self._scan_thread.finished_scan.connect(self._on_scan_done)
        self._scan_thread.failed.connect(
            lambda message: self.failed.emit(f"Model scan failed: {message}")
        )
        self.status_changed.emit("Scanning model folders...")
        self._scan_thread.start()

    def scan_models_blocking(self) -> ScanResult:
        result = self.registry.scan()
        self._on_scan_done(result)
        return result

    def _on_scan_done(self, result: ScanResult) -> None:
        changed = self.ensure_default_model()
        self.models_changed.emit()
        if changed:
            self.config_changed.emit()
        self.status_changed.emit(f"Model scan complete: {result.summary()}")

    # ----- configuration -----------------------------------------------------------
    def apply_config(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._store.save(cfg)
        self.config_changed.emit()

    def set_playback_mode(self, mode: str) -> None:
        if mode not in ("realtime", "all"):
            return
        self.cfg.playback_mode = mode
        self._store.save(self.cfg)

    def set_loop(self, loop: bool) -> None:
        self.cfg.loop = bool(loop)
        self._store.save(self.cfg)
        for session in self._sessions.values():
            session.worker.set_loop(self.cfg.loop)

    # ----- sources -----------------------------------------------------------------
    def list_sources(self) -> list[SourceRow]:
        return self.sources_repo.list_sources()

    def first_source_id(self) -> Optional[int]:
        sources = self.sources_repo.list_sources()
        return sources[0].id if sources else None

    def add_files(self, paths: list[str]) -> list[int]:
        ids: list[int] = []
        for raw in paths:
            path = Path(raw).resolve()
            if not path.exists() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            ids.append(self.sources_repo.add_file(str(path)))
        if ids:
            self.sources_changed.emit()
        return ids

    def add_rtsp(
        self,
        *,
        name: str,
        url: str,
        username: str = "",
        password: str = "",
        transport: str = "tcp",
    ) -> int:
        ok, error = validate_rtsp_url(url)
        if not ok:
            raise ValueError(error)
        password_enc = encrypt_secret(password)
        source_id = self.sources_repo.add_rtsp(
            name=name,
            url=url,
            username=username or None,
            password_enc=password_enc,
            transport=normalize_transport(transport),
        )
        self.sources_changed.emit()
        return source_id

    def remove_source(self, source_id: int) -> None:
        if source_id in self._sessions:
            self.stop_stream(source_id, wait=True)
        self.sources_repo.delete(source_id)
        self.sources_changed.emit()

    # ----- streams -------------------------------------------------------------------
    def start_stream(self, source_id: int, start_frame: int = 0) -> bool:
        if source_id in self._sessions:
            self.set_active(source_id)
            return True

        source = self.sources_repo.get(source_id)
        if source is None:
            self.failed.emit("Source not found.")
            return False
        if source.kind not in ("file", "rtsp"):
            self.failed.emit(f"Unsupported source kind: {source.kind}")
            return False
        if source.kind == "file":
            if not source.path or not Path(source.path).exists():
                self.failed.emit(f"Video file not found:\n{source.path}")
                return False
            source_payload = {
                "id": source.id,
                "name": source.name,
                "kind": source.kind,
                "path": source.path,
            }
        else:
            if not source.url:
                self.failed.emit("RTSP source has no URL configured.")
                return False
            password = decrypt_secret(self.sources_repo.get_password_enc(source.id))
            auth_url = build_rtsp_url(source.url, source.username or "", password)
            source_payload = {
                "id": source.id,
                "name": source.name,
                "kind": source.kind,
                "url": auth_url,
                "transport": normalize_transport(source.transport),
            }

        free_slot = self._first_free_slot()
        if free_slot is None:
            self.failed.emit(
                f"All {self.MAX_SLOTS} stream slots are in use.\n\nStop a stream before starting another."
            )
            return False

        if not self.registry.list_models() and not (
            self._scan_thread is not None and self._scan_thread.isRunning()
        ):
            self.scan_models_blocking()

        model = self.default_model()
        if model is None:
            self.failed.emit(
                "No AI model registered.\n\nOpen Tools > Models and add a .pt or .onnx model."
            )
            return False

        mode, cores, pool_workers = self._resolve_execution(source)
        source.execution_mode = mode
        source.cores = cores
        self.sources_repo.set_execution(source.id, mode, cores)

        batch_channels = None
        if mode == "batched":
            try:
                server = self._ensure_batch_server(model)
                batch_channels = server.acquire_client()
                self._batch_clients[source.id] = int(batch_channels["client_id"])
            except Exception as exc:  # noqa: BLE001
                log.exception("Could not start batched GPU server")
                self.failed.emit(f"Batched GPU server failed:\n{exc}")
                return False

        worker = ProcessSession(
            source_payload,
            model,
            self.cfg,
            start_frame=start_frame,
            slot_id=free_slot,
            mode=mode,
            cores=cores,
            pool_workers=pool_workers,
            batch_channels=batch_channels,
        )

        worker.media_ready.connect(
            lambda info, w=worker: self._on_worker_media(w, info)
        )
        worker.frame_ready.connect(
            lambda image, detections, stats, w=worker: self._on_worker_frame(
                w, image, detections, stats
            )
        )
        worker.progress.connect(
            lambda frame, seconds, w=worker: self._on_worker_progress(w, frame, seconds)
        )
        worker.status_changed.connect(
            lambda message, w=worker: self._on_worker_status(w, message)
        )
        worker.failed.connect(
            lambda message, w=worker: self._on_worker_failed(w, message)
        )
        worker.finished_playback.connect(
            lambda w=worker: self._on_worker_finished(w)
        )
        worker.execution_changed.connect(
            lambda info, w=worker: self._on_worker_execution(w, info)
        )

        session = _Session(
            source=source,
            slot=free_slot,
            worker=worker,
            session_id=f"s{source.id}-{uuid.uuid4().hex[:8]}",
        )
        self._sessions[source.id] = session
        self._keep_alive(worker)
        self.source_state.emit(source.id, "playing")
        self.slots_changed.emit()
        self._choose_active(preferred=source.id)

        worker.start()
        self.sources_repo.touch(source.id)
        self.status_changed.emit(
            f"Playing {source.name} in slot {free_slot} "
            f"({mode} on core(s) {', '.join(str(core) for core in cores)})..."
        )
        return True

    def set_active(self, source_id: int) -> None:
        if source_id not in self._sessions:
            return
        self._choose_active(preferred=source_id)

    def _choose_active(self, preferred: Optional[int] = None) -> None:
        if preferred is not None and preferred in self._sessions:
            new_active: Optional[int] = preferred
        elif self._active_id in self._sessions:
            new_active = self._active_id
        else:
            new_active = (
                min(self._sessions, key=lambda sid: self._sessions[sid].slot)
                if self._sessions
                else None
            )

        self._active_id = new_active
        self.active_changed.emit(new_active or 0)

    def set_paused(self, paused: bool) -> None:
        session = self.active_session
        if session is None:
            return
        session.state = "paused" if paused else "playing"
        session.worker.set_paused(paused)
        self.source_state.emit(session.source.id, session.state)

    def seek(self, frame_index: int) -> None:
        session = self.active_session
        if session is not None:
            session.worker.request_seek(frame_index)

    def stop_stream(self, source_id: int, wait: bool = True) -> None:
        session = self._sessions.pop(source_id, None)
        if session is None:
            return

        worker = session.worker
        worker.request_stop()
        worker.set_paused(False)

        self.source_state.emit(source_id, "idle")
        self.slots_changed.emit()
        self._choose_active()

        if wait:
            if not worker.wait(10000):
                log.warning("Stream session did not stop in time, terminating")
                worker.force_stop()
                worker.wait(3000)
            self._release_batch_client(source_id)
        else:
            self._keep_alive(worker)
            worker.finished.connect(
                lambda sid=source_id: self._release_batch_client(sid)
            )

        self.status_changed.emit(f"Stopped {session.source.name}")

    def stop_active(self, wait: bool = True) -> None:
        if self._active_id is not None:
            self.stop_stream(self._active_id, wait=wait)

    def stop_playback(self, wait: bool = True) -> None:
        self.stop_active(wait=wait)

    def stop_all(self, wait: bool = True) -> None:
        for source_id in list(self._sessions):
            self.stop_stream(source_id, wait=wait)

    def _first_free_slot(self) -> Optional[int]:
        used = {session.slot for session in self._sessions.values()}
        for slot in range(1, self.MAX_SLOTS + 1):
            if slot not in used:
                return slot
        return None

    # ----- worker signal routing -------------------------------------------------
    def _session_for(self, worker: ProcessSession) -> Optional[_Session]:
        session = self._sessions.get(worker.source_id)
        if session is None or session.worker is not worker:
            return None
        return session

    def _on_worker_media(self, worker: ProcessSession, info: dict) -> None:
        if self._session_for(worker) is None:
            return
        self.media_ready.emit(info)

    def _on_worker_frame(
        self, worker: ProcessSession, image: QImage, detections: list, stats: dict
    ) -> None:
        session = self._session_for(worker)
        if session is None:
            return
        if detections:
            worker_pids = stats.get("worker_pids") or []
            worker_pid = int(worker_pids[0]) if worker_pids else stats.get("controller_pid")
            self.detection_writer.enqueue_frame(
                session_id=session.session_id,
                source_id=session.source.id,
                frame_index=int(stats.get("frame_index", 0)),
                detections=detections,
                model_id=stats.get("model_id"),
                worker_pid=None if worker_pid is None else int(worker_pid),
            )
        self.frame_ready.emit(image, detections, stats)

    def _on_worker_progress(
        self, worker: ProcessSession, frame: int, seconds: float
    ) -> None:
        session = self._session_for(worker)
        if session is None:
            return
        self.progress.emit(
            frame,
            seconds,
            {"source_id": session.source.id, "slot": session.slot},
        )

    def _on_worker_status(self, worker: ProcessSession, message: str) -> None:
        if self._session_for(worker) is None:
            return
        self.status_changed.emit(message)

    def _on_worker_execution(self, worker: ProcessSession, info: dict) -> None:
        session = self._session_for(worker)
        if session is None:
            return
        session.source.execution_mode = str(info.get("mode") or session.source.execution_mode)
        cores = [int(core) for core in (info.get("cores") or session.source.cores)]
        session.source.cores = cores
        self.sources_repo.set_execution(session.source.id, session.source.execution_mode, cores)
        self.execution_changed.emit(session.source.id, info)

    def _on_worker_failed(self, worker: ProcessSession, message: str) -> None:
        session = self._session_for(worker)
        if session is None:
            return
        self._retire_session(session)
        self.failed.emit(message)

    def _on_worker_finished(self, worker: ProcessSession) -> None:
        session = self._session_for(worker)
        if session is None:
            return
        self._retire_session(session)
        self.session_finished.emit(session.source.id)

    def _retire_session(self, session: _Session) -> None:
        source_id = session.source.id
        self._sessions.pop(source_id, None)
        self._release_batch_client(source_id)
        self.source_state.emit(source_id, "idle")
        self.slots_changed.emit()
        self._choose_active()
        self.status_changed.emit(f"Finished {session.source.name}")

    # ----- benchmarks -----------------------------------------------------------------
    def start_benchmark(
        self,
        source_id: int,
        mode: str,
        cores: Optional[list[int]] = None,
        pool_workers: Optional[int] = None,
        frames: Optional[int] = None,
        repeats: Optional[int] = None,
    ) -> bool:
        if self._benchmark_worker is not None:
            self.failed.emit("A benchmark is already running.")
            return False
        if mode not in ("isolated", "pooled", "batched"):
            return False
        source = self.sources_repo.get(source_id)
        if source is None or source.kind != "file" or not source.path:
            self.failed.emit("Benchmark source not found.")
            return False
        if not Path(source.path).exists():
            self.failed.emit(f"Video file not found:\n{source.path}")
            return False
        model = self.default_model()
        if model is None:
            self.failed.emit("No AI model registered.")
            return False

        total = core_count()
        selected: list[int] = []
        for core in cores or self._auto_cores(mode):
            try:
                value = int(core)
            except (TypeError, ValueError):
                continue
            if 0 <= value < total and value not in selected:
                selected.append(value)
        if not selected:
            selected = self._auto_cores(mode)
        if mode in ("isolated", "batched"):
            selected = selected[:1]
            workers = 1
        else:
            workers = int(pool_workers or self.cfg.pool_workers or 0) or len(selected)
            workers = max(1, min(workers, len(selected)))

        frame_count = max(1, int(frames or self.cfg.benchmark_frames))
        repeat_count = max(1, int(repeats or self.cfg.benchmark_repeats))
        self._benchmark_state = {
            "source": {
                "id": source.id,
                "name": source.name,
                "kind": source.kind,
                "path": source.path,
            },
            "source_name": source.name,
            "model": model,
            "mode": mode,
            "cores": selected,
            "pool_workers": workers,
            "frames": frame_count,
            "repeats": repeat_count,
            "index": 0,
            "results": [],
            "last_result": None,
            "error": None,
            "cancel": False,
        }
        self.benchmark_started.emit(
            {
                "source_id": source.id,
                "source_name": source.name,
                "mode": mode,
                "cores": selected,
                "pool_workers": workers,
                "frames": frame_count,
                "repeats": repeat_count,
            }
        )
        self.status_changed.emit(
            f"Benchmark started: {mode} on core(s) "
            f"{', '.join(str(core) for core in selected)}"
        )
        self._start_benchmark_repeat()
        return True

    def stop_benchmark(self) -> None:
        state = self._benchmark_state
        if state is None or self._benchmark_worker is None:
            return
        state["cancel"] = True
        self._benchmark_worker.request_stop()
        self.status_changed.emit("Stopping benchmark...")

    def _start_benchmark_repeat(self) -> None:
        state = self._benchmark_state
        if state is None:
            return
        batch_channels = None
        if state["mode"] == "batched":
            try:
                server = self._ensure_batch_server(state["model"])
                batch_channels = server.acquire_client()
                self._bench_batch_client_id = int(batch_channels["client_id"])
            except Exception as exc:  # noqa: BLE001
                log.exception("Could not start batched server for benchmark")
                self._benchmark_state = None
                self.benchmark_failed.emit(f"Batched GPU server failed: {exc}")
                return

        worker = ProcessSession(
            state["source"],
            state["model"],
            self.cfg,
            start_frame=self.cfg.benchmark_start_frame,
            slot_id=0,
            mode=state["mode"],
            cores=state["cores"],
            pool_workers=state["pool_workers"],
            benchmark={
                "frames": state["frames"],
                "warmup": self.cfg.benchmark_warmup,
                "start_frame": self.cfg.benchmark_start_frame,
            },
            batch_channels=batch_channels,
        )
        worker.benchmark_progress.connect(
            lambda payload, w=worker: self._on_benchmark_progress(w, payload)
        )
        worker.benchmark_done.connect(
            lambda payload, w=worker: self._on_benchmark_result(w, payload)
        )
        worker.failed.connect(
            lambda message, w=worker: self._on_benchmark_failed(w, message)
        )
        worker.finished_playback.connect(
            lambda w=worker: self._on_benchmark_finished(w)
        )
        self._benchmark_worker = worker
        self._keep_alive(worker)
        worker.start()

    def _on_benchmark_progress(self, worker: ProcessSession, payload: dict) -> None:
        state = self._benchmark_state
        if state is None or worker is not self._benchmark_worker:
            return
        enriched = dict(payload)
        enriched["repeat"] = state["index"] + 1
        enriched["repeats"] = state["repeats"]
        self.benchmark_progress.emit(enriched)

    def _on_benchmark_result(self, worker: ProcessSession, payload: dict) -> None:
        state = self._benchmark_state
        if state is None or worker is not self._benchmark_worker:
            return
        state["last_result"] = dict(payload)

    def _on_benchmark_failed(self, worker: ProcessSession, message: str) -> None:
        state = self._benchmark_state
        if state is None or worker is not self._benchmark_worker:
            return
        state["error"] = message
        self.benchmark_failed.emit(message)

    def _on_benchmark_finished(self, worker: ProcessSession) -> None:
        state = self._benchmark_state
        if state is None or worker is not self._benchmark_worker:
            return
        self._benchmark_worker = None
        self._release_bench_batch_client()
        if state["cancel"]:
            self._benchmark_state = None
            self.status_changed.emit("Benchmark stopped")
            self.benchmark_stopped.emit()
            return
        if state["error"] is not None:
            self._benchmark_state = None
            return
        result = state["last_result"]
        if result is None:
            self._benchmark_state = None
            self.benchmark_failed.emit("Benchmark ended without a result.")
            return
        state["results"].append(result)
        state["last_result"] = None
        state["index"] += 1
        if state["index"] < state["repeats"]:
            self._start_benchmark_repeat()
            return
        self._finish_benchmark(state)

    def _latest_baseline(self, state: dict):
        for run in self.benchmarks_repo.list_runs(200):
            if (
                run.mode == "isolated"
                and run.source_name == state["source_name"]
                and run.model == state["model"].label
                and run.frames == state["frames"]
                and run.repeats == state["repeats"]
            ):
                return run
        return None

    def _finish_benchmark(self, state: dict) -> None:
        results = state["results"]
        if not results:
            self._benchmark_state = None
            self.benchmark_failed.emit("Benchmark produced no results.")
            return
        repeats = len(results)
        avg_wall = sum(float(item.get("wall_time_s", 0.0)) for item in results) / repeats
        avg_throughput = (
            sum(float(item.get("throughput_fps", 0.0)) for item in results) / repeats
        )
        avg_infer = sum(float(item.get("avg_infer_ms", 0.0)) for item in results) / repeats
        avg_latency = (
            sum(float(item.get("avg_latency_ms", 0.0)) for item in results) / repeats
        )
        workers = int(state["pool_workers"])
        speedup: Optional[float] = None
        efficiency: Optional[float] = None
        if state["mode"] == "isolated":
            speedup = 1.0
            efficiency = 1.0
            baseline = None
        else:
            baseline = self._latest_baseline(state)
            if baseline is not None and baseline.throughput_fps > 0 and avg_throughput > 0:
                speedup = avg_throughput / baseline.throughput_fps
                efficiency = speedup / max(1, workers)

        run_id = self.benchmarks_repo.add(
            source_name=state["source_name"],
            model=state["model"].label,
            mode=state["mode"],
            workers=workers,
            cores=state["cores"],
            frames=state["frames"],
            repeats=repeats,
            wall_time_s=avg_wall,
            throughput_fps=avg_throughput,
            avg_infer_ms=avg_infer,
            avg_latency_ms=avg_latency,
            speedup=speedup,
            efficiency=efficiency,
            config={
                "device": self.cfg.device,
                "cpu_threads": self.cfg.cpu_threads,
                "playback_mode": self.cfg.playback_mode,
                "start_frame": self.cfg.benchmark_start_frame,
                "warmup": self.cfg.benchmark_warmup,
            },
        )
        payload = {
            "run_id": run_id,
            "source_name": state["source_name"],
            "model": state["model"].label,
            "mode": state["mode"],
            "cores": state["cores"],
            "pool_workers": workers,
            "frames": state["frames"],
            "repeats": repeats,
            "wall_time_s": avg_wall,
            "throughput_fps": avg_throughput,
            "avg_infer_ms": avg_infer,
            "avg_latency_ms": avg_latency,
            "speedup": speedup,
            "efficiency": efficiency,
            "baseline_throughput_fps": (
                baseline.throughput_fps if baseline is not None else None
            ),
        }
        self._benchmark_state = None
        self.benchmark_done.emit(payload)
        self.status_changed.emit(
            f"Benchmark complete: {avg_throughput:.2f} fps, "
            f"{avg_infer:.1f} ms/frame"
        )

    # ----- lifecycle ------------------------------------------------------------------
    def _keep_alive(self, worker: ProcessSession) -> None:
        """Hold every worker until its QThread really exits.

        Dropping the last Python reference to a running QThread aborts the
        process, so workers stay referenced until QThread.finished fires.
        """
        if worker in self._retired:
            return
        self._retired.append(worker)

        def _drop(w=worker) -> None:
            if w in self._retired:
                self._retired.remove(w)

        worker.finished.connect(_drop)
        if worker.isFinished():
            _drop()

    def shutdown(self) -> None:
        self.stop_benchmark()
        if self._benchmark_worker is not None:
            if not self._benchmark_worker.wait(15000):
                self._benchmark_worker.force_stop()
                self._benchmark_worker.wait(3000)
            self._benchmark_worker = None
            self._release_bench_batch_client()
            self._benchmark_state = None
        self.stop_all(wait=True)
        for worker in list(self._retired):
            worker.request_stop()
            worker.set_paused(False)
            if not worker.wait(10000):
                log.warning("Retired stream session did not stop in time")
                worker.force_stop()
                worker.wait(3000)
        self._retired.clear()
        if self._scan_thread is not None and self._scan_thread.isRunning():
            self._scan_thread.wait(5000)
        if self._batch_server is not None:
            self._batch_server.close()
            self._batch_server = None
        self._batch_clients.clear()
        self._bench_batch_client_id = None
        self.detection_writer.close(timeout=10.0)
        self.db.close()
