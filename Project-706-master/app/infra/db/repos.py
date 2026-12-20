from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from app.core.models.types import ModelInfo
from app.infra.db.connection import Database


def _model_from_row(row: sqlite3.Row) -> ModelInfo:
    try:
        names = {int(k): str(v) for k, v in json.loads(row["names_json"] or "{}").items()}
    except (ValueError, TypeError):
        names = {}
    try:
        raw_imgsz = json.loads(row["imgsz_json"] or "[640, 640]")
        imgsz = (int(raw_imgsz[0]), int(raw_imgsz[1]))
    except (ValueError, TypeError, IndexError):
        imgsz = (640, 640)

    return ModelInfo(
        id=int(row["id"]),
        name=row["name"],
        path=row["path"],
        format=row["format"],
        arch=row["arch"],
        task=row["task"],
        nc=int(row["nc"] or 0),
        names=names,
        imgsz=imgsz,
        file_size=row["file_size"],
        file_mtime=row["file_mtime"],
        scan_error=row["scan_error"],
    )


class ModelsRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def list_models(self) -> list[ModelInfo]:
        rows = self.db.query("SELECT * FROM models ORDER BY format DESC, name COLLATE NOCASE")
        return [_model_from_row(row) for row in rows]

    def get(self, model_id: int) -> Optional[ModelInfo]:
        row = self.db.query_one("SELECT * FROM models WHERE id = ?", (model_id,))
        return _model_from_row(row) if row else None

    def find_by_path(self, path: str) -> Optional[ModelInfo]:
        row = self.db.query_one("SELECT * FROM models WHERE path = ?", (path,))
        return _model_from_row(row) if row else None

    def count(self) -> int:
        row = self.db.query_one("SELECT COUNT(*) AS n FROM models")
        return int(row["n"]) if row else 0

    def upsert(
        self,
        *,
        path: str,
        name: str,
        format: str,
        arch: Optional[str],
        task: Optional[str],
        nc: int,
        names: dict[int, str],
        imgsz: tuple[int, int],
        file_size: int,
        file_mtime: float,
        scan_error: Optional[str] = None,
    ) -> int:
        payload = (
            name,
            path,
            format,
            arch,
            task,
            int(nc or 0),
            json.dumps({str(k): v for k, v in (names or {}).items()}),
            json.dumps([int(imgsz[0]), int(imgsz[1])]),
            int(file_size or 0),
            float(file_mtime or 0.0),
            scan_error,
        )
        self.db.execute(
            """
            INSERT INTO models
                (name, path, format, arch, task, nc, names_json, imgsz_json,
                 file_size, file_mtime, scan_error, scanned_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(path) DO UPDATE SET
                name = excluded.name,
                format = excluded.format,
                arch = excluded.arch,
                task = excluded.task,
                nc = excluded.nc,
                names_json = excluded.names_json,
                imgsz_json = excluded.imgsz_json,
                file_size = excluded.file_size,
                file_mtime = excluded.file_mtime,
                scan_error = excluded.scan_error,
                scanned_at = excluded.scanned_at
            """,
            payload,
        )
        row = self.db.query_one("SELECT id FROM models WHERE path = ?", (path,))
        if row is None:
            raise RuntimeError(f"Model upsert failed for {path}")
        return int(row["id"])

    def delete(self, model_id: int) -> None:
        self.db.execute("DELETE FROM models WHERE id = ?", (model_id,))


@dataclass
class SourceRow:
    id: int
    name: str
    kind: str
    path: Optional[str] = None
    url: Optional[str] = None
    username: Optional[str] = None
    transport: str = "tcp"
    loop: int = 0
    enabled: int = 1
    model_id: Optional[int] = None
    created_at: Optional[str] = None
    last_opened_at: Optional[str] = None
    execution_mode: str = "isolated"
    cores: list[int] = field(default_factory=list)

    @property
    def location(self) -> str:
        return self.path or self.url or ""


def _optional(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (IndexError, KeyError):
        return default


def _parse_cores(raw: Any) -> list[int]:
    try:
        values = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    result: list[int] = []
    for value in values if isinstance(values, list) else []:
        try:
            result.append(int(value))
        except (TypeError, ValueError):
            continue
    return result


def _source_from_row(row: sqlite3.Row) -> SourceRow:
    return SourceRow(
        id=int(row["id"]),
        name=row["name"],
        kind=row["kind"],
        path=row["path"],
        url=row["url"],
        username=row["username"],
        transport=row["transport"] or "tcp",
        loop=int(row["loop"] or 0),
        enabled=int(row["enabled"] or 0),
        model_id=row["model_id"],
        created_at=row["created_at"],
        last_opened_at=row["last_opened_at"],
        execution_mode=str(_optional(row, "execution_mode", "isolated") or "isolated"),
        cores=_parse_cores(_optional(row, "cores_json", "[]")),
    )


class SourcesRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def list_sources(self, kind: Optional[str] = None) -> list[SourceRow]:
        if kind:
            rows = self.db.query("SELECT * FROM sources WHERE kind = ? ORDER BY id", (kind,))
        else:
            rows = self.db.query("SELECT * FROM sources ORDER BY id")
        return [_source_from_row(row) for row in rows]

    def get(self, source_id: int) -> Optional[SourceRow]:
        row = self.db.query_one("SELECT * FROM sources WHERE id = ?", (source_id,))
        return _source_from_row(row) if row else None

    def add_file(self, path: str, name: Optional[str] = None) -> int:
        resolved = str(Path(path).resolve())
        existing = self.db.query_one(
            "SELECT id FROM sources WHERE kind = 'file' AND path = ?", (resolved,)
        )
        if existing is not None:
            return int(existing["id"])
        display_name = name or Path(resolved).stem
        return self.db.execute(
            "INSERT INTO sources (name, kind, path) VALUES (?, 'file', ?)",
            (display_name, resolved),
        )

    def add_rtsp(
        self,
        *,
        name: str,
        url: str,
        username: Optional[str] = None,
        password_enc: Optional[bytes] = None,
        transport: str = "tcp",
    ) -> int:
        clean_url = str(url).strip()
        clean_name = str(name or "").strip() or clean_url
        clean_user = str(username).strip() if username else None
        clean_transport = "udp" if str(transport).strip().lower() == "udp" else "tcp"
        return self.db.execute(
            """
            INSERT INTO sources (name, kind, url, username, password_enc, transport)
            VALUES (?, 'rtsp', ?, ?, ?, ?)
            """,
            (clean_name, clean_url, clean_user, password_enc, clean_transport),
        )

    def get_password_enc(self, source_id: int) -> Optional[bytes]:
        row = self.db.query_one(
            "SELECT password_enc FROM sources WHERE id = ?", (int(source_id),)
        )
        if row is None:
            return None
        value = row["password_enc"]
        return bytes(value) if value else None

    def touch(self, source_id: int) -> None:
        self.db.execute(
            "UPDATE sources SET last_opened_at = datetime('now') WHERE id = ?", (source_id,)
        )

    def set_execution(self, source_id: int, mode: str, cores: list[int]) -> None:
        safe_mode = mode if mode in ("isolated", "pooled") else "isolated"
        self.db.execute(
            "UPDATE sources SET execution_mode = ?, cores_json = ? WHERE id = ?",
            (safe_mode, json.dumps([int(core) for core in cores]), source_id),
        )

    def delete(self, source_id: int) -> None:
        self.db.execute("DELETE FROM sources WHERE id = ?", (source_id,))


class SettingsRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self.db.query_one("SELECT value FROM settings WHERE key = ?", (key,))
        return row["value"] if row else default

    def set(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def get_json(self, key: str, default: Any = None) -> Any:
        raw = self.get(key)
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except ValueError:
            return default

    def set_json(self, key: str, value: Any) -> None:
        self.set(key, json.dumps(value))


@dataclass
class BenchmarkRun:
    id: int
    created_at: str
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
    speedup: Optional[float] = None
    efficiency: Optional[float] = None
    config_json: str = "{}"


def _benchmark_from_row(row: sqlite3.Row) -> BenchmarkRun:
    return BenchmarkRun(
        id=int(row["id"]),
        created_at=row["created_at"],
        source_name=row["source_name"] or "",
        model=row["model"] or "",
        mode=row["mode"],
        workers=int(row["workers"] or 1),
        cores=_parse_cores(row["cores_json"]),
        frames=int(row["frames"] or 0),
        repeats=int(row["repeats"] or 1),
        wall_time_s=float(row["wall_time_s"] or 0.0),
        throughput_fps=float(row["throughput_fps"] or 0.0),
        avg_infer_ms=float(row["avg_infer_ms"] or 0.0),
        avg_latency_ms=float(row["avg_latency_ms"] or 0.0),
        speedup=None if row["speedup"] is None else float(row["speedup"]),
        efficiency=None if row["efficiency"] is None else float(row["efficiency"]),
        config_json=str(_optional(row, "config_json", "{}") or "{}"),
    )


class BenchmarkRepo:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add(
        self,
        *,
        source_name: str,
        model: str,
        mode: str,
        workers: int,
        cores: list[int],
        frames: int,
        repeats: int,
        wall_time_s: float,
        throughput_fps: float,
        avg_infer_ms: float,
        avg_latency_ms: float,
        speedup: Optional[float] = None,
        efficiency: Optional[float] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> int:
        return self.db.execute(
            """
            INSERT INTO benchmark_runs
                (source_name, model, mode, workers, cores_json, frames, repeats,
                 wall_time_s, throughput_fps, avg_infer_ms, avg_latency_ms,
                 speedup, efficiency, config_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_name,
                model,
                mode,
                int(workers),
                json.dumps([int(core) for core in cores]),
                int(frames),
                int(repeats),
                float(wall_time_s),
                float(throughput_fps),
                float(avg_infer_ms),
                float(avg_latency_ms),
                speedup,
                efficiency,
                json.dumps(config or {}),
            ),
        )

    def list_runs(self, limit: int = 50) -> list[BenchmarkRun]:
        rows = self.db.query(
            "SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT ?", (int(limit),)
        )
        return [_benchmark_from_row(row) for row in rows]

    def export_csv(self, output_path: str | Path, limit: Optional[int] = None) -> int:
        """Export benchmark_runs rows to CSV in ascending id order."""
        if limit is None:
            rows = self.db.query("SELECT * FROM benchmark_runs ORDER BY id ASC")
        else:
            rows = self.db.query(
                "SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT ?", (int(limit),)
            )
            rows = list(reversed(rows))

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "id",
            "created_at",
            "source_name",
            "model",
            "mode",
            "workers",
            "cores_json",
            "frames",
            "repeats",
            "wall_time_s",
            "throughput_fps",
            "avg_infer_ms",
            "avg_latency_ms",
            "speedup",
            "efficiency",
            "config_json",
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row[name] for name in fieldnames})
        return len(rows)


DETECTION_COLUMNS = (
    "id",
    "session_id",
    "source_id",
    "frame_index",
    "ts",
    "track_id",
    "class_id",
    "class_name",
    "conf",
    "x1",
    "y1",
    "x2",
    "y2",
    "model_id",
    "worker_pid",
)


@dataclass
class DetectionRow:
    id: int
    session_id: str
    source_id: Optional[int]
    frame_index: int
    ts: str
    track_id: Optional[int]
    class_id: int
    class_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    model_id: Optional[int]
    worker_pid: Optional[int]


def _detection_from_row(row: sqlite3.Row) -> DetectionRow:
    return DetectionRow(
        id=int(row["id"]),
        session_id=str(row["session_id"]),
        source_id=None if row["source_id"] is None else int(row["source_id"]),
        frame_index=int(row["frame_index"]),
        ts=str(row["ts"]),
        track_id=None if row["track_id"] is None else int(row["track_id"]),
        class_id=int(row["class_id"]),
        class_name=str(row["class_name"]),
        conf=float(row["conf"]),
        x1=float(row["x1"]),
        y1=float(row["y1"]),
        x2=float(row["x2"]),
        y2=float(row["y2"]),
        model_id=None if row["model_id"] is None else int(row["model_id"]),
        worker_pid=None if row["worker_pid"] is None else int(row["worker_pid"]),
    )


class DetectionsRepo:
    """SQLite repository for schema v3 per-frame detections + CSV/JSON export."""

    _INSERT_SQL = (
        "INSERT INTO detections "
        "(session_id, source_id, frame_index, ts, track_id, class_id, class_name, "
        " conf, x1, y1, x2, y2, model_id, worker_pid) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    def __init__(self, db: Database) -> None:
        self.db = db

    def insert_batch(self, rows: Sequence[Sequence[Any]]) -> None:
        if not rows:
            return
        self.db.execute_many(self._INSERT_SQL, rows)

    def _where(
        self,
        session_id: Optional[str] = None,
        source_id: Optional[int] = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(str(session_id))
        if source_id is not None:
            clauses.append("source_id = ?")
            params.append(int(source_id))
        if not clauses:
            return "", params
        return " WHERE " + " AND ".join(clauses), params

    def count(
        self,
        *,
        session_id: Optional[str] = None,
        source_id: Optional[int] = None,
    ) -> int:
        where, params = self._where(session_id=session_id, source_id=source_id)
        row = self.db.query_one(f"SELECT COUNT(*) AS n FROM detections{where}", params)
        return int(row["n"]) if row else 0

    def list_detections(
        self,
        *,
        session_id: Optional[str] = None,
        source_id: Optional[int] = None,
        limit: Optional[int] = 1000,
        order: str = "ASC",
    ) -> list[DetectionRow]:
        where, params = self._where(session_id=session_id, source_id=source_id)
        direction = "DESC" if str(order).upper() == "DESC" else "ASC"
        sql = f"SELECT * FROM detections{where} ORDER BY id {direction}"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self.db.query(sql, params)
        return [_detection_from_row(row) for row in rows]

    def list_sessions(self) -> list[dict[str, Any]]:
        rows = self.db.query(
            """
            SELECT session_id,
                   source_id,
                   COUNT(*) AS rows_count,
                   MIN(ts) AS started_at,
                   MAX(ts) AS ended_at
            FROM detections
            GROUP BY session_id, source_id
            ORDER BY MAX(id) DESC
            """
        )
        return [
            {
                "session_id": str(row["session_id"]),
                "source_id": None if row["source_id"] is None else int(row["source_id"]),
                "rows_count": int(row["rows_count"]),
                "started_at": str(row["started_at"]),
                "ended_at": str(row["ended_at"]),
            }
            for row in rows
        ]

    def delete_session(self, session_id: str) -> None:
        self.db.execute("DELETE FROM detections WHERE session_id = ?", (str(session_id),))

    def export_csv(
        self,
        dest_path: str | Path,
        *,
        session_id: Optional[str] = None,
        source_id: Optional[int] = None,
    ) -> int:
        rows = self.list_detections(
            session_id=session_id, source_id=source_id, limit=None, order="ASC"
        )
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(DETECTION_COLUMNS)
            for row in rows:
                writer.writerow(
                    [
                        row.id,
                        row.session_id,
                        row.source_id,
                        row.frame_index,
                        row.ts,
                        row.track_id,
                        row.class_id,
                        row.class_name,
                        row.conf,
                        row.x1,
                        row.y1,
                        row.x2,
                        row.y2,
                        row.model_id,
                        row.worker_pid,
                    ]
                )
        return len(rows)

    def export_json(
        self,
        dest_path: str | Path,
        *,
        session_id: Optional[str] = None,
        source_id: Optional[int] = None,
    ) -> int:
        rows = self.list_detections(
            session_id=session_id, source_id=source_id, limit=None, order="ASC"
        )
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(row) for row in rows]
        with target.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return len(rows)
