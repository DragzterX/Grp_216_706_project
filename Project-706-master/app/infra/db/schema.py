from __future__ import annotations

import sqlite3

SCHEMA_VERSION = 3

MIGRATIONS: dict[int, list[str]] = {
    1: [
        """
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            format TEXT NOT NULL,
            arch TEXT,
            task TEXT,
            nc INTEGER NOT NULL DEFAULT 0,
            names_json TEXT NOT NULL DEFAULT '{}',
            imgsz_json TEXT NOT NULL DEFAULT '[640, 640]',
            file_size INTEGER,
            file_mtime REAL,
            scan_error TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            scanned_at TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('file', 'rtsp')),
            path TEXT,
            url TEXT,
            username TEXT,
            password_enc BLOB,
            transport TEXT DEFAULT 'tcp',
            loop INTEGER NOT NULL DEFAULT 0,
            enabled INTEGER NOT NULL DEFAULT 1,
            model_id INTEGER REFERENCES models(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            last_opened_at TEXT
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_sources_kind ON sources(kind)",
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS app_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL DEFAULT (datetime('now')),
            level TEXT NOT NULL,
            logger TEXT,
            message TEXT
        )
        """,
    ],
    2: [
        "ALTER TABLE sources ADD COLUMN execution_mode TEXT NOT NULL DEFAULT 'isolated'",
        "ALTER TABLE sources ADD COLUMN cores_json TEXT NOT NULL DEFAULT '[]'",
        """
        CREATE TABLE IF NOT EXISTS benchmark_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            source_name TEXT,
            model TEXT,
            mode TEXT NOT NULL,
            workers INTEGER NOT NULL DEFAULT 1,
            cores_json TEXT NOT NULL DEFAULT '[]',
            frames INTEGER NOT NULL DEFAULT 0,
            repeats INTEGER NOT NULL DEFAULT 1,
            wall_time_s REAL NOT NULL DEFAULT 0,
            throughput_fps REAL NOT NULL DEFAULT 0,
            avg_infer_ms REAL NOT NULL DEFAULT 0,
            avg_latency_ms REAL NOT NULL DEFAULT 0,
            speedup REAL,
            efficiency REAL,
            config_json TEXT NOT NULL DEFAULT '{}'
        )
        """,
    ],
    3: [
        """
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            source_id INTEGER,
            frame_index INTEGER NOT NULL,
            ts TEXT NOT NULL DEFAULT (datetime('now')),
            track_id INTEGER,
            class_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            conf REAL NOT NULL,
            x1 REAL NOT NULL,
            y1 REAL NOT NULL,
            x2 REAL NOT NULL,
            y2 REAL NOT NULL,
            model_id INTEGER,
            worker_pid INTEGER
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_detections_session ON detections(session_id)",
        "CREATE INDEX IF NOT EXISTS idx_detections_source_frame ON detections(source_id, frame_index)",
        "CREATE INDEX IF NOT EXISTS idx_detections_ts ON detections(ts)",
        "CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(class_id)",
    ],
}


def migrate(connection: sqlite3.Connection) -> None:
    current = int(connection.execute("PRAGMA user_version").fetchone()[0])
    for version in range(current + 1, SCHEMA_VERSION + 1):
        for statement in MIGRATIONS.get(version, []):
            connection.execute(statement)
        connection.execute(f"PRAGMA user_version = {version}")
    connection.commit()
