from __future__ import annotations

import csv
import json
import sqlite3

from app.core.models.types import Detection
from app.infra.db.connection import Database
from app.infra.db.detection_writer import AsyncDetectionWriter
from app.infra.db.repos import DETECTION_COLUMNS, DetectionsRepo
from app.infra.db.schema import MIGRATIONS, SCHEMA_VERSION


def _make_det(
    *,
    class_id: int = 2,
    class_name: str = "CAR",
    conf: float = 0.87,
    track_id: int | None = 1,
    xyxy: tuple[float, float, float, float] = (10.0, 20.0, 110.0, 120.0),
) -> Detection:
    return Detection(
        xyxy=xyxy,
        confidence=conf,
        class_id=class_id,
        class_name=class_name,
        track_id=track_id,
    )


def test_schema_v3_fresh_db_has_detections_table_and_indices(tmp_path):
    db = Database(tmp_path / "fresh.db")
    try:
        version = db.query_one("PRAGMA user_version")[0]
        assert version == SCHEMA_VERSION == 3

        tables = {
            row["name"]
            for row in db.query("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "detections" in tables

        indices = {
            row["name"]
            for row in db.query("SELECT name FROM sqlite_master WHERE type='index'")
        }
        assert {
            "idx_detections_session",
            "idx_detections_source_frame",
            "idx_detections_ts",
            "idx_detections_class",
        }.issubset(indices)
    finally:
        db.close()


def test_schema_v3_migrates_from_v2(tmp_path):
    db_path = tmp_path / "upgrade.db"
    conn = sqlite3.connect(str(db_path))
    for v in (1, 2):
        for stmt in MIGRATIONS[v]:
            conn.execute(stmt)
        conn.execute(f"PRAGMA user_version = {v}")
    conn.commit()
    conn.close()

    db = Database(db_path)
    try:
        assert db.query_one("PRAGMA user_version")[0] == 3
        assert DetectionsRepo(db).count() == 0
    finally:
        db.close()


def test_async_writer_batches_and_flushes(tmp_path):
    db = Database(tmp_path / "writer.db")
    repo = DetectionsRepo(db)
    writer = AsyncDetectionWriter(repo, batch_size=5, flush_interval_s=0.2)
    try:
        for frame_idx in range(1, 5):
            accepted = writer.enqueue_frame(
                session_id="sess-1",
                source_id=10,
                frame_index=frame_idx,
                detections=[
                    _make_det(class_id=2, class_name="CAR", conf=0.9, track_id=frame_idx),
                    _make_det(class_id=5, class_name="LARGE_BUS", conf=0.75, track_id=None),
                ],
                model_id=7,
                worker_pid=4321,
            )
            assert accepted == 2

        assert writer.flush(timeout=5.0)
        assert writer.written_count == 8
        assert writer.dropped_count == 0
        assert repo.count(session_id="sess-1") == 8

        rows = repo.list_detections(session_id="sess-1", limit=10)
        assert len(rows) == 8
        assert rows[0].source_id == 10
        assert rows[0].model_id == 7
        assert rows[0].worker_pid == 4321
        assert rows[0].class_name == "CAR"
        assert rows[1].track_id is None
        assert rows[1].class_name == "LARGE_BUS"

        sessions = repo.list_sessions()
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == "sess-1"
        assert sessions[0]["rows_count"] == 8
    finally:
        writer.close()
        db.close()


def test_async_writer_close_drains_remaining(tmp_path):
    db = Database(tmp_path / "drain.db")
    repo = DetectionsRepo(db)
    writer = AsyncDetectionWriter(repo, batch_size=500, flush_interval_s=30.0)
    try:
        writer.enqueue_frame(
            session_id="sess-drain",
            source_id=1,
            frame_index=42,
            detections=[_make_det(class_id=9, class_name="MOTORCYCLE", conf=0.81)],
        )
    finally:
        writer.close(timeout=5.0)

    try:
        assert repo.count(session_id="sess-drain") == 1
    finally:
        db.close()


def test_export_csv_and_json(tmp_path):
    db = Database(tmp_path / "export.db")
    repo = DetectionsRepo(db)
    writer = AsyncDetectionWriter(repo, batch_size=10, flush_interval_s=0.1)
    try:
        writer.enqueue_frame(
            session_id="sess-a",
            source_id=1,
            frame_index=1,
            detections=[_make_det(class_id=2, class_name="CAR", conf=0.91, track_id=11)],
            model_id=1,
            worker_pid=100,
        )
        writer.enqueue_frame(
            session_id="sess-b",
            source_id=2,
            frame_index=5,
            detections=[_make_det(class_id=12, class_name="UTILITY", conf=0.66, track_id=22)],
            model_id=2,
            worker_pid=200,
        )
        assert writer.flush(timeout=5.0)

        csv_path = tmp_path / "out" / "detections.csv"
        written_csv = repo.export_csv(csv_path, session_id="sess-a")
        assert written_csv == 1
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = list(csv.reader(fh))
        assert tuple(reader[0]) == DETECTION_COLUMNS
        assert len(reader) == 2
        assert reader[1][1] == "sess-a"
        assert reader[1][7] == "CAR"

        json_path = tmp_path / "out" / "detections.json"
        written_json = repo.export_json(json_path)
        assert written_json == 2
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert len(payload) == 2
        assert {item["class_name"] for item in payload} == {"CAR", "UTILITY"}
        assert {item["session_id"] for item in payload} == {"sess-a", "sess-b"}

        repo.delete_session("sess-a")
        assert repo.count(session_id="sess-a") == 0
        assert repo.count(session_id="sess-b") == 1
    finally:
        writer.close()
        db.close()
