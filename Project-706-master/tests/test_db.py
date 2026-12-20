from __future__ import annotations

from app.infra.db.connection import Database
from app.infra.db.repos import BenchmarkRepo, ModelsRepo, SettingsRepo, SourcesRepo


def _make_db(tmp_path) -> Database:
    return Database(tmp_path / "test.db")


def test_models_upsert_and_get(tmp_path):
    db = _make_db(tmp_path)
    try:
        repo = ModelsRepo(db)
        model_id = repo.upsert(
            path=r"C:\models\a.pt",
            name="a",
            format="pt",
            arch="YOLO",
            task="detect",
            nc=2,
            names={0: "car", 1: "bus"},
            imgsz=(640, 640),
            file_size=123,
            file_mtime=1.5,
        )
        assert model_id > 0

        model = repo.get(model_id)
        assert model is not None
        assert model.names == {0: "car", 1: "bus"}
        assert model.imgsz == (640, 640)
        assert repo.count() == 1

        same_id = repo.upsert(
            path=r"C:\models\a.pt",
            name="a2",
            format="pt",
            arch="YOLO",
            task="detect",
            nc=2,
            names={0: "car", 1: "bus"},
            imgsz=(640, 640),
            file_size=456,
            file_mtime=2.5,
        )
        assert same_id == model_id
        assert repo.count() == 1
        assert repo.get(model_id).name == "a2"

        repo.delete(model_id)
        assert repo.count() == 0
    finally:
        db.close()


def test_sources_add_is_idempotent(tmp_path):
    db = _make_db(tmp_path)
    try:
        repo = SourcesRepo(db)
        video = tmp_path / "clip.mp4"
        first = repo.add_file(str(video))
        second = repo.add_file(str(video))
        assert first == second

        sources = repo.list_sources()
        assert len(sources) == 1
        assert sources[0].name == "clip"
        assert sources[0].kind == "file"
        assert sources[0].location == str(video.resolve())

        repo.touch(first)
        assert repo.get(first).last_opened_at is not None

        repo.delete(first)
        assert repo.list_sources() == []
    finally:
        db.close()


def test_source_execution_roundtrip(tmp_path):
    db = _make_db(tmp_path)
    try:
        repo = SourcesRepo(db)
        source_id = repo.add_file(str(tmp_path / "clip.mp4"))
        source = repo.get(source_id)
        assert source.execution_mode == "isolated"
        assert source.cores == []

        repo.set_execution(source_id, "pooled", [0, 2])
        source = repo.get(source_id)
        assert source.execution_mode == "pooled"
        assert source.cores == [0, 2]
    finally:
        db.close()


def test_benchmark_runs_roundtrip(tmp_path):
    db = _make_db(tmp_path)
    try:
        repo = BenchmarkRepo(db)
        run_id = repo.add(
            source_name="clip",
            model="survey",
            mode="pooled",
            workers=2,
            cores=[0, 1],
            frames=30,
            repeats=2,
            wall_time_s=1.5,
            throughput_fps=20.0,
            avg_infer_ms=40.0,
            avg_latency_ms=55.0,
            speedup=1.7,
            efficiency=0.85,
        )
        runs = repo.list_runs()
        assert len(runs) == 1
        run = runs[0]
        assert run.id == run_id
        assert run.cores == [0, 1]
        assert run.throughput_fps == 20.0
        assert run.speedup == 1.7
    finally:
        db.close()


def test_settings_json_roundtrip(tmp_path):
    db = _make_db(tmp_path)
    try:
        repo = SettingsRepo(db)
        assert repo.get("missing") is None
        assert repo.get_json("missing", {"a": 1}) == {"a": 1}

        repo.set_json("app", {"device": "cuda", "conf": 0.4})
        assert repo.get_json("app") == {"device": "cuda", "conf": 0.4}

        repo.set("plain", "value")
        assert repo.get("plain") == "value"
    finally:
        db.close()


def test_database_reopen_keeps_data(tmp_path):
    path = tmp_path / "persist.db"
    db = Database(path)
    repo = SettingsRepo(db)
    repo.set("key", "value")
    db.close()

    db = Database(path)
    try:
        assert SettingsRepo(db).get("key") == "value"
    finally:
        db.close()
