from __future__ import annotations

from dataclasses import asdict, replace

from app.infra.config import AppConfig, ConfigStore
from app.infra.db.connection import Database
from app.infra.db.repos import SettingsRepo


def test_config_defaults(tmp_path):
    db = Database(tmp_path / "cfg.db")
    try:
        cfg = ConfigStore(db).load()
        assert cfg == AppConfig()
        assert cfg.device == "auto"
        assert cfg.playback_mode == "realtime"
        assert cfg.imgsz == 640
    finally:
        db.close()


def test_config_roundtrip(tmp_path):
    db = Database(tmp_path / "cfg.db")
    try:
        store = ConfigStore(db)
        cfg = replace(
            AppConfig(),
            default_model_id=7,
            device="cuda",
            conf=0.5,
            analysis_fps=4.0,
            playback_mode="all",
            loop=True,
        )
        store.save(cfg)
        assert store.load() == cfg
        assert asdict(store.load())["loop"] is True
    finally:
        db.close()


def test_config_tolerates_bad_values(tmp_path):
    db = Database(tmp_path / "cfg.db")
    try:
        SettingsRepo(db).set("app", "{not-json")
        assert ConfigStore(db).load() == AppConfig()

        SettingsRepo(db).set("app", '{"conf": "nope", "device": "cpu"}')
        cfg = ConfigStore(db).load()
        assert cfg.device == "cpu"
        assert cfg.conf == AppConfig().conf
    finally:
        db.close()
