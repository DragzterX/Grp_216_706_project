from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from app.infra.db.repos import SettingsRepo


@dataclass
class AppConfig:
    default_model_id: Optional[int] = None
    device: str = "auto"  # auto | cuda | cpu
    conf: float = 0.35
    iou: float = 0.45
    imgsz: int = 640
    max_det: int = 300
    analysis_fps: float = 10.0
    playback_mode: str = "realtime"  # realtime | all
    loop: bool = False
    display_max_width: int = 1280
    execution_mode: str = "isolated"  # isolated | pooled | batched
    pool_workers: int = 0
    batch_max_size: int = 8
    batch_wait_ms: float = 15.0
    cpu_threads: int = 1
    benchmark_frames: int = 60
    benchmark_repeats: int = 1
    benchmark_start_frame: int = 0
    benchmark_warmup: int = 5


class ConfigStore:
    KEY = "app"

    def __init__(self, db) -> None:
        self.repo = SettingsRepo(db)

    def load(self) -> AppConfig:
        raw = self.repo.get_json(self.KEY, {}) or {}
        cfg = AppConfig()
        try:
            if raw.get("default_model_id") is not None:
                cfg.default_model_id = int(raw["default_model_id"])
            cfg.device = str(raw.get("device", cfg.device))
            cfg.conf = float(raw.get("conf", cfg.conf))
            cfg.iou = float(raw.get("iou", cfg.iou))
            cfg.imgsz = int(raw.get("imgsz", cfg.imgsz))
            cfg.max_det = int(raw.get("max_det", cfg.max_det))
            cfg.analysis_fps = float(raw.get("analysis_fps", cfg.analysis_fps))
            cfg.playback_mode = str(raw.get("playback_mode", cfg.playback_mode))
            cfg.loop = bool(raw.get("loop", cfg.loop))
            cfg.display_max_width = int(raw.get("display_max_width", cfg.display_max_width))
            cfg.execution_mode = str(raw.get("execution_mode", cfg.execution_mode))
            if cfg.execution_mode not in ("isolated", "pooled", "batched"):
                cfg.execution_mode = "isolated"
            cfg.pool_workers = max(0, int(raw.get("pool_workers", cfg.pool_workers)))
            cfg.batch_max_size = max(1, int(raw.get("batch_max_size", cfg.batch_max_size)))
            cfg.batch_wait_ms = max(0.0, float(raw.get("batch_wait_ms", cfg.batch_wait_ms)))
            cfg.cpu_threads = max(1, int(raw.get("cpu_threads", cfg.cpu_threads)))
            cfg.benchmark_frames = max(1, int(raw.get("benchmark_frames", cfg.benchmark_frames)))
            cfg.benchmark_repeats = max(1, int(raw.get("benchmark_repeats", cfg.benchmark_repeats)))
            cfg.benchmark_start_frame = max(
                0, int(raw.get("benchmark_start_frame", cfg.benchmark_start_frame))
            )
            cfg.benchmark_warmup = max(
                0, int(raw.get("benchmark_warmup", cfg.benchmark_warmup))
            )
        except (TypeError, ValueError):
            pass
        return cfg

    def save(self, cfg: AppConfig) -> None:
        self.repo.set_json(self.KEY, asdict(cfg))
