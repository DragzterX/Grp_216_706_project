from __future__ import annotations

import os
import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent
    RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT)).resolve()
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    RESOURCE_ROOT = PROJECT_ROOT

DATA_DIR = Path(os.environ.get("VDS_DATA_DIR", PROJECT_ROOT / "data")).resolve()

MODELS_DIR = DATA_DIR / "models"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
LOGS_DIR = DATA_DIR / "logs"

DB_PATH = DATA_DIR / "app.db"
_bundled_qss = RESOURCE_ROOT / "app" / "ui" / "theme" / "light.qss"
QSS_PATH = _bundled_qss if _bundled_qss.exists() else PROJECT_ROOT / "app" / "ui" / "theme" / "light.qss"

def _default_model_dirs() -> list[Path]:
    dirs = [MODELS_DIR]
    extra = os.environ.get("VDS_EXTRA_MODEL_DIRS", "").strip()
    if extra:
        for part in extra.split(os.pathsep):
            cleaned = part.strip()
            if cleaned:
                dirs.append(Path(cleaned).expanduser())
    return dirs


DEFAULT_MODEL_DIRS = _default_model_dirs()

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mkv", ".mov", ".m4v", ".wmv",
    ".flv", ".ts", ".mpg", ".mpeg",
}


def ensure_dirs() -> None:
    for path in (DATA_DIR, MODELS_DIR, BENCHMARKS_DIR, THUMBNAILS_DIR, LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)
