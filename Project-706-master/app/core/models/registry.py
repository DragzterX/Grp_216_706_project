from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from app.core.models.types import ModelInfo
from app.infra.db.repos import ModelsRepo
from app.infra.paths import DEFAULT_MODEL_DIRS

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pt", ".onnx"}


@dataclass
class ScanResult:
    added: int = 0
    updated: int = 0
    failed: int = 0

    def summary(self) -> str:
        return f"{self.added} added, {self.updated} cached, {self.failed} failed"


def extract_model_metadata(path: str | Path) -> dict:
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".onnx":
        return _extract_onnx(target)
    if suffix == ".pt":
        return _extract_pt(target)
    raise ValueError(f"Unsupported model format: {suffix}")


def _extract_onnx(path: Path) -> dict:
    import onnx

    model = onnx.load(str(path))
    meta = {item.key: item.value for item in model.metadata_props}

    names: dict[int, str] = {}
    if "names" in meta:
        try:
            raw = ast.literal_eval(meta["names"])
            if isinstance(raw, dict):
                names = {int(k): str(v) for k, v in raw.items()}
        except (ValueError, SyntaxError):
            log.warning("Could not parse class names from %s", path)

    imgsz = (640, 640)
    raw_imgsz = meta.get("imgsz")
    if raw_imgsz is not None:
        try:
            parsed = ast.literal_eval(raw_imgsz)
            if isinstance(parsed, (list, tuple)) and len(parsed) >= 2:
                imgsz = (int(parsed[0]), int(parsed[1]))
            elif isinstance(parsed, int):
                imgsz = (parsed, parsed)
        except (ValueError, SyntaxError):
            pass
    else:
        try:
            dims = model.graph.input[0].type.tensor_type.shape.dim
            height = int(dims[2].dim_value or 640)
            width = int(dims[3].dim_value or 640)
            imgsz = (width, height)
        except (IndexError, ValueError):
            pass

    nc = len(names)
    if not nc:
        try:
            dims = model.graph.output[0].type.tensor_type.shape.dim
            channels = int(dims[1].dim_value or 0)
            nc = max(0, channels - 4)
        except (IndexError, ValueError):
            nc = 0

    return {
        "arch": "ONNX",
        "task": meta.get("task", "detect"),
        "nc": nc,
        "names": names,
        "imgsz": imgsz,
    }


def _extract_pt(path: Path) -> dict:
    from ultralytics import RTDETR, YOLO

    model = None
    last_exc: Exception | None = None
    for loader in (YOLO, RTDETR):
        try:
            model = loader(str(path))
            break
        except Exception as exc:  # noqa: BLE001 - try alternate Ultralytics loader
            last_exc = exc
            log.debug("%s failed to open %s: %s", loader.__name__, path, exc)
    if model is None:
        assert last_exc is not None
        raise last_exc

    arch = type(model.model).__name__
    names = {int(k): str(v) for k, v in (model.names or {}).items()}

    imgsz = (640, 640)
    overrides = getattr(model, "overrides", {}) or {}
    raw_imgsz = overrides.get("imgsz")
    if raw_imgsz is None:
        yaml_data = getattr(model.model, "yaml", {}) or {}
        raw_imgsz = yaml_data.get("imgsz")
    if isinstance(raw_imgsz, (list, tuple)) and len(raw_imgsz) >= 2:
        imgsz = (int(raw_imgsz[0]), int(raw_imgsz[1]))
    elif isinstance(raw_imgsz, int) and raw_imgsz > 0:
        imgsz = (raw_imgsz, raw_imgsz)

    return {
        "arch": arch,
        "task": model.task or "detect",
        "nc": len(names),
        "names": names,
        "imgsz": imgsz,
    }


class ModelRegistry:
    def __init__(self, db) -> None:
        self.db = db
        self.repo = ModelsRepo(db)

    def list_models(self) -> list[ModelInfo]:
        return self.repo.list_models()

    def get(self, model_id: int) -> Optional[ModelInfo]:
        return self.repo.get(model_id)

    def find_by_path(self, path: str | Path) -> Optional[ModelInfo]:
        return self.repo.find_by_path(str(Path(path).resolve()))

    def scan(
        self,
        dirs: Optional[list[str | Path]] = None,
        progress: Optional[Callable[[str], None]] = None,
    ) -> ScanResult:
        result = ScanResult()
        candidates: list[Path] = []
        seen: set[str] = set()
        for directory in dirs if dirs is not None else DEFAULT_MODEL_DIRS:
            directory_path = Path(directory)
            if not directory_path.exists():
                continue
            try:
                entries = sorted(directory_path.iterdir())
            except OSError:
                continue
            for entry in entries:
                if not entry.is_file() or entry.suffix.lower() not in SUPPORTED_SUFFIXES:
                    continue
                key = str(entry.resolve()).lower()
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(entry.resolve())

        for candidate in candidates:
            if progress:
                progress(f"Scanning {candidate.name}")
            try:
                is_new = self.register_file(candidate)
                if is_new:
                    result.added += 1
                else:
                    result.updated += 1
            except Exception as exc:  # noqa: BLE001 - keep scanning other models
                result.failed += 1
                log.exception("Model scan failed for %s", candidate)
                try:
                    stat = candidate.stat()
                    self.repo.upsert(
                        path=str(candidate),
                        name=candidate.stem,
                        format=candidate.suffix.lstrip(".").lower(),
                        arch=None,
                        task=None,
                        nc=0,
                        names={},
                        imgsz=(640, 640),
                        file_size=stat.st_size,
                        file_mtime=stat.st_mtime,
                        scan_error=str(exc)[:500],
                    )
                except Exception:  # noqa: BLE001
                    log.exception("Could not record scan error for %s", candidate)
        return result

    def register_file(self, path: str | Path, force: bool = False) -> bool:
        target = Path(path).resolve()
        if not target.exists():
            raise FileNotFoundError(str(target))
        suffix = target.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported model format: {suffix}")

        stat = target.stat()
        existing = self.repo.find_by_path(str(target))
        if (
            existing is not None
            and not force
            and not existing.scan_error
            and existing.file_size == stat.st_size
            and abs((existing.file_mtime or 0.0) - stat.st_mtime) < 1.0
        ):
            return False

        meta = extract_model_metadata(target)
        self.repo.upsert(
            path=str(target),
            name=target.stem,
            format=suffix.lstrip("."),
            arch=meta.get("arch"),
            task=meta.get("task"),
            nc=int(meta.get("nc", 0)),
            names=meta.get("names", {}),
            imgsz=meta.get("imgsz", (640, 640)),
            file_size=stat.st_size,
            file_mtime=stat.st_mtime,
            scan_error=None,
        )
        return existing is None

    def remove(self, model_id: int) -> None:
        self.repo.delete(model_id)
