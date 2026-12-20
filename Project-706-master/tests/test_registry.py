from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.core.models.registry import ModelRegistry, extract_model_metadata
from app.infra.db.connection import Database
from app.infra.paths import MODELS_DIR

ONNX_MODEL = Path(os.environ.get("VDS_TEST_ONNX_MODEL", MODELS_DIR / "best.onnx"))
PT_MODEL = Path(os.environ.get("VDS_TEST_PT_MODEL", MODELS_DIR / "rtdetr-l.pt"))
YOLO_PT_MODEL = Path(
    os.environ.get("VDS_TEST_YOLO_PT_MODEL", MODELS_DIR / "yolo26x.pt")
)


@pytest.mark.skipif(not ONNX_MODEL.exists(), reason="ONNX model not present in data/models")
def test_extract_onnx_metadata():
    meta = extract_model_metadata(ONNX_MODEL)
    assert meta["nc"] == 13
    assert len(meta["names"]) == 13
    assert "CAR" in meta["names"].values()
    assert meta["imgsz"] in ((640, 640), (1280, 1280))


@pytest.mark.skipif(not PT_MODEL.exists(), reason="RT-DETR pt model not present in data/models")
def test_extract_pt_metadata():
    meta = extract_model_metadata(PT_MODEL)
    assert "RTDETR" in (meta["arch"] or "").upper()
    assert meta["nc"] == 13
    assert "UTILITY" in meta["names"].values()


@pytest.mark.skipif(not YOLO_PT_MODEL.exists(), reason="YOLO26x pt model not present in data/models")
def test_extract_yolo_pt_metadata():
    meta = extract_model_metadata(YOLO_PT_MODEL)
    assert meta["arch"]
    assert meta["nc"] == 13
    assert "UTILITY" in meta["names"].values()


@pytest.mark.skipif(not ONNX_MODEL.exists(), reason="ONNX model not present in data/models")
def test_register_and_cache(tmp_path):
    db = Database(tmp_path / "models.db")
    try:
        registry = ModelRegistry(db)
        assert registry.register_file(ONNX_MODEL) is True

        model = registry.find_by_path(ONNX_MODEL)
        assert model is not None
        assert model.nc == 13
        assert model.format == "onnx"
        assert model.is_nms_free is False

        assert registry.register_file(ONNX_MODEL) is False
        assert len(registry.list_models()) == 1

        registry.remove(model.id)
        assert registry.list_models() == []
    finally:
        db.close()


def test_scan_records_broken_model(tmp_path):
    db = Database(tmp_path / "scan.db")
    try:
        broken = tmp_path / "broken.onnx"
        broken.write_bytes(b"not an onnx model")
        (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")

        registry = ModelRegistry(db)
        result = registry.scan([tmp_path])
        assert result.failed == 1
        assert result.added == 0

        models = registry.list_models()
        assert len(models) == 1
        assert models[0].scan_error
    finally:
        db.close()
