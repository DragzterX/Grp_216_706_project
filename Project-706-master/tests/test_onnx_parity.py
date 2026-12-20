"""Unit tests for OnnxBackend RT-DETR/end2end decoding and parity matching."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.models.backends.onnx_backend import OnnxBackend
from app.core.models.types import Detection, ModelInfo
from scripts.check_parity import _box_iou, match_detections


def _make_backend(is_rtdetr: bool = False, conf: float = 0.25) -> OnnxBackend:
    info = ModelInfo(
        id=1,
        name="dummy",
        path="dummy.onnx",
        format="onnx",
        arch="RTDETR" if is_rtdetr else "ONNX",
        task="detect",
        nc=13,
        names={2: "CAR", 9: "MOTORCYCLE"},
        imgsz=(640, 640),
    )
    return OnnxBackend(info, conf=conf, iou=0.45, imgsz=640, max_det=300, device="cpu")


def test_rtdetr_preprocess_direct_resize_no_letterbox() -> None:
    backend = _make_backend(is_rtdetr=True)
    frame = np.full((360, 640, 3), 255, dtype=np.uint8)
    blob, scale, pad_x, pad_y = backend._preprocess(frame)
    assert blob.shape == (1, 3, 640, 640)
    assert scale == 1.0
    assert pad_x == 0.0
    assert pad_y == 0.0
    # Top row should be white (1.0), not gray letterbox padding (114/255).
    assert float(blob[0, 0, 0, 0]) == pytest.approx(1.0, abs=1e-4)


def test_rtdetr_postprocess_normalized_cxcywh() -> None:
    backend = _make_backend(is_rtdetr=True, conf=0.2)
    # Single normalized [cx, cy, w, h, score, cls] box centered on a 640x360 frame.
    raw = np.array([[[0.5, 0.5, 0.2, 0.5, 0.85, 2.0]]], dtype=np.float32)
    dets = backend._postprocess(raw, src_w=640, src_h=360, scale=1.0, pad_x=0.0, pad_y=0.0)
    assert len(dets) == 1
    d = dets[0]
    assert d.class_id == 2
    assert d.class_name == "CAR"
    assert d.confidence == pytest.approx(0.85, abs=1e-5)
    assert d.xyxy == pytest.approx((256.0, 90.0, 384.0, 270.0), abs=1e-3)


def test_end2end_postprocess_pixel_xyxy() -> None:
    backend = _make_backend(is_rtdetr=False, conf=0.2)
    # Letterboxed 640x360 -> 640x640 has scale=1.0, pad_x=0.0, pad_y=140.0.
    raw = np.array([[[100.0, 190.0, 300.0, 390.0, 0.72, 9.0]]], dtype=np.float32)
    dets = backend._postprocess(raw, src_w=640, src_h=360, scale=1.0, pad_x=0.0, pad_y=140.0)
    assert len(dets) == 1
    d = dets[0]
    assert d.class_id == 9
    assert d.class_name == "MOTORCYCLE"
    assert d.xyxy == pytest.approx((100.0, 50.0, 300.0, 250.0), abs=1e-3)


def test_parity_matching_and_iou() -> None:
    assert _box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert _box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    ref = [
        Detection((10, 10, 50, 50), 0.9, 2, "CAR"),
        Detection((100, 100, 140, 140), 0.8, 9, "MOTORCYCLE"),
    ]
    cand = [
        Detection((11, 10, 50, 50), 0.88, 2, "CAR"),
        Detection((100, 100, 140, 140), 0.79, 1, "BICYCLE"),  # class mismatch
    ]
    m_any, u_ref, u_cand = match_detections(ref, cand, iou_thresh=0.5, class_aware=False)
    assert len(m_any) == 2 and not u_ref and not u_cand

    m_cls, u_ref_c, u_cand_c = match_detections(ref, cand, iou_thresh=0.5, class_aware=True)
    assert len(m_cls) == 1
    assert len(u_ref_c) == 1 and len(u_cand_c) == 1
