from __future__ import annotations

from dataclasses import asdict, fields
from typing import Any

from app.core.models.types import Detection, ModelInfo
from app.infra.config import AppConfig


def detection_to_dict(detection: Detection) -> dict[str, Any]:
    return {
        "xyxy": [float(value) for value in detection.xyxy],
        "confidence": float(detection.confidence),
        "class_id": int(detection.class_id),
        "class_name": str(detection.class_name),
        "track_id": None if detection.track_id is None else int(detection.track_id),
    }


def detection_from_dict(payload: dict[str, Any]) -> Detection:
    xyxy = payload.get("xyxy") or (0.0, 0.0, 0.0, 0.0)
    return Detection(
        xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
        confidence=float(payload.get("confidence", 0.0)),
        class_id=int(payload.get("class_id", -1)),
        class_name=str(payload.get("class_name", "")),
        track_id=None if payload.get("track_id") is None else int(payload["track_id"]),
    )


def model_to_payload(model: ModelInfo) -> dict[str, Any]:
    payload = asdict(model)
    payload["names"] = {int(key): str(value) for key, value in model.names.items()}
    payload["imgsz"] = [int(model.imgsz[0]), int(model.imgsz[1])]
    return payload


def model_from_payload(payload: dict[str, Any]) -> ModelInfo:
    allowed = {item.name for item in fields(ModelInfo)}
    data = {key: value for key, value in payload.items() if key in allowed}
    data["names"] = {
        int(key): str(value) for key, value in (payload.get("names") or {}).items()
    }
    imgsz = payload.get("imgsz") or (640, 640)
    data["imgsz"] = (int(imgsz[0]), int(imgsz[1]))
    return ModelInfo(**data)


def config_to_payload(cfg: AppConfig) -> dict[str, Any]:
    return asdict(cfg)


def config_from_payload(payload: dict[str, Any]) -> AppConfig:
    allowed = {item.name for item in fields(AppConfig)}
    return AppConfig(**{key: value for key, value in payload.items() if key in allowed})
