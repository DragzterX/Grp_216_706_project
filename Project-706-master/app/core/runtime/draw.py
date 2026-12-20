from __future__ import annotations

import cv2
import numpy as np

from app.core.models.types import Detection

PALETTE = [
    (56, 182, 255),
    (255, 153, 51),
    (124, 220, 74),
    (255, 99, 132),
    (186, 126, 255),
    (64, 220, 176),
    (255, 213, 74),
    (94, 160, 255),
    (255, 120, 200),
    (140, 200, 255),
    (200, 255, 124),
    (255, 180, 120),
    (160, 220, 220),
]


def resize_for_display(frame: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    if width <= max_width or max_width <= 0:
        return frame, 1.0
    scale = max_width / width
    resized = cv2.resize(
        frame,
        (max_width, int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def annotate(
    frame: np.ndarray, detections: list[Detection], scale: float = 1.0
) -> np.ndarray:
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value * scale)) for value in detection.xyxy)
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))
        color = PALETTE[detection.class_id % len(PALETTE)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{detection.class_name} {detection.confidence:.2f}"
        if detection.track_id is not None:
            label += f" #{detection.track_id}"
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        top = max(0, y1 - text_h - 8)
        right = min(width - 1, x1 + text_w + 8)
        cv2.rectangle(canvas, (x1, top), (right, max(0, y1 - 2)), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, max(text_h, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (10, 14, 18),
            1,
            cv2.LINE_AA,
        )
    return canvas


def encode_jpeg(frame: np.ndarray, quality: int = 82) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b""
    return buffer.tobytes()
