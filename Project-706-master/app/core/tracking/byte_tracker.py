from __future__ import annotations

import logging

import numpy as np

from app.core.models.types import Detection

log = logging.getLogger(__name__)


class ByteTracker:
    """Model-agnostic ByteTrack wrapper (one instance per source)."""

    def __init__(self, frame_rate: int = 30) -> None:
        import supervision as sv

        self._sv = sv
        self._frame_rate = max(1, int(frame_rate))
        self._tracker = self._build()

    def _build(self):
        return self._sv.ByteTrack(
            frame_rate=self._frame_rate,
            minimum_consecutive_frames=1,
        )

    def reset(self) -> None:
        self._tracker = self._build()

    def update(self, detections: list[Detection]) -> list[Detection]:
        if not detections:
            return []

        xyxy = np.asarray([det.xyxy for det in detections], dtype=np.float32)
        confidence = np.asarray([det.confidence for det in detections], dtype=np.float32)
        class_id = np.asarray([det.class_id for det in detections], dtype=np.int64)

        sv_detections = self._sv.Detections(
            xyxy=xyxy, confidence=confidence, class_id=class_id
        )
        tracked = self._tracker.update_with_detections(sv_detections)
        if tracked is None or len(tracked) == 0:
            return []

        names = {det.class_id: det.class_name for det in detections}
        tracked_class_ids = getattr(tracked, "class_id", None)
        tracked_ids = getattr(tracked, "tracker_id", None)

        results: list[Detection] = []
        for index in range(len(tracked)):
            class_id_value = (
                int(tracked_class_ids[index]) if tracked_class_ids is not None else -1
            )
            track_id_value = (
                int(tracked_ids[index]) if tracked_ids is not None else None
            )
            coords = tracked.xyxy[index]
            results.append(
                Detection(
                    xyxy=(
                        float(coords[0]),
                        float(coords[1]),
                        float(coords[2]),
                        float(coords[3]),
                    ),
                    confidence=float(tracked.confidence[index]),
                    class_id=class_id_value,
                    class_name=str(names.get(class_id_value, class_id_value)),
                    track_id=track_id_value,
                )
            )
        return results
