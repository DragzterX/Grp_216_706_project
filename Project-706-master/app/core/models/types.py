from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None

    def xywh(self) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.xyxy
        return x1, y1, x2 - x1, y2 - y1


@dataclass
class ModelInfo:
    id: int
    name: str
    path: str
    format: str
    arch: Optional[str] = None
    task: Optional[str] = None
    nc: int = 0
    names: dict[int, str] = field(default_factory=dict)
    imgsz: tuple[int, int] = (640, 640)
    file_size: Optional[int] = None
    file_mtime: Optional[float] = None
    scan_error: Optional[str] = None

    @property
    def is_rtdetr(self) -> bool:
        return "RTDETR" in (self.arch or "").upper()

    @property
    def is_nms_free(self) -> bool:
        return self.is_rtdetr

    @property
    def label(self) -> str:
        bits = [self.format.upper()]
        if self.arch:
            bits.append(self.arch)
        if self.nc:
            bits.append(f"{self.nc} cls")
        return f"{self.name} ({' - '.join(bits)})"
