from __future__ import annotations

import logging

import numpy as np

from app.core.models.types import Detection, ModelInfo

log = logging.getLogger(__name__)


class TorchBackend:
    def __init__(
        self,
        model: ModelInfo,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        device: str,
        cpu_threads: int = 1,
    ) -> None:
        self.model_info = model
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det
        self.cpu_threads = max(1, int(cpu_threads))
        self.device_pref = (device or "auto").lower()
        self.device: str | int = "cpu"
        self._model = None
        self._names = dict(model.names)

    def load(self) -> None:
        from ultralytics import RTDETR, YOLO
        import torch

        torch.set_num_threads(self.cpu_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        loader = RTDETR if self.model_info.is_rtdetr else YOLO
        log.info("Loading %s with %s", self.model_info.path, loader.__name__)
        self._model = loader(self.model_info.path)
        self._names = {int(k): str(v) for k, v in (self._model.names or {}).items()} or self._names
        self.device = self._resolve_device()

        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self._model.predict(
            dummy,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        log.info("Warmup complete: %s", self.describe())

    def _resolve_device(self) -> str | int:
        if self.device_pref == "cpu":
            return "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                return 0
            log.warning("CUDA requested but unavailable, falling back to CPU")
        except Exception:  # noqa: BLE001
            log.exception("CUDA probe failed")
        return "cpu"

    def detect(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        if self._model is None:
            raise RuntimeError("Model is not loaded")
        results = self._model.predict(
            frames,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        batch: list[list[Detection]] = []
        for result in results:
            detections: list[Detection] = []
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confidences = boxes.conf.detach().cpu().numpy()
                classes = boxes.cls.detach().cpu().numpy().astype(int)
                names = getattr(result, "names", None) or self._names
                for coords, score, class_id in zip(xyxy, confidences, classes):
                    class_id = int(class_id)
                    detections.append(
                        Detection(
                            xyxy=(
                                float(coords[0]),
                                float(coords[1]),
                                float(coords[2]),
                                float(coords[3]),
                            ),
                            confidence=float(score),
                            class_id=class_id,
                            class_name=str(names.get(class_id, class_id)),
                        )
                    )
            batch.append(detections)
        return batch

    def describe(self) -> str:
        where = "GPU" if self.device != "cpu" else "CPU"
        return f"{self.model_info.arch or 'PyTorch'} - {where} - {self.imgsz}px"

    def close(self) -> None:
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
