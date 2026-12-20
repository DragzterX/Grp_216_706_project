from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from app.core.models.types import Detection, ModelInfo

log = logging.getLogger(__name__)


def _add_cuda_dll_dirs() -> None:
    """Make torch's bundled CUDA/cuDNN DLLs visible to onnxruntime-gpu.

    onnxruntime-gpu needs cuDNN 9 on the DLL search path. PyTorch ships it in
    ``torch/lib`` but only exports it once torch is imported. Importing torch
    here would add several seconds of startup, so the directory is registered
    directly instead.
    """
    if sys.platform != "win32":
        return
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        return
    torch_dir = Path(spec.origin).parent
    candidates = [torch_dir / "lib"]
    nvidia_root = torch_dir.parent / "nvidia"
    if nvidia_root.is_dir():
        candidates.extend(sorted(nvidia_root.glob("*/bin")))
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        try:
            os.add_dll_directory(str(candidate))
        except OSError:
            log.debug("Could not register DLL directory %s", candidate)
        os.environ["PATH"] = f"{candidate}{os.pathsep}{os.environ.get('PATH', '')}"


class OnnxBackend:
    """ONNX Runtime backend supporting YOLO-style and end-to-end DETR outputs."""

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
        self.device = "cpu"
        self._session = None
        self._input_name: str | None = None
        self._in_w = imgsz
        self._in_h = imgsz
        self._names = dict(model.names)
        self._is_rtdetr = model.is_rtdetr

    def load(self) -> None:
        if self.device_pref != "cpu":
            _add_cuda_dll_dirs()

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = self.cpu_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        providers = ["CPUExecutionProvider"]
        if self.device_pref != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        try:
            self._session = ort.InferenceSession(
                self.model_info.path, options, providers=providers
            )
        except Exception:  # noqa: BLE001
            log.exception("ONNX session failed with %s, retrying on CPU", providers)
            self._session = ort.InferenceSession(
                self.model_info.path, options, providers=["CPUExecutionProvider"]
            )

        active = self._session.get_providers()
        self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"

        try:
            meta = self._session.get_modelmeta().custom_metadata_map or {}
        except Exception:  # noqa: BLE001
            meta = {}
        head = str(meta.get("head", "")).lower()
        desc = str(meta.get("description", "")).lower()
        if "rtdetr" in head or "rt-detr" in desc or "rtdetr" in desc:
            self._is_rtdetr = True

        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        shape = input_meta.shape
        if len(shape) == 4:
            height = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else self.imgsz
            width = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else self.imgsz
            self._in_h, self._in_w = int(height), int(width)

        dummy = np.zeros((self._in_h, self._in_w, 3), dtype=np.uint8)
        self.detect([dummy])
        log.info("Warmup complete: %s", self.describe())

    def detect(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        if self._session is None:
            raise RuntimeError("Model is not loaded")
        return [self._detect_one(frame) for frame in frames]

    def _detect_one(self, frame: np.ndarray) -> list[Detection]:
        blob, scale, pad_x, pad_y = self._preprocess(frame)
        outputs = self._session.run(None, {self._input_name: blob})
        return self._postprocess(
            outputs[0], frame.shape[1], frame.shape[0], scale, pad_x, pad_y
        )

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        height, width = frame.shape[:2]
        if self._is_rtdetr:
            # Ultralytics RT-DETR stretches directly to (in_w, in_h) with no letterbox.
            canvas = cv2.resize(
                frame, (self._in_w, self._in_h), interpolation=cv2.INTER_LINEAR
            )
            scale, left, top = 1.0, 0.0, 0.0
        else:
            scale = min(self._in_w / width, self._in_h / height)
            new_w, new_h = int(round(width * scale)), int(round(height * scale))
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            pad_w = self._in_w - new_w
            pad_h = self._in_h - new_h
            left = pad_w // 2
            top = pad_h // 2
            right = pad_w - left
            bottom = pad_h - top
            canvas = cv2.copyMakeBorder(
                resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(blob), scale, float(left), float(top)

    def _postprocess(
        self,
        output: np.ndarray,
        src_w: int,
        src_h: int,
        scale: float,
        pad_x: float,
        pad_y: float,
    ) -> list[Detection]:
        array = np.asarray(output)
        if array.ndim == 3:
            array = array[0]
        if array.ndim != 2 or array.size == 0:
            return []

        detections: list[Detection] = []
        end2end = array.shape[1] == 6 and array.shape[0] <= 1000

        if end2end:
            # Ultralytics RTDETRDecoder exports (1, 300, 6) as normalized [cx, cy, w, h, score, cls].
            # YOLO end2end exports pixel [x1, y1, x2, y2, score, cls] in letterbox space.
            is_norm_cxcywh = self._is_rtdetr or float(np.max(array[:, :4])) <= 1.5
            for row in array:
                c0, c1, c2, c3, score, class_id = row.tolist()
                if score < self.conf:
                    continue
                if is_norm_cxcywh:
                    x1 = (c0 - c2 / 2.0) * src_w
                    y1 = (c1 - c3 / 2.0) * src_h
                    x2 = (c0 + c2 / 2.0) * src_w
                    y2 = (c1 + c3 / 2.0) * src_h
                    detection = self._make_detection(
                        x1, y1, x2, y2, score, int(class_id),
                        1.0, 0.0, 0.0, src_w, src_h,
                    )
                else:
                    detection = self._make_detection(
                        c0, c1, c2, c3, score, int(class_id),
                        scale, pad_x, pad_y, src_w, src_h,
                    )
                if detection is not None:
                    detections.append(detection)
        else:
            if array.shape[0] < array.shape[1]:
                array = array.T
            boxes = array[:, :4]
            scores_all = array[:, 4:]
            if scores_all.size == 0:
                return []

            class_ids = np.argmax(scores_all, axis=1)
            scores = scores_all[np.arange(len(class_ids)), class_ids]
            mask = scores >= self.conf
            if not np.any(mask):
                return []

            boxes = boxes[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

            xyxy = np.empty_like(boxes)
            xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
            xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
            xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
            xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0

            keep = self._nms_classwise(xyxy, scores, class_ids)
            keep = sorted(keep, key=lambda index: float(scores[index]), reverse=True)[: self.max_det]

            for index in keep:
                x1, y1, x2, y2 = xyxy[index].tolist()
                detection = self._make_detection(
                    x1, y1, x2, y2, float(scores[index]), int(class_ids[index]),
                    scale, pad_x, pad_y, src_w, src_h,
                )
                if detection is not None:
                    detections.append(detection)

        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections[: self.max_det]

    def _make_detection(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        score: float,
        class_id: int,
        scale: float,
        pad_x: float,
        pad_y: float,
        src_w: int,
        src_h: int,
    ) -> Detection | None:
        x1 = (x1 - pad_x) / scale
        x2 = (x2 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        y2 = (y2 - pad_y) / scale

        x1 = max(0.0, min(float(src_w - 1), x1))
        x2 = max(0.0, min(float(src_w - 1), x2))
        y1 = max(0.0, min(float(src_h - 1), y1))
        y2 = max(0.0, min(float(src_h - 1), y2))

        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            return None

        return Detection(
            xyxy=(x1, y1, x2, y2),
            confidence=float(score),
            class_id=int(class_id),
            class_name=str(self._names.get(int(class_id), class_id)),
        )

    def _nms_classwise(
        self, boxes_xyxy: np.ndarray, scores: np.ndarray, classes: np.ndarray
    ) -> list[int]:
        keep: list[int] = []
        for class_id in np.unique(classes):
            indices = np.where(classes == class_id)[0]
            rects = [
                (
                    float(boxes_xyxy[i][0]),
                    float(boxes_xyxy[i][1]),
                    float(boxes_xyxy[i][2] - boxes_xyxy[i][0]),
                    float(boxes_xyxy[i][3] - boxes_xyxy[i][1]),
                )
                for i in indices
            ]
            try:
                picked = cv2.dnn.NMSBoxes(
                    rects,
                    [float(scores[i]) for i in indices],
                    float(self.conf),
                    float(self.iou),
                )
            except cv2.error:
                picked = list(range(len(indices)))
            if picked is None or len(picked) == 0:
                continue
            for offset in np.array(picked).reshape(-1).tolist():
                keep.append(int(indices[offset]))
        return keep

    def describe(self) -> str:
        where = "CUDA" if self.device == "cuda" else "CPU"
        kind = "ONNX/RT-DETR" if self._is_rtdetr else "ONNX"
        return f"{kind} - {where} - {self._in_w}x{self._in_h}"

    def close(self) -> None:
        self._session = None
