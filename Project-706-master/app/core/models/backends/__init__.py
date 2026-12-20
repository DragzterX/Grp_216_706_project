from __future__ import annotations

from app.core.models.types import ModelInfo


def create_backend(model: ModelInfo, cfg):
    kwargs = dict(
        model=model,
        conf=float(cfg.conf),
        iou=float(cfg.iou),
        imgsz=int(cfg.imgsz),
        max_det=int(cfg.max_det),
        device=cfg.device,
        cpu_threads=int(getattr(cfg, "cpu_threads", 1) or 1),
    )
    if model.format.lower() == "onnx":
        from app.core.models.backends.onnx_backend import OnnxBackend

        return OnnxBackend(**kwargs)

    from app.core.models.backends.torch_backend import TorchBackend

    return TorchBackend(**kwargs)
