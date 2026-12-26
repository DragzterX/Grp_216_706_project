"""
bench_workers.py
================
Windows `spawn`-safe multiprocessing helpers for CSE706 parallel vehicle detection.

Design guarantees:
- NO top-level execution code (safe to import inside worker processes on Windows).
- Strict CPU isolation BEFORE model imports (`OMP_NUM_THREADS=1`, etc. + `cv2.setNumThreads(1)`).
- Explicit Windows core affinity pinning via `psutil.Process().cpu_affinity()` with
  read-back verification logged for every worker.
- Deterministic `(feed_id, frame_idx, class_id, conf, xyxy)` detection records.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. CPU Thread-Cap & Affinity Isolation Helpers
# ---------------------------------------------------------------------------

def apply_cpu_isolation(
    core_ids: Optional[List[int]] = None,
    intra_threads: int = 1,
    inter_threads: int = 1,
) -> Dict[str, Any]:
    """
    Pin this process to `core_ids` (if given) and cap BLAS/OpenMP/OpenCV/PyTorch threads.
    Must be called at worker start (ideally before importing heavy libraries).
    Returns a dict of verified read-back values for CSV logging.
    """
    os.environ["OMP_NUM_THREADS"] = str(intra_threads)
    os.environ["MKL_NUM_THREADS"] = str(intra_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(intra_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(intra_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(intra_threads)

    import psutil
    import cv2

    cv2.setNumThreads(intra_threads)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass

    proc = psutil.Process()
    affinity_error = None
    if core_ids:
        try:
            proc.cpu_affinity(list(core_ids))
        except Exception as exc:
            affinity_error = str(exc)

    try:
        actual_affinity = sorted(proc.cpu_affinity())
    except Exception:
        actual_affinity = []

    try:
        import torch
        torch.set_num_threads(intra_threads)
        try:
            torch.set_num_interop_threads(inter_threads)
        except RuntimeError:
            # Can only be set once per process before parallel work starts
            pass
        torch_threads = torch.get_num_threads()
    except Exception:
        torch_threads = None

    return {
        "pid": os.getpid(),
        "requested_cores": list(core_ids) if core_ids else [],
        "actual_affinity": actual_affinity,
        "affinity_mask": ",".join(str(c) for c in actual_affinity),
        "affinity_error": affinity_error,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "cv2_threads": cv2.getNumThreads(),
        "torch_threads": torch_threads,
    }


def build_core_schedule(physical_cores: int, logical_cores: int) -> Dict[str, List[int]]:
    """
    Build deterministic Windows core ID lists favoring distinct physical cores first.
    On Intel i5-12400F (6P / 12T), even IDs [0, 2, 4, 6, 8, 10] map to physical cores
    and odd IDs [1, 3, 5, 7, 9, 11] are their SMT siblings.
    """
    if logical_cores >= 2 * physical_cores and physical_cores > 0:
        physical_ids = [2 * i for i in range(physical_cores)]
        smt_ids = [2 * i + 1 for i in range(physical_cores)]
        ordered = physical_ids + smt_ids
    else:
        physical_ids = list(range(min(physical_cores, logical_cores)))
        ordered = list(range(logical_cores))

    return {
        "physical_ids": physical_ids,
        "ordered_logical_ids": ordered,
    }


# ---------------------------------------------------------------------------
# 2. Preprocessing & Model Loader Helpers
# ---------------------------------------------------------------------------

def letterbox_bgr(img_bgr, target_size: int = 640, color: Tuple[int, int, int] = (114, 114, 114)):
    """Resize preserving aspect ratio with padding to `(target_size, target_size)`."""
    import cv2
    import numpy as np

    h, w = img_bgr.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (left, top)


def load_ultralytics_model(model_path: str, model_name: str):
    """Load YOLO or RT-DETR model using ultralytics."""
    from ultralytics import YOLO, RTDETR

    if "rtdetr" in model_name.lower():
        return RTDETR(model_path)
    return YOLO(model_path)


def _extract_ultralytics_detections(
    result,
    feed_id: int,
    frame_idx: int,
    timestamp_s: float,
    names: Dict[int, str],
) -> List[Dict[str, Any]]:
    """Convert one ultralytics Result into standardized DetectionRecord dicts."""
    records: List[Dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return records

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)

    for box, conf, cls_id in zip(xyxy, confs, clss):
        cid = int(cls_id)
        records.append({
            "feed_id": int(feed_id),
            "frame_idx": int(frame_idx),
            "timestamp_s": float(timestamp_s),
            "class_id": cid,
            "class_name": names.get(cid, f"CLASS_{cid}"),
            "conf": float(conf),
            "x1": float(box[0]),
            "y1": float(box[1]),
            "x2": float(box[2]),
            "y2": float(box[3]),
        })
    return records


def _run_onnx_cpu_single(
    session,
    input_name: str,
    img_bgr,
    img_size: int,
    conf_thresh: float,
    feed_id: int,
    frame_idx: int,
    timestamp_s: float,
    names: Dict[int, str],
    model_name: str,
) -> List[Dict[str, Any]]:
    """
    Minimal ONNX Runtime CPU inference helper for single 640x640 letterboxed image.
    Supports both YOLO-style outputs (1, N, 6) / (1, 4+C, N) and RT-DETR outputs.
    """
    import cv2
    import numpy as np

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    outputs = session.run(None, {input_name: tensor})
    out = outputs[0]

    if out.ndim == 3:
        out = out[0]

    records: List[Dict[str, Any]] = []
    # Case 1: End-to-end (N, 6) -> [x1, y1, x2, y2, conf, cls_id]
    if out.ndim == 2 and out.shape[1] == 6:
        for row in out:
            conf = float(row[4])
            if conf < conf_thresh:
                continue
            cid = int(row[5])
            records.append({
                "feed_id": int(feed_id),
                "frame_idx": int(frame_idx),
                "timestamp_s": float(timestamp_s),
                "class_id": cid,
                "class_name": names.get(cid, f"CLASS_{cid}"),
                "conf": conf,
                "x1": float(row[0]),
                "y1": float(row[1]),
                "x2": float(row[2]),
                "y2": float(row[3]),
            })
        return records

    # Case 2: RT-DETR / normalized cxcywh + class scores (N, 4+C)
    if "rtdetr" in model_name.lower() and out.ndim == 2 and out.shape[1] > 4:
        boxes_cxcywh = out[:, :4]
        scores = out[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(scores)), cls_ids]
        mask = confs >= conf_thresh
        for b, conf, cid in zip(boxes_cxcywh[mask], confs[mask], cls_ids[mask]):
            cx, cy, w, h = b * img_size if b.max() <= 2.0 else b
            cid = int(cid)
            records.append({
                "feed_id": int(feed_id),
                "frame_idx": int(frame_idx),
                "timestamp_s": float(timestamp_s),
                "class_id": cid,
                "class_name": names.get(cid, f"CLASS_{cid}"),
                "conf": float(conf),
                "x1": float(cx - w / 2.0),
                "y1": float(cy - h / 2.0),
                "x2": float(cx + w / 2.0),
                "y2": float(cy + h / 2.0),
            })
        return records

    # Case 3: Classic YOLO raw (4+C, N) -> transpose to (N, 4+C) + NMS
    if out.ndim == 2 and out.shape[0] < out.shape[1]:
        out = out.T
    if out.ndim == 2 and out.shape[1] > 4:
        boxes_cxcywh = out[:, :4]
        scores = out[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(scores)), cls_ids]
        mask = confs >= conf_thresh
        boxes_cxcywh = boxes_cxcywh[mask]
        confs = confs[mask]
        cls_ids = cls_ids[mask]
        if len(confs) == 0:
            return records
        # cv2.dnn.NMSBoxes expects [x, y, w, h]
        xywh = np.column_stack([
            boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0,
            boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0,
            boxes_cxcywh[:, 2],
            boxes_cxcywh[:, 3],
        ]).tolist()
        keep = cv2.dnn.NMSBoxes(xywh, confs.tolist(), conf_thresh, 0.45)
        if len(keep) > 0:
            for idx in np.array(keep).flatten():
                x, y, w, h = xywh[idx]
                cid = int(cls_ids[idx])
                records.append({
                    "feed_id": int(feed_id),
                    "frame_idx": int(frame_idx),
                    "timestamp_s": float(timestamp_s),
                    "class_id": cid,
                    "class_name": names.get(cid, f"CLASS_{cid}"),
                    "conf": float(confs[idx]),
                    "x1": float(x),
                    "y1": float(y),
                    "x2": float(x + w),
                    "y2": float(y + h),
                })
    return records


# ---------------------------------------------------------------------------
# 3. CPU-Only Scaling Worker (Cell 10)
# ---------------------------------------------------------------------------

def cpu_infer_worker(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Spawn-safe worker process for Cell 10 (CPU-Only core scaling).
    Processes a pre-assigned shard of frames `(feed_id, frame_idx, timestamp_s, img_bgr)`
    with strict thread caps and optional Windows CPU affinity pinning.
    """
    core_ids = args.get("core_ids")
    intra_threads = int(args.get("intra_threads", 1))
    inter_threads = int(args.get("inter_threads", 1))
    isolation_info = apply_cpu_isolation(
        core_ids=core_ids,
        intra_threads=intra_threads,
        inter_threads=inter_threads,
    )

    model_path = args["model_path"]
    model_name = args["model_name"]
    model_format = args["model_format"].lower().lstrip(".")
    img_size = int(args["img_size"])
    conf_thresh = float(args["conf_thresh"])
    names: Dict[int, str] = args["names"]
    frames: List[Tuple[int, int, float, Any]] = args["frames"]

    t_load_start = time.perf_counter()
    if model_format == "onnx":
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_threads
        sess_opts.inter_op_num_threads = inter_threads
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        input_name = session.get_inputs()[0].name
        model = None
    else:
        model = load_ultralytics_model(model_path, model_name)
        session = None
        input_name = ""
    load_s = time.perf_counter() - t_load_start

    # Warmup (1 frame) so lazy graph initialization doesn't pollute timing
    if frames:
        _, _, _, warm_img = frames[0]
        if model_format == "onnx":
            _run_onnx_cpu_single(
                session, input_name, warm_img, img_size, conf_thresh, 0, -1, 0.0, names, model_name
            )
        else:
            _ = model.predict(
                source=warm_img, imgsz=img_size, conf=conf_thresh,
                device="cpu", verbose=False
            )

    detections: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    t_run_start = time.perf_counter()
    for feed_id, frame_idx, timestamp_s, img_bgr in frames:
        t0 = time.perf_counter()
        if model_format == "onnx":
            recs = _run_onnx_cpu_single(
                session, input_name, img_bgr, img_size, conf_thresh,
                feed_id, frame_idx, timestamp_s, names, model_name,
            )
        else:
            res = model.predict(
                source=img_bgr, imgsz=img_size, conf=conf_thresh,
                device="cpu", verbose=False
            )
            recs = _extract_ultralytics_detections(res[0], feed_id, frame_idx, timestamp_s, names)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        detections.extend(recs)
    worker_wall_s = time.perf_counter() - t_run_start

    return {
        "worker_id": args.get("worker_id", 0),
        "isolation": isolation_info,
        "load_s": load_s,
        "worker_wall_s": worker_wall_s,
        "frames_processed": len(frames),
        "latencies_ms": latencies_ms,
        "detections": detections,
    }


# ---------------------------------------------------------------------------
# 4. Hybrid CPU Decode/Preprocess Producer Worker (Cell 13)
# ---------------------------------------------------------------------------

def hybrid_decode_worker(
    worker_id: int,
    assigned_feeds: List[Dict[str, Any]],
    frames_per_feed: int,
    frame_stride: int,
    img_size: int,
    core_ids: Optional[List[int]],
    out_queue,
    start_barrier,
    stats_queue,
) -> None:
    """
    Spawn-safe producer process for Cell 13 (CPU + GPU Hybrid Pipeline).
    Opens all assigned video handles BEFORE waiting on `start_barrier` so the
    concurrent 4-feed capture contract holds strictly.
    Decodes + letterboxes frames and pushes them into the bounded `out_queue`.
    """
    isolation_info = apply_cpu_isolation(core_ids=core_ids, intra_threads=1, inter_threads=1)
    import cv2

    # Open all assigned captures before synchronized start
    caps = []
    for feed in assigned_feeds:
        cap = cv2.VideoCapture(feed["path"])
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {feed['path']}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        caps.append({
            "feed_id": int(feed["feed_id"]),
            "cap": cap,
            "fps": float(fps),
            "read_idx": 0,
            "kept": 0,
        })

    # Synchronize all producers with the GPU consumer
    if start_barrier is not None:
        start_barrier.wait()

    t_start = time.perf_counter()
    decode_ms_list: List[float] = []
    preprocess_ms_list: List[float] = []
    frames_sent = 0

    try:
        while any(c["kept"] < frames_per_feed for c in caps):
            for c in caps:
                if c["kept"] >= frames_per_feed:
                    continue
                t0 = time.perf_counter()
                ok, frame = c["cap"].read()
                t1 = time.perf_counter()
                if not ok:
                    c["kept"] = frames_per_feed  # EOF safeguard
                    continue

                cur_idx = c["read_idx"]
                c["read_idx"] += 1
                if cur_idx % frame_stride != 0:
                    continue

                decode_ms = (t1 - t0) * 1000.0
                tp0 = time.perf_counter()
                padded, _, _ = letterbox_bgr(frame, target_size=img_size)
                preprocess_ms = (time.perf_counter() - tp0) * 1000.0

                timestamp_s = cur_idx / c["fps"]
                out_queue.put({
                    "feed_id": c["feed_id"],
                    "frame_idx": cur_idx,
                    "timestamp_s": timestamp_s,
                    "img": padded,
                    "decode_ms": decode_ms,
                    "preprocess_ms": preprocess_ms,
                })
                decode_ms_list.append(decode_ms)
                preprocess_ms_list.append(preprocess_ms)
                c["kept"] += 1
                frames_sent += 1
    finally:
        for c in caps:
            c["cap"].release()
        out_queue.put(None)  # sentinel per worker
        worker_wall_s = time.perf_counter() - t_start
        stats_queue.put({
            "worker_id": worker_id,
            "isolation": isolation_info,
            "frames_sent": frames_sent,
            "worker_wall_s": worker_wall_s,
            "decode_ms_list": decode_ms_list,
            "preprocess_ms_list": preprocess_ms_list,
        })
