"""PyTorch (.pt) vs ONNX (.onnx) parity checker for Vehicle Detection models.

Compares ``TorchBackend`` and ``OnnxBackend`` (the exact inference paths used
by the app) on frames from a video or image directory, measuring:
  - Raw ONNX output shape & coordinate range sanity (pixel vs normalized)
  - Matched box IoU (mean / median / min)
  - Class label agreement %
  - Confidence drift (mean / max absolute delta)
  - Per-frame latency (mean / median / p95 ms) and FPS

Saves JSON and Markdown reports to ``data/reports/parity_report.{json,md}``.

Usage:
    python scripts/check_parity.py
    python scripts/check_parity.py --video data/samples/sample1.mp4 --frames 20 --conf 0.003
    python scripts/check_parity.py --pt data/models/rtdetr-l.pt --onnx data/models/rtdetr-l.onnx --devices cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.core.models.backends import create_backend  # noqa: E402
from app.core.models.registry import extract_model_metadata  # noqa: E402
from app.core.models.types import Detection, ModelInfo  # noqa: E402
from app.infra.config import AppConfig  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def match_detections(
    ref: list[Detection],
    cand: list[Detection],
    iou_thresh: float = 0.5,
    class_aware: bool = False,
) -> tuple[list[tuple[Detection, Detection, float]], list[Detection], list[Detection]]:
    """Greedy maximum-IoU one-to-one matching between reference and candidate detections."""
    pairs: list[tuple[float, int, int]] = []
    for i, r in enumerate(ref):
        for j, c in enumerate(cand):
            if class_aware and r.class_id != c.class_id:
                continue
            iou = _box_iou(r.xyxy, c.xyxy)
            if iou >= iou_thresh:
                pairs.append((iou, i, j))
    pairs.sort(key=lambda item: item[0], reverse=True)

    used_ref: set[int] = set()
    used_cand: set[int] = set()
    matches: list[tuple[Detection, Detection, float]] = []
    for iou, i, j in pairs:
        if i in used_ref or j in used_cand:
            continue
        used_ref.add(i)
        used_cand.add(j)
        matches.append((ref[i], cand[j], iou))

    unmatched_ref = [r for i, r in enumerate(ref) if i not in used_ref]
    unmatched_cand = [c for j, c in enumerate(cand) if j not in used_cand]
    return matches, unmatched_ref, unmatched_cand


def _build_model_info(path: Path) -> ModelInfo:
    meta = extract_model_metadata(path)
    return ModelInfo(
        id=0,
        name=path.stem,
        path=str(path),
        format=path.suffix.lstrip(".").lower(),
        arch=meta.get("arch"),
        task=meta.get("task"),
        nc=int(meta.get("nc", 0)),
        names=meta.get("names", {}),
        imgsz=meta.get("imgsz", (640, 640)),
    )


def _load_frames(video: Path | None, images_dir: Path | None, max_frames: int, stride: int) -> tuple[list[np.ndarray], str]:
    frames: list[np.ndarray] = []
    if images_dir is not None:
        files = sorted(
            p for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        for p in files[:max_frames]:
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(img)
        return frames, f"images:{images_dir}"

    if video is None:
        raise ValueError("Provide --video or --images")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    idx = 0
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(1, stride) == 0:
                frames.append(frame)
            idx += 1
    finally:
        cap.release()
    return frames, f"video:{video.name}"


def _inspect_raw_onnx(onnx_backend: Any, frame: np.ndarray) -> dict[str, Any]:
    blob, _scale, _pad_x, _pad_y = onnx_backend._preprocess(frame)
    outputs = onnx_backend._session.run(None, {onnx_backend._input_name: blob})
    arr = np.asarray(outputs[0])
    info: dict[str, Any] = {
        "output_shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "is_rtdetr": bool(getattr(onnx_backend, "_is_rtdetr", False)),
    }
    if arr.ndim == 3:
        mat = arr[0]
        if mat.shape[1] == 6 and mat.shape[0] <= 1000:
            info["layout"] = "end2end_6col"
            info["coord_min"] = [round(float(v), 4) for v in mat[:, :4].min(axis=0)]
            info["coord_max"] = [round(float(v), 4) for v in mat[:, :4].max(axis=0)]
            info["score_max"] = round(float(mat[:, 4].max()), 6)
            info["coord_format"] = (
                "normalized_cxcywh"
                if (info["is_rtdetr"] or float(mat[:, :4].max()) <= 1.5)
                else "pixel_xyxy"
            )
        else:
            if mat.shape[0] < mat.shape[1]:
                mat = mat.T
            info["layout"] = "yolo_anchors"
            info["box_min"] = [round(float(v), 3) for v in mat[:, :4].min(axis=0)]
            info["box_max"] = [round(float(v), 3) for v in mat[:, :4].max(axis=0)]
            info["score_max"] = round(float(mat[:, 4:].max()), 6)
            info["coord_format"] = "pixel_cxcywh"
    return info


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _evaluate_pair(
    pt_path: Path,
    onnx_path: Path,
    frames: list[np.ndarray],
    device: str,
    conf: float,
    iou: float,
    imgsz: int,
    match_iou: float,
) -> dict[str, Any]:
    pt_info = _build_model_info(pt_path)
    onnx_info = _build_model_info(onnx_path)
    cfg = AppConfig(device=device, conf=conf, iou=iou, imgsz=imgsz)

    pt_backend = create_backend(pt_info, cfg)
    onnx_backend = create_backend(onnx_info, cfg)

    t0 = time.perf_counter()
    pt_backend.load()
    pt_load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    onnx_backend.load()
    onnx_load_s = time.perf_counter() - t0

    raw_info = _inspect_raw_onnx(onnx_backend, frames[0]) if frames else {}

    pt_times: list[float] = []
    onnx_times: list[float] = []
    total_ref = 0
    total_cand = 0
    matched_ious: list[float] = []
    conf_deltas: list[float] = []
    class_agree = 0
    matched_agnostic = 0
    matched_class_aware = 0

    try:
        for frame in frames:
            t = time.perf_counter()
            pt_dets = pt_backend.detect([frame])[0]
            pt_times.append((time.perf_counter() - t) * 1000.0)

            t = time.perf_counter()
            onnx_dets = onnx_backend.detect([frame])[0]
            onnx_times.append((time.perf_counter() - t) * 1000.0)

            total_ref += len(pt_dets)
            total_cand += len(onnx_dets)

            m_any, _, _ = match_detections(pt_dets, onnx_dets, iou_thresh=match_iou, class_aware=False)
            matched_agnostic += len(m_any)
            for ref_d, cand_d, box_iou in m_any:
                matched_ious.append(box_iou)
                conf_deltas.append(abs(cand_d.confidence - ref_d.confidence))
                if ref_d.class_id == cand_d.class_id:
                    class_agree += 1

            m_cls, _, _ = match_detections(pt_dets, onnx_dets, iou_thresh=match_iou, class_aware=True)
            matched_class_aware += len(m_cls)
    finally:
        pt_backend.close()
        onnx_backend.close()

    precision = (matched_class_aware / total_cand) if total_cand else None
    recall = (matched_class_aware / total_ref) if total_ref else None
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )
    class_acc = (class_agree / matched_agnostic) if matched_agnostic else None

    return {
        "model": pt_path.stem,
        "pt_path": str(pt_path),
        "onnx_path": str(onnx_path),
        "device_requested": device,
        "pt_desc": pt_backend.describe(),
        "onnx_desc": onnx_backend.describe(),
        "pt_load_s": round(pt_load_s, 2),
        "onnx_load_s": round(onnx_load_s, 2),
        "raw_onnx": raw_info,
        "frames": len(frames),
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "match_iou": match_iou,
        "pt_detections": total_ref,
        "onnx_detections": total_cand,
        "matched_agnostic": matched_agnostic,
        "matched_class_aware": matched_class_aware,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "class_agreement": round(class_acc, 4) if class_acc is not None else None,
        "iou_mean": round(float(np.mean(matched_ious)), 4) if matched_ious else None,
        "iou_median": round(float(np.median(matched_ious)), 4) if matched_ious else None,
        "iou_min": round(float(np.min(matched_ious)), 4) if matched_ious else None,
        "conf_drift_mean": round(float(np.mean(conf_deltas)), 6) if conf_deltas else None,
        "conf_drift_max": round(float(np.max(conf_deltas)), 6) if conf_deltas else None,
        "pt_latency": _latency_stats(pt_times),
        "onnx_latency": _latency_stats(onnx_times),
    }


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val}{suffix}"


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ONNX vs PyTorch Parity Report",
        "",
        f"- Generated: `{report['timestamp']}`",
        f"- Source: `{report['source']}` ({report['frame_count']} frames, {report['frame_size']})",
        f"- Parameters: `conf={report['conf']}`, `iou={report['iou']}`, `imgsz={report['imgsz']}`, `match_iou={report['match_iou']}`",
        "",
        "## Summary",
        "",
        "| Model | Device | Raw Format | PT / ONNX dets | Class Match | Mean IoU | Min IoU | Mean / Max Conf Δ | PT mean ms (FPS) | ONNX mean ms (FPS) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        raw_fmt = r["raw_onnx"].get("coord_format", "unknown")
        cls_pct = f"{r['class_agreement'] * 100:.1f}%" if r["class_agreement"] is not None else "n/a"
        drift = (
            f"{r['conf_drift_mean']:.5f} / {r['conf_drift_max']:.5f}"
            if r["conf_drift_mean"] is not None
            else "n/a"
        )
        pt_lat = f"{r['pt_latency']['mean_ms']:.1f} ({r['pt_latency']['fps']:.1f})"
        ox_lat = f"{r['onnx_latency']['mean_ms']:.1f} ({r['onnx_latency']['fps']:.1f})"
        lines.append(
            f"| `{r['model']}` | `{r['device_requested']}` | `{raw_fmt}` | "
            f"{r['pt_detections']} / {r['onnx_detections']} | {cls_pct} | "
            f"{_fmt(r['iou_mean'])} | {_fmt(r['iou_min'])} | {drift} | {pt_lat} | {ox_lat} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- `OnnxBackend` handles Ultralytics `RTDETRDecoder` `(1, 300, 6)` outputs as "
        "normalized `[cx, cy, w, h, score, cls]` with direct (non-letterboxed) resize."
    )
    lines.append(
        "- If a row shows `n/a` for IoU / Class Match, no boxes passed `--conf` on the "
        "sampled frames (common on synthetic clips; re-run on real traffic video)."
    )
    lines.append("")
    lines.append("## Raw ONNX Inspection")
    lines.append("")
    for r in report["results"]:
        lines.append(f"### `{r['model']}` (`{r['device_requested']}`)")
        lines.append(f"- PT backend: `{r['pt_desc']}` (load {r['pt_load_s']:.2f}s)")
        lines.append(f"- ONNX backend: `{r['onnx_desc']}` (load {r['onnx_load_s']:.2f}s)")
        lines.append(f"- Raw output: `{json.dumps(r['raw_onnx'])}`")
        lines.append("")
    return "\n".join(lines)


def _discover_pairs(models_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for pt in sorted(models_dir.glob("*.pt")):
        onnx = pt.with_suffix(".onnx")
        if onnx.exists():
            pairs.append((pt, onnx))
    return pairs


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PyTorch (.pt) vs ONNX (.onnx) detections and latency",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pt", type=Path, help="Single .pt model path")
    parser.add_argument("--onnx", type=Path, help="Single .onnx model path")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "data" / "models")
    parser.add_argument("--video", type=Path, default=ROOT / "data" / "samples" / "sample1.mp4")
    parser.add_argument("--images", type=Path, default=None, help="Optional directory of test images")
    parser.add_argument("--frames", type=int, default=10, help="Number of frames/images to evaluate")
    parser.add_argument("--stride", type=int, default=3, help="Frame sampling stride for videos")
    parser.add_argument("--devices", default="cuda,cpu", help="Comma-separated devices (cuda,cpu)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--match-iou", type=float, default=0.5, help="IoU threshold for parity matching")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "reports")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(argv if argv is not None else sys.argv[1:]))

    if args.pt or args.onnx:
        if not (args.pt and args.onnx):
            print("ERROR: --pt and --onnx must be provided together", file=sys.stderr)
            return 2
        pairs = [(args.pt.resolve(), args.onnx.resolve())]
    else:
        pairs = _discover_pairs(args.models_dir.resolve())
        if not pairs:
            print(f"ERROR: no matching .pt/.onnx pairs in {args.models_dir}", file=sys.stderr)
            return 2

    frames, source_label = _load_frames(
        video=args.video.resolve() if args.images is None else None,
        images_dir=args.images.resolve() if args.images is not None else None,
        max_frames=max(1, args.frames),
        stride=max(1, args.stride),
    )
    if not frames:
        print(f"ERROR: no frames loaded from {source_label}", file=sys.stderr)
        return 2

    h, w = frames[0].shape[:2]
    devices = [d.strip().lower() for d in args.devices.split(",") if d.strip()]
    results: list[dict[str, Any]] = []

    for pt_path, onnx_path in pairs:
        for device in devices:
            print(f"[parity] {pt_path.stem} ({device}) on {len(frames)} frames (conf={args.conf})...")
            res = _evaluate_pair(
                pt_path=pt_path,
                onnx_path=onnx_path,
                frames=frames,
                device=device,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                match_iou=args.match_iou,
            )
            results.append(res)
            print(
                f"  format={res['raw_onnx'].get('coord_format')}  "
                f"dets(pt/onnx)={res['pt_detections']}/{res['onnx_detections']}  "
                f"iou_mean={_fmt(res['iou_mean'])}  "
                f"cls_match={_fmt(res['class_agreement'])}  "
                f"conf_Δ={_fmt(res['conf_drift_max'])}  "
                f"lat(ms)={res['pt_latency']['mean_ms']:.1f}/{res['onnx_latency']['mean_ms']:.1f}"
            )

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source_label,
        "frame_count": len(frames),
        "frame_size": f"{w}x{h}",
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "match_iou": args.match_iou,
        "results": results,
    }

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "parity_report.json"
    md_path = out_dir / "parity_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"[parity] saved {json_path}")
    print(f"[parity] saved {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
