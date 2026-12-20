"""Headless pipeline self-test: decode -> detect -> track on a recorded video.

This does not start Qt; it exercises the same backend and tracker used by the
application so GPU/CPU setup can be validated from a terminal.

Usage:
    python scripts/selftest_pipeline.py --model D:\\path\\model.pt --video D:\\path\\clip.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from app.core.models.backends import create_backend  # noqa: E402
from app.core.models.registry import extract_model_metadata  # noqa: E402
from app.core.models.types import ModelInfo  # noqa: E402
from app.core.tracking.byte_tracker import ByteTracker  # noqa: E402
from app.infra.config import AppConfig  # noqa: E402


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the detection/tracking pipeline on a recorded video",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Path to a .pt or .onnx model")
    parser.add_argument("--video", required=True, help="Path to a recorded video")
    parser.add_argument("--frames", type=int, default=5, help="Number of frames to process")
    parser.add_argument("--start", type=int, default=0, help="First frame index")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(argv if argv is not None else sys.argv[1:]))

    model_path = Path(args.model).resolve()
    video_path = Path(args.video).resolve()
    for path in (model_path, video_path):
        if not path.exists():
            print(f"ERROR: missing file: {path}", file=sys.stderr)
            return 2

    meta = extract_model_metadata(model_path)
    info = ModelInfo(
        id=0,
        name=model_path.stem,
        path=str(model_path),
        format=model_path.suffix.lstrip(".").lower(),
        arch=meta.get("arch"),
        task=meta.get("task"),
        nc=int(meta.get("nc", 0)),
        names=meta.get("names", {}),
        imgsz=meta.get("imgsz", (640, 640)),
    )
    print(f"MODEL: {info.label}  names={len(info.names)}  imgsz={info.imgsz}")

    cfg = AppConfig(
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
    )
    backend = create_backend(info, cfg)
    load_start = time.perf_counter()
    backend.load()
    print(f"BACKEND: {backend.describe()}  load={time.perf_counter() - load_start:.2f}s")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"ERROR: cannot open video: {video_path}", file=sys.stderr)
        backend.close()
        return 2

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    print(f"VIDEO: {video_path.name}  {width}x{height}  {fps:.2f} fps  frames={total}")

    if args.start > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    tracker = ByteTracker(frame_rate=int(round(fps)))
    seen: dict[int, str] = {}
    processed = 0
    infer_total = 0.0
    wall_start = time.perf_counter()

    try:
        while processed < max(1, args.frames):
            ok, frame = capture.read()
            if not ok:
                break
            start = time.perf_counter()
            detections = backend.detect([frame])[0]
            infer_ms = (time.perf_counter() - start) * 1000.0
            infer_total += infer_ms

            tracked = tracker.update(detections)
            processed += 1

            for detection in tracked:
                if detection.track_id is not None and detection.track_id not in seen:
                    seen[detection.track_id] = detection.class_name

            summary = ", ".join(
                f"{d.class_name}#{d.track_id}" if d.track_id is not None else d.class_name
                for d in tracked[:6]
            )
            print(
                f"frame {processed:03d}: {len(tracked)} detections, "
                f"{infer_ms:.1f} ms  {summary}"
            )
    finally:
        capture.release()
        backend.close()

    elapsed = time.perf_counter() - wall_start
    print(
        f"SUMMARY: frames={processed} unique_tracks={len(seen)} "
        f"avg_infer={infer_total / processed:.1f} ms  pipeline={processed / elapsed:.2f} fps"
    )
    if seen:
        print("CLASSES:", ", ".join(sorted(set(seen.values()))))
    return 0 if processed else 1


if __name__ == "__main__":
    raise SystemExit(main())
