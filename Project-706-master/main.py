from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vehicle Detection and Classification System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--smoke", action="store_true", help="Run an automated offscreen smoke test")
    parser.add_argument("--video", default="", help="Video file used by the smoke test")
    parser.add_argument("--model", default="", help="Model file to register and use")
    parser.add_argument("--duration", type=float, default=20.0, help="Smoke test duration in seconds")
    parser.add_argument("--start", type=int, default=0, help="First video frame for the smoke test")
    parser.add_argument("--screenshot", default="", help="Save a window screenshot to this path")
    parser.add_argument(
        "--grid", action="store_true", help="Collapse to the 2x2 grid after starting (smoke)"
    )
    return parser.parse_args(argv)


def _preload_onnxruntime() -> None:
    """Import onnxruntime before PyQt5.

    In this environment, importing onnxruntime after any PyQt5 module fails
    with a DLL initialization error (conflicting MSVC runtime). ORT is loaded
    once up front so .onnx models work inside the Qt application.
    """
    try:
        importlib.import_module("onnxruntime")
    except Exception as exc:  # noqa: BLE001
        print(f"WARN: onnxruntime preload failed: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(argv if argv is not None else sys.argv[1:]))

    if args.smoke:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        if not args.video:
            print("SMOKE: --video is required with --smoke", file=sys.stderr)
            return 2

    _preload_onnxruntime()

    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication

    from app.controllers.app_controller import AppController
    from app.core.models.registry import ModelRegistry
    from app.infra.config import ConfigStore
    from app.infra.db.connection import Database
    from app.infra.logging import setup_logging
    from app.infra.paths import DB_PATH, QSS_PATH, ensure_dirs
    from app.ui.windows.main_window import MainWindow

    ensure_dirs()
    setup_logging()

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Vehicle Detection and Classification")
    app.setStyle("Fusion")
    stylesheet = Path(QSS_PATH)
    if stylesheet.exists():
        app.setStyleSheet(stylesheet.read_text(encoding="utf-8"))

    db = Database(DB_PATH)
    registry = ModelRegistry(db)
    store = ConfigStore(db)
    controller = AppController(db, registry, store)

    if args.model:
        _added, errors = controller.add_model_files([args.model])
        for error in errors:
            print(f"MODEL: {error}", file=sys.stderr)
        model = registry.find_by_path(args.model)
        if model is not None:
            controller.set_default_model(model.id)

    window = MainWindow(controller)
    window.resize(1480, 900)
    window.show()

    if not args.smoke:
        controller.start_model_scan()
        return app.exec_()

    controller.scan_models_blocking()
    if args.model:
        model = registry.find_by_path(args.model)
        if model is not None:
            controller.set_default_model(model.id)

    counters = {"frames": 0, "detections": 0}
    timing = {"started": False}

    def _count(_image, detections, _stats) -> None:
        counters["frames"] += 1
        counters["detections"] += len(detections)
        if not timing["started"]:
            timing["started"] = True
            QTimer.singleShot(max(1000, int(args.duration * 1000)), app.quit)

    controller.frame_ready.connect(_count)

    result = {"code": 0}

    def _start() -> None:
        if not window.start_video(args.video, start_frame=args.start):
            print("SMOKE: failed to start playback", file=sys.stderr)
            result["code"] = 2
            app.quit()
            return
        if args.grid:
            window.show_grid()

    QTimer.singleShot(300, _start)
    QTimer.singleShot(max(10_000, int(args.duration * 1000) + 120_000), app.quit)
    app.exec_()

    if args.screenshot:
        target = Path(args.screenshot)
        target.parent.mkdir(parents=True, exist_ok=True)
        window.grab().save(str(target))
        print(f"SMOKE: screenshot saved to {target}")

    print(
        f"SMOKE: frames={counters['frames']} detections={counters['detections']} "
        f"state={controller.state} model={controller.model_label()}"
    )
    controller.shutdown()
    return int(result["code"])


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
