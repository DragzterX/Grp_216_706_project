from __future__ import annotations

import csv
import json
from pathlib import Path

from app.infra.db.connection import Database
from app.infra.db.repos import BenchmarkRepo
from scripts import plot_benchmarks, run_benchmarks


def _seed_db(db_path: Path) -> None:
    db = Database(db_path)
    try:
        repo = BenchmarkRepo(db)
        rows = [
            ("E1", "isolated", 1, 10.0, 100.0, 100.0, 1.0, 1.0, {"experiment": "E1", "device": "cpu"}),
            ("E1", "pooled", 2, 18.0, 55.0, 110.0, 1.8, 0.9, {"experiment": "E1", "device": "cpu"}),
            ("E2", "isolated", 2, 14.0, 70.0, 140.0, None, None, {"experiment": "E2", "streams": 2}),
            ("E2", "pooled", 2, 17.0, 60.0, 120.0, None, None, {"experiment": "E2", "streams": 2}),
            ("E3", "pt_cuda", 1, 45.0, 22.0, 22.0, None, None, {"experiment": "E3", "device": "cuda", "format": "pt"}),
            ("E3", "onnx_cuda", 1, 52.0, 19.0, 19.0, None, None, {"experiment": "E3", "device": "cuda", "format": "onnx"}),
            ("E4", "cuda_640", 1, 50.0, 20.0, 20.0, None, None, {"experiment": "E4", "arch": "RT-DETR-L", "imgsz": 640}),
            ("E4", "cuda_640", 1, 35.0, 28.0, 28.0, None, None, {"experiment": "E4", "arch": "YOLO26x", "imgsz": 640}),
            ("E5", "isolated_gpu", 2, 40.0, 50.0, 50.0, None, None, {"experiment": "E5", "streams": 2, "p95_latency_ms": 60.0, "peak_vram_mb": 2200.0}),
            ("E5", "batched", 1, 55.0, 36.0, 36.0, None, None, {"experiment": "E5", "streams": 2, "p95_latency_ms": 42.0, "peak_vram_mb": 1100.0}),
            ("E6", "queue_pickle", 1, 200.0, 5.0, 5.0, None, None, {"experiment": "E6", "subtest": "ipc", "label": "Queue"}),
            ("E6", "shared_memory", 1, 900.0, 1.1, 1.1, None, None, {"experiment": "E6", "subtest": "ipc", "label": "SHM"}),
            ("E6", "profiler_off", 1, 10000.0, 0.001, 0.001, None, None, {"experiment": "E6", "subtest": "profiler", "label": "OFF"}),
            ("E6", "profiler_on", 1, 2000.0, 0.5, 0.5, None, None, {"experiment": "E6", "subtest": "profiler", "label": "ON"}),
        ]
        for model_name, mode, workers, fps, infer_ms, lat_ms, sp, eff, cfg in rows:
            repo.add(
                source_name="sample1.mp4",
                model=model_name,
                mode=mode,
                workers=workers,
                cores=[0] if workers == 1 else [0, 1],
                frames=20,
                repeats=1,
                wall_time_s=20.0 / fps,
                throughput_fps=fps,
                avg_infer_ms=infer_ms,
                avg_latency_ms=lat_ms,
                speedup=sp,
                efficiency=eff,
                config=cfg,
            )
    finally:
        db.close()


def test_benchmark_repo_export_csv(tmp_path: Path) -> None:
    db_path = tmp_path / "bench.db"
    csv_path = tmp_path / "out.csv"
    _seed_db(db_path)

    db = Database(db_path)
    try:
        repo = BenchmarkRepo(db)
        runs = repo.list_runs(limit=50)
        assert len(runs) == 14
        assert json.loads(runs[0].config_json)["experiment"] == "E6"
        exported = repo.export_csv(csv_path)
        assert exported == 14
    finally:
        db.close()

    with csv_path.open("r", encoding="utf-8") as handle:
        parsed = list(csv.DictReader(handle))
    assert len(parsed) == 14
    assert "config_json" in parsed[0]
    assert json.loads(parsed[0]["config_json"])["experiment"] == "E1"


def test_plot_benchmarks_generates_all_figures(tmp_path: Path) -> None:
    db_path = tmp_path / "bench.db"
    out_dir = tmp_path / "plots"
    _seed_db(db_path)

    rc = plot_benchmarks.main(["--db", str(db_path), "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "benchmark_runs.csv").exists()
    for name in (
        "e1_core_scaling.png",
        "e2_multistream.png",
        "e3_runtime_comparison.png",
        "e4_arch_tradeoff.png",
        "e5_gpu_batching.png",
        "e6_overhead.png",
    ):
        fig = out_dir / name
        assert fig.exists() and fig.stat().st_size > 1000


def test_run_benchmarks_dry_run(capsys) -> None:
    rc = run_benchmarks.main(["--experiments", "E1,E3,E5,E6", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "E1:" in out
    assert "E3:" in out
    assert "E5:" in out
    assert "E6:" in out
    assert "E2:" not in out


def test_bench_profiler_overhead() -> None:
    off_st, on_st = run_benchmarks.bench_profiler_overhead(iterations=20)
    assert off_st["wall_s"] >= 0.0
    assert on_st["avg_ms"] >= 0.0
