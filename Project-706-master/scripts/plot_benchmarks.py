"""Export SQLite benchmark_runs to CSV and generate matplotlib figures (E1-E6).

Usage:
    python scripts/plot_benchmarks.py --db data/app.db --out-dir data/reports/benchmarks
    python scripts/plot_benchmarks.py --csv data/reports/benchmarks/benchmark_runs.csv --out-dir data/reports/benchmarks
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.infra.db.connection import Database  # noqa: E402
from app.infra.db.repos import BenchmarkRepo  # noqa: E402
from app.infra.paths import DB_PATH  # noqa: E402

PALETTE = {
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _parse_config(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def load_runs_from_csv(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            cfg = _parse_config(raw.get("config_json"))
            rows.append(
                {
                    "id": _safe_int(raw.get("id")),
                    "created_at": raw.get("created_at", ""),
                    "source_name": raw.get("source_name", ""),
                    "model": raw.get("model", ""),
                    "mode": raw.get("mode", ""),
                    "workers": _safe_int(raw.get("workers"), 1),
                    "frames": _safe_int(raw.get("frames")),
                    "repeats": _safe_int(raw.get("repeats"), 1),
                    "wall_time_s": _safe_float(raw.get("wall_time_s")),
                    "throughput_fps": _safe_float(raw.get("throughput_fps")),
                    "avg_infer_ms": _safe_float(raw.get("avg_infer_ms")),
                    "avg_latency_ms": _safe_float(raw.get("avg_latency_ms")),
                    "speedup": None
                    if raw.get("speedup") in (None, "")
                    else _safe_float(raw.get("speedup")),
                    "efficiency": None
                    if raw.get("efficiency") in (None, "")
                    else _safe_float(raw.get("efficiency")),
                    "config": cfg,
                }
            )
    return rows


def export_db_to_csv(db_path: Path, csv_path: Path) -> int:
    db = Database(db_path)
    try:
        repo = BenchmarkRepo(db)
        return repo.export_csv(csv_path)
    finally:
        db.close()


def _latest_by_key(rows: list[dict[str, Any]], key_fn) -> list[dict[str, Any]]:
    chosen: dict[Any, dict[str, Any]] = {}
    for row in rows:
        chosen[key_fn(row)] = row
    return list(chosen.values())


def _style_ax(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _annotate_bars(ax, bars, fmt: str = "{:.1f}") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1E293B",
        )


def _plot_e1(rows: list[dict[str, Any]], out_dir: Path) -> Path | None:
    e1 = [r for r in rows if r["config"].get("experiment") == "E1"]
    if not e1:
        return None
    e1 = _latest_by_key(e1, lambda r: (r["mode"], r["workers"]))
    e1.sort(key=lambda r: (r["workers"], r["mode"]))

    labels = [f"{r['mode']}\n({r['workers']}w)" for r in e1]
    fps = [r["throughput_fps"] for r in e1]
    speedup = [r["speedup"] if r["speedup"] is not None else 1.0 for r in e1]
    workers = [max(1, r["workers"]) for r in e1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    bars = ax1.bar(labels, fps, color=PALETTE["blue"], width=0.58)
    _annotate_bars(ax1, bars, "{:.2f}")
    _style_ax(ax1, "E1: Core Scaling — Throughput (CPU)", "Mode & Workers", "Throughput (FPS)")

    ax2.plot(labels, speedup, marker="o", linewidth=2, color=PALETTE["teal"], label="Measured Speedup")
    ax2.plot(labels, workers, linestyle="--", linewidth=1.2, color=PALETTE["slate"], label="Ideal Linear")
    for x_i, y_i in enumerate(speedup):
        ax2.text(x_i, y_i, f"{y_i:.2f}x", ha="center", va="bottom", fontsize=8)
    _style_ax(ax2, "E1: Core Scaling — Speedup vs Ideal", "Mode & Workers", "Speedup (x)")
    ax2.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    out = out_dir / "e1_core_scaling.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_e2(rows: list[dict[str, Any]], out_dir: Path) -> Path | None:
    e2 = [r for r in rows if r["config"].get("experiment") == "E2"]
    if not e2:
        return None
    e2 = _latest_by_key(e2, lambda r: (r["config"].get("streams", 1), r["mode"]))
    stream_counts = sorted({int(r["config"].get("streams", 1)) for r in e2})
    modes = sorted({r["mode"] for r in e2})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    width = 0.36
    xs = list(range(len(stream_counts)))
    colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"]]

    for idx, mode in enumerate(modes):
        offset = (idx - (len(modes) - 1) / 2.0) * width
        lookup = {int(r["config"].get("streams", 1)): r for r in e2 if r["mode"] == mode}
        agg_fps = [lookup[s]["throughput_fps"] if s in lookup else 0.0 for s in stream_counts]
        avg_lat = [lookup[s]["avg_latency_ms"] if s in lookup else 0.0 for s in stream_counts]
        b1 = ax1.bar([x + offset for x in xs], agg_fps, width=width, label=mode, color=colors[idx % len(colors)])
        _annotate_bars(ax1, b1, "{:.1f}")
        b2 = ax2.bar([x + offset for x in xs], avg_lat, width=width, label=mode, color=colors[idx % len(colors)])
        _annotate_bars(ax2, b2, "{:.0f}")

    tick_labels = [f"{s} stream{'s' if s > 1 else ''}" for s in stream_counts]
    ax1.set_xticks(xs, tick_labels)
    ax2.set_xticks(xs, tick_labels)
    _style_ax(ax1, "E2: Multi-Stream Aggregate FPS (CPU)", "Concurrent Streams", "Aggregate FPS")
    _style_ax(ax2, "E2: Multi-Stream Avg Latency (CPU)", "Concurrent Streams", "Latency (ms)")
    ax1.legend(fontsize=8, frameon=False)
    ax2.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    out = out_dir / "e2_multistream.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_e3(rows: list[dict[str, Any]], out_dir: Path) -> Path | None:
    e3 = [r for r in rows if r["config"].get("experiment") == "E3"]
    if not e3:
        return None
    e3 = _latest_by_key(e3, lambda r: (r["model"], r["config"].get("device", ""), r["config"].get("format", "")))
    e3.sort(key=lambda r: (r["config"].get("device", ""), r["model"], r["config"].get("format", "")))

    labels = [
        f"{Path(r['model']).stem}\n{r['config'].get('format', '?').upper()} / {r['config'].get('device', '?').upper()}"
        for r in e3
    ]
    fps = [r["throughput_fps"] for r in e3]
    infer_ms = [r["avg_infer_ms"] for r in e3]
    bar_colors = [
        PALETTE["blue"] if r["config"].get("format") == "pt" else PALETTE["teal"]
        for r in e3
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    b1 = ax1.bar(labels, fps, color=bar_colors, width=0.62)
    _annotate_bars(ax1, b1, "{:.1f}")
    _style_ax(ax1, "E3: .pt vs .onnx Throughput", "Model / Format / Device", "Throughput (FPS)")
    ax1.tick_params(axis="x", labelsize=7.5)

    b2 = ax2.bar(labels, infer_ms, color=bar_colors, width=0.62)
    _annotate_bars(ax2, b2, "{:.1f}")
    _style_ax(ax2, "E3: .pt vs .onnx Avg Inference Time", "Model / Format / Device", "Avg Infer (ms)")
    ax2.tick_params(axis="x", labelsize=7.5)

    fig.tight_layout()
    out = out_dir / "e3_runtime_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_e4(rows: list[dict[str, Any]], out_dir: Path) -> Path | None:
    e4 = [r for r in rows if r["config"].get("experiment") == "E4"]
    if not e4:
        return None
    e4 = _latest_by_key(e4, lambda r: (r["model"], r["config"].get("imgsz", 640)))
    e4.sort(key=lambda r: (int(r["config"].get("imgsz", 640)), r["model"]))

    labels = [
        f"{r['config'].get('arch', Path(r['model']).stem)}\n{r['config'].get('imgsz', 640)}px"
        for r in e4
    ]
    fps = [r["throughput_fps"] for r in e4]
    infer_ms = [r["avg_infer_ms"] for r in e4]
    colors = [
        PALETTE["purple"] if "detr" in str(r["config"].get("arch", "")).lower() else PALETTE["amber"]
        for r in e4
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    b1 = ax1.bar(labels, fps, color=colors, width=0.58)
    _annotate_bars(ax1, b1, "{:.1f}")
    _style_ax(ax1, "E4: Architecture Trade-off — FPS (CUDA)", "Architecture & Resolution", "Throughput (FPS)")

    b2 = ax2.bar(labels, infer_ms, color=colors, width=0.58)
    _annotate_bars(ax2, b2, "{:.1f}")
    _style_ax(ax2, "E4: Architecture Trade-off — Latency (CUDA)", "Architecture & Resolution", "Avg Infer (ms)")

    fig.tight_layout()
    out = out_dir / "e4_arch_tradeoff.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_e5(rows: list[dict[str, Any]], out_dir: Path) -> Path | None:
    e5 = [r for r in rows if r["config"].get("experiment") == "E5"]
    if not e5:
        return None
    e5 = _latest_by_key(e5, lambda r: (int(r["config"].get("streams", 1)), r["mode"]))
    stream_counts = sorted({int(r["config"].get("streams", 1)) for r in e5})
    modes = sorted({r["mode"] for r in e5})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    xs = list(range(len(stream_counts)))
    width = 0.36
    color_map = {"isolated_gpu": PALETTE["red"], "batched": PALETTE["teal"]}

    for idx, mode in enumerate(modes):
        offset = (idx - (len(modes) - 1) / 2.0) * width
        lookup = {int(r["config"].get("streams", 1)): r for r in e5 if r["mode"] == mode}
        c = color_map.get(mode, PALETTE["blue"])
        fps = [lookup[s]["throughput_fps"] if s in lookup else 0.0 for s in stream_counts]
        p95 = [
            _safe_float(lookup[s]["config"].get("p95_latency_ms"), lookup[s]["avg_latency_ms"])
            if s in lookup
            else 0.0
            for s in stream_counts
        ]
        vram = [
            _safe_float(lookup[s]["config"].get("peak_vram_mb"), 0.0)
            if s in lookup
            else 0.0
            for s in stream_counts
        ]
        label = "Mode C Batched" if mode == "batched" else "N Isolated GPU"
        b1 = ax1.bar([x + offset for x in xs], fps, width=width, label=label, color=c)
        _annotate_bars(ax1, b1, "{:.1f}")
        b2 = ax2.bar([x + offset for x in xs], p95, width=width, label=label, color=c)
        _annotate_bars(ax2, b2, "{:.0f}")
        b3 = ax3.bar([x + offset for x in xs], vram, width=width, label=label, color=c)
        _annotate_bars(ax3, b3, "{:.0f}")

    tick_labels = [f"{s} stream{'s' if s > 1 else ''}" for s in stream_counts]
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(xs, tick_labels)
        ax.legend(fontsize=8, frameon=False)
    _style_ax(ax1, "E5: GPU Batching — Aggregate FPS", "Concurrent Streams", "Aggregate FPS")
    _style_ax(ax2, "E5: GPU Batching — p95 Latency", "Concurrent Streams", "p95 Latency (ms)")
    _style_ax(ax3, "E5: GPU Batching — Peak VRAM", "Concurrent Streams", "VRAM (MB)")

    fig.tight_layout()
    out = out_dir / "e5_gpu_batching.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_e6(rows: list[dict[str, Any]], out_dir: Path) -> Path | None:
    e6 = [r for r in rows if r["config"].get("experiment") == "E6"]
    if not e6:
        return None
    ipc = _latest_by_key(
        [r for r in e6 if r["config"].get("subtest") == "ipc"],
        lambda r: r["mode"],
    )
    prof = _latest_by_key(
        [r for r in e6 if r["config"].get("subtest") == "profiler"],
        lambda r: r["mode"],
    )
    if not ipc and not prof:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1, ax2 = axes
    if ipc:
        ipc.sort(key=lambda r: r["mode"])
        labels = [str(r["config"].get("label", r["mode"])) for r in ipc]
        vals = [r["avg_latency_ms"] for r in ipc]
        b = ax1.bar(labels, vals, color=[PALETTE["amber"], PALETTE["teal"]][: len(vals)], width=0.52)
        _annotate_bars(ax1, b, "{:.3f}")
        _style_ax(ax1, "E6a: Frame IPC Overhead", "Transport", "Avg Round-Trip (ms)")
    else:
        ax1.set_visible(False)

    if prof:
        prof.sort(key=lambda r: r["mode"])
        labels = [str(r["config"].get("label", r["mode"])) for r in prof]
        vals = [r["avg_latency_ms"] for r in prof]
        b = ax2.bar(labels, vals, color=[PALETTE["slate"], PALETTE["blue"]][: len(vals)], width=0.52)
        _annotate_bars(ax2, b, "{:.3f}")
        _style_ax(ax2, "E6b: Telemetry Polling Overhead", "Profiler State", "Avg Loop Cost (ms)")
    else:
        ax2.set_visible(False)

    fig.tight_layout()
    out = out_dir / "e6_overhead.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_plots(rows: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for plotter in (_plot_e1, _plot_e2, _plot_e3, _plot_e4, _plot_e5, _plot_e6):
        path = plotter(rows, out_dir)
        if path is not None:
            saved.append(path)
    return saved


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export benchmark_runs from SQLite to CSV and generate matplotlib figures.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--db", type=Path, default=DB_PATH, help="Path to SQLite app.db")
    parser.add_argument("--csv", type=Path, default=None, help="Read directly from existing CSV instead of DB")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "reports" / "benchmarks",
        help="Output directory for CSV and PNG figures",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(argv if argv is not None else sys.argv[1:]))
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.csv is not None:
        csv_path = args.csv.resolve()
        if not csv_path.exists():
            print(f"ERROR: CSV file not found: {csv_path}", file=sys.stderr)
            return 2
        rows = load_runs_from_csv(csv_path)
        print(f"LOADED {len(rows)} rows from {csv_path}")
    else:
        db_path = args.db.resolve()
        if not db_path.exists():
            print(f"ERROR: DB file not found: {db_path}", file=sys.stderr)
            return 2
        csv_path = out_dir / "benchmark_runs.csv"
        count = export_db_to_csv(db_path, csv_path)
        print(f"EXPORTED {count} rows -> {csv_path}")
        rows = load_runs_from_csv(csv_path)

    if not rows:
        print("No benchmark rows to plot.")
        return 0

    figures = generate_plots(rows, out_dir)
    for fig in figures:
        print(f"PLOT: {fig}")
    by_exp: dict[str, int] = defaultdict(int)
    for r in rows:
        by_exp[str(r["config"].get("experiment", "other"))] += 1
    print("SUMMARY:", dict(sorted(by_exp.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
