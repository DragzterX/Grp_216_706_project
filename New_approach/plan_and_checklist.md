# CSE706 Simplified Parallel Vehicle Detection Plan & Checklist

**Workspace:** `d:\Coding_projects\706_project\New_approach\`
**Notebook:** `d:\Coding_projects\706_project\New_approach\project.ipynb`
**Goal:** Simplify the project into **one self-contained Jupyter notebook** that runs 4 concurrent traffic camera feeds (randomly selecting 4 of the 5 videos in `706_videos/`), detects vehicles for security monitoring, and benchmarks **CPU (1 → max cores)**, **GPU-only**, and **CPU + GPU** parallelism.

---

## 1. Discovered Hardware & Existing Assets

- **CPU:** Intel Core i5-12400F — **6 physical cores / 12 logical threads** (`os.cpu_count() = 12`)
- **GPU:** NVIDIA GeForce RTX 3060 (**12 GB VRAM**)
- **Existing Python venv:** `d:\Coding_projects\706_project\Project-706-master\.venv`
  - Installed: Python 3.12, `torch 2.8.0+cu126`, `ultralytics 8.4.248`, `onnxruntime-gpu 1.23.2` (`CUDAExecutionProvider`, `CPUExecutionProvider`), `opencv`, `psutil 7.1.0`, `matplotlib 3.11.2`.
  - Missing (for notebook convenience): `ipykernel`, `pandas` (easy one-time install).
- **Existing Models (reusable directly — no retraining needed):**
  Located in `d:\Coding_projects\706_project\Project-706-master\data\models\`:
  1. `yolo26x.pt` (112.9 MB) / `yolo26x.onnx` (212.6 MB) — **YOLO26x** (13 Bangladeshi vehicle classes)
  2. `rtdetr-l.pt` (63.4 MB) / `rtdetr-l.onnx` (122.6 MB) — **RT-DETR-L** (13 Bangladeshi vehicle classes)
- **Test Videos (`New_approach/706_videos/`):**
  5 clips (`09.00.00-10.00.00_part1.mp4` .. `part5.mp4`), each:
  - **2688×1664**, ~**24.93 FPS**, ~**14,950 frames** (~10 min each, ~196 MB each).
  - **13 Vehicle Classes:** `0 AUTO_RICKSHAW`, `1 BICYCLE`, `2 CAR`, `3 CYCLE_RICKSHAW`, `4 HEAVY_TRUCK`, `5 LARGE_BUS`, `6 MEDIUM_TRUCK`, `7 MICROBUS`, `8 MINI_BUS`, `9 MOTORCYCLE`, `10 PUSH_CART`, `11 SMALL_TRUCK`, `12 UTILITY`.

---

## 2. Recommended Simplified Pipeline

Keep all 3 execution modes (**CPU**, **GPU**, **CPU+GPU**) on the **exact same input frames** and **exact same detection output format** so every benchmark is a fair apples-to-apples comparison.

```text
[4 Random Videos from 706_videos/]
        │  (fixed random seed + fixed window, e.g. N frames per feed)
        ▼
[1. Frame Reader / Collector]
   Read & tag frames as (feed_id, frame_idx, timestamp, image)
   (Use stride/frame-limit so runs finish in seconds–minutes, not hours!)
        │
        ▼
[2. Preprocessor]
   Resize/letterbox 2688×1664 → 640×640, BGR→RGB, normalize
        │
        ▼
[3. Parallel Vehicle Detection Engine]  ← Main Course Experiment
   ├── Cell A: CPU-Only Scaling (1, 2, 3, ..., N cores)
   ├── Cell B: GPU-Only Evaluation (batch sizes 1, 2, 4, 8, FP32 vs FP16)
   └── Cell C: CPU + GPU Hybrid Pipeline (CPU workers decode/preprocess
               + GPU runs batched inference + CPU postprocesses/logs)
        │
        ▼
[4. Security Output & Logging]
   Per-feed vehicle counts, class breakdown, bounding box overlays,
   optional alert flags (e.g., heavy truck / bus / high density)
        │
        ▼
[5. Benchmark Metrics & Charts]
   Aggregate FPS, per-feed FPS, latency (mean/p95), speedup, parallel
   efficiency, CPU %, RAM MB, GPU %, VRAM MB → summary table + plots
```

---

## 3. How to Evaluate Each of the 3 Parallel Sections

### Section A — CPU-Only Core Scaling (1 → max cores)
- **What to run:** Auto-detect physical cores (`6`) and logical cores (`12`).
- **Recommendation:** Test `1, 2, 3, 4, 5, 6` physical cores first, and optionally include `8, 10, 12` logical threads (clearly marked) to show Hyper-Threading gains vs contention.
- **How to run safely in Jupyter on Windows:**
  - Use `ThreadPoolExecutor` / controlled intra-op threads for ONNX Runtime (`intra_op_num_threads` or `ProcessPoolExecutor` with a tiny worker helper — note: Windows `spawn` in notebooks can pickle badly if worker functions live inside the notebook, so either cap threads cleanly via `ort.SessionOptions` / `torch.set_num_threads(k)` or use a minimal `thread_pool` + thread-local sessions).
- **Metrics to record per core count `k`:**
  - Total wall time (s) for the fixed `4 × N` frames
  - Aggregate FPS = `(4 × N) / total_time`
  - Per-feed FPS = `Aggregate FPS / 4`
  - Speedup `S(k) = FPS(k) / FPS(1)`
  - Parallel Efficiency `E(k) = S(k) / k × 100%`
  - Avg/Max CPU %, Peak RAM (MB), Mean & p95 latency (ms/frame)

### Section B — GPU-Only Evaluation (RTX 3060)
- Since a GPU doesn't scale by "CPU core count", evaluate **GPU utilization & batching efficiency**:
  1. **Batch Size Sweep:** `batch_size = 1, 2, 4, 8` (and optionally `16`) — feeding frames from all 4 feeds together in a single GPU forward pass.
  2. **Precision Check:** `FP32` vs `FP16` (half precision) using `.pt` on CUDA.
  3. **Model Comparison (optional quick bonus):** `yolo26x` vs `rtdetr-l` at `imgsz=640`.
  4. **Runtime Comparison (optional):** `.pt` (PyTorch) vs `.onnx` (ONNX Runtime CUDA).
- **Note on Fairness:** Warm up the GPU (e.g., 5–10 dummy frames) and call `torch.cuda.synchronize()` before starting/stopping timers.
- **Metrics to record:**
  - Aggregate FPS, Per-feed FPS, Mean & p95 latency (ms/frame & ms/batch)
  - Speedup vs CPU 1-core baseline (and vs CPU max-core baseline)
  - Peak GPU VRAM (MB) and avg GPU utilization (%) via `nvidia-smi`

### Section C — CPU + GPU Hybrid Pipeline
- **Best realistic design (Producer–Consumer Pipeline):**
  - **CPU Workers (`k` workers, e.g., `1, 2, 4, 6`):** Continuously decode the 4 `2688×1664` video feeds, resize/letterbox frames to `640×640`, and push batches into a bounded queue.
  - **GPU Worker (1 dedicated model copy in VRAM):** Pulls micro-batches of 4 frames (one per road, or up to `batch_size`), runs inference on RTX 3060, and pushes results out.
  - **CPU Postprocessor:** Computes vehicle counts, class summaries, security alerts, and records timings.
- **Sweep:** Test varying CPU worker counts (`1, 2, 4, 6`) + GPU to show how CPU decoding/preprocessing overlaps with GPU inference (pipeline speedup vs GPU-only).
- **Metrics to record:**
  - End-to-end Aggregate FPS (including video decode + resize + inference + postprocess!)
  - Per-stage breakdown: decode ms, preprocess ms, GPU inference ms, postprocess ms
  - Queue wait time / starvation indicator
  - Speedup vs CPU-only & vs GPU-only (single-threaded decode)
  - CPU %, RAM MB, GPU %, VRAM MB

---

## 4. Key Practical Suggestions (Important!)

1. **Do NOT run full 10-minute videos on CPU:** Each video is `2688×1664` and `~14,950` frames. Use a configurable constant at the top of the notebook:
   - e.g., `FRAMES_PER_FEED = 20` (for quick CPU 1→12 sweep) and `FRAMES_PER_FEED = 100` (for GPU & CPU+GPU). Total work = `4 × FRAMES_PER_FEED`.
   - Use the **exact same `4` randomly chosen videos** (set `RANDOM_SEED = 42` so results are reproducible, with a toggle to re-randomize).
2. **Use `imgsz = 640` as the default:** The `2688×1664` source frames are huge; resizing to `640×640` keeps both `yolo26x` and `rtdetr-l` fast and matches how the ONNX models were exported (`640×640`).
3. **Model choice in the notebook:** Make `MODEL_NAME = "yolo26x"` (or `"rtdetr-l"`) a single config variable at the top so you can easily compare both models without rewriting cells.
4. **Reuse the existing `.venv`:** Point `project.ipynb`'s kernel to `d:\Coding_projects\706_project\Project-706-master\.venv`. You only need to install `ipykernel` and `pandas` into it.
5. **Keep it visual for the course report:** Include one cell that displays a **2×2 grid** of the 4 feeds with drawn bounding boxes, labels, and vehicle counts (great for screenshots in your report/slides), plus **comparison plots** (CPU Core Scaling FPS/Speedup/Efficiency, GPU Batch Size vs FPS & VRAM, and CPU vs GPU vs CPU+GPU bar chart).

---

## 5. Step-by-Step Checklist for `New_approach/project.ipynb`

### Phase 0 — Approval & Setup
- [ ] Review and approve this plan, pipeline, and test parameters (`FRAMES_PER_FEED`, model choice, CPU core range).
- [ ] Install `ipykernel` and `pandas` into `Project-706-master\.venv` (and register kernel if needed).

### Phase 1 — Notebook Structure & Shared Setup Cells
- [ ] **Cell 1 (Markdown + Title):** Project overview, 4-road security scenario, hardware summary.
- [ ] **Cell 2 (Config & Imports):** Paths (`706_videos/`, `../Project-706-master/data/models/`), `RANDOM_SEED`, `FRAMES_PER_FEED`, `FRAME_STRIDE`, `MODEL_NAME`, `IMG_SIZE = 640`, `CONF_THRESH = 0.25`, auto-detect CPU cores & GPU.
- [ ] **Cell 3 (Video Selection & Metadata):** Randomly select 4 of the 5 videos, verify readability, print specs (`resolution`, `fps`, `frames`).
- [ ] **Cell 4 (Model Loader & Shared Helpers):** Reusable loader for `yolo26x` / `rtdetr-l` (`.pt` & `.onnx`), unified timing/psutil/GPU-VRAM profiler, standardized detection result format, and security summary helper (vehicle counts by class).
- [ ] **Cell 5 (Visual Sanity Check — 2×2 Road Grid):** Run 1 frame from each of the 4 feeds and display a 2×2 matplotlib grid with bounding boxes & vehicle counts to confirm detection works properly.

### Phase 2 — The 3 Parallel Benchmark Cells (Main Course Experiment)
- [ ] **Cell 6 (CPU-Only Scaling — 1 → max cores):** Run detection across 4 feeds for `1..6` physical cores (and optional `8, 10, 12` logical threads). Save results to `cpu_results_df`.
- [ ] **Cell 7 (GPU-Only Evaluation):** Run detection on RTX 3060 across `batch_size = [1, 2, 4, 8]` and `FP32` vs `FP16` (with GPU warmup & CUDA sync). Save results to `gpu_results_df`.
- [ ] **Cell 8 (CPU + GPU Hybrid Pipeline):** Producer-consumer pipeline where `k` CPU workers decode/preprocess the 4 feeds in parallel while the GPU runs batched inference and CPU postprocesses. Sweep `k = [1, 2, 4, 6]`. Save results to `hybrid_results_df`.

### Phase 3 — Analysis, Comparison Charts & Export
- [ ] **Cell 9 (Side-by-Side Comparison Table & CSV Export):** Merge best CPU, best GPU, and best CPU+GPU runs into one summary table and save CSVs to `New_approach/results/`.
- [ ] **Cell 10 (Plots for Report):**
  1. CPU Core Scaling: Aggregate FPS, Speedup vs Ideal Linear, Parallel Efficiency (%)
  2. GPU Evaluation: Batch Size vs FPS & Peak VRAM (FP32 vs FP16)
  3. Final Head-to-Head Bar Chart: CPU (1 core) vs CPU (best) vs GPU (best) vs CPU+GPU (best)
  4. CPU+GPU Pipeline Stage Breakdown (decode vs preprocess vs inference vs postprocess)
- [ ] **Cell 11 (Optional Bonus):** Repeat headline comparison for the 2nd model (`rtdetr-l` vs `yolo26x`) or `.pt` vs `.onnx`.

### Phase 4 — Verify & Document
- [ ] Run the full `project.ipynb` end-to-end and verify clean execution and realistic numbers.
- [ ] Save plots & summary CSV for the CSE706 report / presentation.
