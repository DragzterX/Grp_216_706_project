# Vehicle Detection and Classification System (CSE706 — Group 16)

Desktop PyQt5 application for multi-stream Bangladeshi traffic vehicle detection, classification, tracking, and CPU/GPU performance profiling. Supports PyTorch (`.pt` — YOLO & RT-DETR) and ONNX Runtime (`.onnx` — CUDA/CPU) backends across up to 4 concurrent video streams.

## Requirements

- Windows 10/11 (64-bit)
- Python 3.12
- NVIDIA GPU with CUDA 12.6 drivers (optional; falls back to CPU automatically)

## Environment Setup (`.venv`)

From inside `Project-706-master/`:

```powershell
# 1. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CUDA PyTorch first (for NVIDIA GPUs)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126

# 3. Install all remaining dependencies
pip install -r requirements.txt
```

If you do not have an NVIDIA GPU, skip step 2 and just run `pip install -r requirements.txt`.

## Model & Video Placement

Runtime assets are gitignored and live under `data/`:

- **Models:** Place `.pt` and `.onnx` files in `data/models/`
  - `data/models/rtdetr-l.pt` / `rtdetr-l.onnx` (RT-DETR-L, 13 classes)
  - `data/models/yolo26x.pt` / `yolo26x.onnx` (YOLO26x, 13 classes)
  - Extra model folders can be added via the `VDS_EXTRA_MODEL_DIRS` environment variable (`;`-separated on Windows).
- **Sample Videos:** Place `.mp4` (or `.avi`, `.mkv`, `.mov`, etc.) clips in `data/samples/`.
  - Naming two clips `sample1.mp4` and `sample2.mp4` automatically enables the end-to-end worker tests in `tests/test_worker.py` (or override with `VDS_TEST_VIDEO1` / `VDS_TEST_VIDEO2`).

### Exporting `.pt` Models to `.onnx`

```powershell
.\.venv\Scripts\python.exe -c "from ultralytics import RTDETR; RTDETR('data/models/rtdetr-l.pt').export(format='onnx', imgsz=640, opset=17, simplify=False)"
.\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('data/models/yolo26x.pt').export(format='onnx', imgsz=640, opset=17, simplify=False)"
```

*(Install `onnxslim` if you want `simplify=True`.)*

## Running the App

```powershell
# Recommended (double-click or CLI):
.\launch_app.bat

# PowerShell launcher with health check:
.\launch_app.ps1 -CheckOnly

# Or directly:
.\.venv\Scripts\python.exe main.py
```

### Optional `--onedir` PyInstaller Build

Models and videos are intentionally kept **outside** the bundle (`data/models/`, `data/samples/`) so they can be swapped without rebuilding:

```powershell
pip install pyinstaller
.\.venv\Scripts\pyinstaller.exe packaging\vds_onedir.spec --noconfirm
```

Inside the GUI:
1. Click **Add Video** (`Ctrl+O`) or use the left **Sources** panel to add `.mp4` files.
2. Open **Tools → Models** to pick your active model (`.pt` or `.onnx`).
3. Open **Tools → Settings** to adjust confidence/IoU thresholds, image size (`480`–`1280`), device (`auto`/`cuda`/`cpu`), and worker/parallelism options.
4. Click **Play** to start detection and ByteTrack tracking (double-click a stream tile or toggle grid view to inspect up to 4 streams at once).
5. Open **Tools → Dashboard** for live FPS, CPU/GPU/RAM/VRAM profiling, and benchmark runs.

## Verification Commands

```powershell
# Unit & integration tests
.\.venv\Scripts\pytest.exe -v

# Headless pipeline self-test (decode -> detect -> track, no Qt)
.\.venv\Scripts\python.exe scripts/selftest_pipeline.py --model data/models/rtdetr-l.onnx --video data/samples/sample1.mp4 --frames 10

# Automated offscreen GUI smoke test
.\.venv\Scripts\python.exe main.py --smoke --model data/models/rtdetr-l.onnx --video data/samples/sample1.mp4 --duration 5
```

## 13-Class Taxonomy

`0` AUTO_RICKSHAW, `1` BICYCLE, `2` CAR, `3` CYCLE_RICKSHAW, `4` HEAVY_TRUCK, `5` LARGE_BUS, `6` MEDIUM_TRUCK, `7` MICROBUS, `8` MINI_BUS, `9` MOTORCYCLE, `10` PUSH_CART, `11` SMALL_TRUCK, `12` UTILITY
