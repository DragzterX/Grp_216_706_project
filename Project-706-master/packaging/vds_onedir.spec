# -*- mode: python ; coding: utf-8 -*-
"""Optional --onedir PyInstaller spec for Vehicle Detection and Classification System.

Design notes:
- Uses --onedir (COLLECT) rather than --onefile so CUDA, ONNX Runtime, and PyQt5
  DLLs are NOT unpacked into a temp folder on every startup.
- Intentionally keeps `data/models/` and `data/samples/` OUTSIDE the bundle.
  When frozen, `app/infra/paths.py` resolves `DATA_DIR` relative to the
  executable directory (or `VDS_DATA_DIR`), so checkpoints and videos can be
  swapped without rebuilding.

Usage (from Project-706-master/, after installing pyinstaller in .venv):
    .\\.venv\\Scripts\\pyinstaller.exe packaging\\vds_onedir.spec --noconfirm
"""

from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "app" / "ui" / "theme" / "light.qss"), "app/ui/theme"),
]

hiddenimports = [
    "onnxruntime",
    "onnxruntime.capi._pybind_state",
    "cryptography.fernet",
    "psutil",
    "pyqtgraph",
    "scipy.optimize",
    "sklearn.utils._typedefs",
    "sqlite3",
]

excludes = [
    "pytest",
    "tkinter",
    "matplotlib.tests",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VehicleDetectionSystem",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="VehicleDetectionSystem",
)
