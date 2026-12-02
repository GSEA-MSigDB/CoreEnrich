# PyInstaller spec: onedir bundle next to CoreEnrich.exe (redistribute the whole dist/CoreEnrich folder).
# -*- mode: python ; coding: utf-8 -*-
#

import glob
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

block_cipher = None
_specpath = globals().get("SPECPATH")
if not _specpath:
    raise RuntimeError("PyInstaller did not provide SPECPATH while executing CoreEnrich.spec")
_SPEC_DIR = Path(_specpath).resolve()
_PROJECT_ROOT = _SPEC_DIR
while _PROJECT_ROOT != _PROJECT_ROOT.parent:
    if (_PROJECT_ROOT / "pyproject.toml").is_file():
        break
    _PROJECT_ROOT = _PROJECT_ROOT.parent
else:
    raise RuntimeError(f"Could not find pyproject.toml above {_SPEC_DIR}")
_INTERNALS_DIR = _PROJECT_ROOT / "src" / "coreenrich"
if not _INTERNALS_DIR.is_dir():
    raise RuntimeError(f"Expected package directory missing: {_INTERNALS_DIR}")
_DARWIN = sys.platform == "darwin"
sys.path.insert(0, str(_SPEC_DIR))
try:
    from build_utils import FROZEN_PURE_MODULES, get_pyinstaller_assets
except Exception as e:
    raise RuntimeError(f"Failed to import build_utils from {_SPEC_DIR}: {e}") from e

datas, binaries, hiddenimports = get_pyinstaller_assets(_SPEC_DIR, _PROJECT_ROOT, _INTERNALS_DIR)
if not hiddenimports:
    raise RuntimeError("PyInstaller asset collection returned no hiddenimports; refusing to freeze an empty bundle.")
if not FROZEN_PURE_MODULES:
    raise RuntimeError("Required frozen pure modules are empty; refusing to freeze.")

a = Analysis(
    ["lea_launcher.py"],
    pathex=[str(_SPEC_DIR), str(_PROJECT_ROOT), str(_INTERNALS_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(_SPEC_DIR / "hooks")],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
    runtime_hooks=[],
    # Do not exclude PIL/Pillow: matplotlib.colors imports PIL at module load.
    excludes=[
        "torch", "pytest", "dask", "numba", "cupy", "tkinter", "PyQt5", "PyQt6", "IPython", "wx",
        "pyarrow", "boto3", "botocore", "h5py", "openpyxl", "notebook", "jupyter",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtNetwork",
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
        "PySide6.QtWebChannel", "PySide6.QtWebSockets",
        "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DInput", "PySide6.Qt3DLogic",
        "PySide6.Qt3DAnimation", "PySide6.Qt3DExtras",
        "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
        "PySide6.QtBluetooth", "PySide6.QtPositioning", "PySide6.QtSensors",
        "PySide6.QtSerialPort", "PySide6.QtCharts", "PySide6.QtDataVisualization",
        "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets",
        "PySide6.QtNfc", "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtStateMachine",
        "matplotlib.backends.backend_qt", "matplotlib.backends.backend_qtagg",
        "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_webagg",
        "matplotlib.backends.backend_gtk3agg", "matplotlib.backends.backend_gtk4agg",
        "matplotlib.tests", "scipy.tests", "numpy.tests", "pandas.tests",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
    optimize=1,
)

# Hidden imports that fail to resolve are warnings. matplotlib imports these
# at module load, and the frozen importer only finds them if they are in the
# PYZ. A data-file copy under Contents/Resources is not an importable module.
_pure_names = {str(_entry[0]) for _entry in a.pure}
_missing_pure = [name for name in FROZEN_PURE_MODULES if name not in _pure_names]
if _missing_pure:
    raise RuntimeError(
        "These modules were not collected into the PYZ archive: "
        + ", ".join(_missing_pure)
        + ". matplotlib imports them at startup."
    )

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

_ASSETS_DIR = _PROJECT_ROOT / "assets"
_ICO = _ASSETS_DIR / "coreenrich.ico"
_ICNS = _ASSETS_DIR / "coreenrich.icns"
_VERSION_INFO = _SPEC_DIR / "file_version_info.txt"
_BUNDLE_ID = "org.gsea-msigdb.coreenrich"
_APP_VERSION = "0.1"
if not _DARWIN and not _ICO.is_file():
    raise RuntimeError(f"Missing Windows icon asset: {_ICO}")
if _DARWIN and not _ICNS.is_file():
    raise RuntimeError(f"Missing macOS icon asset: {_ICNS}")
if not _DARWIN and not _VERSION_INFO.is_file():
    raise RuntimeError(f"Missing Windows version resource: {_VERSION_INFO}")

_exe_kwargs = {
    "exclude_binaries": True,
    "name": "CoreEnrich",
    "debug": False,
    "bootloader_ignore_signals": False,
    "strip": False,
    "upx": False,
    "console": False,
    "disable_windowed_traceback": False,
    "argv_emulation": False,
    "target_arch": "universal2" if _DARWIN else None,
    "codesign_identity": None,
    "entitlements_file": None,
}
if _DARWIN:
    _exe_kwargs["icon"] = str(_ICNS)
else:
    _exe_kwargs["icon"] = str(_ICO)
    _exe_kwargs["version"] = str(_VERSION_INFO)

gui_exe = EXE(
    pyz,
    a.scripts,
    [],
    **_exe_kwargs,
)

coll = COLLECT(
    gui_exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="CoreEnrich",
)

if _DARWIN:
    app = BUNDLE(
        coll,
        name="CoreEnrich.app",
        icon=str(_ICNS),
        bundle_identifier=_BUNDLE_ID,
        info_plist={
            "CFBundleName": "CoreEnrich",
            "CFBundleDisplayName": "CoreEnrich",
            "CFBundleIdentifier": _BUNDLE_ID,
            "CFBundleShortVersionString": _APP_VERSION,
            "CFBundleVersion": _APP_VERSION,
            "CFBundlePackageType": "APPL",
            "LSMinimumSystemVersion": "13.0",
            "NSHumanReadableCopyright": (
                "Copyright (c) 2026 Sanford Burnham Prebys / GSEA-MSigDB"
            ),
            "NSHighResolutionCapable": True,
        },
    )
