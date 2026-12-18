\
# PyInstaller onedir build. Run on Windows x64 with the project venv activated.
from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = []

for package in ("psychopy", "cv2", "PIL", "pylsl", "numpy"):
    try:
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

a = Analysis(
    ["motiva-no-baseline.py"],
    pathex=[],
    binaries=binaries,
    datas=datas + [
        ("car-ani-right.mp4", "."),
        ("Car-Plantar-Flexion.mp4", "."),
        ("plantar_flexion.mp4", "."),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="MotivaSCI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
coll = COLLECT(
    exe, a.binaries, a.datas,
    strip=False,
    upx=False,
    name="MotivaSCI",
)
