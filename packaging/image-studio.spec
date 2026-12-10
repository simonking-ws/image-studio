# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置（onedir）。

用法: python tools_build_exe.py
产物: dist/ImageStudio/（exe + 运行库；模型由构建脚本另行拷贝）
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = Path(SPECPATH).parent

datas = []
binaries = []
hiddenimports = []

# 界面资源（应用图标 + QSS 用的小图标）
_assets = ROOT / "assets"
if _assets.exists():
    datas.append((str(_assets), "assets"))

# 空状态的内置示例图（与 assets 一样落到 _internal 内）
_examples = ROOT / "samples" / "examples"
if _examples.exists():
    datas.append((str(_examples), "samples/examples"))

# 界面图标由 QSvgRenderer 渲染，需显式声明
hiddenimports += ["PySide6.QtSvg"]

# 部分第三方库启动时用 importlib.metadata 读取自身版本号
# （如 pymatting），PyInstaller 默认不打 dist-info，需显式拷贝元数据
for pkg in (
    "pymatting",
    "rembg",
    "insightface",
    "onnxruntime",
    "pooch",
    "imageio",
    "scikit-image",
    "scipy",
    "opencv-python",
    "Pillow",
    "numpy",
):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

# rembg / insightface 有大量动态导入与数据文件，整体收集
for pkg in ("rembg", "insightface", "onnxruntime"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

hiddenimports += [
    "rembg.sessions",
    "insightface.app",
    "insightface.model_zoo",
    "PIL.PngImagePlugin",
    "PIL.JpegImagePlugin",
    "PIL.WebPImagePlugin",
    "scipy.ndimage",
    "skimage",
    "pooch",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=[
        "matplotlib",
        "tkinter",
        "pytest",
        "IPython",
        "torch",
        "torchvision",
        "tensorflow",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtQuick",
        "PySide6.QtQml",
        "PySide6.Qt3DCore",
        "PySide6.QtMultimedia",
        "PySide6.QtCharts",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ImageStudio",
    debug=False,
    strip=False,
    upx=False,
    console=False,  # 窗口程序：双击不弹黑框（异常看 %LOCALAPPDATA%\image-studio\logs\app.log）
    # 资源管理器/任务栏/快捷方式都读 exe 内嵌图标（多尺寸 16~256）
    icon=str(ROOT / "assets" / "icon.ico") if (ROOT / "assets" / "icon.ico").exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="ImageStudio",
)
