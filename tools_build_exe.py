"""打包为独立 exe（PyInstaller onedir，模型随包分发）。

用法:
    python tools_build_exe.py

产物:
    dist/ImageStudio/ImageStudio.exe
    dist/ImageStudio/models/        （约 1GB，直接拷贝，不打进 _internal）
    dist/ImageStudio/README.md
    （samples/examples 随 spec 进入 _internal，界面内置示例直接可用）
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist" / "ImageStudio"


def main() -> int:
    t0 = time.time()
    print("=" * 60)
    print("构建 exe: PyInstaller onedir")
    print("=" * 60)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        str(ROOT / "packaging" / "image-studio.spec"),
        "--noconfirm",
        "--clean",
        "--distpath",
        str(ROOT / "dist"),
        "--workpath",
        str(ROOT / "build"),
    ]
    ret = subprocess.run(cmd, cwd=ROOT).returncode
    if ret != 0:
        print("\n❌ PyInstaller 构建失败（退出码 %d）" % ret)
        return ret

    # 模型外置：直接拷到 exe 同级目录（config.ROOT 指向 exe 所在目录）。
    # samples/examples 已由 spec 打进 _internal（界面内置示例卡片读那里），
    # 不再整目录拷贝 —— 否则会把测试截图一并塞进安装包。
    src = ROOT / "models"
    dst = DIST / "models"
    if src.exists():
        if dst.exists():
            print("已存在，跳过拷贝:", dst)
        else:
            print("拷贝 models ...")
            shutil.copytree(src, dst)

    readme = ROOT / "README.md"
    if readme.exists():
        shutil.copy2(readme, DIST / "README.md")

    exe = DIST / "ImageStudio.exe"
    size_mb = (
        sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file()) / 1024 / 1024
    )
    print("\n✅ 构建完成，总耗时 %.0fs" % (time.time() - t0))
    print("   程序: %s" % exe)
    print("   体积: %.0f MB（含模型）" % size_mb)
    print("   日志: %%LOCALAPPDATA%%\\image-studio\\logs\\app.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
