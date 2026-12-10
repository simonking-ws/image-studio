"""Image Studio 入口。

用法:
    python main.py                      # 启动 GUI（工具栏「接口」可开启 REST 服务）
    python main.py --selftest           # 无界面自检（验证架构）
    python main.py --input a.png --op enhance --params '{"strength":0.8}' --output b.png
    python main.py --input a.png --op matting --op background_replace   # 多步流水线
    python main.py --batch DIR --op matting                              # 批量 CLI
    python main.py --api --port 8765     # 只跑本地 HTTP API（无界面）
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 打包成窗口程序后没有控制台，sys.stdout/stderr 是 None，任何 print 都会抛异常。
# 用 devnull 顶上，保证 --api / --selftest 在 exe 里也能安静跑完（退出码仍有效）。
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = sys.stdout

# Windows 控制台默认 GBK，无法输出 ✓ 等字符，统一改 UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# 保证项目根目录在 sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_gui() -> int:
    from PySide6.QtWidgets import QApplication

    from app.bootstrap import bootstrap
    from app.infra.logging_setup import get_logger
    from ui.main_window import MainWindow

    bootstrap()
    log = get_logger("main")

    # Windows 任务栏默认按进程分组，直接用 python.exe 的图标。
    # 指定 AppUserModelID 后，任务栏才认我们这个应用，图标也才会用窗口图标。
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "image-studio.app.1"
            )
        except Exception as exc:  # 拿不到就只是任务栏图标不对，不影响使用
            log.debug("设置 AppUserModelID 失败: %s", exc)

    app = QApplication(sys.argv)
    app.setApplicationName("Image Studio")
    app.setOrganizationName("image-studio")

    from ui.theme import app_icon

    ic = app_icon()
    if not ic.isNull():
        app.setWindowIcon(ic)   # 对话框、消息框等子窗口都继承这个图标

    window = MainWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    log.info("GUI 启动完成，拖放已启用（窗口 %.0f×%.0f）",
             window.width(), window.height())
    return app.exec()


def run_selftest() -> int:
    """无界面自检：验证插件机制、依赖解析、算子执行。"""
    from app.bootstrap import bootstrap

    bootstrap()

    import numpy as np

    from app.core.operator import get_operator, operators_by_group, registered_operators
    from app.services.session import Session

    print("=" * 60)
    print("Image Studio 自检")
    print("=" * 60)

    # 1. 算子注册
    metas = registered_operators()
    print(f"[1] 已注册算子: {len(metas)}")
    for group, items in operators_by_group().items():
        print(f"    {group}: {', '.join(m.name for m in items)}")
    assert len(metas) >= 4, "算子数量不足"

    # 2. 参数 schema
    print("\n[2] 参数 schema:")
    for mid in ("matting", "background_replace"):
        op = get_operator(mid)
        specs = op.params()
        print(f"    {mid}: {len(specs)} 参数 -> {[s.name for s in specs]}")
        defaults = op.defaults()
        assert set(defaults) == {s.name for s in specs}

    # 3. 依赖解析（换背景依赖 mask，应先规划抠图）
    from app.core.context import ImageCtx
    from app.core.dependency import dependency_chain, missing_inputs

    print("\n[3] 依赖解析:")
    ctx = ImageCtx(image=np.zeros((64, 64, 4), dtype=np.uint8))
    bg_meta = get_operator("background_replace").meta
    missing = missing_inputs(ctx, bg_meta)
    chain = dependency_chain(ctx, bg_meta)
    print(f"    换背景缺失字段: {missing}")
    print(f"    自动补齐链: {chain}")
    assert "mask" in missing
    assert "matting" in chain

    # 补上 mask 后，链应为空
    ctx.mask = np.zeros((64, 64), dtype=np.uint8)
    assert dependency_chain(ctx, bg_meta) == []
    print("    mask 就绪后依赖链为空 ✓")

    # 4. 背景特效（纯算法，无需模型）
    print("\n[4] 背景特效算子:")
    op = get_operator("background_effects")
    ctx2 = ImageCtx(
        image=np.full((128, 128, 4), 200, dtype=np.uint8),
        mask=np.zeros((128, 128), dtype=np.uint8),
    )
    ctx2.mask[32:96, 32:96] = 255
    for eff in ("bokeh", "shadow", "glow"):
        c = ctx2.snapshot()
        out = op.run(
            c, {**op.defaults(), "effect": eff},
            lambda p, s: None, lambda: False,
        )
        assert out.image is not None
        print(f"    {eff}: ok, shape={out.image.shape}")

    # 5. 手动笔画
    print("\n[5] 手动修正笔画:")
    from app.operators.manual_refine import apply_strokes

    mask = np.zeros((100, 100), dtype=np.uint8)
    result = apply_strokes(
        mask,
        [{"points": [(10, 10), (90, 90)], "size": 20, "mode": "add"}],
        mode="add",
    )
    assert result[50, 50] > 127, "笔画未生效"
    erased = apply_strokes(
        result, [{"points": [(50, 50)], "size": 30, "mode": "erase"}], mode="erase"
    )
    assert erased[50, 50] < 127, "橡皮未生效"
    print("    画笔加/擦除均生效 ✓")

    # 6. 会话与撤销
    print("\n[6] 会话/撤销:")
    session = Session()
    session.load_array(np.zeros((32, 32, 4), dtype=np.uint8))
    session.push_undo()
    session.ctx.extra["test"] = 1
    assert session.undo()
    assert "test" not in session.ctx.extra
    assert session.redo()
    print("    undo/redo ✓")

    # 7. 导出
    print("\n[7] 导出:")
    from app.services.export import export

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for fmt in ("png", "jpg", "webp"):
            p = export(
                np.full((40, 40, 4), 128, dtype=np.uint8),
                str(Path(tmp) / f"t.{fmt}"),
                fmt=fmt,
            )
            assert Path(p).exists(), f"{fmt} 导出失败"
            print(f"    {fmt}: {Path(p).stat().st_size} bytes")

    print("\n" + "=" * 60)
    print("全部自检通过 ✓")
    print("=" * 60)
    return 0


def run_api(port: int, host: str = "127.0.0.1") -> int:
    """启动本地 HTTP API 服务（阻塞）。"""
    from app.api.service import serve
    from app.bootstrap import bootstrap

    bootstrap()
    return serve(host=host, port=port)


def main() -> int:
    parser = argparse.ArgumentParser(description="Image Studio")
    parser.add_argument("--selftest", action="store_true", help="无界面自检")
    parser.add_argument("--batch", type=str, help="批量处理的文件夹")
    parser.add_argument(
        "--op",
        action="append",
        default=None,
        help="算子 id，可多次指定组成流水线（批量仅支持单个）",
    )
    parser.add_argument(
        "--params",
        type=str,
        help='算子参数 JSON：对象（各步共用）或与 --op 等长的数组（逐步指定）',
    )
    parser.add_argument("--input", type=str, help="单图处理输入")
    parser.add_argument("--output", type=str, help="输出路径")
    parser.add_argument("--gui", action="store_true", help="启动图形界面")
    parser.add_argument("--api", action="store_true", help="启动本地 HTTP API 服务")
    parser.add_argument("--port", type=int, default=8765, help="API 端口（默认 8765）")
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="API 监听地址：127.0.0.1 仅本机，0.0.0.0 允许局域网访问",
    )
    args = parser.parse_args()

    # 未指定时保持旧行为：默认抠图
    if not args.op:
        args.op = ["matting"]

    if args.selftest:
        return run_selftest()

    if args.api:
        return run_api(args.port, args.host)

    if args.batch or args.input:
        from cli import run_cli

        return run_cli(args)

    return run_gui()


if __name__ == "__main__":
    sys.exit(main())
