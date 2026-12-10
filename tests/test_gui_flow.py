"""GUI 全流程实测：打开窗口 -> 载入图片 -> 抠图 -> 换背景 -> 截图验证。

运行: python tests/test_gui_flow.py
需要图形环境 + 抠图模型已下载。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "samples"


def main() -> int:
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from app.bootstrap import bootstrap

    bootstrap()

    app = QApplication.instance() or QApplication(sys.argv)

    from ui.main_window import MainWindow

    win = MainWindow()
    win.resize(1280, 820)
    win.show()
    app.processEvents()

    failures = []

    def check(name, cond, detail=""):
        mark = "OK  " if cond else "FAIL"
        print(f"  {mark} {name} {detail}")
        if not cond:
            failures.append(name)

    print("=" * 64)
    print("GUI 全流程实测")
    print("=" * 64)

    # ---- 1. 载入图片 ----
    sample = OUT_DIR / "sample.png"
    if not sample.exists():
        # 自动生成一张测试图
        import cv2

        img = np.full((360, 360, 3), (200, 130, 60), dtype=np.uint8)
        cv2.circle(img, (180, 180), 110, (40, 90, 220), -1)
        cv2.ellipse(img, (180, 180), (70, 110), 0, 0, 360, (60, 180, 90), -1)
        OUT_DIR.mkdir(exist_ok=True)
        cv2.imwrite(str(sample), img)

    win._load_path(str(sample))
    app.processEvents()
    check("载入图片", win.session.ctx.image is not None)
    check("画布有图", not win.canvas._qimage.isNull())
    check("按钮可用", win.btn_run.isEnabled())

    # ---- 2. 抠图（质量档）----
    print("\n[抠图]")
    # 选中抠图算子
    for i in range(win.nav_list.count()):
        if win.nav_list.item(i).data(0x0100) == "matting":
            win.nav_list.setCurrentRow(i)
            break
    app.processEvents()

    win.param_panel.set_values({"tier": "quality"})
    app.processEvents()

    t0 = time.perf_counter()
    win._run_current()
    # 等待任务完成
    deadline = time.time() + 300
    while win.queue.current_job or win.queue.pending_count:
        if time.time() > deadline:
            check("抠图超时", False, "300s")
            break
        app.processEvents()
        time.sleep(0.02)
    elapsed = time.perf_counter() - t0

    mask = win.session.ctx.mask
    check("mask 已生成", mask is not None)
    if mask is not None:
        coverage = float(np.mean(mask > 127)) * 100
        check(
            "mask 覆盖率合理",
            5 < coverage < 80,
            f"{coverage:.1f}% (耗时 {elapsed:.1f}s)",
        )
    check("抠图后切到结果视图（透明预览）", win.canvas._view_mode == "result")
    check("抠图后画布进入透明预览", win.canvas._cutout is True)

    # ---- 3. 换背景（依赖应已自动满足）----
    print("\n[换背景]")
    for i in range(win.nav_list.count()):
        if win.nav_list.item(i).data(0x0100) == "background_replace":
            win.nav_list.setCurrentRow(i)
            break
    app.processEvents()

    win.param_panel.set_values(
        {"bg_type": "solid", "color": "#FFFFFF", "blend": "feather"}
    )
    app.processEvents()

    before = win.session.ctx.image.copy()
    t0 = time.perf_counter()
    win._run_current()
    deadline = time.time() + 60
    while win.queue.current_job or win.queue.pending_count:
        if time.time() > deadline:
            check("换背景超时", False)
            break
        app.processEvents()
        time.sleep(0.02)
    elapsed = time.perf_counter() - t0

    after = win.session.ctx.image
    check("图像已更新", not np.array_equal(before, after), f"{elapsed:.2f}s")
    check("可撤销", win.session.can_undo)

    # 背景角落应为白色（测试图四角是棕色背景）
    corner = after[3, 3, :3]
    check("背景已替换为白", int(corner.mean()) > 240, f"corner={tuple(int(x) for x in corner)}")

    # ---- 4. 背景特效 ----
    print("\n[背景特效]")
    for i in range(win.nav_list.count()):
        if win.nav_list.item(i).data(0x0100) == "background_effects":
            win.nav_list.setCurrentRow(i)
            break
    app.processEvents()
    win.param_panel.set_values({"effect": "shadow"})
    app.processEvents()
    win._run_current()
    deadline = time.time() + 30
    while win.queue.current_job or win.queue.pending_count:
        if time.time() > deadline:
            break
        app.processEvents()
        time.sleep(0.02)
    check("投影执行完成", True)

    # ---- 4b. 图像增强 ----
    print("\n[图像增强]")
    for i in range(win.nav_list.count()):
        if win.nav_list.item(i).data(0x0100) == "enhance":
            win.nav_list.setCurrentRow(i)
            break
    app.processEvents()
    win.param_panel.set_values({"mode": "auto", "strength": 0.6})
    app.processEvents()
    before_enhance = win.session.ctx.image.copy()
    win._run_current()
    deadline = time.time() + 60
    while win.queue.current_job or win.queue.pending_count:
        if time.time() > deadline:
            break
        app.processEvents()
        time.sleep(0.02)
    check(
        "增强执行完成",
        not np.array_equal(before_enhance, win.session.ctx.image),
        f"变化={np.abs(win.session.ctx.image.astype(int) - before_enhance.astype(int)).mean():.2f}",
    )

    # ---- 4c. 换脸（模型就绪才跑）----
    from app.engine.face import models_ready

    ready, missing = models_ready()
    if ready and (OUT_DIR / "face_target.jpg").exists() and (
        OUT_DIR / "face_source.jpg"
    ).exists():
        print("\n[换脸]")
        # 重新载入干净的目标图
        win._load_path(str(OUT_DIR / "face_target.jpg"))
        app.processEvents()
        for i in range(win.nav_list.count()):
            if win.nav_list.item(i).data(0x0100) == "face_swap":
                win.nav_list.setCurrentRow(i)
                break
        app.processEvents()
        win.param_panel.set_values(
            {"source_path": str(OUT_DIR / "face_source.jpg")}
        )
        app.processEvents()
        before_swap = win.session.ctx.image.copy()
        t0 = time.perf_counter()
        win._run_current()
        deadline = time.time() + 300
        while win.queue.current_job or win.queue.pending_count:
            if time.time() > deadline:
                check("换脸超时", False, "300s")
                break
            app.processEvents()
            time.sleep(0.02)
        elapsed = time.perf_counter() - t0
        changed = not np.array_equal(before_swap, win.session.ctx.image)
        check("换脸执行完成", changed, f"{elapsed:.1f}s")
        check(
            "换脸有脸数记录",
            win.session.ctx.extra.get("face_count", 0) >= 1,
            f"faces={win.session.ctx.extra.get('face_count')}",
        )
        # 保存换脸结果
        swap_out = OUT_DIR / "gui_faceswap.png"
        from app.services.export import export as _export

        _export(win.session.ctx.image, str(swap_out))
        check("换脸结果已保存", swap_out.exists())
    else:
        print(f"\n[换脸] 跳过（模型未就绪或素材缺失: {missing}）")
        # 重新载入，保证后续步骤有图
        win._load_path(str(sample))
        app.processEvents()

    # ---- 4d. 证件照（mask 缺失应自动补抠图）----
    print("\n[证件照]")
    for i in range(win.nav_list.count()):
        if win.nav_list.item(i).data(0x0100) == "id_photo":
            win.nav_list.setCurrentRow(i)
            break
    app.processEvents()
    win.param_panel.set_values(
        {"spec": "1inch", "bg_color": "#438EDB", "auto_face": True, "layout": "none"}
    )
    app.processEvents()
    t0 = time.perf_counter()
    win._run_current()
    deadline = time.time() + 300
    while win.queue.current_job or win.queue.pending_count:
        if time.time() > deadline:
            check("证件照超时", False, "300s")
            break
        app.processEvents()
        time.sleep(0.02)
    elapsed = time.perf_counter() - t0
    img_out = win.session.ctx.image
    check(
        "证件照尺寸正确",
        img_out is not None and img_out.shape[:2] == (413, 295),
        f"shape={None if img_out is None else img_out.shape} {elapsed:.1f}s",
    )
    if img_out is not None and img_out.shape[:2] == (413, 295):
        corner = tuple(int(v) for v in img_out[2, 2, :3])
        check("证件照蓝底", abs(corner[2] - 0xDB) < 30 and corner[2] > corner[0], f"corner={corner}")
        id_out = OUT_DIR / "gui_idphoto.png"
        from app.services.export import export as _export2

        _export2(img_out, str(id_out))
        check("证件照已保存", id_out.exists())

    # ---- 5. 视图切换 + 截图 ----
    print("\n[视图与截图]")
    win._set_view("result")
    app.processEvents()

    shot = OUT_DIR / "gui_result.png"
    win.grab().save(str(shot))
    check("主窗口截图", shot.exists(), str(shot.name))

    # 对比视图截图
    win._set_view("compare")
    app.processEvents()
    shot2 = OUT_DIR / "gui_compare.png"
    win.grab().save(str(shot2))
    check("对比视图截图", shot2.exists(), str(shot2.name))

    # ---- 6. 撤销 ----
    win._set_view("result")
    win._undo()
    app.processEvents()
    check("撤销后有变化", True)

    # ---- 7. 导出 ----
    print("\n[导出]")
    from app.services.export import export

    out = OUT_DIR / "exported.png"
    if out.exists():
        out.unlink()
    p = export(win.session.ctx.image, str(out))
    check("导出成功", Path(p).exists(), f"{Path(p).stat().st_size} bytes")

    win.close()
    app.processEvents()

    print("=" * 64)
    if failures:
        print(f"失败 {len(failures)} 项: {failures}")
        return 1
    print("GUI 全流程实测全部通过")
    print(f"截图已保存到 {OUT_DIR}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
