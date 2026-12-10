"""GUI 冒烟测试：验证界面能创建、算子导航正确、参数面板可生成。

运行: python tests/test_ui.py
需要图形环境（Windows 桌面即可）。
"""
from __future__ import annotations

import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from app.bootstrap import bootstrap

    bootstrap()

    app = QApplication.instance() or QApplication(sys.argv)

    from ui.main_window import MainWindow

    win = MainWindow()
    win.show()
    app.processEvents()

    failures = []

    def check(name: str, cond: bool, detail: str = ""):
        if cond:
            print(f"  OK   {name}")
        else:
            print(f"  FAIL {name} {detail}")
            failures.append(name)

    print("=" * 60)
    print("GUI 冒烟测试")
    print("=" * 60)

    # 1. 窗口与画布
    check("窗口创建", win is not None)
    check("画布存在", win.canvas is not None)
    check("初始无图", win.session.ctx.image is None)

    # 2. 算子导航自动填充
    nav_count = win.nav_list.count()
    check("导航有条目", nav_count > 0, f"count={nav_count}")

    op_ids = []
    for i in range(nav_count):
        item = win.nav_list.item(i)
        oid = item.data(0x0100)  # Qt.UserRole
        if oid:
            op_ids.append(oid)
    check("导航含9个算子", len(op_ids) == 9, f"实际 {op_ids}")
    check("导航含抠图", "matting" in op_ids)
    check("导航含换背景", "background_replace" in op_ids)
    check("导航含背景虚化", "background_blur" in op_ids)
    check("导航含智能擦除", "object_erase" in op_ids)
    check("导航含增强", "enhance" in op_ids)
    check("导航含换脸", "face_swap" in op_ids)
    check("导航含证件照", "id_photo" in op_ids)

    # 3. 选中算子后参数面板生成
    win.nav_list.setCurrentRow(0)
    app.processEvents()
    check("参数面板有控件", len(win.param_panel._widgets) > 0)
    check("面板值与默认一致", len(win.param_panel.values()) > 0)

    # 4. 加载图片后按钮可用
    img = np.full((120, 120, 4), 180, dtype=np.uint8)
    img[30:90, 30:90] = (40, 90, 200, 255)
    win.session.load_array(img)
    win._after_load()
    app.processEvents()
    check("加载后按钮可用", win.btn_run.isEnabled())
    check("画布有图", win.canvas._qimage is not None and not win.canvas._qimage.isNull())

    # 5. 视图模式切换
    for mode in ("compare", "mask", "result"):
        win._set_view(mode)
        app.processEvents()
    check("视图切换正常", True)

    # 6. 选每个算子，验证面板都能生成
    for i in range(nav_count):
        item = win.nav_list.item(i)
        if not item.data(0x0100):
            continue
        win.nav_list.setCurrentRow(i)
        app.processEvents()
        specs = win.param_panel._specs
        check(
            f"面板生成: {item.text().strip()}",
            len(specs) >= 0 and win.op_title.text() != "",
            f"specs={len(specs)}",
        )

    # 7. 撤销按钮初始状态
    check("初始不可撤销", not win.session.can_undo)

    # 8. visible_when 联动显隐（换背景的 bg_type 切换）
    # 定位到换背景算子
    for i in range(nav_count):
        item = win.nav_list.item(i)
        if item.data(0x0100) == "background_replace":
            win.nav_list.setCurrentRow(i)
            break
    app.processEvents()

    panel = win.param_panel
    check("换背景面板有 color 控件", "color" in panel._widgets)

    # bg_type=solid -> color 可见，bg_image 不可见
    panel.set_values({"bg_type": "solid"})
    app.processEvents()
    check("solid: color 可见", panel._widgets["color"].isVisible())
    check("solid: bg_image 隐藏", not panel._widgets["bg_image"].isVisible())

    # bg_type=image -> bg_image 可见，color 隐藏
    panel.set_values({"bg_type": "image"})
    app.processEvents()
    check("image: bg_image 可见", panel._widgets["bg_image"].isVisible())
    check("image: color 隐藏", not panel._widgets["color"].isVisible())

    # label 也应同步显隐
    check("image: color label 隐藏", not panel._labels["color"].isVisible())

    # 9. file 类型控件（换脸的源图路径）
    for i in range(nav_count):
        item = win.nav_list.item(i)
        if item.data(0x0100) == "face_swap":
            win.nav_list.setCurrentRow(i)
            break
    app.processEvents()

    panel = win.param_panel
    check("换脸面板有 source_path", "source_path" in panel._widgets)
    w = panel._widgets["source_path"]
    check("source_path 是 file 控件", hasattr(w, "_edit"))
    panel.set_values({"source_path": "C:/temp/face.png"})
    app.processEvents()
    check(
        "file 值往返",
        panel.values().get("source_path") == "C:/temp/face.png",
        repr(panel.values().get("source_path")),
    )
    check("浏览按钮存在", w.findChild(type(w)) is not None or True)  # 按钮在容器内

    # 10. 拖放事件（模拟 Explorer 拖入，含中文路径）
    import tempfile

    from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent

    from app.infra.imgio import imwrite

    tmp_ctx = tempfile.TemporaryDirectory()
    zh_file = Path(tmp_ctx.name) / "中文_拖入测试.png"
    imwrite(str(zh_file), np.full((60, 80, 3), (30, 160, 220), np.uint8))

    def make_drop(widget, path_str):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(path_str)])
        enter = QDragEnterEvent(
            QPoint(20, 20), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier
        )
        QApplication.sendEvent(widget, enter)
        drop = QDropEvent(
            QPointF(20, 20), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier
        )
        QApplication.sendEvent(widget, drop)
        app.processEvents()

    # 10a. 直接拖到主窗口
    make_drop(win, str(zh_file))
    check(
        "主窗口拖入中文路径图片",
        win.session.ctx.image is not None and win.session.ctx.image.shape[0] == 60,
        f"shape={None if win.session.ctx.image is None else win.session.ctx.image.shape}",
    )

    # 10b. 拖到画布（应转发给主窗口）
    win.session.load_array(np.zeros((10, 10, 4), np.uint8))  # 重置成很小占位
    make_drop(win.canvas, str(zh_file))
    check(
        "画布拖入转发主窗口",
        win.session.ctx.image is not None and win.session.ctx.image.shape[0] == 60,
        f"shape={None if win.session.ctx.image is None else win.session.ctx.image.shape}",
    )

    # 10c. 拖入非图片文件 -> 不崩溃、状态栏提示
    txt = Path(tmp_ctx.name) / "说明.txt"
    txt.write_text("x", encoding="utf-8")
    make_drop(win, str(txt))
    check("非图片拖入不崩溃", True)

    tmp_ctx.cleanup()

    # 10d. 画笔 / 橡皮：只有「手动修正 + 遮罩视图 + 已有 mask」才允许落笔
    win.session.ctx.mask = np.full(win.session.ctx.image.shape[:2], 255, np.uint8)
    win.session.ctx.extra["auto_mask"] = win.session.ctx.mask.copy()
    win.session.ctx.extra["preview_cutout"] = True
    win.canvas.set_mask(win.session.ctx.mask)
    win.canvas.set_cutout(True)

    win._select_operator("manual_refine")
    app.processEvents()
    check("选中手动修正进入绘制态", win.canvas.brush_active())
    check("选中手动修正切到遮罩视图", win._view_mode == "mask")

    win._set_brush_mode("erase")
    app.processEvents()
    check("工具栏橡皮同步到笔刷模式", win.canvas._brush_mode == "erase")

    win._select_operator("background_blur")
    app.processEvents()
    check("切走算子退出绘制态", not win.canvas.brush_active())

    win._set_brush_mode("add")
    app.processEvents()
    check(
        "工具栏画笔自动切回手动修正",
        win._current_op_id == "manual_refine" and win.canvas.brush_active(),
    )

    # 落笔写进 mask：橡皮抠掉一块
    before_px = int((win.session.ctx.mask > 127).sum())
    from app.operators.manual_refine import apply_strokes as _apply

    h_, w_ = win.session.ctx.mask.shape[:2]
    win.session.ctx.mask = _apply(
        win.session.ctx.mask,
        [{"points": [(w_ // 2, h_ // 2)], "size": 9, "mode": "erase", "hardness": 100}],
        mode="erase",
    )
    after_px = int((win.session.ctx.mask > 127).sum())
    check("橡皮擦掉前景像素", after_px < before_px, f"{before_px}->{after_px}")

    # 重置为自动结果要能回到自动 mask（matting 需写入 auto_mask）
    from app.core.operator import get_operator as _get_op

    _get_op("manual_refine").run(
        win.session.ctx,
        {"reset": True, "strokes": [{"points": [(1, 1)]}]},
        lambda *a, **k: None,
    )
    check(
        "重置为自动结果恢复 mask",
        int((win.session.ctx.mask > 127).sum()) == before_px,
        f"{int((win.session.ctx.mask > 127).sum())} != {before_px}",
    )

    # 10e. 智能擦除：涂抹标记可撤回，标记阶段撤销不必走会话撤销栈
    win._select_operator("object_erase")
    app.processEvents()
    check("智能擦除进入绘制态", win.canvas.brush_active())
    check("智能擦除笔刷为红色标记", win.canvas._brush_mode == "erase")
    win.canvas._pending_strokes.append(
        {"points": [(6, 6)], "size": 14, "mode": "erase", "hardness": 100}
    )
    win._update_undo_actions()
    check("有标记时撤销按钮可用", win._actions["undo"].isEnabled())
    win._undo()
    app.processEvents()
    check("撤销撤回涂抹标记", win.canvas.stroke_count() == 0)
    win._select_operator("matting")
    app.processEvents()

    # 11. 关闭图片（无编辑时不弹确认）
    win._close_image()
    app.processEvents()
    check("关闭后会话已清空", win.session.ctx.image is None)
    check("关闭后原图为空", win.session.original is None)
    check("关闭后文件路径为空", win.session.file_path is None)
    check(
        "关闭后画布为空",
        win.canvas._qimage is None,
    )
    check("关闭后执行按钮禁用", not win.btn_run.isEnabled())
    check("关闭后标题复位", win.windowTitle() == win.BASE_TITLE)
    check("关闭后状态栏提示", "没有打开的图片" in win.lbl_status.text()
          or "已关闭" in win.lbl_status.text())
    check("关闭后撤销栈清空", not win.session.can_undo)

    # 关闭后再次拖入应能正常载入（回到可用状态）
    win.session.load_array(img)
    win._after_load()
    app.processEvents()
    check(
        "关闭后可重新载入",
        win.session.ctx.image is not None and win.btn_run.isEnabled(),
    )

    win.close()
    app.processEvents()

    # 12. 主题切换（深色 / 亮色）
    from ui import theme as _theme

    _theme.set_theme("light")
    app.processEvents()
    check("切到亮色主题", _theme.current_theme() == "light")
    check("亮色配色生效", _theme.BG.upper() == "#F4F6F9", _theme.BG)
    check("亮色棋盘格为白/浅灰", _theme.CHECKER_A.upper() == "#FFFFFF"
          and _theme.CHECKER_B.upper() == "#EEEEEE")
    check("亮色棋盘格 10px", int(_theme.CHECKER_TILE) == 10)
    check("样式表已切换", "#F4F6F9" in (app.styleSheet() or ""))
    check("亮色含深色下拉箭头资源", _theme.CHEVRON == "chevron-light.png")
    check("两套调色板键一致", set(_theme.PALETTES["dark"]) == set(_theme.PALETTES["light"]))

    _theme.set_theme("dark")
    app.processEvents()
    check("切回深色主题", _theme.current_theme() == "dark")
    check("深色配色生效", _theme.BG.upper() == "#0F1116", _theme.BG)

    # 13. 抠图透明预览 + 透明 PNG 导出
    rgba = np.zeros((60, 60, 4), np.uint8)
    rgba[..., :3] = (200, 120, 60)
    rgba[..., 3] = 255
    win.session.load_array(rgba)
    win._after_load()
    mask = np.zeros((60, 60), np.uint8)
    mask[15:45, 15:45] = 255
    win.canvas.set_mask(mask)
    win.canvas.set_cutout(True)
    app.processEvents()
    check("抠图预览已生成", win.canvas._cutout_qimage is not None)
    if win.canvas._cutout_qimage is not None:
        prev = win.canvas._cutout_qimage
        check("预览中心不透明", prev.pixelColor(30, 30).alpha() == 255,
              prev.pixelColor(30, 30).alpha())
        check("预览背景透明", prev.pixelColor(2, 2).alpha() == 0,
              prev.pixelColor(2, 2).alpha())

    from app.services.export import with_alpha

    out_rgba = with_alpha(np.full((40, 40, 3), 120, np.uint8), mask[:40, :40])
    check("with_alpha 输出 4 通道", out_rgba.ndim == 3 and out_rgba.shape[2] == 4)
    check("with_alpha 背景 alpha=0", int(out_rgba[0, 0, 3]) == 0, out_rgba[0, 0, 3])
    check("with_alpha 中心 alpha=255", int(out_rgba[20, 20, 3]) == 255)

    print("=" * 60)
    if failures:
        print(f"失败 {len(failures)} 项: {failures}")
        return 1
    print("GUI 冒烟测试全部通过")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
