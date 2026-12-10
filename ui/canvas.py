"""画布组件：显示、缩放、平移、Before/After 对比、笔刷绘制。

设计：
- 纯 QWidget + paintEvent，自绘以完全控制棋盘格/对比/笔刷叠加
- 三种视图模式: result(结果) / compare(对比滑块) / mask(遮罩编辑)
- 缩放: 滚轮（Ctrl+滚轮更细腻），平移: 中键或 Alt+左键拖拽
- 笔刷: 在遮罩模式下直接在图上画，笔画收集后交给算子
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from . import theme
from .examples import Example
from .examples import thumbnail as example_thumbnail
from .icons import pixmap as icon_pixmap

# 空状态示例卡片
CARD_W = 126
CARD_H = 112
CARD_GAP = 14
CARD_MIN_W = 78


def qimage_to_rgba(img: QImage) -> np.ndarray:
    """QImage -> (h, w, 4) uint8 RGBA 数组（拷贝）。"""
    img = img.convertToFormat(QImage.Format_RGBA8888)
    w, h = img.width(), img.height()
    buf = bytes(img.constBits())
    stride = img.bytesPerLine()
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, stride // 4, 4)
    # frombuffer 是只读视图，必须拷贝后才能改 alpha
    return np.array(arr[:, :w], dtype=np.uint8, copy=True)


def numpy_to_qimage(arr: np.ndarray) -> QImage:
    """numpy RGBA/RGB/灰度 -> QImage（拷贝数据，避免悬垂指针）。"""
    if arr is None:
        return QImage()
    # QImage 要求行连续；非连续数组（如切片）必须先复制
    arr = np.ascontiguousarray(arr)
    if arr.ndim == 2:
        h, w = arr.shape
        return QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
    h, w, c = arr.shape
    if c == 4:
        return QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
    if c == 3:
        return QImage(arr.data, w, h, w * 3, QImage.Format_RGB888).copy()
    raise ValueError(f"不支持的通道数: {c}")


class Canvas(QWidget):
    """图像画布。"""

    # 笔画开始/结束信号，供主窗口记录 undo
    stroke_started = Signal()
    stroke_finished = Signal(list)  # strokes
    zoom_changed = Signal(float)
    # 空状态里点了示例图，携带图片路径
    example_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(360, 260)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

        self._qimage: Optional[QImage] = None
        self._original: Optional[QImage] = None
        self._mask: Optional[np.ndarray] = None
        self._mask_overlay: Optional[QImage] = None
        # 抠图结果预览：背景按 mask 变透明，露出棋盘格
        self._cutout = False
        self._cutout_qimage: Optional[QImage] = None

        # 空状态：内置示例卡片
        self._examples: list[tuple[Example, QPixmap]] = []
        self._example_rects: list[QRectF] = []
        self._hover_example = -1

        # 视图变换
        self._user_zoomed = False  # 用户手动缩放/平移后不再自动适配
        self._zoom = 1.0
        self._offset = QPoint(0, 0)
        self._panning = False
        self._pan_start = QPoint()

        # 对比滑块
        self._view_mode = "result"  # result | compare | mask
        self._split = 0.5  # 对比分割位置 0~1

        # 笔刷
        self._brush_active = False
        self._brush_mode = "add"
        self._brush_size = 24
        self._brush_hardness = 70
        self._current_stroke: list = []
        self._pending_strokes: list = []  # 尚未应用的笔画（预览用）
        self._cursor_pos: Optional[QPoint] = None

        # 拖放交给主窗口统一处理（避免子控件吞掉事件）
        self.setAcceptDrops(True)
        self._sync_cursor()

    # ---- 拖放：转发给主窗口 ----
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        win = self.window()
        if hasattr(win, "handle_drop_urls") and event.mimeData().hasUrls():
            win.handle_drop_urls(event.mimeData().urls())
            event.acceptProposedAction()

    # ------------------------------------------------------------------
    # 数据设置
    # ------------------------------------------------------------------
    # ---- 空状态示例 ----
    def set_examples(self, items: list[Example]) -> None:
        """设置空画布上展示的内置示例（缩略图在这里统一解码一次）。"""
        self._examples = [(ex, example_thumbnail(ex.path)) for ex in items]
        self._example_rects = []
        self._hover_example = -1
        self.update()

    def _layout_examples(self) -> list[QRectF]:
        """把卡片排成一行居中；画布太小或太挤时干脆不展示。"""
        n = len(self._examples)
        if not n or self.height() < 430:
            return []
        avail = self.width() - 60
        cw = min(CARD_W, (avail - CARD_GAP * (n - 1)) / n)
        if cw < CARD_MIN_W:
            return []
        ch = cw * CARD_H / CARD_W
        total = cw * n + CARD_GAP * (n - 1)
        left = (self.width() - total) / 2
        # 图标 + 三行文案占 172px，整块垂直居中
        top = max(64.0, (self.height() - (172 + ch)) / 2 + 172)
        return [QRectF(left + i * (cw + CARD_GAP), top, cw, ch) for i in range(n)]

    def _example_at(self, pos: QPointF) -> int:
        if not self._example_rects:
            self._example_rects = self._layout_examples()
        for i, rect in enumerate(self._example_rects):
            if rect.contains(pos):
                return i
        return -1

    def set_image(self, arr: Optional[np.ndarray]) -> None:
        self._qimage = numpy_to_qimage(arr) if arr is not None else QImage()
        self._user_zoomed = False
        self._hover_example = -1
        self._pending_strokes.clear()  # 换图后旧的涂抹标记没有意义
        self._current_stroke = []
        self._rebuild_cutout()
        self.fit_view()
        self._sync_cursor()
        self.update()

    def set_original(self, arr: Optional[np.ndarray]) -> None:
        self._original = numpy_to_qimage(arr) if arr is not None else QImage()

    def set_mask(self, mask: Optional[np.ndarray]) -> None:
        self._mask = None if mask is None else mask.copy()
        self._mask_overlay = self._build_mask_overlay(self._mask)
        self._rebuild_cutout()
        self.update()

    def set_cutout(self, enabled: bool) -> None:
        """是否把当前图按 mask 变透明（抠图结果预览）。"""
        enabled = bool(enabled)
        if enabled == self._cutout:
            return
        self._cutout = enabled
        if enabled:
            self._rebuild_cutout()
        self.update()

    def _rebuild_cutout(self) -> None:
        """生成"背景透明"的预览图：alpha 取 mask。"""
        self._cutout_qimage = None
        if (
            self._mask is None
            or self._qimage is None
            or self._qimage.isNull()
        ):
            return
        rgba = qimage_to_rgba(self._qimage)
        h, w = rgba.shape[:2]
        m = self._mask
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape[:2] != (h, w):
            import cv2

            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        alpha = np.clip(m.astype(np.uint16), 0, 255).astype(np.uint8)
        rgba[..., 3] = np.minimum(rgba[..., 3], alpha)
        self._cutout_qimage = numpy_to_qimage(rgba)

    def _display_image(self) -> Optional[QImage]:
        """当前应当显示的图：抠图预览下用透明版。"""
        if self._cutout and self._cutout_qimage is not None:
            return self._cutout_qimage
        return self._qimage

    def _build_mask_overlay(self, mask: Optional[np.ndarray]) -> Optional[QImage]:
        """把"被删除的背景"染成半透明红，做快速遮罩效果。"""
        if mask is None:
            return None
        h, w = mask.shape[:2]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = 58
        rgba[..., 2] = 58
        rgba[..., 3] = np.where(mask < 127, 120, 0).astype(np.uint8)
        return numpy_to_qimage(rgba)

    def set_view_mode(self, mode: str) -> None:
        if mode in ("result", "compare", "mask"):
            self._view_mode = mode
            self.update()

    def set_split(self, value: float) -> None:
        self._split = max(0.0, min(1.0, value))
        self.update()

    def set_brush(self, mode: str, size: int, hardness: int) -> None:
        self._brush_mode = mode
        self._brush_size = size
        self._brush_hardness = hardness
        self._sync_cursor()
        self.update()

    def set_brush_active(self, active: bool) -> None:
        """进入/退出绘制态：只有绘制态下左键才会落笔。"""
        active = bool(active)
        if active == self._brush_active:
            return
        self._brush_active = active
        if not active:
            self._current_stroke = []
        self._sync_cursor()
        self.update()

    def brush_active(self) -> bool:
        return self._brush_active

    def clear_pending_strokes(self) -> None:
        self._pending_strokes.clear()
        self.update()

    def stroke_count(self) -> int:
        return len(self._pending_strokes)

    def pop_pending_stroke(self) -> bool:
        """撤回最后一笔涂抹（智能擦除的选区撤销）。"""
        if not self._pending_strokes:
            return False
        self._pending_strokes.pop()
        self.update()
        return True

    def clear(self) -> None:
        """清空画布（关闭图片后回到空状态）。"""
        self._qimage = None
        self._original = None
        self._mask = None
        self._mask_overlay = None
        self._hover_example = -1
        self._pending_strokes.clear()
        self._current_stroke.clear()
        self._brush_active = False
        self._zoom = 1.0
        self._offset = QPoint(0, 0)
        self._view_mode = "result"
        self._sync_cursor()
        self.update()

    def _sync_cursor(self) -> None:
        if self._qimage is None or self._qimage.isNull():
            self.setCursor(Qt.PointingHandCursor)
        elif self._brush_active:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    # ------------------------------------------------------------------
    def fit_view(self) -> None:
        if self._qimage is None or self._qimage.isNull():
            return
        iw, ih = self._qimage.width(), self._qimage.height()
        if iw == 0 or ih == 0:
            return
        # 留出内边距，避免图片贴边
        pad = 28
        avail_w = max(40, self.width() - pad * 2)
        avail_h = max(40, self.height() - pad * 2)
        scale = min(avail_w / iw, avail_h / ih)
        self._zoom = max(0.05, min(8.0, scale))
        self._offset = QPoint(
            (self.width() - iw * self._zoom) // 2,
            (self.height() - ih * self._zoom) // 2,
        )
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_level(self) -> float:
        return self._zoom

    def zoom_by(self, factor: float, anchor: Optional[QPointF] = None) -> None:
        """以 anchor（控件坐标）为锚点缩放。"""
        if self._qimage is None or self._qimage.isNull():
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2, self.height() / 2)
        old_zoom = self._zoom
        new_zoom = max(0.05, min(20.0, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-6:
            return
        ratio = new_zoom / old_zoom
        self._user_zoomed = True
        self._zoom = new_zoom
        self._offset = QPoint(
            int(anchor.x() - (anchor.x() - self._offset.x()) * ratio),
            int(anchor.y() - (anchor.y() - self._offset.y()) * ratio),
        )
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _image_rect(self):
        if self._qimage is None or self._qimage.isNull():
            return None
        w = int(self._qimage.width() * self._zoom)
        h = int(self._qimage.height() * self._zoom)
        return (self._offset.x(), self._offset.y(), w, h)

    def _widget_to_image(self, pos: QPoint) -> Optional[QPoint]:
        rect = self._image_rect()
        if rect is None:
            return None
        x0, y0, w, h = rect
        if w <= 0 or h <= 0:
            return None
        ix = (pos.x() - x0) / w * self._qimage.width()
        iy = (pos.y() - y0) / h * self._qimage.height()
        if ix < 0 or iy < 0 or ix >= self._qimage.width() or iy >= self._qimage.height():
            return None
        return QPoint(int(ix), int(iy))

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        # 先铺满整块（控件是不透明绘制，圆角之外若不上色会露出黑底）
        painter.fillRect(self.rect(), QColor(theme.BG))

        # 画布底：圆角面板
        frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.setBrush(QColor(theme.CANVAS_BG))
        painter.drawRoundedRect(frame, 10, 10)

        if self._qimage is None or self._qimage.isNull():
            self._paint_empty_state(painter)
            painter.end()
            return

        rect = self._image_rect()
        if rect is None:
            painter.end()
            return
        x0, y0, w, h = rect
        target = (x0, y0, w, h)

        painter.save()
        painter.setClipRect(frame.adjusted(1, 1, -1, -1).toRect(), Qt.IntersectClip)
        # 图像四角轻微圆角，避免"一张生硬的矩形贴在面板上"
        img_path = QPainterPath()
        img_path.addRoundedRect(QRectF(x0, y0, w, h), 6, 6)
        painter.setClipPath(img_path, Qt.IntersectClip)
        if self._view_mode == "compare" and self._original is not None:
            self._paint_compare(painter, target)
        elif self._view_mode == "mask":
            self._paint_mask_view(painter, target)
        else:
            self._paint_checker(painter, target)
            display = self._display_image()
            painter.drawImage(
                x0, y0,
                display.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation),
            )
        painter.restore()

        # 待应用笔画预览
        if self._pending_strokes or self._current_stroke:
            self._paint_strokes_preview(painter, target)

        # 笔刷光标
        if self._brush_active and self._cursor_pos is not None:
            r = max(3.0, self._brush_size * self._zoom / 2)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 110), 3))
            painter.drawEllipse(self._cursor_pos, r, r)
            painter.setPen(QPen(QColor(theme.ACCENT), 1.4))
            painter.drawEllipse(self._cursor_pos, r, r)
            painter.setBrush(QColor("#FFFFFF"))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(self._cursor_pos, 1.6, 1.6)

        # 对比滑块手柄
        if self._view_mode == "compare":
            self._paint_compare_handle(painter, target)

        painter.end()

    # ---- 空状态 ----
    def _paint_empty_state(self, painter: QPainter) -> None:
        area = QRectF(self.rect()).adjusted(26, 26, -26, -26)

        # 虚线投放框
        pen = QPen(QColor(theme.EMPTY_BORDER), 1.2, Qt.DashLine)
        pen.setDashPattern([5, 5])
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(area, 12, 12)

        self._example_rects = self._layout_examples()
        if self._example_rects:
            block_top = float(self._example_rects[0].top()) - 172
        else:
            block_top = float(self.rect().center().y()) - 76

        # 图标
        cx = self.rect().center().x()
        icon_size = 46
        pm: QPixmap = icon_pixmap("image", theme.EMPTY_ICON, icon_size, 1.5)
        painter.drawPixmap(QPointF(cx - icon_size / 2, block_top), pm)

        f = QFont("Microsoft YaHei UI")
        f.setPixelSize(14)
        f.setBold(True)
        painter.setFont(f)
        painter.setPen(QColor(theme.EMPTY_TITLE))
        painter.drawText(
            QRectF(self.rect().left(), block_top + 60, self.rect().width(), 22),
            Qt.AlignHCenter | Qt.AlignTop,
            "把图片拖到这里",
        )

        f2 = QFont("Microsoft YaHei UI")
        f2.setPixelSize(11)
        painter.setFont(f2)
        painter.setPen(QColor(theme.EMPTY_SUB))
        painter.drawText(
            QRectF(self.rect().left(), block_top + 88, self.rect().width(), 18),
            Qt.AlignHCenter | Qt.AlignTop,
            "或按 Ctrl+O 打开  ·  支持 PNG / JPG / WebP / BMP / TIFF",
        )
        painter.setPen(QColor(theme.ACCENT))
        painter.drawText(
            QRectF(self.rect().left(), block_top + 108, self.rect().width(), 18),
            Qt.AlignHCenter | Qt.AlignTop,
            "点击空白处选择文件",
        )

        if not self._example_rects:
            return

        painter.setFont(f2)
        painter.setPen(QColor(theme.EMPTY_OR))
        painter.drawText(
            QRectF(self.rect().left(), block_top + 141, self.rect().width(), 18),
            Qt.AlignHCenter | Qt.AlignTop,
            "— 或点开一张内置示例 —",
        )

        for i, rect in enumerate(self._example_rects):
            example, thumb = self._examples[i]
            self._paint_example_card(
                painter, rect, example, thumb, i == self._hover_example
            )

    def _paint_example_card(
        self,
        painter: QPainter,
        rect: QRectF,
        example: Example,
        thumb: QPixmap,
        hovered: bool,
    ) -> None:
        """一张示例卡片：圆角缩略图 + 标题 + 用途小字。"""
        painter.setPen(
            QPen(
                QColor(theme.ACCENT if hovered else theme.CARD_BORDER),
                1.3 if hovered else 1.0,
            )
        )
        painter.setBrush(QColor(theme.CARD_BG_HOVER if hovered else theme.CARD_BG))
        painter.drawRoundedRect(rect, 9, 9)

        pad = 7.0
        text_h = 34.0
        thumb_rect = QRectF(
            rect.x() + pad,
            rect.y() + pad,
            rect.width() - pad * 2,
            rect.height() - pad * 2 - text_h,
        )

        if not thumb.isNull() and thumb_rect.width() > 0 and thumb_rect.height() > 0:
            clip = QPainterPath()
            clip.addRoundedRect(thumb_rect, 6, 6)
            painter.save()
            painter.setClipPath(clip)
            sw, sh = float(thumb.width()), float(thumb.height())
            ratio = thumb_rect.width() / thumb_rect.height()
            if sw / sh > ratio:  # 图更宽，裁左右
                take = sh * ratio
                src = QRectF((sw - take) / 2, 0, take, sh)
            else:  # 图更高，裁上下
                take = sw / ratio
                src = QRectF(0, (sh - take) / 2, sw, take)
            painter.drawPixmap(thumb_rect, thumb, src)
            painter.restore()

        title_font = QFont("Microsoft YaHei UI")
        title_font.setPixelSize(12)
        title_font.setBold(hovered)
        painter.setFont(title_font)
        painter.setPen(QColor(theme.CARD_TITLE_HOVER if hovered else theme.CARD_TITLE))
        painter.drawText(
            QRectF(rect.x(), thumb_rect.bottom() + 4, rect.width(), 15),
            Qt.AlignHCenter | Qt.AlignTop,
            example.title,
        )

        note_font = QFont("Microsoft YaHei UI")
        note_font.setPixelSize(9)
        painter.setFont(note_font)
        painter.setPen(QColor(theme.CARD_NOTE_HOVER if hovered else theme.CARD_NOTE))
        painter.drawText(
            QRectF(rect.x(), thumb_rect.bottom() + 19, rect.width(), 12),
            Qt.AlignHCenter | Qt.AlignTop,
            example.note,
        )

    def _paint_checker(self, painter: QPainter, target) -> None:
        """透明区域画棋盘格（颜色与方格尺寸随主题）。"""
        x0, y0, w, h = target
        size = max(4, int(theme.CHECKER_TILE))
        a = QColor(theme.CHECKER_A)
        b = QColor(theme.CHECKER_B)
        painter.save()
        painter.setClipRect(x0, y0, w, h, Qt.IntersectClip)
        painter.fillRect(x0, y0, w, h, b)
        cols = int(w) // size + 1
        rows = int(h) // size + 1
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2:
                    continue
                painter.fillRect(
                    x0 + c * size, y0 + r * size, size, size, a
                )
        painter.restore()

    def _paint_compare(self, painter: QPainter, target) -> None:
        x0, y0, w, h = target
        split_x = x0 + int(w * self._split)

        # 左：原图
        left_w = max(1, int(w * self._split))
        painter.save()
        painter.setClipRect(x0, y0, left_w, h, Qt.IntersectClip)
        self._paint_checker(painter, target)
        painter.drawImage(
            x0, y0,
            self._original.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation),
        )
        painter.restore()

        # 右：结果
        painter.save()
        painter.setClipRect(split_x, y0, max(1, x0 + w - split_x), h, Qt.IntersectClip)
        self._paint_checker(painter, target)
        painter.drawImage(
            x0, y0,
            self._display_image().scaled(
                w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
            ),
        )
        painter.restore()

        # 标签
        self._paint_tag(painter, x0 + 10, y0 + 10, "原图")
        self._paint_tag(painter, x0 + w - 10, y0 + 10, "结果", align_right=True)

    def _paint_tag(
        self,
        painter: QPainter,
        x: float,
        y: float,
        text: str,
        align_right: bool = False,
        small: bool = False,
    ) -> None:
        f = QFont("Microsoft YaHei UI")
        f.setPixelSize(10 if small else 11)
        f.setBold(not small)
        painter.setFont(f)
        tw = painter.fontMetrics().horizontalAdvance(text)
        w = tw + 18
        h = 19 if small else 21
        left = x - w if align_right else x
        painter.setPen(Qt.NoPen)
        painter.setBrush(theme.tag_color(small))
        painter.drawRoundedRect(QRectF(left, y, w, h), 6, 6)
        painter.setPen(theme.tag_text_color(small))
        painter.drawText(QRectF(left, y, w, h), Qt.AlignCenter, text)

    def _paint_mask_view(self, painter: QPainter, target) -> None:
        x0, y0, w, h = target
        if self._mask is None:
            painter.setPen(QColor(150, 150, 150))
            painter.drawText(self.rect(), Qt.AlignCenter, "暂无遮罩 — 先执行一次抠图")
            return

        self._paint_checker(painter, target)
        if self._qimage and not self._qimage.isNull():
            painter.drawImage(
                x0, y0,
                self._qimage.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation),
            )
        if self._mask_overlay is not None:
            painter.drawImage(
                x0, y0,
                self._mask_overlay.scaled(
                    w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
                ),
            )

        self._paint_tag(painter, x0 + 10, y0 + 10, "遮罩视图")
        self._paint_tag(painter, x0 + 10, y0 + 37, "红色 = 将被删除", small=True)

    def _paint_compare_handle(self, painter: QPainter, target) -> None:
        x0, y0, w, h = target
        sx = x0 + int(w * self._split)

        painter.setPen(QPen(QColor(*theme.SPLIT_SHADOW), 3))
        painter.drawLine(sx, y0, sx, y0 + h)

        painter.setPen(QPen(QColor(theme.SPLIT_LINE), 2))
        painter.drawLine(sx, y0, sx, y0 + h)

        cy = y0 + h // 2
        painter.setBrush(QColor(theme.ACCENT))
        painter.setPen(QPen(QColor("#FFFFFF"), 2))
        painter.drawEllipse(QPoint(sx, cy), 9, 9)

        painter.setPen(QPen(QColor("#FFFFFF"), 1.6, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(sx - 3, cy - 2, sx - 5, cy)
        painter.drawLine(sx - 3, cy + 2, sx - 5, cy)
        painter.drawLine(sx + 3, cy - 2, sx + 5, cy)
        painter.drawLine(sx + 3, cy + 2, sx + 5, cy)

    def _paint_strokes_preview(self, painter: QPainter, target) -> None:
        x0, y0, w, h = target
        iw = self._qimage.width()
        ih = self._qimage.height()
        sx, sy = w / iw, h / ih

        painter.save()
        painter.setClipRect(x0, y0, w, h, Qt.IntersectClip)
        for stroke in self._pending_strokes + (
            [self._current_stroke] if self._current_stroke else []
        ):
            mode = stroke.get("mode", "add")
            color = QColor(34, 221, 128, 120) if mode == "add" else QColor(255, 82, 82, 120)
            painter.setPen(
                QPen(color, max(2, stroke.get("size", 24) * sx), Qt.SolidLine, Qt.RoundCap)
            )
            pts = stroke.get("points", [])
            for i in range(1, len(pts)):
                x1 = x0 + pts[i - 1][0] * sx
                y1 = y0 + pts[i - 1][1] * sy
                x2 = x0 + pts[i][0] * sx
                y2 = y0 + pts[i][1] * sy
                painter.drawLine(int(x1), int(y1), int(x2), int(y2))
            if len(pts) == 1:
                painter.drawPoint(int(x0 + pts[0][0] * sx), int(y0 + pts[0][1] * sy))
        painter.restore()

    # ------------------------------------------------------------------
    # 交互
    # ------------------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._qimage is None or self._qimage.isNull():
            return
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        fine = bool(event.modifiers() & Qt.ControlModifier)
        factor = (1.06 if fine else 1.14) ** steps
        self.zoom_by(factor, event.position())
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        # 空画布：点示例卡片就直接打开示例，点空白处走文件对话框
        if self._qimage is None or self._qimage.isNull():
            if event.button() == Qt.LeftButton:
                hit = self._example_at(event.position())
                if hit >= 0:
                    self.example_requested.emit(str(self._examples[hit][0].path))
                    return
                win = self.window()
                if hasattr(win, "_open_image"):
                    win._open_image()
            return

        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and event.modifiers() & Qt.AltModifier
        ):
            self._panning = True
            self._user_zoomed = True
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.LeftButton and self._brush_active:
            img_pos = self._widget_to_image(event.position().toPoint())
            if img_pos is not None:
                self._current_stroke = {
                    "points": [(img_pos.x(), img_pos.y())],
                    "size": self._brush_size,
                    "mode": self._brush_mode,
                    "hardness": self._brush_hardness,
                }
                self.stroke_started.emit()
                self.update()
            return

        if event.button() == Qt.LeftButton and self._view_mode == "compare":
            self._update_split(event.position().toPoint())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        # 空画布：示例卡片做 hover 反馈
        if self._qimage is None or self._qimage.isNull():
            hit = self._example_at(event.position())
            if hit != self._hover_example:
                self._hover_example = hit
                self.setCursor(
                    Qt.PointingHandCursor if hit >= 0 else Qt.ArrowCursor
                )
                self.update()
            return

        pos = event.position().toPoint()
        self._cursor_pos = pos

        if self._panning:
            delta = pos - self._pan_start
            self._offset += delta
            self._pan_start = pos
            self.update()
            return

        if self._brush_active and self._current_stroke:
            img_pos = self._widget_to_image(pos)
            if img_pos is not None:
                pts = self._current_stroke["points"]
                last = pts[-1]
                # 距离太近不记录，减小数据量
                if (img_pos.x() - last[0]) ** 2 + (img_pos.y() - last[1]) ** 2 >= 4:
                    pts.append((img_pos.x(), img_pos.y()))
                    self.update()
            return

        if self._view_mode == "compare" and event.buttons() & Qt.LeftButton:
            self._update_split(pos)
            return

        if self._brush_active:
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MiddleButton,) or self._panning:
            self._panning = False
            self._sync_cursor()

        if event.button() == Qt.LeftButton and self._current_stroke:
            stroke = self._current_stroke
            self._current_stroke = []
            if stroke["points"]:
                self._pending_strokes.append(stroke)
                self.stroke_finished.emit([stroke])
            else:
                self.stroke_finished.emit([])
            self.update()

    def _update_split(self, pos: QPoint) -> None:
        rect = self._image_rect()
        if rect is None:
            return
        x0, _, w, _ = rect
        if w > 0:
            self.set_split((pos.x() - x0) / w)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._qimage is not None and not self._qimage.isNull():
            # 用户没手动缩放过时，跟随窗口尺寸保持"适应窗口"
            if not self._user_zoomed:
                self.fit_view()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._qimage is not None and not self._qimage.isNull():
            self.fit_view()

    def leaveEvent(self, event) -> None:
        if self._hover_example != -1:
            self._hover_example = -1
            self.update()
        super().leaveEvent(event)
