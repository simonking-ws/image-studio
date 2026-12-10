"""会话管理：ImageCtx + 撤销栈 + 原图快照。"""
from __future__ import annotations

from typing import Optional

from ..core.context import ImageCtx
from ..infra import config
from ..infra.logging_setup import get_logger

log = get_logger("services.session")


class Session:
    """一次编辑会话。

    - ctx: 当前图像上下文
    - undo/redo: 基于 ctx.snapshot() 的快照栈
    - original: 导入时的原图，用于 before/after 对比
    """

    def __init__(self) -> None:
        self.ctx = ImageCtx()
        self.original: Optional = None
        self._undo: list = []
        self._redo: list = []
        self._max_depth = config.settings["undo_depth"]
        self.file_path: Optional[str] = None
        # 会话级附加数据（如批量文件列表），与 ctx.extra 分开
        self.extra: dict = {}

    # ---- 导入 ----
    def load_image(self, path: str) -> None:
        import cv2

        from ..infra.imgio import imread

        img = imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"无法读取图片: {path}")

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        elif img.shape[2] == 4:
            pass

        import cv2 as _cv2

        rgba = _cv2.cvtColor(img, _cv2.COLOR_BGRA2RGBA)
        self.ctx = ImageCtx(image=rgba)
        self.original = rgba.copy()
        self.file_path = path
        self._undo.clear()
        self._redo.clear()
        log.info("导入图片: %s %sx%s", path, rgba.shape[1], rgba.shape[0])

    def load_array(self, rgba) -> None:
        self.ctx = ImageCtx(image=rgba.copy())
        self.original = rgba.copy()
        self.file_path = None
        self._undo.clear()
        self._redo.clear()

    # ---- 撤销 ----
    def push_undo(self) -> None:
        """在修改 ctx 之前调用。"""
        self._undo.append(self.ctx.snapshot())
        if len(self._undo) > self._max_depth:
            self._undo.pop(0)
        self._redo.clear()

    def extra_has_edit(self) -> bool:
        """是否经过 AI 编辑（决定导出时是否加 AIGC 水印）。"""
        return bool(self._undo)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self.ctx.snapshot())
        self.ctx = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self.ctx.snapshot())
        self.ctx = self._redo.pop()
        return True

    def reset(self) -> None:
        if self.original is not None:
            self.ctx = ImageCtx(image=self.original.copy())
            self._undo.clear()
            self._redo.clear()

    def close(self) -> None:
        """关闭当前图片，清空全部会话状态（用于「关闭图片」）。"""
        self.ctx = ImageCtx()
        self.original = None
        self.file_path = None
        self._undo.clear()
        self._redo.clear()
        self.extra.clear()
