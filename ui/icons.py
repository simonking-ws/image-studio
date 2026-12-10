"""单色线性图标集。

图标以 24×24 的 SVG 路径定义，运行时按需着色/缩放渲染成 QIcon，
避免引入额外的图标资源包，也让整套图标风格统一。

用法:
    icon = icon("save", "#B9C2D0", 18)
    pix  = pixmap("image", "#39404F", 56)
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap

# 24×24 网格，stroke 风格，圆头收笔
_PATHS: dict[str, str] = {
    # ---- 文件操作 ----
    "open": (
        "M4 7.5A1.5 1.5 0 0 1 5.5 6h3.4l1.8 2.3h7.8A1.5 1.5 0 0 1 20 9.8v7.7"
        "a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z"
    ),
    "close": "M6.5 6.5l11 11M17.5 6.5l-11 11",
    "save": (
        "M6 4.5h8.3L19 9.2V18a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 5 18V6"
        "a1.5 1.5 0 0 1 1-1.5zM8.6 4.5v4.3h6V4.5M8.6 19.5v-4.6h6.8v4.6"
    ),
    "save_as": (
        "M12 4v9.4M8.2 9.8L12 13.6l3.8-3.8M5 16.4v2.1A1.5 1.5 0 0 0 6.5 20h11"
        "a1.5 1.5 0 0 0 1.5-1.5v-2.1"
    ),
    # ---- 编辑 ----
    "undo": "M8.6 6.6L4 11.2l4.6 4.6M4 11.2h10.3a5 5 0 0 1 5 5v1.3",
    "redo": "M15.4 6.6L20 11.2l-4.6 4.6M20 11.2H9.7a5 5 0 0 0-5 5v1.3",
    "layers": (
        "M12 3.6l8 4.2-8 4.2-8-4.2zM4 12.4l8 4.2 8-4.2M4 16.4l8 4.2 8-4.2"
    ),
    "reset": "M20 12a8 8 0 1 1-2.7-6M20 4.6V9h-4.4",
    "brush": "M15.4 4.2l4.4 4.4-9.6 9.6-4.4 1.1 1.1-4.4zM13.1 6.5l4.4 4.4",
    "eraser": (
        "M9 19.6h10.2M4.6 15l6.8-6.8a2 2 0 0 1 2.9 0l2.5 2.5a2 2 0 0 1 0 2.9"
        "L13.7 19.6H9.2L4.6 15z"
    ),
    # ---- 视图 ----
    "zoom_in": (
        '<circle cx="10.6" cy="10.6" r="5.9"/>'
        '<path d="M15.1 15.1l4.4 4.4M10.6 8.2v4.8M8.2 10.6h4.8"/>'
    ),
    "zoom_out": (
        '<circle cx="10.6" cy="10.6" r="5.9"/>'
        '<path d="M15.1 15.1l4.4 4.4M8.2 10.6h4.8"/>'
    ),
    "fit": "M9.4 4.6H4.6v4.8M14.6 4.6h4.8v4.8M9.4 19.4H4.6v-4.8M14.6 19.4h4.8v-4.8",
    "image": (
        "M4.6 6.6A1.6 1.6 0 0 1 6.2 5h11.6a1.6 1.6 0 0 1 1.6 1.6v10.8"
        "a1.6 1.6 0 0 1-1.6 1.6H6.2a1.6 1.6 0 0 1-1.6-1.6z"
        '<circle cx="9" cy="9.6" r="1.55"/>'
        '<path d="M4.9 17.3l4.3-4.4 2.7 2.7 2.3-2.3 5.2 5.2"/>'
    ),
    # ---- 功能（左侧导航） ----
    "scissors": (
        '<circle cx="6.6" cy="17.4" r="2.5"/><circle cx="6.6" cy="6.6" r="2.5"/>'
        '<path d="M8.8 8.3L19.4 18.6M8.8 15.7L19.4 5.4"/>'
    ),
    "sparkles": (
        "M11.4 3.6l1.8 4.8 4.8 1.8-4.8 1.8-1.8 4.8-1.8-4.8L4.8 10.2l4.8-1.8z"
        "M17.6 14.6l.9 2.3 2.3.9-2.3.9-.9 2.3-.9-2.3-2.3-.9 2.3-.9z"
    ),
    "sliders": (
        "M4.6 8h14.8M4.6 16h14.8"
        '<circle cx="9.4" cy="8" r="2.1"/><circle cx="15" cy="16" r="2.1"/>'
    ),
    "users": (
        '<circle cx="9.6" cy="8.6" r="3.3"/>'
        "M3.9 19.5a5.8 5.8 0 0 1 11.4 0M16.4 5.8a3 3 0 0 1 0 5.7"
        "M17.7 14.7a5.4 5.4 0 0 1 3.3 4.8"
    ),
    "idcard": (
        "M3.6 7.6A1.6 1.6 0 0 1 5.2 6h13.6a1.6 1.6 0 0 1 1.6 1.6v8.8"
        "a1.6 1.6 0 0 1-1.6 1.6H5.2a1.6 1.6 0 0 1-1.6-1.6z"
        '<circle cx="8.8" cy="11" r="1.9"/>'
        "M6 15.1a3.5 3.5 0 0 1 5.6 0M13.6 10.2h4.4M13.6 13.4h4.4"
    ),
    "aperture": (
        '<circle cx="12" cy="12" r="9"/>'
        "M12 5.6l5.5 3.2v6.4L12 18.4l-5.5-3.2V8.8z"
    ),
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        "M12 2.6v2.2M12 19.2v2.2M2.6 12h2.2M19.2 12h2.2"
        "M5.4 5.4l1.6 1.6M17 17l1.6 1.6M18.6 5.4L17 7M7 17l-1.6 1.6"
    ),
    "moon": "M20 14.2A8.2 8.2 0 1 1 9.8 4a6.6 6.6 0 0 0 10.2 10.2z",
    # 接口 / 插头：两个插脚 + 插头体 + 引线
    "plug": (
        "M9 3.2v3.4M15 3.2v3.4"
        "M6.4 6.6h11.2v3.6a5.6 5.6 0 0 1-11.2 0z"
        "M12 15.8v4.9"
    ),
}


def _normalize(body: str) -> str:
    """统一 path 数据的可读性（Qt 解析器对部分紧凑写法不友好）。"""
    return re.sub(r"(?<=[0-9.])-", " -", body)


_PATH_CMDS = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]")


def _wrap_paths(body: str) -> str:
    """把与 <circle>/<path> 混排的裸 path 数据各自包成 <path>。

    否则裸数据会被当成文本节点，整段图形静默丢失。
    """
    out: list[str] = []
    for token in re.findall(r"<[^>]*>|[^<]+", body):
        if token.startswith("<"):
            out.append(token)
        elif _PATH_CMDS.search(token):
            out.append(f'<path d="{token.strip()}"/>')
        else:
            out.append(token)
    return "".join(out)


def _svg(body: str, color: str, stroke: float) -> str:
    body = _wrap_paths(_normalize(body))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
        'viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="{stroke}" '
        'stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg>"
    )


@lru_cache(maxsize=256)
def pixmap(name: str, color: str = "#FFFFFF", size: int = 18, stroke: float = 1.7) -> QPixmap:
    """按名称渲染单色图标位图（2× 超采样，适配高分屏）。"""
    body = _PATHS.get(name)
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    if body is None:
        return pm

    try:
        from PySide6.QtSvg import QSvgRenderer
    except Exception:  # pragma: no cover - QtSvg 缺失时降级为空白图标
        return pm

    renderer = QSvgRenderer(QByteArray(_svg(body, color, stroke).encode("utf-8")))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing, True)
    # 必须显式给目标矩形：PySide6 下无参 render(painter) 不会绘制
    renderer.render(painter, QRectF(0, 0, size * 2, size * 2))
    painter.end()
    pm.setDevicePixelRatio(2.0)
    return pm


@lru_cache(maxsize=256)
def icon(
    name: str,
    color: str = "#FFFFFF",
    size: int = 18,
    stroke: float = 1.7,
    disabled_color: Optional[str] = None,
) -> QIcon:
    """按名称取 QIcon（带禁用态）。"""
    ic = QIcon(pixmap(name, color, size, stroke))
    if disabled_color:
        ic.addPixmap(pixmap(name, disabled_color, size, stroke), QIcon.Disabled)
    return ic


def has(name: str) -> bool:
    return name in _PATHS
