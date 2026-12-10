"""内置示例图片。

空画布上直接列出几张图，点开就能试抠图 / 换背景 / 证件照，
省去用户先到处找素材。素材随包分发，路径相对本文件解析
（打包后与 assets 同理，位于 _internal 内）。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImageReader, QPixmap

# ui/examples.py -> ui -> 项目根（打包后为 _internal）
SAMPLES = Path(__file__).resolve().parent.parent / "samples" / "examples"

# 约 2 倍卡片尺寸，缩小时更干净
THUMB = QSize(272, 168)


@dataclass(frozen=True)
class Example:
    """一张内置示例图。"""

    title: str  # 卡片标题
    note: str  # 一句话点明能演示什么
    path: Path


_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("人像", "抠图 · 证件照", "example_portrait.jpg"),
    ("宠物", "毛发边缘", "example_pet.jpg"),
    ("产品", "换背景", "example_product.jpg"),
    ("汽车", "多轮廓主体", "example_car.jpg"),
)


def available_examples() -> list[Example]:
    """返回实际存在的示例图（缺文件时自动跳过，不影响启动）。"""
    out: list[Example] = []
    for title, note, fname in _CATALOG:
        path = SAMPLES / fname
        if path.is_file():
            out.append(Example(title, note, path))
    return out


def thumbnail(path: Path) -> QPixmap:
    """按目标尺寸解码缩略图，避免为一张小卡片加载整张大图。"""
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid():
        reader.setScaledSize(size.scaled(THUMB, Qt.KeepAspectRatioByExpanding))
    img = reader.read()
    return QPixmap.fromImage(img) if not img.isNull() else QPixmap()
