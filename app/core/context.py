"""ImageCtx: 所有算子共享的图像上下文。

四大功能共享中间产物：抠图产出 mask 供换背景复用，人脸检测供换脸复用。
每个字段都有明确的生产者/消费者，算子通过 inputs/outputs 声明依赖，
框架据此自动决定需要先跑哪些算子。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

# Context 字段名常量，避免拼写错误
IMAGE = "image"
MASK = "mask"
FACE_BOXES = "face_boxes"
FACE_ALIGNED = "face_aligned"
PARSE_MAP = "parse_map"


@dataclass
class ImageCtx:
    """一次编辑会话中的图像上下文。

    image: HxWx4 uint8 RGBA，当前编辑结果
    mask:  HxW uint8 (0/255) 或 float alpha，抠图结果
    """

    image: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    face_boxes: Optional[list] = None
    face_aligned: Optional[np.ndarray] = None
    parse_map: Optional[np.ndarray] = None
    # 自由字段，算子可写入中间数据（如证件照的排版结果）
    extra: dict = field(default_factory=dict)
    # 出错信息，由服务层填充
    error: Optional[str] = None

    def has(self, field_name: str) -> bool:
        """判断上下文是否已具备某个字段。"""
        if field_name == IMAGE:
            return self.image is not None
        if field_name == MASK:
            return self.mask is not None
        if field_name == FACE_BOXES:
            return self.face_boxes is not None
        if field_name == FACE_ALIGNED:
            return self.face_aligned is not None
        if field_name == PARSE_MAP:
            return self.parse_map is not None
        return self.extra.get(field_name) is not None

    def get(self, field_name: str) -> Any:
        if field_name == IMAGE:
            return self.image
        if field_name == MASK:
            return self.mask
        if field_name == FACE_BOXES:
            return self.face_boxes
        if field_name == FACE_ALIGNED:
            return self.face_aligned
        if field_name == PARSE_MAP:
            return self.parse_map
        return self.extra.get(field_name)

    def set(self, field_name: str, value: Any) -> None:
        if field_name == IMAGE:
            self.image = value
        elif field_name == MASK:
            self.mask = value
        elif field_name == FACE_BOXES:
            self.face_boxes = value
        elif field_name == FACE_ALIGNED:
            self.face_aligned = value
        elif field_name == PARSE_MAP:
            self.parse_map = value
        else:
            self.extra[field_name] = value

    def snapshot(self) -> "ImageCtx":
        """深拷贝当前上下文，用于撤销栈。"""
        return ImageCtx(
            image=None if self.image is None else self.image.copy(),
            mask=None if self.mask is None else self.mask.copy(),
            face_boxes=None if self.face_boxes is None else list(self.face_boxes),
            face_aligned=None if self.face_aligned is None else self.face_aligned.copy(),
            parse_map=None if self.parse_map is None else self.parse_map.copy(),
            extra=dict(self.extra),
            error=self.error,
        )

    @staticmethod
    def image_hash(image: np.ndarray) -> str:
        """图片内容哈希，用作缓存 key。"""
        return hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest()[:16]
