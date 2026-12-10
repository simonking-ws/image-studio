"""算子插件包。

新增算子：在本目录新建文件，用 @register 装饰 Operator 子类即可，
主窗口与服务层零改动。导入顺序影响导航显示顺序。
"""
# 导入顺序即导航顺序（@register 按导入先后注册）
from . import (
    matting,
    manual_refine,
    background_replace,
    background_blur,
    background_effects,
    object_erase,
    enhance,
    face_swap,
    id_photo,
)

__all__ = [
    "matting",
    "manual_refine",
    "background_replace",
    "background_blur",
    "background_effects",
    "object_erase",
    "enhance",
    "face_swap",
    "id_photo",
]
