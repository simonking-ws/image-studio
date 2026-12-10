"""智能抠图算子。"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register


@register
class MattingOperator(Operator):
    meta = OperatorMeta(
        id="matting",
        name="智能抠图",
        group="抠图",
        inputs=["image"],
        outputs=["mask"],
        description="AI 自动分离前景与背景，输出带透明通道的前景",
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="tier",
                label="质量档位",
                type="choice",
                default="quality",
                choices=[
                    ("fast", "快速（<1秒）"),
                    ("quality", "平衡（推荐）"),
                    ("max", "最高精度（较慢）"),
                ],
                help="质量越高越慢，预览用快速档，出图用最高精度",
            ),
            ParamSpec(
                name="feather",
                label="边缘羽化",
                type="int",
                default=1,
                min=0,
                max=10,
                step=1,
                help="柔化边缘，减少锯齿",
            ),
            ParamSpec(
                name="despeckle",
                label="去噪点",
                type="bool",
                default=True,
                help="移除 mask 中的孤立小块",
            ),
        ]

    def run(
        self,
        ctx: ImageCtx,
        options: dict,
        progress: Callable[[int, str], None],
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> ImageCtx:
        from ..engine.matting import matting_engine

        if ctx.image is None:
            raise ValueError("缺少输入图像")

        mask = matting_engine.cutout(
            ctx.image,
            tier=options.get("tier", "quality"),
            progress=progress,
        )

        if should_cancel and should_cancel():
            return ctx

        if options.get("despeckle", True):
            mask = _despeckle(mask)

        feather = int(options.get("feather", 1))
        if feather > 0:
            mask = _feather(mask, feather)

        ctx.mask = mask
        # 记一份自动结果，供「重置为自动结果」回滚手动画笔
        ctx.extra["auto_mask"] = mask.copy()
        return ctx


def _feather(mask: np.ndarray, radius: int) -> np.ndarray:
    """高斯羽化边缘。"""
    import cv2

    if radius <= 0:
        return mask
    blurred = cv2.GaussianBlur(mask, (0, 0), sigmaX=radius)
    # 保持主体内部不被削弱：只柔化过渡带
    return blurred


def _despeckle(mask: np.ndarray, min_area: int = 64) -> np.ndarray:
    """移除面积过小的连通域。"""
    import cv2

    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 127).astype(np.uint8), connectivity=8
    )
    if num <= 1:
        return mask
    keep = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    # 保留原来非零的像素，避免误删细小但重要的部分（如发丝）
    result = keep.copy()
    result[(mask > 0) & (keep == 0) & (mask < 127)] = mask[
        (mask > 0) & (keep == 0) & (mask < 127)
    ]
    return result
