"""手动 Mask 修正算子。

自动抠图不可能 100% 对，必须能手工补擦边缘。
设计要点：mask 是 ImageCtx 中唯一可被手动修改的字段，
所有依赖它的算子（换背景、证件照）自动感知更新。

笔画数据由 UI 层收集（brush_strokes），这里负责应用到 mask。
纯 CPU 毫秒级。
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register


@register
class ManualRefineOperator(Operator):
    meta = OperatorMeta(
        id="manual_refine",
        name="手动修正",
        group="抠图",
        inputs=["image", "mask"],
        outputs=["mask"],
        description="画笔补充前景，橡皮擦除，手工修正抠图边缘",
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="brush_mode",
                label="笔刷",
                type="choice",
                default="add",
                choices=[
                    ("add", "画笔（补前景）"),
                    ("erase", "橡皮（删前景）"),
                ],
            ),
            ParamSpec(
                name="brush_size",
                label="笔刷大小",
                type="int",
                default=24,
                min=2,
                max=200,
                step=2,
            ),
            ParamSpec(
                name="brush_hardness",
                label="硬度",
                type="int",
                default=70,
                min=0,
                max=100,
                step=5,
                help="0=最柔，100=最硬",
            ),
            ParamSpec(
                name="reset",
                label="重置为自动结果",
                type="bool",
                default=False,
                help="勾选后应用时丢弃所有手动画笔，回到自动抠图",
            ),
        ]

    def validate(self, options: dict) -> Optional[str]:
        if options.get("reset") and not options.get("strokes"):
            return "当前没有需要重置的修正"
        return None

    def run(
        self,
        ctx: ImageCtx,
        options: dict,
        progress: Callable[[int, str], None],
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> ImageCtx:
        strokes = options.get("strokes") or []

        if options.get("reset"):
            # 回到自动抠图结果（由服务层重新触发 matting）
            ctx.mask = ctx.extra.get("auto_mask")
            ctx.extra["strokes"] = []
            if progress:
                progress(100, "已重置")
            return ctx

        if ctx.mask is None:
            raise ValueError("缺少 mask，请先执行智能抠图")
        if not strokes:
            if progress:
                progress(100, "无修改")
            return ctx

        progress(20, "应用笔画")
        ctx.mask = apply_strokes(
            ctx.mask,
            strokes,
            mode=options.get("brush_mode", "add"),
            default_size=int(options.get("brush_size", 24)),
            hardness=int(options.get("brush_hardness", 70)),
        )
        # 记录笔画，便于撤销与重放（赋新列表：快照里 extra 是浅拷贝，原地 append 会污染撤销栈）
        ctx.extra["strokes"] = list(ctx.extra.get("strokes", [])) + strokes
        progress(100, "完成")
        return ctx


def apply_strokes(
    mask: np.ndarray,
    strokes: list,
    mode: str = "add",
    default_size: int = 24,
    hardness: int = 70,
) -> np.ndarray:
    """把笔画应用到 mask。

    strokes: [{"points": [(x,y), ...], "size": int, "mode": "add"|"erase"}]
    """
    import cv2

    result = mask.copy()
    h, w = result.shape[:2]

    for stroke in strokes:
        points = [(int(x), int(y)) for x, y in stroke.get("points", [])]
        if not points:
            continue
        size = int(stroke.get("size", default_size))
        stroke_mode = stroke.get("mode", mode)
        hard = int(stroke.get("hardness", hardness))
        radius = max(1, size // 2)

        # 单点：画一个圆
        if len(points) == 1:
            _stamp(result, points[0], radius, hard, stroke_mode, (w, h))
            continue

        # 多点：沿线段插值盖章，保证连续
        for i in range(1, len(points)):
            x0, y0 = points[i - 1]
            x1, y1 = points[i]
            dist = int(np.hypot(x1 - x0, y1 - y0))
            steps = max(1, dist // max(1, radius // 2))
            for s in range(steps + 1):
                t = s / steps
                x = int(x0 + (x1 - x0) * t)
                y = int(y0 + (y1 - y0) * t)
                _stamp(result, (x, y), radius, hard, stroke_mode, (w, h))

    return result


def _stamp(
    canvas: np.ndarray,
    center: tuple,
    radius: int,
    hardness: int,
    mode: str,
    shape: tuple,
) -> None:
    """在 mask 上盖一个软边圆。"""
    import cv2

    w, h = shape
    cx, cy = center
    if cx < 0 or cy < 0 or cx >= w or cy >= h:
        return

    # 硬度决定羽化程度：hardness=100 全硬，0 全柔
    sigma = max(0.5, radius * (1.0 - hardness / 100.0) + 0.5)

    x0, x1 = max(0, cx - radius * 2), min(w, cx + radius * 2 + 1)
    y0, y1 = max(0, cy - radius * 2), min(h, cy + radius * 2 + 1)
    if x0 >= x1 or y0 >= y1:
        return

    ys, xs = np.ogrid[y0:y1, x0:x1]
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    alpha = np.exp(-dist2 / (2 * sigma * sigma))
    alpha[dist2 > radius * radius] = 0.0
    alpha = (alpha * 255).astype(np.uint8)

    roi = canvas[y0:y1, x0:x1]
    if mode == "erase":
        # 关键：uint8 直接 subtract 会下溢回绕（158-255 -> 159），
        # 必须在有符号域计算再截断
        diff = roi.astype(np.int16) - alpha.astype(np.int16)
        np.clip(diff, 0, 255, out=diff)
        roi[:] = diff.astype(np.uint8)
    else:
        # 向 mask 中加上
        np.maximum(roi, alpha, out=roi)
