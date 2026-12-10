"""智能擦除：涂抹物体 → 由周围像素补上。

交互与「手动修正」不同：那边笔刷改的是 alpha mask，这边笔刷标记的是"要填掉的洞"，
所以完全不动 ctx.mask，只在执行时把笔画栅格化成临时空洞 mask 交给 inpaint 引擎。

依赖：无（只要 image），所以任何图片上都能直接用。
"""
from __future__ import annotations

from typing import Callable, Optional

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register
from ..engine.inpaint import available_engines, build_hole_mask, default_engine, inpaint


@register
class ObjectEraseOperator(Operator):
    meta = OperatorMeta(
        id="object_erase",
        name="智能擦除",
        group="消除",
        inputs=["image"],
        outputs=["image"],
        description="涂抹画面里不想要的东西（路人、杂物、水印）；默认用 LaMa 模型生成纹理，也可切换传统算法",
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="method",
                label="填充算法",
                type="choice",
                default=default_engine(),
                choices=available_engines(),
                help="AI 生成：LaMa 模型补出真实纹理（推荐，需下载模型）；结构延续：线条不歪；快速/精细：传统算法兜底",
            ),
            ParamSpec(
                name="expand",
                label="选区外扩",
                type="int",
                default=6,
                min=0,
                max=40,
                step=2,
                help="把选区向外扩几像素，能带走物体的投影与边缘残留",
            ),
            ParamSpec(
                name="feather",
                label="边缘融合",
                type="int",
                default=3,
                min=0,
                max=20,
                step=1,
                help="交界处做柔化，0 = 不做融合",
            ),
            ParamSpec(
                name="brush_size",
                label="笔刷大小",
                type="int",
                default=48,
                min=4,
                max=200,
                step=2,
            ),
            ParamSpec(
                name="reset",
                label="清空选区",
                type="bool",
                default=False,
                help="清除画布上的所有涂抹标记，重新开始",
            ),
        ]

    def validate(self, options: dict) -> Optional[str]:
        if options.get("reset"):
            return None
        if not options.get("strokes"):
            return "请先在画布上涂抹要擦除的物体"
        return None

    def run(
        self,
        ctx: ImageCtx,
        options: dict,
        progress: Callable[[int, str], None],
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> ImageCtx:
        if ctx.image is None:
            raise ValueError("缺少输入图像")

        if options.get("reset"):
            ctx.extra["erase_strokes"] = []
            progress(100, "已清空选区")
            return ctx

        strokes = options.get("strokes") or []
        h, w = ctx.image.shape[:2]

        progress(5, "生成选区")
        hole = build_hole_mask(h, w, strokes, expand=int(options.get("expand", 6)))

        if should_cancel and should_cancel():
            return ctx

        ctx.image = inpaint(
            ctx.image,
            hole,
            method=str(options.get("method", "telea")),
            feather=int(options.get("feather", 3)),
            progress=progress,
        )
        ctx.extra["erase_strokes"] = []
        progress(100, "擦除完成")
        return ctx
