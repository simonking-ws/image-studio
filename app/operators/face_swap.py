"""换脸算子：把源图的人脸替换到当前图片。

依赖 insightface 检测 + inswapper 模型（首次需下载，见 tools_download_models.py）。
图像约定：ctx.image 是 RGBA(RGB序)，引擎收发 BGR，此处负责转换。
"""
from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register


@register
class FaceSwapOperator(Operator):
    meta = OperatorMeta(
        id="face_swap",
        name="换脸",
        group="换脸",
        inputs=["image"],
        outputs=["image"],
        description="将源图人脸替换到当前图片（insightface，CPU）",
        slow=True,
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="source_path",
                label="源人脸图片",
                type="file",
                default="",
                help="包含要贴上去的人脸的图片",
            ),
            ParamSpec(
                name="source_face_index",
                label="源图人脸序号",
                type="int",
                default=0,
                min=0,
                max=10,
                step=1,
                help="源图有多张脸时取第几张（从 0 开始）",
            ),
            ParamSpec(
                name="target_face_index",
                label="目标人脸序号",
                type="int",
                default=0,
                min=-1,
                max=10,
                step=1,
                help="-1 = 替换图中所有脸",
            ),
        ]

    def validate(self, options: dict) -> Optional[str]:
        path = (options.get("source_path") or "").strip()
        if not path:
            return "请选择源人脸图片"
        if not os.path.isfile(path):
            return f"文件不存在: {path}"
        return None

    def run(
        self,
        ctx: ImageCtx,
        options: dict,
        progress: Callable[[int, str], None],
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> ImageCtx:
        if ctx.image is None:
            raise ValueError("缺少 image")

        err = self.validate(options)
        if err:
            raise ValueError(err)

        from ..engine.face import face_engine, models_ready

        ready, missing = models_ready()
        if not ready:
            raise ValueError(
                f"人脸模型未就绪，缺少: {missing}。"
                "请运行 python tools_download_models.py 下载"
            )

        import cv2

        rgba = ctx.image
        path = options["source_path"].strip()

        if progress:
            progress(5, "读取源图")
        from ..infra.imgio import imread

        source_bgr = imread(path, cv2.IMREAD_COLOR)
        if source_bgr is None:
            raise ValueError(f"无法读取源图: {path}")

        # RGBA(RGB序) -> BGR（引擎/insightface 约定）
        target_bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

        out_bgr, n_faces = face_engine.swap(
            target_bgr,
            source_bgr,
            target_index=int(options.get("target_face_index", 0)),
            source_index=int(options.get("source_face_index", 0)),
            progress=progress,
        )

        if should_cancel and should_cancel():
            return ctx

        # BGR -> RGBA，保留原 alpha
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        if rgba.shape[2] == 4:
            out = np.dstack([out_rgb, rgba[:, :, 3]])
        else:
            out = out_rgb

        ctx.image = out.astype(np.uint8)
        ctx.extra["face_count"] = n_faces

        if progress:
            progress(100, f"完成，共 {n_faces} 张人脸")
        return ctx
