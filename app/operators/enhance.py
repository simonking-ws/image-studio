"""图像增强算子：降噪 / 锐化 / 对比度 / 色彩 / 清晰度。

全部传统 CV 算法，CPU 毫秒~秒级，不需要 AI 模型。
strength(0~1) 统一控制强度，auto 模式为三步组合。
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register


@register
class EnhanceOperator(Operator):
    meta = OperatorMeta(
        id="enhance",
        name="图像增强",
        group="增强修复",
        inputs=["image"],
        outputs=["image"],
        description="降噪 / 锐化 / 对比度 / 色彩 / 清晰度提升（纯 CPU）",
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="mode",
                label="增强模式",
                type="choice",
                default="auto",
                choices=[
                    ("auto", "智能增强"),
                    ("denoise", "降噪"),
                    ("sharpen", "锐化"),
                    ("contrast", "对比度"),
                    ("color", "色彩增强"),
                    ("clarity", "清晰度"),
                ],
                help="auto = 降噪 + 对比度 + 锐化 三步组合",
            ),
            ParamSpec(
                name="strength",
                label="强度",
                type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
            ),
        ]

    def validate(self, options: dict) -> Optional[str]:
        modes = {"auto", "denoise", "sharpen", "contrast", "color", "clarity"}
        mode = options.get("mode", "auto")
        if mode not in modes:
            return f"未知增强模式: {mode}（可选: {', '.join(sorted(modes))}）"
        try:
            s = float(options.get("strength", 0.5))
        except (TypeError, ValueError):
            return "strength 应为数字"
        if not 0.0 <= s <= 1.0:
            return f"strength 应在 0~1 之间，当前 {s}"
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

        mode = options.get("mode", "auto")
        strength = float(options.get("strength", 0.5))
        strength = min(1.0, max(0.0, strength))

        if progress:
            progress(20, "增强处理中")

        img = ctx.image
        rgb = img[:, :, :3]
        alpha = img[:, :, 3] if img.shape[2] == 4 else None

        if mode == "auto":
            out = _auto(rgb, strength, should_cancel)
        elif mode == "denoise":
            out = _denoise(rgb, strength)
        elif mode == "sharpen":
            out = _sharpen(rgb, strength)
        elif mode == "contrast":
            out = _contrast(rgb, strength)
        elif mode == "color":
            out = _color(rgb, strength)
        elif mode == "clarity":
            out = _clarity(rgb, strength)
        else:
            raise ValueError(f"未知增强模式: {mode}")

        if progress:
            progress(90, "合成")

        if alpha is not None:
            out = np.dstack([out, alpha])
        ctx.image = out.astype(np.uint8)

        if progress:
            progress(100, "完成")
        return ctx


# ---------------------------------------------------------------------------
# 各模式实现（输入 RGB uint8，输出 RGB uint8）
# ---------------------------------------------------------------------------
def _denoise(rgb: np.ndarray, strength: float) -> np.ndarray:
    """非局部均值降噪。"""
    import cv2

    h = 3.0 + strength * 12.0
    return cv2.fastNlMeansDenoisingColored(
        rgb, None, h, h, templateWindowSize=7, searchWindowSize=21
    )


def _sharpen(rgb: np.ndarray, strength: float) -> np.ndarray:
    """USM 锐化。"""
    import cv2

    sigma = 1.0 + strength * 3.0
    amount = 0.4 + strength * 1.6
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma).astype(np.float32)
    out = rgb.astype(np.float32) + amount * (rgb.astype(np.float32) - blurred)
    return np.clip(out, 0, 255).astype(np.uint8)


def _contrast(rgb: np.ndarray, strength: float) -> np.ndarray:
    """CLAHE 局部对比度（LAB 的 L 通道）。"""
    import cv2

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=1.0 + strength * 5.0, tileGridSize=(8, 8)
    )
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _color(rgb: np.ndarray, strength: float) -> np.ndarray:
    """饱和度 + 轻微亮度提升。"""
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] *= 1.0 + strength * 0.8  # 饱和度
    hsv[:, :, 2] = np.minimum(hsv[:, :, 2] * (1.0 + strength * 0.2), 255.0)
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _clarity(rgb: np.ndarray, strength: float) -> np.ndarray:
    """大半径 Unsharp：提升局部对比（"清晰度"）。"""
    import cv2

    sigma = 8.0 + strength * 16.0
    amount = 0.3 + strength * 0.9
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma).astype(np.float32)
    out = rgb.astype(np.float32) + amount * (rgb.astype(np.float32) - blurred)
    return np.clip(out, 0, 255).astype(np.uint8)


def _auto(
    rgb: np.ndarray,
    strength: float,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """组合：轻降噪 -> CLAHE -> 轻锐化，按 strength 缩放每步。"""
    s = strength
    out = _denoise(rgb, s * 0.5)
    if should_cancel and should_cancel():
        return out
    out = _contrast(out, s * 0.6)
    if should_cancel and should_cancel():
        return out
    out = _sharpen(out, s * 0.6)
    return out
