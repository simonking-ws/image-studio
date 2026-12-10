"""背景特效算子：景深虚化、投影、边缘光晕。

全部传统算法，CPU 毫秒级，不需要 AI 模型。
作用于换背景之后的结果，让合成图更"不假"。
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register


@register
class BackgroundEffectsOperator(Operator):
    meta = OperatorMeta(
        id="background_effects",
        name="背景特效",
        group="换背景",
        inputs=["image", "mask"],
        outputs=["image"],
        description="景深虚化 / 投影 / 边缘光晕，让合成更真实",
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="effect",
                label="特效",
                type="choice",
                default="none",
                choices=[
                    ("none", "无"),
                    ("bokeh", "景深虚化"),
                    ("shadow", "投影"),
                    ("glow", "边缘光晕"),
                ],
            ),
            ParamSpec(
                name="bokeh_radius",
                label="虚化强度",
                type="int",
                default=12,
                min=1,
                max=40,
                step=1,
                visible_when={"effect": "bokeh"},
            ),
            ParamSpec(
                name="shadow_offset",
                label="投影偏移",
                type="int",
                default=12,
                min=0,
                max=60,
                step=1,
                visible_when={"effect": "shadow"},
            ),
            ParamSpec(
                name="shadow_blur",
                label="投影柔度",
                type="int",
                default=16,
                min=1,
                max=50,
                step=1,
                visible_when={"effect": "shadow"},
            ),
            ParamSpec(
                name="shadow_opacity",
                label="投影浓度",
                type="int",
                default=55,
                min=5,
                max=100,
                step=5,
                visible_when={"effect": "shadow"},
            ),
            ParamSpec(
                name="shadow_color",
                label="投影颜色",
                type="color",
                default="#000000",
                visible_when={"effect": "shadow"},
            ),
            ParamSpec(
                name="glow_color",
                label="光晕颜色",
                type="color",
                default="#FFFFFF",
                visible_when={"effect": "glow"},
            ),
            ParamSpec(
                name="glow_radius",
                label="光晕范围",
                type="int",
                default=14,
                min=2,
                max=60,
                step=1,
                visible_when={"effect": "glow"},
            ),
        ]

    def run(
        self,
        ctx: ImageCtx,
        options: dict,
        progress: Callable[[int, str], None],
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> ImageCtx:
        if ctx.image is None or ctx.mask is None:
            raise ValueError("需要 image 和 mask")

        effect = options.get("effect", "none")
        if effect == "none":
            if progress:
                progress(100, "无特效")
            return ctx

        progress(30, "处理中")
        if effect == "bokeh":
            ctx.image = _bokeh(
                ctx.image, ctx.mask, int(options.get("bokeh_radius", 12))
            )
        elif effect == "shadow":
            ctx.image = _shadow(
                ctx.image,
                ctx.mask,
                offset=int(options.get("shadow_offset", 12)),
                blur=int(options.get("shadow_blur", 16)),
                opacity=int(options.get("shadow_opacity", 55)),
                color=options.get("shadow_color", "#000000"),
            )
        elif effect == "glow":
            ctx.image = _glow(
                ctx.image,
                ctx.mask,
                color=options.get("glow_color", "#FFFFFF"),
                radius=int(options.get("glow_radius", 14)),
            )

        progress(100, "完成")
        return ctx


def _parse_color(value: str) -> tuple:
    value = (value or "#000000").lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    try:
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))
    except (ValueError, IndexError):
        return (0, 0, 0)


def _bokeh(img: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    """背景虚化，前景保持清晰（人像模式）。"""
    import cv2

    if radius <= 0:
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=radius)
    alpha = cv2.GaussianBlur(
        (mask > 127).astype(np.float32), (0, 0), sigmaX=2
    )[:, :, None]
    out = blurred * (1 - alpha) + img.astype(np.float32) * alpha
    out[:, :, 3] = img[:, :, 3]  # 保留 alpha
    return out.astype(np.uint8)


def _shadow(
    img: np.ndarray,
    mask: np.ndarray,
    offset: int,
    blur: int,
    opacity: int,
    color: str,
) -> np.ndarray:
    """在前景背后加投影。"""
    import cv2

    h, w = mask.shape[:2]
    rgb = _parse_color(color)

    # 阴影 mask：偏移 + 模糊
    shadow_mask = np.zeros((h, w), dtype=np.uint8)
    dx, dy = offset, max(1, offset // 2)
    shifted = np.zeros_like(mask)
    y0, y1 = dy, h
    x0, x1 = dx, w
    if y1 > y0 and x1 > x0:
        shifted[y0:y1, x0:x1] = mask[h - (y1 - y0) : h, w - (x1 - x0) : w]
    shadow_mask = shifted

    if blur > 0:
        shadow_mask = cv2.GaussianBlur(shadow_mask, (0, 0), sigmaX=blur)

    strength = (shadow_mask.astype(np.float32) / 255.0) * (opacity / 100.0)
    # 阴影不能盖住前景
    fg_sel = mask > 127
    strength[fg_sel] = 0.0

    shadow_layer = np.zeros_like(img, dtype=np.float32)
    shadow_layer[:, :, :3] = np.array(rgb, dtype=np.float32)

    base = img.astype(np.float32)
    out = base * (1 - strength[:, :, None]) + shadow_layer * strength[:, :, None]

    # 前景原样保留（保证主体不被阴影影响）
    out[fg_sel] = base[fg_sel]
    # alpha 不受阴影影响（背景可能透明）
    out[:, :, 3] = base[:, :, 3]
    return np.clip(out, 0, 255).astype(np.uint8)


def _glow(img: np.ndarray, mask: np.ndarray, color: str, radius: int) -> np.ndarray:
    """前景外缘发光。"""
    import cv2

    rgb = _parse_color(color)
    # 外扩区域 = mask 模糊 - mask
    mask_f = (mask > 127).astype(np.float32)
    expanded = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=radius)
    glow = np.clip(expanded - mask_f, 0, 1)
    glow[mask_f > 0.5] = 0.0  # 前景内部不加光晕

    glow_layer = np.zeros_like(img, dtype=np.float32)
    glow_layer[:, :, :3] = np.array(rgb, dtype=np.float32)

    base = img.astype(np.float32)
    out = base * (1 - glow[:, :, None]) + glow_layer * glow[:, :, None]
    out[:, :, 3] = base[:, :, 3]  # 保留 alpha
    return np.clip(out, 0, 255).astype(np.uint8)
