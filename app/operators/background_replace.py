"""换背景算子。

CPU 策略：不用扩散模型，用经典图像算法保证速度
  前景提取 → 色彩匹配(Reinhard) → 泊松融合/羽化 → 新背景合成

快速档 alpha 合成 <1 秒，融合档 Poisson 1~3 秒。
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register


@register
class BackgroundReplaceOperator(Operator):
    meta = OperatorMeta(
        id="background_replace",
        name="换背景",
        group="换背景",
        inputs=["image", "mask"],
        outputs=["image"],
        description="保持前景不变，替换为纯色/渐变/图片背景",
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="bg_type",
                label="背景类型",
                type="choice",
                default="solid",
                choices=[
                    ("solid", "纯色"),
                    ("gradient", "渐变"),
                    ("image", "图片背景"),
                    ("transparent", "透明（导出PNG）"),
                ],
            ),
            ParamSpec(
                name="color",
                label="颜色",
                type="color",
                default="#FFFFFF",
                visible_when={"bg_type": "solid"},
            ),
            ParamSpec(
                name="color_top",
                label="渐变起始色",
                type="color",
                default="#4A90D9",
                visible_when={"bg_type": "gradient"},
            ),
            ParamSpec(
                name="color_bottom",
                label="渐变结束色",
                type="color",
                default="#FFFFFF",
                visible_when={"bg_type": "gradient"},
            ),
            ParamSpec(
                name="bg_image",
                label="背景图片路径",
                type="str",
                default="",
                visible_when={"bg_type": "image"},
                help="留空则使用当前打开的第二张图",
            ),
            ParamSpec(
                name="blend",
                label="融合方式",
                type="choice",
                default="feather",
                choices=[
                    ("feather", "边缘羽化（快）"),
                    ("poisson", "泊松融合（自然，稍慢）"),
                    ("none", "硬边缘"),
                ],
            ),
            ParamSpec(
                name="feather_radius",
                label="羽化半径",
                type="int",
                default=3,
                min=0,
                max=20,
                step=1,
                visible_when={"blend": "feather"},
            ),
            ParamSpec(
                name="color_match",
                label="前景色彩匹配",
                type="bool",
                default=False,
                help="让前景色调向新背景靠拢，融合更真实",
            ),
        ]

    def run(
        self,
        ctx: ImageCtx,
        options: dict,
        progress: Callable[[int, str], None],
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> ImageCtx:
        if ctx.image is None:
            raise ValueError("缺少输入图像")
        if ctx.mask is None:
            raise ValueError("缺少 mask，请先执行智能抠图")

        progress(10, "构建背景")
        bg_type = options.get("bg_type", "solid")
        h, w = ctx.image.shape[:2]

        if bg_type == "transparent":
            # 直接输出带 alpha 的前景
            rgba = ctx.image.copy()
            rgba[:, :, 3] = ctx.mask
            ctx.image = rgba
            progress(100, "完成")
            return ctx

        background = _build_background(
            bg_type, options, (h, w), ctx.extra.get("bg_image_array")
        )
        if background is None:
            raise ValueError("背景图片加载失败，请检查路径")

        progress(40, "色彩匹配")
        foreground = ctx.image.copy()
        if options.get("color_match"):
            foreground = _color_match(foreground, ctx.mask, background)

        progress(60, "合成")
        blend = options.get("blend", "feather")
        if blend == "poisson":
            result = _poisson_blend(foreground, background, ctx.mask)
        elif blend == "feather":
            radius = int(options.get("feather_radius", 3))
            result = _feather_blend(foreground, background, ctx.mask, radius)
        else:
            result = _hard_blend(foreground, background, ctx.mask)

        if should_cancel and should_cancel():
            return ctx

        ctx.image = result
        # 记录参数，供历史/导出使用
        ctx.extra["bg_options"] = dict(options)
        progress(100, "完成")
        return ctx


# --------------------------------------------------------------------------
def _build_background(
    bg_type: str, options: dict, shape: tuple, custom_image=None
) -> Optional[np.ndarray]:
    h, w = shape
    if bg_type == "solid":
        color = _parse_color(options.get("color", "#FFFFFF"))
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        bg[:, :] = color
        return bg

    if bg_type == "gradient":
        top = _parse_color(options.get("color_top", "#4A90D9"))
        bottom = _parse_color(options.get("color_bottom", "#FFFFFF"))
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        bg = (
            np.array(top, dtype=np.float32) * (1 - t)
            + np.array(bottom, dtype=np.float32) * t
        )
        return np.repeat(bg.astype(np.uint8), w, axis=1)

    if bg_type == "image":
        if custom_image is not None:
            return _resize_to(custom_image, (h, w))
        path = options.get("bg_image", "").strip()
        if path:
            img = _load_image(path)
            if img is not None:
                return _resize_to(img, (h, w))
        return None

    return None


def _load_image(path: str) -> Optional[np.ndarray]:
    import cv2

    from ..infra.imgio import imread

    img = imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _resize_to(img: np.ndarray, shape: tuple) -> np.ndarray:
    """裁剪+缩放，保持比例铺满。"""
    import cv2

    h, w = shape
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih)
    nh, nw = int(ih * scale), int(iw * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    # 居中裁剪
    y0 = max(0, (nh - h) // 2)
    x0 = max(0, (nw - w) // 2)
    return resized[y0 : y0 + h, x0 : x0 + w]


def _parse_color(value: str) -> tuple:
    value = (value or "#FFFFFF").lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    try:
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))
    except (ValueError, IndexError):
        return (255, 255, 255)


def _feather_blend(
    fg: np.ndarray, bg: np.ndarray, mask: np.ndarray, radius: int
) -> np.ndarray:
    """羽化融合。fg 为 RGBA，bg 为 RGB，输出不透明 RGBA。"""
    import cv2

    alpha = mask.astype(np.float32) / 255.0
    if radius > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=radius)
    alpha = alpha[:, :, None]

    fg_rgb = fg[:, :, :3].astype(np.float32)
    bg_f = bg.astype(np.float32)
    if bg_f.ndim == 2:
        bg_f = bg_f[:, :, None]
    out = fg_rgb * alpha + bg_f * (1 - alpha)
    return _as_opaque(out.astype(np.uint8))


def _hard_blend(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = bg.copy()
    if out.ndim == 2:
        out = np.stack([out] * 3, axis=-1)
    sel = mask > 127
    out[sel] = fg[:, :, :3][sel]
    return _as_opaque(out)


def _poisson_blend(
    fg: np.ndarray, bg: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """泊松融合：边缘无缝过渡。"""
    import cv2

    try:
        fg_rgb = fg[:, :, :3]
        if bg.ndim == 2:
            bg = np.stack([bg] * 3, axis=-1)

        # 找到前景包围盒，缩小计算区域提速
        ys, xs = np.where(mask > 60)
        if len(xs) == 0:
            return _hard_blend(fg, bg, mask)
        pad = 8
        y0 = max(0, ys.min() - pad)
        y1 = min(mask.shape[0], ys.max() + pad)
        x0 = max(0, xs.min() - pad)
        x1 = min(mask.shape[1], xs.max() + pad)

        fg_roi = fg_rgb[y0:y1, x0:x1]
        bg_roi = bg[y0:y1, x0:x1]
        mask_roi = mask[y0:y1, x0:x1]

        center = ((x0 + x1) // 2, (y0 + y1) // 2)
        blended = cv2.seamlessClone(
            fg_roi,
            bg_roi,
            (mask_roi > 60).astype(np.uint8) * 255,
            center,
            cv2.NORMAL_CLONE,
        )
        result = bg.copy()
        result[y0:y1, x0:x1] = blended
        return _as_opaque(result)
    except Exception:
        # 泊松失败时回退到羽化
        return _feather_blend(fg, bg, mask, 3)


def _as_opaque(rgb: np.ndarray) -> np.ndarray:
    """RGB -> 不透明 RGBA（换背景后图像完全不透明）。"""
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    h, w = rgb.shape[:2]
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.concatenate([rgb, alpha], axis=2)


def _color_match(
    fg: np.ndarray, mask: np.ndarray, bg: np.ndarray
) -> np.ndarray:
    """Reinhard 色彩迁移：把前景色调向背景靠拢。"""
    sel = mask > 127
    if not sel.any():
        return fg

    out = fg.astype(np.float32)
    for c in range(3):
        src = fg[:, :, c][sel].astype(np.float32)
        ref = bg[:, :, c].astype(np.float32).ravel()
        src_mean, src_std = src.mean(), src.std() + 1e-6
        ref_mean, ref_std = ref.mean(), ref.std() + 1e-6
        transferred = (src - src_mean) * (ref_std / src_std) + ref_mean
        channel = out[:, :, c]
        channel[sel] = np.clip(transferred, 0, 255)
        out[:, :, c] = channel
    return out.astype(np.uint8)
