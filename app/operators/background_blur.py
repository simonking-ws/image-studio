"""背景虚化算子（大光圈 / 人像模式）。

主体保持清晰，背景按景深虚化。与「背景特效」里的景深选项相比，
这里是可独立调用的完整版本：

- 虚化风格：柔和高斯 / 散景光斑（圆盘核卷积，亮部会弥散成光斑）
- 景深过渡：按背景到主体的距离分层虚化，贴着主体的背景更清晰
- 边缘羽化：控制前景/背景的过渡宽度，避免剪贴感
- 背景压暗：虚化同时压暗背景，进一步突出主体

纯传统算法（OpenCV），CPU 百毫秒级，不需要任何模型。
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register

# 背景虚化的分层数：远处最糊，近处（贴主体）保留部分细节
_LAYERS = 3


@register
class BackgroundBlurOperator(Operator):
    meta = OperatorMeta(
        id="background_blur",
        name="背景虚化",
        group="换背景",
        inputs=["image", "mask"],
        outputs=["image"],
        description="模糊背景、保留主体清晰，支持散景光斑与景深层次",
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="strength",
                label="虚化强度",
                type="int",
                default=45,
                min=0,
                max=100,
                step=1,
                help="按画面尺寸换算模糊半径，图越大同样的数值越明显",
            ),
            ParamSpec(
                name="style",
                label="虚化风格",
                type="choice",
                default="soft",
                choices=[
                    ("soft", "柔和高斯"),
                    ("bokeh", "散景光斑"),
                ],
            ),
            ParamSpec(
                name="highlight",
                label="光斑亮度",
                type="int",
                default=35,
                min=0,
                max=100,
                step=5,
                visible_when={"style": "bokeh"},
                help="背景高光向外弥散的程度，越大越像大光圈",
            ),
            ParamSpec(
                name="depth",
                label="景深过渡",
                type="int",
                default=45,
                min=0,
                max=100,
                step=5,
                help="0 为整片均匀虚化；越大则贴近主体的背景越清晰",
            ),
            ParamSpec(
                name="feather",
                label="边缘羽化",
                type="int",
                default=6,
                min=0,
                max=24,
                step=1,
                help="前景与背景交界处的过渡宽度",
            ),
            ParamSpec(
                name="dim",
                label="背景压暗",
                type="int",
                default=0,
                min=-60,
                max=40,
                step=5,
                help="负数压暗背景、正数提亮，只影响背景",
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
            raise ValueError("需要先打开图片")
        if ctx.mask is None:
            raise ValueError("需要 mask（会先自动抠图）")

        strength = _clamp(int(options.get("strength", 45)), 0, 100)
        if strength <= 0:
            if progress:
                progress(100, "未做处理")
            return ctx

        alpha = _foreground_alpha(ctx.mask, ctx.image.shape[:2])
        if progress:
            progress(25, "虚化背景")

        ctx.image = blur_background(
            ctx.image,
            alpha,
            strength=strength,
            style=str(options.get("style", "soft")),
            depth=_clamp(int(options.get("depth", 45)), 0, 100),
            feather=_clamp(int(options.get("feather", 6)), 0, 24),
            dim=_clamp(int(options.get("dim", 0)), -60, 40),
            highlight=_clamp(int(options.get("highlight", 35)), 0, 100),
            should_cancel=should_cancel,
        )
        if progress:
            progress(100, "完成")
        return ctx


# --------------------------------------------------------------------------
# 实现
# --------------------------------------------------------------------------
def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(value)))


def _foreground_alpha(mask, shape) -> np.ndarray:
    """把各种形态的 mask 统一成 0..1 的 HxW float。"""
    import cv2

    h, w = shape[0], shape[1]
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    peak = float(m.max()) if m.size else 0.0
    if peak > 1.0:
        m = m / 255.0
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(m, 0.0, 1.0)


def blur_background(
    img: np.ndarray,
    alpha: np.ndarray,
    *,
    strength: int = 45,
    style: str = "soft",
    depth: int = 45,
    feather: int = 6,
    dim: int = 0,
    highlight: int = 0,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """核心实现，单独拆出来便于「背景特效」等算子复用。"""
    import cv2

    h, w = img.shape[:2]
    rgb = img[:, :, :3].astype(np.float32)
    src_alpha = img[:, :, 3]

    # 模糊半径跟画面尺寸走，同一强度对不同分辨率观感一致
    sigma = max(1.0, strength / 100.0 * min(h, w) / 18.0)

    far = _blur(rgb, sigma, style)
    if should_cancel and should_cancel():
        return img

    if depth > 0:
        # 按「背景到主体的距离」在三层之间过渡：近处用弱模糊，远处用全量
        near = _blur(rgb, sigma * 0.22, "soft")
        mid = _blur(rgb, sigma * 0.55, "soft")
        blurred = _depth_mix(alpha, near, mid, far, depth)
    else:
        blurred = far

    if style == "bokeh" and highlight > 0:
        blurred = _add_highlight(blurred, highlight, sigma)

    if dim:
        blurred = np.clip(blurred * (1.0 + dim / 100.0), 0, 255)

    # 前景贴合：羽化宽度可控，过渡带太宽会让主体边缘被背景吃掉
    a = alpha
    if feather > 0:
        a = cv2.GaussianBlur(a, (0, 0), max(0.5, feather / 2.0))
    a = np.clip(a, 0.0, 1.0)[:, :, None]

    out = rgb * a + blurred * (1.0 - a)
    return np.dstack([np.clip(out, 0, 255), src_alpha]).astype(np.uint8)


def _blur(rgb: np.ndarray, sigma: float, style: str) -> np.ndarray:
    """按风格模糊。散景走圆盘核，高斯走标准实现。"""
    import cv2

    if sigma <= 0:
        return rgb
    if style != "bokeh":
        return cv2.GaussianBlur(rgb, (0, 0), sigma)
    return _disc_blur(rgb, sigma)


def _disc_blur(rgb: np.ndarray, sigma: float) -> np.ndarray:
    """圆盘核卷积近似光圈散景。

    全尺寸大核太慢，先缩到 1/3 再做小核卷积再放大；
    模糊本身不依赖细节，放大后的误差看不出来，但速度提升一个量级。
    """
    import cv2

    h, w = rgb.shape[:2]
    scale = 3
    sw, sh = max(8, w // scale), max(8, h // scale)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    radius = int(round(max(1.0, sigma * 0.7) / scale))
    radius = max(1, min(radius, 24))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    kernel = ((xx * xx + yy * yy) <= radius * radius).astype(np.float32)
    kernel /= kernel.sum()

    out = cv2.filter2D(small, -1, kernel, borderType=cv2.BORDER_REFLECT)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def _depth_mix(
    alpha: np.ndarray,
    near: np.ndarray,
    mid: np.ndarray,
    far: np.ndarray,
    depth: int,
) -> np.ndarray:
    """背景按到主体的距离取不同模糊层，模拟浅景深。"""
    import cv2

    h, w = alpha.shape[:2]
    # 背景像素(1) 到前景(0) 的距离
    bg = (alpha < 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(bg, cv2.DIST_L2, 3)

    span = max(1.0, (depth / 100.0) * min(h, w) * 0.35)
    t = np.clip(dist / span, 0.0, 1.0).astype(np.float32)

    w_near = np.clip(1.0 - t / 0.45, 0.0, 1.0)
    w_far = np.clip((t - 0.45) / 0.55, 0.0, 1.0)
    w_mid = np.clip(1.0 - w_near - w_far, 0.0, 1.0)

    total = np.maximum(w_near + w_mid + w_far, 1e-6)[:, :, None]
    weights = np.dstack([w_near, w_mid, w_far]) / total

    # 逐层加权，避免一次性堆 3 层大矩阵
    return (
        near * weights[:, :, 0:1]
        + mid * weights[:, :, 1:2]
        + far * weights[:, :, 2:3]
    ).astype(np.float32)


def _add_highlight(blurred: np.ndarray, amount: int, sigma: float) -> np.ndarray:
    """把背景里「相对突出」的亮点弥散开，形成散景光斑。

    阈值取背景亮度中位数 + 偏移：亮背景不会整片泛白，
    只有真正比周围亮的光点才会向外扩散。
    """
    import cv2

    lum = cv2.cvtColor(
        np.clip(blurred, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
    ).astype(np.float32) / 255.0

    base = float(np.median(lum))
    thresh = min(0.92, max(0.66, base + 0.25))
    hot = np.clip((lum - thresh) / 0.25, 0.0, 1.0)
    if hot.max() <= 0:
        return blurred

    halo = cv2.GaussianBlur(hot, (0, 0), max(2.0, sigma * 2.0))
    # 朝白色靠拢（而非直接加亮），保留原有明暗对比
    gain = np.clip(halo * (amount / 100.0) * 0.9, 0.0, 0.85)[:, :, None]
    return blurred + (255.0 - blurred) * gain
