"""证件照算子：规格裁剪 + 人脸定位 + 背景替换 + 排版。

流程：抠图(依赖自动补齐) -> 人脸定位裁剪到规格尺寸 -> 纯色背景 -> 可选拼版。
尺寸按 300DPI 从毫米换算，满足打印精度。
人脸模型缺失时改用抠图前景定位（仍保证人物居中，只是不按脸部构图）。
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from ..core.context import ImageCtx
from ..core.operator import Operator, OperatorMeta, ParamSpec, register

# 300 DPI（打印标准精度）
DPI = 300

# 构图常量 ---------------------------------------------------------------
FACE_RATIO = 0.45      # 脸框（额头到下巴）占照片高度，证件照常见 45%~55%
FACE_RATIO_MAX = 0.66  # 头高（发顶到下巴）占照片高度上限：居中放大不得越线
HEAD_EXTRA = 0.12      # 发顶比额头再高出的量（相对脸框高度）
TOP_MARGIN = 0.10      # 头顶留白占照片高度

# 证件照规格：毫米 (宽, 高)
SPECS = {
    "1inch": {"label": "一寸 (25×35)", "mm": (25.0, 35.0)},
    "2inch": {"label": "二寸 (35×53)", "mm": (35.0, 53.0)},
    "small2": {"label": "小二寸 (33×48)", "mm": (33.0, 48.0)},
    "passport": {"label": "护照 (33×48)", "mm": (33.0, 48.0)},
    "us_visa": {"label": "美签 (51×51)", "mm": (51.0, 51.0)},
    "jp_visa": {"label": "日签 (45×45)", "mm": (45.0, 45.0)},
}

# 排版纸张：6寸相纸 (152×102mm)
PAPER_MM = (152.0, 102.0)


def mm_to_px(mm: float) -> int:
    """毫米 -> 像素 @300DPI。"""
    return max(1, round(mm / 25.4 * DPI))


def spec_pixels(spec_id: str) -> tuple:
    """返回 (宽px, 高px)。"""
    w_mm, h_mm = SPECS[spec_id]["mm"]
    return mm_to_px(w_mm), mm_to_px(h_mm)


@register
class IdPhotoOperator(Operator):
    meta = OperatorMeta(
        id="id_photo",
        name="证件照",
        group="证件照",
        inputs=["image", "mask"],
        outputs=["image"],
        description="规格裁剪 + 人脸自动定位 + 纯色背景 + 拼版导出",
        slow=True,
    )

    def params(self) -> list:
        return [
            ParamSpec(
                name="spec",
                label="规格",
                type="choice",
                default="1inch",
                choices=[(k, v["label"]) for k, v in SPECS.items()],
            ),
            ParamSpec(
                name="bg_color",
                label="背景颜色",
                type="color",
                default="#FFFFFF",
                help="常用：白 #FFFFFF / 蓝 #438EDB / 红 #FF0000",
            ),
            ParamSpec(
                name="auto_face",
                label="人脸自动定位",
                type="bool",
                default=True,
                help="按脸部位置对齐构图；关闭则按抠图人物位置居中对齐",
            ),
            ParamSpec(
                name="align",
                label="构图对齐",
                type="choice",
                default="person",
                choices=[
                    ("person", "人物居中"),
                    ("face", "人脸居中"),
                ],
                help="人物居中：左右留白相等（默认）；人脸居中：五官轴线对中线，"
                     "符合证件照标准。侧身的人脸在中间、肩膀却顶到一侧时两者会不同",
            ),
            ParamSpec(
                name="layout",
                label="拼版",
                type="choice",
                default="none",
                choices=[
                    ("none", "单张"),
                    ("4", "4张"),
                    ("8", "8张"),
                    ("9", "9张"),
                ],
                help="按 6 寸相纸排版，打印后自行剪裁",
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

        spec_id = options.get("spec", "1inch")
        if spec_id not in SPECS:
            raise ValueError(f"未知规格: {spec_id}")
        bg = _parse_color(options.get("bg_color", "#FFFFFF"))
        auto_face = bool(options.get("auto_face", True))
        align = str(options.get("align", "person"))
        layout = str(options.get("layout", "none"))

        tw, th = spec_pixels(spec_id)

        if progress:
            progress(15, "定位人脸")
        face_box = None
        if auto_face:
            face_box = _detect_face(ctx, progress)

        if progress:
            progress(45, "裁剪到规格")
        rgba = ctx.image
        mask = ctx.mask
        if mask.shape[:2] != rgba.shape[:2]:
            raise ValueError("mask 与 image 尺寸不一致")

        image_c, mask_c = _crop_to_spec(rgba, mask, tw, th, face_box, align=align)

        if progress:
            progress(65, "替换背景")
        out = _replace_bg(image_c, mask_c, bg)

        if layout != "none":
            if progress:
                progress(80, f"拼版 {layout} 张")
            out = _make_layout(out, int(layout))

        ctx.image = out
        # 记下分辨率：导出时写进文件元数据，打印软件才不会按 72DPI 放大尺寸
        ctx.set("dpi", DPI)
        if progress:
            progress(100, "完成")
        return ctx


# ---------------------------------------------------------------------------
def _parse_color(value: str) -> tuple:
    value = (value or "#FFFFFF").lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    try:
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))
    except (ValueError, IndexError):
        return (255, 255, 255)


def _detect_face(ctx: ImageCtx, progress) -> Optional[tuple]:
    """检测最大人脸，返回 bbox (x0,y0,x1,y1)。模型缺失返回 None。"""
    try:
        from ..engine.face import face_engine, models_ready

        ready, _ = models_ready()
        if not ready:
            return None
        import cv2

        bgr = cv2.cvtColor(ctx.image, cv2.COLOR_RGBA2BGR)
        faces = face_engine.detect(bgr)
        if not faces:
            return None
        # 取最大脸
        face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )
        return tuple(float(v) for v in face.bbox)
    except Exception:
        return None


def _crop_to_spec(
    rgba: np.ndarray,
    mask: np.ndarray,
    tw: int,
    th: int,
    face_box: Optional[tuple],
    align: str = "person",
) -> tuple:
    """等比缩放 + 裁剪到规格，并让**人物严格居中**。

    四条硬规则：
      1. **只做等比缩放**。绝不横向、纵向分别拉伸（那样人脸会被拉宽/压扁）；
      2. **水平居中是无条件成立的**：锚点（人脸中心）必须落在 tw/2。
         放不下就左右补底色——证件照背景本来就要换成纯色，补出来的部分
         和背景完全一致，所以这里不许"夹取位置"（旧版把 left 夹在
         [0, new_w-tw] 里，一旦居中需要越界就必然偏，图像宽于目标框时还会
         偏到某一侧）；
      3. 垂直按"头顶留白 = TOP_MARGIN"定位；头顶上方允许补底色（那里本来就是背景），
         但下方不留空边（避免肩下面出现一条底色彩条）；
      4. 缩放比例单一 scale，同时作用于宽和高。
    """
    import cv2

    h, w = rgba.shape[:2]

    # --- 1. 定标 ---
    fill_scale = max(tw / float(w), th / float(h))
    scale = fill_scale

    anchor_x = w / 2.0
    head_top: Optional[float] = None
    scale_cap: Optional[float] = None

    # 抠图前景的锚点（无脸时直接用它；有脸时用来校正"发顶"）
    fg = _foreground_anchor(mask)

    if face_box is not None:
        fx0, fy0, fx1, fy1 = face_box
        face_h = max(1.0, float(fy1 - fy0))
        anchor_x = (fx0 + fx1) / 2.0
        # 人脸框顶是额头，头发还在上面；先按经验估计发顶
        head_top = float(fy0) - HEAD_EXTRA * face_h
        # 抠图前景顶部若落在额头往上一点的合理范围，用它更准（真实发顶）
        if fg is not None and (float(fy0) - 0.25 * face_h) <= fg[1] <= float(fy0):
            head_top = float(fg[1])
        head_h = max(face_h * (1.0 + HEAD_EXTRA), float(fy1) - float(head_top))
        scale = max(scale, th * FACE_RATIO / face_h)
        scale_cap = th * FACE_RATIO_MAX / head_h
    elif fg is not None:
        anchor_x, head_top = fg

    # --- 2. 垂直：头顶要真留得出 TOP_MARGIN，不要靠"贴顶"凑 ---
    if head_top is not None:
        room = max(1.0, float(h) - float(head_top))
        scale = max(scale, th * (1.0 - TOP_MARGIN) / room)

    # 人脸大小有上限：不能为了构图把脸放大到超过证件照标准
    if scale_cap is not None:
        scale = min(scale, max(scale_cap, fill_scale))

    # --- 3. 等比缩放（同一 scale 作用于宽和高）---
    new_w = max(tw, int(math.ceil(w * scale)))
    new_h = max(th, int(math.ceil(h * scale)))
    if (new_w, new_h) != (w, h):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        rgba = cv2.resize(rgba, (new_w, new_h), interpolation=interp)
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # --- 4. 定位 ---
    # 用实际缩放比（ceil 后的尺寸），别用标称 scale，定位才没有半像素漂移
    sx = new_w / float(w)
    sy = new_h / float(h)

    if head_top is not None:
        top = int(round(head_top * sy - th * TOP_MARGIN))
        # 只收紧下边界：头顶上方可以补底色，人物下方不留彩条
        top = min(top, new_h - th)
    else:
        top = (new_h - th) // 2

    # 水平锚点：
    #   person（默认）：按可见轮廓中点，左右留白相等——肉眼判断的"居中"；
    #   face：按人脸中心，符合证件照"五官轴线对齐中线"的标准。
    #   侧身、头发偏向一侧时两者会明显不同，交给用户选。
    anchor = None
    if align != "face":
        anchor = _silhouette_center(mask, top, th)
        # 抠图不可用（掩码全满/全空）时自动退回人脸中心
        if anchor is not None and abs(anchor - anchor_x * sx) > tw * 0.25:
            anchor = None  # 轮廓中点离脸太远，多半是抠图带进了别的东西
    if anchor is None:
        anchor = anchor_x * sx

    # 不夹取：负数就是"左边要补底色"，超出右边界就是"右边要补底色"
    left = int(round(anchor - tw / 2.0))

    return _crop_with_pad(rgba, mask, left, top, tw, th)


def _silhouette_center(mask: np.ndarray, top: int, th: int,
                       band_ratio: float = 0.6) -> Optional[float]:
    """头肩带内人物轮廓的水平中点（左右留白相等的那个位置）。

    只统计可见区域**上部 band_ratio** 的像素：证件照真正露出的是头肩，
    下半身往往被画框切掉，用整段算中点会把整个人拽向身体伸出的那一侧
    （侧身照片里特别明显）。

    取最大连通域的像素做 1%/99% 分位裁剪：几根头发丝或抠图残留的碎块
    不会把中点拽走。抠图不可用（掩码几乎全满/全空）时返回 None。
    """
    import cv2

    h, w = mask.shape[:2]
    y0, y1 = max(0, top), min(h, top + th)
    if y1 - y0 < 8:
        return None
    y1 = y0 + max(8, int(round((y1 - y0) * band_ratio)))
    sel = mask[y0:y1] > 127
    if int(sel.sum()) < 64 or sel.mean() > 0.95:
        return None

    n, lab, stats, _ = cv2.connectedComponentsWithStats(sel.astype(np.uint8), 8)
    if n <= 1:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    xs = np.nonzero(lab == biggest)[1]
    if xs.size < 64:
        return None
    lo, hi = np.percentile(xs, [1.0, 99.0])
    return float((lo + hi) / 2.0)


def _crop_with_pad(
    rgba: np.ndarray, mask: np.ndarray, left: int, top: int, tw: int, th: int
) -> tuple:
    """取框；越界处补"空白"（mask=0 表示会被填成纯色背景，图像边缘复制即可）。"""
    import cv2

    h, w = rgba.shape[:2]
    pad_left = max(0, -left)
    pad_top = max(0, -top)
    pad_right = max(0, left + tw - w)
    pad_bottom = max(0, top + th - h)

    if pad_left or pad_top or pad_right or pad_bottom:
        rgba = cv2.copyMakeBorder(
            rgba, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
        )
        # mask 补 0：补出来的区域必须理解为"背景"，后续才会被刷成纯色
        mask = cv2.copyMakeBorder(
            mask, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=0,
        )
        left += pad_left
        top += pad_top

    return (
        np.ascontiguousarray(rgba[top : top + th, left : left + tw]),
        np.ascontiguousarray(mask[top : top + th, left : left + tw]),
    )


def _foreground_anchor(mask: np.ndarray) -> Optional[tuple]:
    """无脸时的构图锚点：(水平中心, 头顶位置)。

    掩码几乎全满（没抠过图）或几乎没有前景时判断不了人物在哪，返回 None，
    交给几何居中兜底。
    """
    if mask is None:
        return None
    sel = mask > 127
    ratio = float(sel.mean())
    if ratio < 0.02 or ratio > 0.95:
        return None
    ys, xs = np.nonzero(sel)
    # 用中位数而非均值：举起的胳膊、飘起的头发等少量像素不会把中心拽偏
    return float(np.median(xs)), float(ys.min())


def _replace_bg(rgba: np.ndarray, mask: np.ndarray, bg: tuple) -> np.ndarray:
    """mask 内保留前景，mask 外填纯色，边缘羽化。

    羽化前先把前景色向背景区扩散一小圈：否则边缘混合用的是原背景的像素色，
    换底色后人像轮廓外会浮出一圈脏边（灰墙换白底最明显）。
    """
    import cv2

    alpha = mask.astype(np.float32) / 255.0
    rgb = _spread_foreground(rgba[:, :, :3].astype(np.float32), alpha)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=1.5)[:, :, None]

    out = np.empty(rgba.shape, dtype=np.float32)
    out[:, :, :3] = np.array(bg, dtype=np.float32)
    out[:, :, :3] = rgb * alpha + out[:, :, :3] * (1 - alpha)
    if rgba.ndim == 3 and rgba.shape[2] == 4:
        out[:, :, 3] = 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _spread_foreground(rgb: np.ndarray, alpha: np.ndarray, max_dist: float = 12.0) -> np.ndarray:
    """把前景颜色按最近邻铺到背景区（只铺 max_dist 像素以内）。"""
    import cv2

    solid = (alpha > 0.5).astype(np.uint8)
    if solid.size == 0 or solid.all() or not solid.any():
        return rgb

    dist, labels = cv2.distanceTransformWithLabels(
        1 - solid, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(solid)
    # label 从 1 开始，按行优先对应 nonzero 的顺序（已用构造用例验证过）
    lut_y = np.concatenate([[0], ys]).astype(np.int32)
    lut_x = np.concatenate([[0], xs]).astype(np.int32)
    labels = np.clip(labels, 0, len(lut_y) - 1)

    near = rgb[lut_y[labels], lut_x[labels]]
    take = (solid == 0) & (dist <= max_dist)
    out = rgb.copy()
    out[take] = near[take]
    return out


def _make_layout(tile: np.ndarray, count: int) -> np.ndarray:
    """把单张证件照拼到 6 寸相纸上（白底，均匀间隔）。"""
    import cv2

    th, tw = tile.shape[:2]
    paper_w, paper_h = mm_to_px(PAPER_MM[0]), mm_to_px(PAPER_MM[1])

    if count <= 4:
        cols, rows = 2, 2
    elif count <= 8:
        cols, rows = 4, 2
    else:
        cols, rows = 3, 3

    gap = mm_to_px(3.0)
    margin_x = max(0, (paper_w - cols * tw - (cols - 1) * gap) // 2)
    margin_y = max(0, (paper_h - rows * th - (rows - 1) * gap) // 2)

    # 单张超出纸张时等比缩小
    if tw > paper_w or th > paper_h:
        scale = min(paper_w / tw, paper_h / th)
        tile = cv2.resize(
            tile,
            (max(1, int(tw * scale)), max(1, int(th * scale))),
            interpolation=cv2.INTER_AREA,
        )
        th, tw = tile.shape[:2]
        gap = mm_to_px(3.0)
        margin_x = max(0, (paper_w - cols * tw - (cols - 1) * gap) // 2)
        margin_y = max(0, (paper_h - rows * th - (rows - 1) * gap) // 2)

    paper = np.full((paper_h, paper_w, 4), 255, dtype=np.uint8)
    placed = 0
    for r in range(rows):
        for c in range(cols):
            if placed >= count:
                break
            x = margin_x + c * (tw + gap)
            y = margin_y + r * (th + gap)
            if y + th > paper_h or x + tw > paper_w:
                break
            paper[y : y + th, x : x + tw] = tile
            placed += 1
    return paper
