"""图像修补（inpainting）引擎：把指定区域"补"掉。

用于「智能擦除」：用户在要抹掉的物体上涂抹 → 得到一张空洞区域 mask →
用周围像素把空洞填上，视觉上物体就消失了。

为什么不用单一算法：

  - Telea / Navier-Stokes（OpenCV 自带）是从边界**沿法线方向往洞里推**，
    填充结果会朝洞中心汇聚。洞越小越看不出来，一旦洞有几十像素宽，
    画面里原本笔直的线条（条纹、门框、地平线）就会被吸弯、拧成斜的一坨，
    也就是用户说的"扭曲"。
  - 本模块默认走「结构延续」：先用降采样粗糙地铺一层颜色，再从结构张量
    得到每处线条的走向，**沿线条方向**在洞两侧的已知像素之间做线性插值。
    直线的两侧颜色一样，插值出来就还是直线，不会被拧弯。
    对没有明显走向的平坦/杂乱区域，退回粗糙底图（本来就是模糊的，看不出扭曲）。

纯 numpy + cv2，几十到上百毫秒，可跑在任务队列线程里。
"""
from __future__ import annotations

from typing import Optional

import numpy as np

# 空洞面积占比超过这个比例就走两遍（预填 + 收尾）
_LARGE_HOLE_RATIO = 0.012

# 结构延续算法支持的方向：水平 / 垂直 / 两条对角线
_DIRECTIONS = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0))

# 粗糙底图的降采样比例（越小越快，越大越准）
_COARSE_SCALE = 0.25


def build_hole_mask(
    height: int,
    width: int,
    strokes: list,
    expand: int = 6,
) -> np.ndarray:
    """把笔画栅格化成"要修补"的二值 mask（255 = 空洞）。"""
    import cv2

    mask = np.zeros((height, width), np.uint8)
    for stroke in strokes or []:
        pts = [(int(x), int(y)) for x, y in stroke.get("points", [])]
        if not pts:
            continue
        radius = max(2, int(stroke.get("size", 48)) // 2)
        if len(pts) == 1:
            cv2.circle(mask, pts[0], radius, 255, -1)
            continue
        thickness = max(3, radius * 2)
        for i in range(1, len(pts)):
            cv2.line(mask, pts[i - 1], pts[i], 255, thickness, cv2.LINE_AA)
        # 两端补圆，避免粗线端头是方角
        cv2.circle(mask, pts[0], radius, 255, -1)
        cv2.circle(mask, pts[-1], radius, 255, -1)

    expand = int(max(0, expand))
    if expand > 0 and mask.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (expand * 2 + 1, expand * 2 + 1))
        mask = cv2.dilate(mask, k)
    return mask


# ----------------------------------------------------------------------
# 结构延续填充
# ----------------------------------------------------------------------
def _coarse_base(color: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """降采样后 Telea 铺一层，再放大 —— 只求低频颜色大致对，不求纹理。"""
    import cv2

    h, w = hole.shape
    small = cv2.resize(color, None, fx=_COARSE_SCALE, fy=_COARSE_SCALE,
                       interpolation=cv2.INTER_AREA)
    if small.shape[0] < 3 or small.shape[1] < 3:
        return cv2.inpaint(color, hole, 3, cv2.INPAINT_TELEA)
    small_hole = cv2.resize(hole, (small.shape[1], small.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, small_hole, 3, cv2.INPAINT_TELEA)
    return cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)


def _line_fill(img: np.ndarray, hole: np.ndarray):
    """沿**水平方向**在左右最近的已知像素之间插值。返回 (图, 每像素是否可填)。"""
    height, width = hole.shape
    known = ~hole
    cols = np.arange(width)[None, :]
    rows = np.arange(height)[:, None]

    idx_f = np.where(known, cols, -1)
    last = np.maximum.accumulate(idx_f, axis=1)          # 左侧最近已知列
    idx_b = np.where(known, cols, width)
    nxt = np.minimum.accumulate(idx_b[:, ::-1], axis=1)[:, ::-1]  # 右侧最近已知列

    valid_f = last >= 0
    valid_b = nxt < width
    dist_f = cols - last
    dist_b = nxt - cols

    w_f = np.where(valid_f, 1.0 / (dist_f + 0.5), 0.0)
    w_b = np.where(valid_b, 1.0 / (dist_b + 0.5), 0.0)
    total = w_f + w_b
    ok = total > 1e-6

    v_f = img[rows, np.clip(last, 0, width - 1)]
    v_b = img[rows, np.clip(nxt, 0, width - 1)]
    out = (v_f * w_f[..., None] + v_b * w_b[..., None]) / np.maximum(total, 1e-6)[..., None]
    return out.astype(np.float32), ok


def _shear(img: np.ndarray, hole: np.ndarray, slope: int):
    """把图按行错位（第 i 行右移 i*slope），让斜线变成水平线；返回错位图与反查索引。"""
    height, width = hole.shape
    pad = abs(slope) * max(height - 1, 0)
    nw = width + pad
    off = pad if slope < 0 else 0
    rows = np.arange(height)
    cols = rows[:, None] * slope + off + np.arange(width)[None, :]

    out = np.zeros((height, nw) + img.shape[2:], np.float32)
    out_hole = np.ones((height, nw), bool)   # 空白区当作"已知"，不影响填充
    out[rows[:, None], cols] = img
    out_hole[rows[:, None], cols] = hole
    return out, out_hole, cols, nw


def _fill_direction(img: np.ndarray, hole: np.ndarray, dx: float, dy: float):
    """沿 (dx, dy) 方向铺一条直线插值。返回 (结果, 可用掩码)。"""
    if dx != 0 and dy == 0:                     # 水平
        return _line_fill(img, hole)
    if dx == 0 and dy != 0:                     # 垂直：转置后按水平处理
        out, ok = _line_fill(np.transpose(img, (1, 0, 2)), np.transpose(hole, (1, 0)))
        return np.transpose(out, (1, 0, 2)), np.transpose(ok, (1, 0))

    slope = int(round(dy / dx)) if dx else 0
    if slope == 0:
        return _line_fill(img, hole)
    sheared, sheared_hole, cols, nw = _shear(img, hole, slope)
    filled, ok_s = _line_fill(sheared, sheared_hole)

    height, width = hole.shape
    rows = np.arange(height)
    # 反查回原坐标系：filled[rows, cols] 的行宽是错位后的，按原列序取回来即可
    out = filled[rows[:, None], cols].astype(np.float32)
    ok = ok_s[rows[:, None], cols]
    return out, ok


def _structure_tangent(base: np.ndarray, known: Optional[np.ndarray] = None):
    """结构张量 → 每条线走向的切角（弧度）与相干度（0~1）。

    known 给定时走"归一化卷积"：只统计洞**外**的真实像素，再按距离把方向
    铺进洞里。若直接拿填充后的图算，洞内那坨糊斑会给出假方向，把填充带歪。
    """
    import cv2

    gray = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)

    if known is None:
        sigma = 4.0
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
        jss = jxx + jyy
    else:
        # 模糊半径按洞的大小自适应：大洞要铺得更远才够得着洞心
        area = float(np.count_nonzero(~known))
        sigma = float(np.clip(0.35 * np.sqrt(max(area, 1.0)), 4.0, 48.0))
        m = known.astype(np.float32)
        norm = cv2.GaussianBlur(m, (0, 0), sigma)
        norm = np.maximum(norm, 1e-3)
        jxx = cv2.GaussianBlur(gx * gx * m, (0, 0), sigma) / norm
        jyy = cv2.GaussianBlur(gy * gy * m, (0, 0), sigma) / norm
        jxy = cv2.GaussianBlur(gx * gy * m, (0, 0), sigma) / norm
        jss = jxx + jyy

    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) / (jss + 1e-6)
    gradient_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    # 洞心没有任何样本时相干度自然为 0，交给底图兜底
    coherence = np.where(jss > 1e-6, coherence, 0.0)
    return gradient_angle + np.pi / 2.0, coherence


def _coherence_fill(color: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """按局部结构走向填充：直线继续是直线，不朝洞心汇聚。"""
    height, width = hole.shape
    ys, xs = np.nonzero(hole)
    if ys.size == 0:
        return color

    base = _coarse_base(color, hole)
    out = color.astype(np.float32).copy()

    # 只处理空洞的包围盒（外扩一圈），大图上省很多时间
    pad = 56
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(height, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(width, int(xs.max()) + pad + 1)

    sub = color[y0:y1, x0:x1].astype(np.float32)
    sub_hole = hole[y0:y1, x0:x1]
    sub_base = base[y0:y1, x0:x1].astype(np.float32)

    # 结构张量只在包围盒里算（外扩一圈已够上下文），比整图快好几倍；
    # 只统计洞外像素，方向由外向内铺进去
    sub_tan, sub_coh = _structure_tangent(sub_base, ~sub_hole)

    weights = []
    fills = []
    for dx, dy in _DIRECTIONS:
        filled, ok = _fill_direction(sub, sub_hole, dx, dy)
        align = np.abs(np.cos(sub_tan - np.arctan2(dy, dx)))
        # 只让"顺着线条"的那一两个方向有话语权：
        # 先把偏差大的方向压到 0，再三次方拉开差距，避免斜向涂进来形成糊斑
        align = np.clip((align - 0.55) / 0.45, 0.0, 1.0) ** 3
        w = align
        w = np.where(ok & sub_hole, w, 0.0).astype(np.float32)
        weights.append(w)
        fills.append(filled)

    # 底图只在"没有任何方向可对齐"时兜底，权重压很低，避免把模糊色抹进条纹里
    w_base = np.where(sub_hole, 0.05, 0.0).astype(np.float32)
    total = w_base + sum(weights)
    # 可疑情况下所有权重都为 0（洞里没有任何一侧有已知像素）→ 用底图兜底
    weak = total < 1e-4

    acc = sub_base * w_base[..., None]
    for w, f in zip(weights, fills):
        acc += f * w[..., None]
    acc = acc / np.maximum(total, 1e-4)[..., None]
    acc = np.where(weak[..., None], sub_base, acc)

    blended = np.where(sub_hole[..., None], acc, sub)
    out[y0:y1, x0:x1] = blended
    return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# 对外接口
# ----------------------------------------------------------------------
def _classic_fill(color: np.ndarray, hole: np.ndarray, method: str) -> np.ndarray:
    """Telea / Navier-Stokes 传统路径（保留为「快速」「精细」两档）。"""
    import cv2

    flag = cv2.INPAINT_TELEA if method != "ns" else cv2.INPAINT_NS
    radius = 3 if method != "ns" else 5

    ratio = float(hole.mean()) / 255.0
    filled = color.copy()
    if ratio > _LARGE_HOLE_RATIO:
        # 大块空洞：先 1/3 尺寸铺结构，再全尺寸收边
        small = cv2.resize(color, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA)
        small_hole = cv2.resize(hole, (small.shape[1], small.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
        small_fill = cv2.inpaint(small, small_hole, radius, flag)
        up = cv2.resize(small_fill, (color.shape[1], color.shape[0]),
                        interpolation=cv2.INTER_CUBIC)
        sel = hole > 0
        filled[sel] = up[sel]
    return cv2.inpaint(filled, hole, radius, flag)


def inpaint(
    image: np.ndarray,
    hole: np.ndarray,
    method: str = "coherence",
    feather: int = 3,
    progress=None,
) -> np.ndarray:
    """按 hole（255=待修补）修补 image，返回同 dtype / 同通道数的新图。

    image: HxWx3 或 HxWx4（BGRA / RGBA 均可，alpha 原样保留）
    method: coherence（结构延续，默认）/ telea（快速）/ ns（Navier-Stokes）
    """
    import cv2

    if image is None or hole is None:
        raise ValueError("缺少输入图像或空洞区域")
    if hole.shape[:2] != image.shape[:2]:
        hole = cv2.resize(
            hole, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    has_alpha = image.ndim == 3 and image.shape[2] == 4
    color = image[..., :3] if has_alpha else image
    alpha = image[..., 3].copy() if has_alpha else None

    bin_hole = (hole > 127).astype(np.uint8) * 255
    if not bin_hole.any():
        raise ValueError("没有需要擦除的区域，请先在画布上涂抹")

    if progress:
        progress(5, "分析空洞")

    if method == "lama":
        from .lama import inpaint_with_lama, is_available

        if is_available():
            if progress:
                progress(15, "加载修补模型（首次约 10 秒）")
            filled = inpaint_with_lama(color, bin_hole, progress=progress)
        else:
            # 模型没下全（或没下）时不让用户白等，退到结构延续
            if progress:
                progress(45, "模型缺失，改用结构延续")
            filled = _coherence_fill(color, bin_hole)
    elif method == "coherence":
        if progress:
            progress(45, "沿结构延续")
        filled = _coherence_fill(color, bin_hole)
    else:
        if progress:
            progress(45, "结构预填" if float(bin_hole.mean()) / 255.0 > _LARGE_HOLE_RATIO
                     else "边缘修补")
        filled = _classic_fill(color, bin_hole, method)

    # 空洞内部一定是复制出来的像素，用软边把交界处融一下，避免硬缝
    feather = int(max(0, feather))
    if feather > 0:
        if progress:
            progress(90, "边缘融合")
        soft = cv2.GaussianBlur(bin_hole, (0, 0), feather).astype(np.float32) / 255.0
        a = soft[..., None]
        filled = (filled.astype(np.float32) * a + color.astype(np.float32) * (1 - a))
        filled = np.clip(filled, 0, 255).astype(np.uint8)

    if progress:
        progress(97, "合成输出")

    if has_alpha:
        out = np.empty((image.shape[0], image.shape[1], 4), np.uint8)
        out[..., :3] = filled
        out[..., 3] = alpha
        return out
    return filled


def available_engines() -> list:
    from .lama import is_available

    engines = []
    if is_available():
        engines.append(("lama", "AI 生成（LaMa，有纹理）"))
    engines += [
        ("coherence", "结构延续（线条不歪）"),
        ("telea", "快速（边缘扩散）"),
        ("ns", "精细（Navier-Stokes）"),
    ]
    return engines


def default_engine() -> str:
    from .lama import is_available

    return "lama" if is_available() else "coherence"
