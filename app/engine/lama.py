"""LaMa 生成式修补：用真正的 inpainting 模型把洞补出一块"看起来合理"的内容。

为什么需要它：

    「结构延续」只是在洞两侧之间插值，洞里必然是平滑色带；
    「位移复制」能把纹理搬过来，但洞一长、两侧内容又不一样时，只能整块搬，
    必然搬错。草地、树叶、毛发这类高频纹理，靠传统算法填不住。

    LaMa（Large Mask Inpainting）是分辨率无关的傅里叶卷积修补模型，
    512 输入也能补大洞，补出来有纹理、有结构，不会糊成一条带子。

    模型文件 lama_fp32.onnx 约 208MB，放在 models/ 下。
    没有模型时 is_available() 返回 False，调用方回退到传统算法。

CPU 上按块推理：洞区裁剪边长不超过 SINGLE_MAX 时缩到 512 跑一次（整洞在视野内，
速度最快）；超过则按 512 分块、块间重叠 OVERLAP 再用汉宁窗羽化拼接——
否则 4K 图整块缩放会把洞压成几十像素，补出来的细节全靠猜。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

MODEL_NAME = "lama_fp32.onnx"
MODEL_MIN_BYTES = 100 * 1024 * 1024     # 小于这个多半是下载没完成
TILE = 512            # 模型固定输入边长
OVERLAP = 64          # 块间重叠，给羽化留余量
SINGLE_MAX = 640      # 洞区裁剪边长不超过它就单次推理（整洞可见，最准）
MAX_TILES = 12        # 单次擦除最多跑多少块；超了才降采样（降采样是最后手段）

_SESSION = None
_IO = {}


def model_path() -> Path:
    """模型位置：项目 models/ 优先，兼容打包后的临时解包目录。"""
    from ..infra import config

    primary = config.MODELS_LOCAL / MODEL_NAME
    if primary.is_file():
        return primary
    base = getattr(sys, "_MEIPASS", None)
    if base:
        bundled = Path(base) / "models" / MODEL_NAME
        if bundled.is_file():
            return bundled
    return primary


def is_available() -> bool:
    p = model_path()
    try:
        return p.is_file() and p.stat().st_size >= MODEL_MIN_BYTES
    except OSError:
        return False


def _session_and_io():
    """懒加载 onnxruntime 会话，并探测输入输出名/形状。"""
    global _SESSION, _IO
    if _SESSION is not None:
        return _SESSION, _IO

    import onnxruntime as ort

    sess = ort.InferenceSession(str(model_path()), providers=["CPUExecutionProvider"])
    inputs = {i.name: i.shape for i in sess.get_inputs()}
    outputs = [o.name for o in sess.get_outputs()]

    image_in = next((n for n in inputs if "image" in n.lower()), None)
    mask_in = next((n for n in inputs if "mask" in n.lower()), None)
    if image_in is None or mask_in is None:
        # 按顺序兜底：第一个当图，第二个当 mask
        names = list(inputs)
        image_in, mask_in = names[0], names[1] if len(names) > 1 else names[0]

    _SESSION = sess
    _IO = {
        "image": image_in,
        "mask": mask_in,
        "output": outputs[0],
        "image_shape": inputs.get(image_in),
        "mask_shape": inputs.get(mask_in),
    }
    return _SESSION, _IO


def _fixed_size(shape) -> Optional[int]:
    """固定分辨率导出时返回边长；动态 shape 返回 None。"""
    if not shape:
        return None
    dims = [d for d in shape[2:] if d is not None and d > 0]
    if len(dims) == 2 and dims[0] == dims[1]:
        return int(dims[0])
    return None


def _run_tile(sess, io, image_rgb: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    """跑一次推理。输入尺寸已是固定边长时不做无谓的缩放。"""
    size = _fixed_size(io["image_shape"])
    need_resize = bool(size) and image_rgb.shape[:2] != (size, size)
    if need_resize:
        import cv2

        img = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(mask01, (size, size), interpolation=cv2.INTER_NEAREST)
    else:
        img, msk = image_rgb, mask01

    feed = {
        io["image"]: np.ascontiguousarray(img.transpose(2, 0, 1)[None], np.float32),
        io["mask"]: np.ascontiguousarray(msk[None, None], np.float32),
    }
    out = sess.run([io["output"]], feed)[0][0]
    out = np.transpose(out, (1, 2, 0))

    if need_resize:
        import cv2

        out = cv2.resize(out, (image_rgb.shape[1], image_rgb.shape[0]),
                         interpolation=cv2.INTER_LINEAR)
    # 注意：这个导出模型的输出已经是 0~255，不是 0~1（实测输出范围 0~255）
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def _starts(length: int, size: int, stride: int) -> list:
    """块起点：保证每块都完整落在图内（最后一块贴边对齐）。"""
    if length <= size:
        return [0]
    points = list(range(0, length - size, stride))
    if not points or points[-1] != length - size:
        points.append(length - size)
    return points


def _hole_thickness(mask01: np.ndarray) -> float:
    """洞的"厚度"= 最大内切圆直径。长条笔画很薄，方块很厚。

    厚度超过半个块边长时，块里几乎没有已知像素可用，模型只能瞎猜出糊斑；
    这种洞要先降采样，让整洞的四周都被上下文包住。
    """
    import cv2

    m = (mask01 > 0.5).astype(np.uint8)
    if not m.any():
        return 0.0
    ys, xs = np.nonzero(m)
    sub = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if sub.size == 0:
        return 0.0
    # 先补一圈 0：洞占满包围盒时 OpenCV 的距离变换没有"种子"，
    # 会返回一个极大的垃圾值（实测 6.8e38），必须先把边界钉成背景
    padded = np.pad(sub, 1, mode="constant")
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    return float(max(0.0, float(dist.max()) - 1.0)) * 2.0


def _count_hole_tiles(mask01: np.ndarray, size: int, stride: int) -> int:
    """按当前分辨率估算"含洞的块"有多少个（含洞的才真要跑推理）。"""
    h, w = mask01.shape[:2]
    n = 0
    for y in _starts(h, size, stride):
        for x in _starts(w, size, stride):
            if mask01[y : y + size, x : x + size].any():
                n += 1
    return n


def _inpaint_tiled(sess, io, image_rgb: np.ndarray, mask01: np.ndarray,
                   progress=None) -> np.ndarray:
    """分块推理 + 汉宁窗羽化拼接，只跑含洞的块。"""
    import cv2

    size = _fixed_size(io["image_shape"]) or TILE
    h0, w0 = mask01.shape[:2]
    h, w = h0, w0
    if h < size or w < size:
        # 洞区被裁得很扁（长条笔画常见），补到边长再切块；末尾再裁回去，
        # 千万别整体 resize —— 那会把填充内容挤偏，洞底会露出未填充的黑边。
        image_rgb = cv2.copyMakeBorder(
            image_rgb, 0, max(0, size - h), 0, max(0, size - w), cv2.BORDER_REPLICATE
        )
        mask01 = cv2.copyMakeBorder(
            mask01, 0, max(0, size - h), 0, max(0, size - w),
            cv2.BORDER_CONSTANT, value=0,
        )
        h, w = mask01.shape[:2]

    stride = max(1, size - OVERLAP)
    ys = _starts(h, size, stride)
    xs = _starts(w, size, stride)
    todo = [
        (y, x)
        for y in ys
        for x in xs
        if float(mask01[y : y + size, x : x + size].max()) > 0.5
    ]

    win = _window((size, size))
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w), np.float32)

    for i, (y, x) in enumerate(todo, 1):
        if progress:
            progress(
                25 + int(55 * (i - 1) / max(1, len(todo))),
                f"分块修补 {i}/{len(todo)}",
            )
        out = _run_tile(
            sess, io,
            image_rgb[y : y + size, x : x + size],
            mask01[y : y + size, x : x + size],
        )
        # 每块只对"洞内"出份，权重按汉宁窗，块边缘自然过渡
        weight = win * (mask01[y : y + size, x : x + size] > 0.5)
        acc[y : y + size, x : x + size] += out * weight[..., None]
        wsum[y : y + size, x : x + size] += weight

    # 输入是 0~1，模型输出是 0~255；底图也换算成 0~255，别把两种量纲混在一张图里
    result = image_rgb * 255.0
    filled = wsum > 1e-3
    result[filled] = acc[filled] / wsum[filled][:, None]
    return result[:h0, :w0]


def _window(shape) -> np.ndarray:
    """块间羽化权重：中间 1，边缘趋 0，避免拼接硬缝。"""
    h, w = shape
    wy = np.hanning(max(h, 2)).astype(np.float32)
    wx = np.hanning(max(w, 2)).astype(np.float32)
    win = np.outer(np.clip(wy, 0, 1), np.clip(wx, 0, 1))
    return np.clip(win * 1.6, 0.02, 1.0)


def inpaint_with_lama(
    image: np.ndarray,
    hole: np.ndarray,
    progress=None,
) -> np.ndarray:
    """image: HxWx3(BGR)；hole: 255=待补。返回同形状 uint8（alpha 由调用方保留）。"""
    import cv2

    mask = (hole > 127).astype(np.uint8)
    bgr = image[..., :3] if image.ndim == 3 and image.shape[2] == 4 else image

    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return image.copy()

    sess, io = _session_and_io()
    if progress:
        progress(25, "模型推理")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask01 = mask.astype(np.float32)

    # 只在洞口附近跑：裁一块把洞包住的区域，四周留些上下文给模型
    pad = 96
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(height, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(width, int(xs.max()) + pad + 1)

    crop_rgb = rgb[y0:y1, x0:x1]
    crop_mask = mask01[y0:y1, x0:x1]
    crop_h, crop_w = crop_mask.shape

    # 选择"按原始像素分块"还是"整体降采样单次推理"：
    #   1. 洞很薄（长条笔画、细物体）：分块最合适 —— 每块都有两侧上下文，
    #      又能保住原始像素细节；
    #   2. 洞很厚（一大片方块）：块内没有上下文，分块只会糊成一团，
    #      降采样让整洞进一个视野反而更连贯；
    #   3. 块数超限（洞横跨大半张 4K 图）：继续降采样，避免跑几十块。
    thick = _hole_thickness(crop_mask)
    work = 1.0
    if thick > TILE * 0.6:
        work = (TILE * 0.5) / thick

    while work > 0.2:
        work_w = max(1, int(round(crop_w * work)))
        work_h = max(1, int(round(crop_h * work)))
        probe = crop_mask
        if (work_w, work_h) != (crop_w, crop_h):
            probe = cv2.resize(crop_mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
        if _count_hole_tiles(probe, TILE, TILE - OVERLAP) <= MAX_TILES:
            break
        work *= 0.85

    if work < 1.0:
        small_w = max(TILE, int(round(crop_w * work)))
        small_h = max(TILE, int(round(crop_h * work)))
        crop_rgb = cv2.resize(crop_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
        crop_mask = cv2.resize(crop_mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)

    if max(crop_mask.shape) <= SINGLE_MAX:
        # 整洞能进一个 512 视野，单次推理最准也最快
        piece = _run_tile(sess, io, crop_rgb, crop_mask)
    else:
        piece = _inpaint_tiled(sess, io, crop_rgb, crop_mask, progress=progress)

    if progress:
        progress(85, "合成输出")

    if piece.shape[:2] != (crop_h, crop_w):
        piece = cv2.resize(piece, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)

    out_bgr = cv2.cvtColor(np.clip(piece, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    result = bgr.copy()
    region = result[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1] > 0
    region[m] = out_bgr[m]
    return result
