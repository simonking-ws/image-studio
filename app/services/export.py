"""导出：PNG/JPG/WebP + AIGC 合规水印。

《人工智能生成合成内容标识办法》(2025-09-01 施行) 要求
AI 生成/修改的内容带显式+隐式标识：
  - 显式：可见水印（可配置开关）
  - 隐式：EXIF/元数据中的生成标识
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..infra import config
from ..infra.imgio import imwrite
from ..infra.logging_setup import get_logger

log = get_logger("services.export")

FORMATS = {
    "png": [".png"],
    "jpg": [".jpg", ".jpeg"],
    "webp": [".webp"],
}


def with_alpha(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """用 mask 作为 alpha 通道，得到可导出的 RGBA 抠图结果。"""
    import cv2

    if image is None:
        raise ValueError("没有可导出的图像")
    if mask is None:
        return image
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        rgba = image.copy()
    else:
        alpha = np.full(image.shape[:2], 255, dtype=np.uint8)
        rgba = np.dstack([image, alpha])

    m = mask[..., 0] if mask.ndim == 3 else mask
    if m.shape[:2] != image.shape[:2]:
        m = cv2.resize(m, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    rgba[..., 3] = np.minimum(rgba[..., 3], m.astype(np.uint8))
    return rgba


def export(
    image: np.ndarray,
    path: str,
    fmt: Optional[str] = None,
    watermark: Optional[bool] = None,
    quality: Optional[int] = None,
    source_note: str = "",
    dpi: Optional[int] = None,
) -> str:
    """导出图像，返回实际写入的路径。

    dpi 给定时写入分辨率元数据（证件照按 300DPI 打印才不会尺寸跑偏）。
    """
    import cv2

    if image is None:
        raise ValueError("没有可导出的图像")

    path_p = Path(path)
    fmt = fmt or path_p.suffix.lstrip(".").lower() or config.settings["export_format"]
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in FORMATS:
        raise ValueError(f"不支持的格式: {fmt}")

    # 补扩展名
    if path_p.suffix.lower() not in FORMATS[fmt]:
        path_p = path_p.with_suffix(f".{fmt}")

    apply_wm = config.settings["aigc_watermark"] if watermark is None else watermark
    out = image.copy()

    has_alpha = out.shape[2] == 4 if out.ndim == 3 else False

    if fmt == "jpg":
        # JPG 不支持 alpha，需合成到白底
        if has_alpha:
            out = _flatten_alpha(out, (255, 255, 255))
        out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        ok = imwrite(
            str(path_p),
            out_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, quality or config.settings["jpeg_quality"]],
        )
    elif fmt == "webp":
        out_bgr = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR if has_alpha else cv2.COLOR_RGB2BGR)
        ok = imwrite(
            str(path_p),
            out_bgr,
            [cv2.IMWRITE_WEBP_QUALITY, quality or 90],
        )
    else:  # png
        out_bgr = cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA if has_alpha else cv2.COLOR_RGB2BGR)
        ok = imwrite(str(path_p), out_bgr)

    if not ok:
        raise IOError(f"写入失败: {path_p}")

    # 隐式标识 + 分辨率元数据
    if apply_wm or dpi:
        _write_metadata(
            path_p,
            source_note if apply_wm else "",
            dpi=dpi,
            quality=quality or config.settings["jpeg_quality"],
        )

    log.info("导出: %s", path_p)
    return str(path_p)


def _flatten_alpha(image: np.ndarray, bg: tuple) -> np.ndarray:
    alpha = image[:, :, 3:4].astype(np.float32) / 255.0
    rgb = image[:, :, :3].astype(np.float32)
    bg_arr = np.array(bg, dtype=np.float32)
    out = rgb * alpha + bg_arr * (1 - alpha)
    return out.astype(np.uint8)


def _write_metadata(
    path: Path, source_note: str, dpi: Optional[int] = None, quality: int = 95
) -> None:
    """写入 AIGC 隐式标识与 DPI；失败不阻断导出。"""
    try:
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        img = Image.open(path)
        note = "AI-generated/edited by image-studio"
        if source_note:
            note += f" | {source_note}"

        suffix = path.suffix.lower()
        # 重存时必须带上原来接近的画质，否则会被 PIL 默认 quality=75 压一遍
        kwargs = {"quality": quality, "subsampling": 0} if suffix in (".jpg", ".jpeg") else {}
        if dpi:
            kwargs["dpi"] = (int(dpi), int(dpi))

        if suffix == ".png":
            meta = PngInfo()
            if source_note:
                meta.add_text("Software", note)
                meta.add_text("Description", "AIGC: matting/face-swap/try-on")
            img.save(path, pnginfo=meta, **kwargs)
        else:
            exif = img.getexif()
            if source_note:
                exif[305] = "image-studio"  # Software tag
                exif[270] = note  # ImageDescription
            img.save(path, exif=exif, **kwargs)
    except Exception as exc:
        log.warning("写入元数据失败（不影响导出）: %s", exc)


def add_visible_watermark(
    image: np.ndarray, text: str = "AI生成", opacity: int = 45
) -> np.ndarray:
    """显式水印：右下角半透明文字。"""
    import cv2

    out = image.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, w / 1600)
    thickness = max(1, int(scale * 2))

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    org = (w - tw - int(w * 0.02), h - int(h * 0.02))

    overlay = out.copy()
    cv2.putText(overlay, text, org, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # 混合
    mask = np.zeros(out.shape[:2], dtype=np.uint8)
    cv2.putText(mask, text, org, font, scale, 255, thickness, cv2.LINE_AA)
    a = (opacity / 100.0) * (mask.astype(np.float32) / 255.0)
    a = a[:, :, None]
    if out.shape[2] == 4:
        rgb = out[:, :, :3].astype(np.float32)
        blended = rgb * (1 - a) + overlay[:, :, :3].astype(np.float32) * a
        out[:, :, :3] = blended.astype(np.uint8)
    else:
        blended = out.astype(np.float32) * (1 - a) + overlay.astype(np.float32) * a
        out = blended.astype(np.uint8)
    return out
