"""Unicode 路径安全的图像读写。

cv2.imread/imwrite 在 Windows 上用 C 运行时 fopen，
路径含中文（或非 ANSI 字符集字符）时直接失败。
统一改用 Python 文件对象（完整支持 Unicode）+ imdecode/imencode。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def imread(path: str, flags: int = None) -> Optional[np.ndarray]:
    """读取图片，路径支持中文。失败返回 None（与 cv2.imread 语义一致）。"""
    import cv2

    if flags is None:
        flags = cv2.IMREAD_UNCHANGED
    try:
        with open(path, "rb") as f:
            data = f.read()
    except (OSError, ValueError):
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)


def imwrite(path: str, image: np.ndarray, params: Optional[list] = None) -> bool:
    """写入图片，路径支持中文。成功返回 True（与 cv2.imwrite 语义一致）。"""
    import cv2

    ext = Path(path).suffix
    if not ext:
        path = str(path) + ".png"
        ext = ".png"
    try:
        ok, buf = cv2.imencode(ext, image, params or [])
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
    except (OSError, ValueError):
        return False
    return True
