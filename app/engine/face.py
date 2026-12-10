"""人脸引擎：检测 + 换脸（insightface，纯 CPU）。

模型（首次使用前需下载，见 tools_download_models.py，走国内镜像）：
  - buffalo_l      : SCRFD 检测 + ArcFace 识别（~277MB）
  - inswapper_128  : 换脸模型（~528MB，许可需核对，非商用场景）

图像约定：与 cv2 / insightface 一致，本引擎所有方法收发 BGR uint8。
"""
from __future__ import annotations

import os
import threading
from typing import Callable, Optional

import numpy as np

from ..infra.config import INSIGHTFACE_DIR
from ..infra.logging_setup import get_logger
from ..infra.model_store import ModelInfo, store

log = get_logger("engine.face")

# 模型统一放在项目 models/insightface 下（insightface 约定 root/models/xxx）
_ROOT = str(INSIGHTFACE_DIR)
BUFFALO_DIR = os.path.join(_ROOT, "models", "buffalo_l")
INSWAPPER_PATH = os.path.join(_ROOT, "models", "inswapper_128.onnx")

# 需要的 buffalo_l 文件（FaceAnalysis 检测 + 识别必需）
_BUFFALO_REQUIRED = ("det_10g.onnx", "w600k_r50.onnx")


def models_ready() -> tuple:
    """返回 (是否就绪, 缺失描述)。"""
    missing = []
    if not all(
        os.path.exists(os.path.join(BUFFALO_DIR, f)) for f in _BUFFALO_REQUIRED
    ):
        missing.append("buffalo_l（人脸检测/识别）")
    if not os.path.exists(INSWAPPER_PATH):
        missing.append("inswapper_128（换脸模型）")
    return (not missing), "、".join(missing)


def _make_detector():
    def factory():
        from insightface.app import FaceAnalysis

        log.info("加载 FaceAnalysis(buffalo_l) providers=CPU")
        app = FaceAnalysis(
            name="buffalo_l", root=_ROOT, providers=["CPUExecutionProvider"]
        )
        app.prepare(ctx_id=-1, det_size=(640, 640))
        return app

    return factory


def _make_swapper():
    def factory():
        import contextlib
        import io

        import onnxruntime as ort
        from insightface.model_zoo.inswapper import INSwapper

        log.info("加载 INSwapper: %s", INSWAPPER_PATH)
        # 自建 session：指定 CPU、线程数与全量图优化
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(
            INSWAPPER_PATH, sess_options=so, providers=["CPUExecutionProvider"]
        )
        # insightface 库内会 print('inswapper-shape:', ...)，屏蔽掉调试输出
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            return INSwapper(model_file=INSWAPPER_PATH, session=sess)

    return factory


def register_models() -> None:
    """把人脸模型注册进全局 ModelStore（懒加载）。"""
    store.register(
        ModelInfo(
            id="face.detector",
            name="人脸检测 (buffalo_l)",
            size_mb=277,
            license="MIT (insightface 模型)",
            source="insightface:buffalo_l",
        ),
        _make_detector(),
    )
    store.register(
        ModelInfo(
            id="face.inswapper",
            name="换脸 (inswapper_128)",
            size_mb=528,
            license="需核对（非商用限制）",
            source="hf:ezioruan/inswapper_128.onnx",
        ),
        _make_swapper(),
    )


class FaceEngine:
    """人脸检测与换脸。所有方法收发 BGR uint8（cv2 约定）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    # ---- 内部：懒加载 ----
    def _app(self):
        if not store.is_loaded("face.detector"):
            register_models()
        return store.get("face.detector")

    def _swapper(self):
        if not store.is_loaded("face.inswapper"):
            register_models()
        return store.get("face.inswapper")

    # ---- 对外 ----
    def detect(
        self,
        bgr: np.ndarray,
        progress: Optional[Callable[[int, str], None]] = None,
    ) -> list:
        """检测人脸，返回 insightface Face 列表（含 bbox/kps/embedding）。"""
        if bgr is None or bgr.ndim != 3:
            raise ValueError("输入必须是图像数组")
        if progress:
            progress(20, "人脸检测中")
        app = self._app()
        with self._lock:
            faces = app.get(bgr)
        if progress:
            progress(100, f"检测到 {len(faces)} 张人脸")
        return faces

    def swap(
        self,
        target_bgr: np.ndarray,
        source_bgr: np.ndarray,
        target_index: int = 0,
        source_index: int = 0,
        progress: Optional[Callable[[int, str], None]] = None,
    ) -> tuple:
        """把 source_bgr 的人脸贴到 target_bgr。

        target_index: 目标图第几张脸（-1 = 所有脸）
        source_index: 源图取第几张脸
        返回 (新 BGR 图, 目标图人脸数)
        """
        # 1. 源脸
        if progress:
            progress(10, "检测源人脸")
        src_faces = self.detect(source_bgr)
        if not src_faces:
            raise ValueError("源图中未检测到人脸")
        si = source_index if 0 <= source_index < len(src_faces) else 0
        source_face = src_faces[si]

        # 2. 目标脸
        if progress:
            progress(35, "检测目标人脸")
        tgt_faces = self.detect(target_bgr)
        if not tgt_faces:
            raise ValueError("图中未检测到人脸")

        # 3. 逐脸替换
        swapper = self._swapper()
        if target_index < 0:
            indices = list(range(len(tgt_faces)))
        else:
            indices = [min(target_index, len(tgt_faces) - 1)]

        out = target_bgr.copy()
        total = len(indices)
        with self._lock:
            for k, i in enumerate(indices):
                if progress:
                    progress(
                        50 + int(45 * k / max(1, total)),
                        f"换脸 {k + 1}/{total}",
                    )
                out = swapper.get(
                    out, tgt_faces[i], source_face, paste_back=True
                )
        out = np.ascontiguousarray(out)

        if progress:
            progress(100, "完成")
        return out, len(tgt_faces)


face_engine = FaceEngine()
