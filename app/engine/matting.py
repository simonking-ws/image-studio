"""抠图引擎：封装 rembg / ONNX 模型。

CPU 选型策略（按质量/速度分档）：
  - fast    : MODNet / u2net_phn     <1s   快速预览
  - quality : isnet-general-use      1~3s  默认，最佳平衡
  - max     : birefnet               3~8s  发丝级精度
"""
from __future__ import annotations

import os
import threading
from typing import Callable, Optional

import numpy as np

from ..infra import config
from ..infra.logging_setup import get_logger
from ..infra.model_store import ModelInfo, store

log = get_logger("engine.matting")

# 抠图模型统一放项目 models/rembg 下（rembg 通过 U2NET_HOME 定位）
os.environ["U2NET_HOME"] = str(config.REMBG_DIR)

# 线程数：rembg 读取 OMP_NUM_THREADS 配置 ONNX 并行度（留一核给界面）
os.environ.setdefault(
    "OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) - 1))
)

# 各档位对应的 rembg 模型名（必须是 rembg sessions_class 中真实存在的）
MODEL_PRESETS = {
    "fast": "u2netp",              # 4.4MB，秒出，适合预览
    "quality": "isnet-general-use",  # 179MB，质量/速度最佳平衡（默认）
    "max": "birefnet-general",     # 最高精度，发丝级
}

# 各模型体积（MB），用于 UI 提示首次下载
MODEL_SIZES = {
    "u2netp": 4.4,
    "isnet-general-use": 179,
    "birefnet-general": 900,
}

# 各模型许可（发布前需逐项核对）
MODEL_LICENSES = {
    "u2netp": "Apache-2.0 (U^2-Net)",
    "isnet-general-use": "见仓库（ISNet）",
    "birefnet-general": "见仓库（BiRefNet，需核对商用条款）",
}


def _make_session(model_name: str, providers: list):
    """工厂：创建 rembg session（首次调用会自动下载模型）。"""
    from rembg import new_session

    def factory():
        log.info("创建抠图 session: %s providers=%s", model_name, providers)
        return new_session(model_name, providers=providers)

    return factory


def register_models() -> None:
    """把各档位抠图模型注册进全局 ModelStore。"""
    providers = [config.settings["providers"]]
    for tier, model_name in MODEL_PRESETS.items():
        store.register(
            ModelInfo(
                id=f"matting.{tier}",
                name=f"抠图模型 ({model_name})",
                size_mb=MODEL_SIZES.get(model_name, 100),
                license=MODEL_LICENSES.get(model_name, "需核对"),
                source=f"rembg:{model_name}",
                description=model_name,
            ),
            _make_session(model_name, providers),
        )


class MattingEngine:
    """统一的抠图入口。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def cutout(
        self,
        image: np.ndarray,
        tier: str = "quality",
        progress: Optional[Callable[[int, str], None]] = None,
    ) -> np.ndarray:
        """输入 RGBA uint8，返回 alpha mask (HxW uint8)。"""
        from PIL import Image

        if image.ndim != 3 or image.shape[2] != 4:
            raise ValueError("输入必须是 RGBA 四通道图像")

        if progress:
            progress(10, "加载模型")

        providers = [config.settings["providers"]]
        # 按 tier 选择 session（ModelStore 负责懒加载与去重）
        model_id = f"matting.{tier}"
        if not store.is_loaded(model_id):
            register_models()
        session = store.get(model_id, progress=None)

        if progress:
            progress(40, "推理中")

        pil = Image.fromarray(image, "RGBA")
        with self._lock:  # ONNX session 推理加锁，避免并发问题
            from rembg import remove

            out = remove(pil, session=session, only_mask=True)

        if progress:
            progress(90, "后处理")

        mask = np.asarray(out)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask = mask.astype(np.uint8)

        if progress:
            progress(100, "完成")
        return mask


matting_engine = MattingEngine()
