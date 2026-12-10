"""模型管理：下载、校验、懒加载、LRU 卸载。

设计要点：
- 懒加载：首次使用某功能才加载模型
- LRU 卸载：空闲超时释放内存（CPU 机器内存宝贵）
- 镜像源：国内网络走 hf-mirror
- manifest 记录每个模型的版本与 license
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import config
from .logging_setup import get_logger

log = get_logger("model_store")


@dataclass
class ModelInfo:
    id: str
    name: str
    size_mb: float
    license: str  # 记录许可，发布前需核对
    source: str  # 下载地址或 "builtin"
    sha256: Optional[str] = None
    description: str = ""


@dataclass
class _Loaded:
    obj: object
    last_used: float = field(default_factory=time.monotonic)


class ModelStore:
    """模型生命周期管理：get() 懒加载，空闲自动卸载。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._factories: dict = {}  # id -> factory()
        self._infos: dict = {}  # id -> ModelInfo
        self._loaded: dict = {}  # id -> _Loaded
        self._loading: dict = {}  # id -> threading.Event

    # ---- 注册 ----
    def register(self, info: ModelInfo, factory: Callable[[], object]) -> None:
        self._infos[info.id] = info
        self._factories[info.id] = factory

    def info(self, model_id: str) -> ModelInfo:
        return self._infos[model_id]

    def is_loaded(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._loaded

    def loaded_ids(self) -> list:
        with self._lock:
            return list(self._loaded.keys())

    # ---- 获取（懒加载 + 同模型并发去重）----
    def get(self, model_id: str, progress: Optional[Callable[[int, str], None]] = None):
        if model_id not in self._factories:
            raise KeyError(f"未注册的模型: {model_id}")

        with self._lock:
            if model_id in self._loaded:
                entry = self._loaded[model_id]
                entry.last_used = time.monotonic()
                return entry.obj

            # 已有别的线程在加载，等它完成
            if model_id in self._loading:
                event = self._loading[model_id]
                wait_more = True
            else:
                event = threading.Event()
                self._loading[model_id] = event
                wait_more = False

        if wait_more:
            event.wait()
            with self._lock:
                entry = self._loaded.get(model_id)
            if entry is None:
                raise RuntimeError(f"模型加载失败: {model_id}")
            return entry.obj

        try:
            if progress:
                progress(0, f"加载模型 {self._infos[model_id].name}")
            obj = self._factories[model_id]()
            with self._lock:
                self._loaded[model_id] = _Loaded(obj=obj)
            if progress:
                progress(100, "模型就绪")
            log.info("模型已加载: %s", model_id)
            return obj
        finally:
            with self._lock:
                self._loading.pop(model_id, None)
            event.set()

    # ---- 卸载 ----
    def unload(self, model_id: str) -> None:
        with self._lock:
            if model_id in self._loaded:
                del self._loaded[model_id]
                log.info("模型已卸载: %s", model_id)

    def unload_idle(self) -> int:
        """卸载空闲超时的模型，返回释放数量。"""
        idle = config.settings["model_idle_unload_sec"]
        now = time.monotonic()
        freed = []
        with self._lock:
            for mid, entry in list(self._loaded.items()):
                if now - entry.last_used > idle:
                    del self._loaded[mid]
                    freed.append(mid)
        for mid in freed:
            log.info("空闲卸载模型: %s", mid)
        return len(freed)

    def unload_all(self) -> None:
        with self._lock:
            self._loaded.clear()

    def memory_report(self) -> dict:
        with self._lock:
            return {
                "loaded": {
                    mid: self._infos[mid].size_mb for mid in self._loaded
                },
                "total_mb": sum(
                    self._infos[mid].size_mb for mid in self._loaded
                ),
            }


# 全局单例
store = ModelStore()
