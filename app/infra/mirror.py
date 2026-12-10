"""模型下载镜像：让 rembg/pooch 的下载走国内镜像。

rembg 用 pooch 从 GitHub Release 下载模型，国内直连极慢
（实测 50KB/s，179MB 需 50 分钟）且可能因本地代理 SSL 失败。

方案：包装 pooch.retrieve，按配置的镜像顺序依次尝试，
任一镜像成功即可；哈希不匹配会自动换下一个镜像。
文件已存在且哈希正确时直接返回，不产生网络请求。
"""
from __future__ import annotations

import threading
from typing import Optional

from . import config
from .logging_setup import get_logger

log = get_logger("infra.mirror")

# 内置镜像（前缀，拼接到原始 URL 前）。空串 = 直连。
_BUILTIN_MIRRORS = [
    "https://gh-proxy.com/",
    "https://ghproxy.net/",
    "",
]

_installed = False
_lock = threading.Lock()


def mirrors() -> list:
    """返回启用的镜像前缀列表（去重，保序）。"""
    configured = config.settings.get("model_mirrors") or []
    if not configured:
        configured = _BUILTIN_MIRRORS
    out: list = []
    for m in configured:
        if m not in out:
            out.append(m)
    # 保证直连兜底在最后
    if "" not in out:
        out.append("")
    return out


def install() -> None:
    """包装 pooch.retrieve。幂等，可重复调用。"""
    global _installed
    with _lock:
        if _installed:
            return
        try:
            import pooch
        except ImportError:
            log.debug("pooch 未安装，跳过镜像包装")
            return

        original = pooch.retrieve

        def retrieve(url, known_hash=None, *args, **kwargs):
            # 快速路径：文件已存在且哈希正确，pooch 自己会跳过下载
            candidates = [m + url for m in mirrors()]
            last_err: Optional[Exception] = None

            for i, candidate in enumerate(candidates):
                try:
                    result = original(candidate, known_hash, *args, **kwargs)
                    if i > 0:
                        log.info("镜像下载成功: %s", candidate[:80])
                    return result
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    log.debug(
                        "镜像失败 (%s): %s", candidate[:60], str(exc)[:120]
                    )
                    continue

            raise last_err if last_err else RuntimeError("所有镜像均失败")

        retrieve._mirrored = True  # type: ignore[attr-defined]
        pooch.retrieve = retrieve
        _installed = True
        log.info("模型下载镜像已启用: %s", mirrors())


def status() -> dict:
    return {"installed": _installed, "mirrors": mirrors()}
