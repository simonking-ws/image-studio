"""日志：控制台 + 文件双输出。"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from . import config

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        config.ensure_dirs()
        # 配置全局 root，保证任意命名空间（app.* / ui.* / services.*）都落盘
        root = logging.getLogger()
        root.setLevel(logging.INFO)

        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(stream)

        file_handler = RotatingFileHandler(
            config.LOG_DIR / "app.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
        _configured = True
    return logging.getLogger(name)
