"""全局配置。存放在用户目录，避免污染项目。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

APP_NAME = "image-studio"

# 项目根目录（打包为 exe 后指向 exe 所在目录，模型随之分发）
if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent.parent.parent

# 用户数据目录（配置、日志、缓存）
if os.name == "nt":
    DATA_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
else:
    DATA_DIR = Path.home() / f".{APP_NAME}"

LOG_DIR = DATA_DIR / "logs"
CACHE_DIR = DATA_DIR / "cache"

# 项目内模型目录（随项目走，不占 C 盘）
#   models/insightface/   insightface root（buffalo_l + inswapper_128）
#   models/rembg/         rembg/U2NET_HOME（u2netp、isnet 等）
MODELS_LOCAL = ROOT / "models"
INSIGHTFACE_DIR = MODELS_LOCAL / "insightface"
REMBG_DIR = MODELS_LOCAL / "rembg"

CONFIG_FILE = DATA_DIR / "config.json"

_DEFAULTS = {
    # 模型下载镜像（国内网络）
    "hf_mirror": "https://hf-mirror.com",
    "use_mirror": True,
    # 推理后端
    "providers": "CPUExecutionProvider",  # 可切换 DirectMLExecutionProvider
    # 模型空闲卸载秒数（释放内存）
    "model_idle_unload_sec": 600,
    # 撤销栈深度
    "undo_depth": 20,
    # 界面主题：dark / light
    "ui_theme": "dark",
    # 导出
    "export_format": "png",
    "jpeg_quality": 92,
    # 合规：导出时加 AIGC 水印
    "aigc_watermark": True,
    # 本地 HTTP 接口（REST）：端口 / 监听网卡 / 是否随界面自启
    "api_port": 8765,
    "api_host": "127.0.0.1",   # "0.0.0.0" 时同局域网可访问
    "api_autostart": False,
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, LOG_DIR, CACHE_DIR, INSIGHTFACE_DIR, REMBG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load() -> dict:
    cfg = dict(_DEFAULTS)
    if CONFIG_FILE.exists():
        try:
            cfg.update(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    return cfg


def save(cfg: dict) -> None:
    ensure_dirs()
    CONFIG_FILE.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# 模块级单例，各处直接 import 使用
settings = load()
