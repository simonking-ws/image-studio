"""应用初始化：注册算子、注册模型、建目录。"""
from __future__ import annotations

from app.core.dependency import invalidate_cache
from app.infra import config
from app.infra.logging_setup import get_logger

log = get_logger("app.bootstrap")


def bootstrap() -> None:
    """启动时调用一次。"""
    config.ensure_dirs()

    # 0. 修复 CA 信任链（本地代理/企业网关自签证书问题）
    from app.infra import net, mirror

    net.setup()
    mirror.install()

    # 1. 注册所有算子插件（触发 @register）
    from app.core.operator import load_all_plugins

    load_all_plugins()
    invalidate_cache()

    # 2. 注册模型（懒加载工厂，此处不下模型）
    from app.engine.matting import register_models

    register_models()

    # 3. 载入配置
    log.info("配置目录: %s", config.DATA_DIR)
    log.info("推理后端: %s", config.settings["providers"])
    log.info("引导完成")
