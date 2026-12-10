"""网络层：CA 证书修复。

问题：requests/urllib3 默认只信任 certifi 的 CA 包，
而 Windows 上常见本地代理（如 Steamcommunity302、企业网关）
会把自签 CA 装进系统证书库 —— urllib 默认用系统库所以能通，
requests 却报 CERTIFICATE_VERIFY_FAILED。

解决：启动时合并「certifi + Windows 系统证书库」生成统一 CA bundle，
设置 REQUESTS_CA_BUNDLE，让所有 HTTP 客户端一致信任。
"""
from __future__ import annotations

import os
import ssl
from pathlib import Path
from typing import Optional

from . import config
from .logging_setup import get_logger

log = get_logger("infra.net")

_bundle_path: Optional[Path] = None


def _windows_store_certs() -> list:
    """读取 Windows 证书库，返回 PEM 字符串列表。"""
    pems: list = []
    if not hasattr(ssl, "enum_certificates"):
        return pems

    for store_name in ("ROOT", "CA"):
        try:
            entries = ssl.enum_certificates(store_name)
        except OSError as exc:
            log.debug("读取证书库 %s 失败: %s", store_name, exc)
            continue

        for der, encoding, trust in entries:
            # 编码为 'x509_asn' 表示 DER 格式证书
            if encoding != "x509_asn":
                continue
            # CA 库中 trust 为 None 表示不受信任的中间证书，跳过
            if store_name == "CA" and trust is None:
                continue
            try:
                pems.append(ssl.DER_cert_to_PEM_cert(der))
            except ValueError:
                continue
    return pems


def ensure_ca_bundle() -> Optional[str]:
    """生成/复用合并后的 CA bundle，返回路径。失败返回 None。"""
    global _bundle_path

    if _bundle_path is not None and _bundle_path.exists():
        return str(_bundle_path)

    try:
        import certifi

        parts = [Path(certifi.where()).read_text(encoding="utf-8")]
    except Exception as exc:
        log.warning("读取 certifi 失败: %s", exc)
        parts = []

    system_certs = _windows_store_certs()
    parts.extend(system_certs)

    if not parts:
        return None

    try:
        config.ensure_dirs()
        out = config.DATA_DIR / "ca-bundle.pem"
        out.write_text("\n".join(parts), encoding="utf-8")
        _bundle_path = out
        log.info(
            "CA bundle 已生成: %s (certifi + 系统证书 %d 张)",
            out, len(system_certs),
        )
        return str(out)
    except OSError as exc:
        log.warning("写入 CA bundle 失败: %s", exc)
        return None


def setup() -> None:
    """配置 requests/urllib3 的 CA 路径。启动时调用。"""
    bundle = ensure_ca_bundle()
    if bundle:
        # requests 在每次请求时读取这些环境变量
        os.environ["REQUESTS_CA_BUNDLE"] = bundle
        os.environ["CURL_CA_BUNDLE"] = bundle
        # 影响部分底层客户端
        os.environ.setdefault("SSL_CERT_FILE", bundle)
        log.info("已启用统一 CA 信任链")
    else:
        log.warning("未能生成 CA bundle，HTTPS 下载可能失败")
