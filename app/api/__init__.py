"""本地 HTTP API 层（REST）。

- server.py  请求处理与端点实现（纯标准库）
- service.py 服务生命周期（可在界面内开关、可指定端口）
"""
from .service import ApiService, ServiceError, serve

__all__ = ["ApiService", "ServiceError", "serve"]
