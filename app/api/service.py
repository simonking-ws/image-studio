"""HTTP 服务的生命周期管理（可在界面内开关）。

两种用法：
    GUI  —— ApiService().start(port) / .stop()，与界面共用同一进程，
            模型只加载一份，切图/调参时也能被外部 REST 调用。
    CLI  —— serve(host, port) 阻塞运行（python main.py --api --port 8765）。

设计要点：
    - 服务跑在独立 daemon 线程，不占用 Qt 事件循环；
    - 每个请求独立 Session，服务线程不触碰任何 Qt 对象；
    - 端口被占用/无权限时给出可读的中文提示，而不是裸 OSError。
"""
from __future__ import annotations

import errno
import socket
import threading
import time
from typing import Optional

from ..infra.logging_setup import get_logger
from .server import create_server

log = get_logger("api.service")

DEFAULT_PORT = 8765
HOST_LOCAL = "127.0.0.1"   # 只监听本机，外部机器访问不到
HOST_LAN = "0.0.0.0"       # 监听所有网卡，同局域网设备可访问

_lan_ip_cache: Optional[str] = None


class ServiceError(RuntimeError):
    """启动/停止服务失败（带用户可读的提示）。"""


def lan_ip() -> str:
    """本机在局域网中的地址；拿不到就回退 127.0.0.1。"""
    global _lan_ip_cache
    if _lan_ip_cache is not None:
        return _lan_ip_cache
    ip = HOST_LOCAL
    sock = None
    try:
        # 只做 UDP connect 选路，不会真的发包
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
    except OSError:
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except OSError:
            ip = HOST_LOCAL
    finally:
        if sock is not None:
            sock.close()
    _lan_ip_cache = ip
    return ip


def _bind_hint(port: int, host: str, exc: OSError) -> str:
    """把 bind 失败翻译成人话。"""
    winerror = getattr(exc, "winerror", None)
    if winerror == 10048 or exc.errno == errno.EADDRINUSE:
        return (
            f"端口 {port} 已被占用，请换一个端口"
            "（可能是另一个 Image Studio 实例或其它程序）"
        )
    if winerror == 10049 or exc.errno == errno.EADDRNOTAVAIL:
        return f"监听地址不可用：{host}"
    if winerror == 10013 or exc.errno in (errno.EACCES, errno.EPERM):
        return f"端口 {port} 没有使用权限（1024 以下端口通常需要管理员）"
    return f"无法在 {host}:{port} 启动服务：{exc}"


class ApiService:
    """可在运行期反复启停的 HTTP 服务。

    线程安全：start/stop 都加锁，UI 线程与请求线程可共存。
    """

    def __init__(self) -> None:
        self._server = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self.host = HOST_LOCAL
        self.port = 0
        self.started_at: Optional[float] = None
        self.last_error: str = ""

    # ---- 状态 ----
    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def url(self) -> str:
        """给用户看的地址：监听 0.0.0.0 时换成局域网 IP。"""
        if not self.running:
            return ""
        host = lan_ip() if self.host in (HOST_LAN, "") else self.host
        return f"http://{host}:{self.port}"

    @property
    def local_url(self) -> str:
        """始终指向本机回环地址，方便本地脚本直接粘贴。"""
        return f"http://{HOST_LOCAL}:{self.port}" if self.running else ""

    def status(self) -> dict:
        return {
            "running": self.running,
            "host": self.host,
            "port": self.port,
            "url": self.url,
            "local_url": self.local_url,
            "lan_url": f"http://{lan_ip()}:{self.port}" if self.running else "",
            "uptime": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
            "error": self.last_error,
        }

    # ---- 启停 ----
    def start(self, port: int = DEFAULT_PORT, host: str = HOST_LOCAL) -> str:
        """启动服务并返回访问地址；已在同配置下运行则直接返回。"""
        try:
            port = int(port)
        except (TypeError, ValueError) as exc:
            raise ServiceError(f"端口不合法：{port!r}") from exc
        if not 0 <= port <= 65535:
            raise ServiceError("端口需在 1–65535 之间")
        host = (host or HOST_LOCAL).strip()

        with self._lock:
            if self._server is not None:
                if (host, port) == (self.host, self.port) or port == 0:
                    return self.url
                self._stop_locked()  # 换了端口/网卡，先停旧的

            try:
                server = create_server(host, port)
            except OSError as exc:
                self.last_error = _bind_hint(port, host, exc)
                log.warning("API 启动失败: %s", self.last_error)
                raise ServiceError(self.last_error) from exc

            self._server = server
            self.host = host
            self.port = int(server.server_address[1])
            self.started_at = time.time()
            self.last_error = ""

            th = threading.Thread(
                target=self._serve_forever,
                args=(server,),
                name="image-studio-api",
                daemon=True,
            )
            th.start()
            self._thread = th
            log.info("HTTP 接口已开启: %s（监听 %s:%d）",
                     self.url, host, self.port)
            return self.url

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def restart(self, port: int = DEFAULT_PORT, host: str = HOST_LOCAL) -> str:
        self.stop()
        return self.start(port, host)

    # ---- 内部 ----
    @staticmethod
    def _serve_forever(server) -> None:
        try:
            server.serve_forever(poll_interval=0.1)
        except Exception:  # noqa: BLE001 线程异常不能静默吞掉
            log.exception("HTTP 服务线程异常退出")
        finally:
            try:
                server.server_close()
            except OSError:
                pass

    def _stop_locked(self) -> None:
        server, thread = self._server, self._thread
        self._server = None
        self._thread = None
        if server is None:
            return
        try:
            # shutdown() 必须由其它线程调用；只停 accept 循环，
            # 正在处理的请求会自己跑完，不会被强行掐断。
            server.shutdown()
        except Exception:  # noqa: BLE001
            log.exception("停止 HTTP 服务失败")
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self.started_at = None
        log.info("HTTP 接口已关闭（原端口 %d）", self.port)


def serve(host: str = HOST_LOCAL, port: int = DEFAULT_PORT) -> int:
    """阻塞式运行（CLI 用）。Ctrl+C 退出。"""
    svc = ApiService()
    try:
        url = svc.start(port, host)
    except ServiceError as exc:
        print(f"启动失败: {exc}")
        return 1

    print(f"Image Studio API 已启动: {url}")
    if svc.host == HOST_LAN:
        print(f"  局域网访问: http://{lan_ip()}:{svc.port}")
    print(f"  接口文档:   {url}/")
    print("  GET  /api/health      健康检查")
    print("  GET  /api/operators   算子清单")
    print("  POST /api/process     单图处理（JSON / 图片直传，raw=1 返回二进制）")
    print("  POST /api/batch       批量处理")
    print("Ctrl+C 停止")
    try:
        while svc.running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n停止服务")
    finally:
        svc.stop()
    return 0
