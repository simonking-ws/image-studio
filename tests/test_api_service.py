"""M6 测试：界面内 HTTP 接口（开关 / 端口 / REST 调用形态）。

覆盖：
- ApiService 生命周期：随机端口、幂等启动、停止后端口释放、占用报错
- REST 形态：图片直传、multipart、query 参数、raw 二进制、Accept 协商、文档页
- 对话框：开启/停止按钮、状态文案、状态栏胶囊、关窗停服

运行: python tests/test_api_service.py
"""
from __future__ import annotations

import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  OK   {name} {detail}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def make_png(w: int = 160, h: int = 120) -> bytes:
    """渐变测试图（PNG 字节）。"""
    import cv2

    x = np.linspace(0, 255, w, dtype=np.uint8)
    y = np.linspace(0, 255, h, dtype=np.uint8)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = x[None, :]
    img[:, :, 1] = y[:, None]
    img[:, :, 2] = 96
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def free_port() -> int:
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def get(url: str, timeout: float = 30):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def post(url: str, data: bytes, ctype: str, accept: str | None = None):
    headers = {"Content-Type": ctype}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def err_text(body: bytes) -> str:
    if body[:4] == b"\x89PNG" or body[:2] == b"\xff\xd8":
        return ""  # 二进制响应，不做文本化（避免污染控制台）
    try:
        return json.loads(body.decode("utf-8")).get("error", "")
    except Exception:  # noqa: BLE001
        return body.decode("utf-8", "replace")[:200]


# ==========================================================================
def test_lifecycle() -> None:
    print("\n[服务生命周期]")
    from app.api.service import ApiService, ServiceError

    svc = ApiService()
    check("初始未运行", not svc.running)
    check("未运行时没有地址", svc.url == "" and svc.local_url == "")

    url = svc.start(0, "127.0.0.1")   # 随机端口
    port = svc.port
    check("启动成功", svc.running and port > 0, f"port={port}")
    check("地址指向本机", url.startswith("http://127.0.0.1:"), url)
    check("status 字段完整",
          {"running", "host", "port", "url", "uptime"} <= set(svc.status()))

    again = svc.start(0, "127.0.0.1")
    check("重复启动幂等", again == url and svc.port == port)

    for bad in (-1, 70000):
        try:
            svc.start(bad, "127.0.0.1")
            check(f"非法端口 {bad} 被拦截", False)
        except ServiceError:
            check(f"非法端口 {bad} 被拦截", True)

    other = ApiService()
    try:
        other.start(port, "127.0.0.1")
        check("端口占用报错", False)
    except ServiceError as exc:
        check("端口占用报错", True)
        check("占用提示可读", "已被占用" in str(exc), str(exc))
    check("冲突实例未运行", not other.running)

    svc.stop()
    check("停止成功", not svc.running)

    # 端口必须被真正释放，否则下次启动会被自己挡住
    svc2 = ApiService()
    try:
        svc2.start(port, "127.0.0.1")
        check("停止后端口可复用", True, f"port={port}")
    except ServiceError as exc:
        check("停止后端口可复用", False, str(exc))
    finally:
        svc2.stop()


# ==========================================================================
def test_rest_shapes() -> None:
    print("\n[REST 调用形态]")
    import cv2

    from app.api.service import ApiService

    svc = ApiService()
    base = svc.start(0, "127.0.0.1")
    port = svc.port
    png = make_png()
    try:
        # health
        status, _, body = get(f"{base}/api/health")
        health = json.loads(body)
        check("health 200", status == 200, str(status))
        check("health 带端口", health.get("port") == port, str(health.get("port")))
        check("health 带版本", health.get("api_version") == "1.1")
        check("擦除引擎含 lama", "lama" in [e[0] for e in health.get("erase_engines", [])],
              str(health.get("erase_engines")))

        # 文档页
        status, headers, body = get(f"{base}/")
        html = body.decode("utf-8")
        check("文档页 200", status == 200, str(status))
        check("文档页是 HTML", "text/html" in headers.get("Content-Type", ""))
        check("文档页含端点", "/api/process" in html and "/api/batch" in html)
        check("文档页带真实端口", str(port) in html)

        # 图片直传 + raw
        status, headers, body = post(
            f"{base}/api/process?steps=enhance&raw=1", png, "image/png"
        )
        check("直传 raw 200", status == 200, err_text(body))
        check("raw 返回图片", headers.get("Content-Type") == "image/png",
              headers.get("Content-Type", ""))
        check("raw 是 PNG", body[:4] == b"\x89PNG", str(body[:8]))
        decoded = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_UNCHANGED)
        check("raw 尺寸一致", decoded is not None and decoded.shape[:2] == (120, 160))

        # Accept 协商：浏览器 <img src> 拿到的就是图片
        status, headers, body = post(
            f"{base}/api/process?steps=enhance", png, "image/png", accept="image/webp"
        )
        check("Accept 协商为图片", headers.get("Content-Type") == "image/png",
              headers.get("Content-Type", ""))

        # 多步 + 全局 params（query 里传 JSON）
        status, headers, body = post(
            f'{base}/api/process?steps=enhance,enhance&params={{"mode":"sharpen"}}&raw=1',
            png, "image/png",
        )
        check("多步 + 全局参数 200", status == 200, err_text(body))

        # multipart（浏览器 FormData / Postman）
        bd = "----ImageStudioBoundary"
        parts = [
            f'--{bd}\r\nContent-Disposition: form-data; name="steps"\r\n\r\nenhance\r\n'.encode(),
            (
                f'--{bd}\r\nContent-Disposition: form-data; name="image"; '
                f'filename="a.png"\r\nContent-Type: image/png\r\n\r\n'
            ).encode() + png + b"\r\n",
            f"--{bd}--\r\n".encode(),
        ]
        status, headers, body = post(
            f"{base}/api/process?raw=1", b"".join(parts),
            f"multipart/form-data; boundary={bd}",
        )
        check("multipart 200", status == 200, err_text(body))
        check("multipart 返回图片", body[:4] == b"\x89PNG")

        # 直传 + 指定格式（jpg 无 alpha）
        status, headers, body = post(
            f"{base}/api/process?steps=enhance&raw=1&format=jpg", png, "image/png"
        )
        check("format=jpg 生效", headers.get("Content-Type") == "image/jpeg",
              headers.get("Content-Type", ""))
        check("jpg 魔数", body[:2] == b"\xff\xd8", str(body[:4]))

        # JSON 调用仍默认 base64（老用法兼容）
        status, _, body = post(
            f"{base}/api/process",
            json.dumps({"image": __import__("base64").b64encode(png).decode(),
                        "steps": ["enhance"]}).encode(),
            "application/json",
        )
        res = json.loads(body)
        check("JSON 默认返回 base64", status == 200 and bool(res.get("image")),
              err_text(body))

    finally:
        svc.stop()


# ==========================================================================
def test_errors() -> None:
    print("\n[错误处理]")
    from app.api.service import ApiService

    svc = ApiService()
    base = svc.start(0, "127.0.0.1")
    png = make_png(64, 48)
    try:
        status, _, body = post(f"{base}/api/process?steps=enhance", b"", "image/png")
        check("空请求体 -> 400", status == 400, str(status))

        status, _, body = post(f"{base}/api/process?raw=1", png, "image/png")
        check("直传缺 steps -> 400", status == 400, str(status))
        check("提示含 steps 用法", "steps" in err_text(body), err_text(body))

        status, _, body = post(
            f"{base}/api/process?steps=no_such_op&raw=1", png, "image/png"
        )
        check("未知算子 -> 400", status == 400, str(status))

        status, _, body = post(
            f"{base}/api/process?steps=enhance&return=bogus", png, "image/png"
        )
        check("非法 return -> 400", status == 400, str(status))

        status, _, _ = get(f"{base}/api/nope")
        check("未知路径 -> 404", status == 404, str(status))

        status, _, body = post(
            f"{base}/api/process?steps=enhance&params={{bad+json}}", png, "image/png"
        )
        check("坏 params JSON -> 400", status == 400, str(status))
        check("提示含 params", "params" in err_text(body), err_text(body))
    finally:
        svc.stop()


# ==========================================================================
def test_dialog() -> None:
    print("\n[界面开关]")
    from PySide6.QtWidgets import QApplication

    from app.infra import config

    app = QApplication.instance() or QApplication(sys.argv)

    saved_cfg = dict(config.settings)
    win = None
    try:
        from ui.main_window import MainWindow

        win = MainWindow()
        win.show()
        app.processEvents()

        check("主窗口创建接口服务对象", win.api is not None and not win.api.running)
        check("未运行时状态栏不显示胶囊", not win.btn_api.isVisible())

        win._open_api_dialog()
        dlg = win._api_dialog
        app.processEvents()
        check("对话框已创建", dlg is not None)
        check("初始显示未启动", dlg.lbl_state.text() == "未启动", dlg.lbl_state.text())
        check("未运行时端口可编辑", dlg.spin_port.isEnabled())
        check("未运行时停止按钮隐藏", not dlg.btn_stop.isVisible())
        check("示例含 curl", "curl" in dlg.txt_example.toPlainText())

        port = free_port()
        dlg.spin_port.setValue(port)
        app.processEvents()
        check("地址跟随端口", str(port) in dlg.lbl_url.text(), dlg.lbl_url.text())

        dlg.btn_start.click()
        app.processEvents()
        check("按钮开启成功", win.api.running and win.api.port == port)
        check("状态显示运行中", dlg.lbl_state.text() == "运行中", dlg.lbl_state.text())
        check("运行时端口锁定", not dlg.spin_port.isEnabled())
        check("显示停止按钮", dlg.btn_stop.isVisible())
        check("地址可复制", dlg.btn_copy.isEnabled())
        check("状态栏胶囊出现", win.btn_api.isVisible())
        check("胶囊带端口", str(port) in win.btn_api.text(), win.btn_api.text())
        check("端口写入配置", int(config.settings["api_port"]) == port)

        # 界面内服务确实能用
        status, _, body = get(f"http://127.0.0.1:{port}/api/health", timeout=20)
        check("界面内服务可访问", status == 200 and json.loads(body)["port"] == port)

        dlg.btn_stop.click()
        app.processEvents()
        check("按钮停止成功", not win.api.running)
        check("状态回到未启动", dlg.lbl_state.text() == "未启动", dlg.lbl_state.text())
        check("胶囊隐藏", not win.btn_api.isVisible())

        # 自启动配置
        dlg.chk_auto.setChecked(True)
        app.processEvents()
        check("自启动写入配置", config.settings["api_autostart"] is True)
        dlg.chk_auto.setChecked(False)

        # 关窗兜底停服
        win.api.start(free_port(), "127.0.0.1")
        check("关窗前服务在跑", win.api.running)
        win.close()
        app.processEvents()
        check("关窗后服务停止", not win.api.running)
    finally:
        if win is not None:
            try:
                win.api.stop()
            except Exception:  # noqa: BLE001
                pass
            win.close()
        config.settings.clear()
        config.settings.update(saved_cfg)
        config.save(config.settings)


# ==========================================================================
def main() -> int:
    global PASS, FAIL
    print("=" * 60)
    print("M6 测试: 界面内 HTTP 接口")
    print("=" * 60)

    from app.bootstrap import bootstrap

    bootstrap()

    test_lifecycle()
    test_rest_shapes()
    test_errors()
    test_dialog()

    print("=" * 60)
    print(f"通过 {PASS}/{PASS + FAIL}" + ("" if FAIL == 0 else f"，失败 {FAIL}"))
    print("=" * 60)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
