"""本地 HTTP API 服务（REST）。

在界面里开启（工具栏「接口」）或用命令行：
    python main.py --api --port 8765

端点:
    GET  /                    接口文档（浏览器里直接看得懂的说明页）
    GET  /api/health          服务状态 + 模型就绪情况
    GET  /api/operators       算子清单 + 参数 schema（供前端动态渲染）
    POST /api/process         单图流水线处理（多步骤、依赖自动补齐）
    POST /api/batch           文件夹批量处理（含断点续传）

请求格式（/api/process）:
    1) JSON:        {"image" | "image_path": ..., "steps": [...], "return": ...}
    2) 图片直传:    Content-Type: image/png，body 就是图片字节
                   参数走 query，如 ?steps=matting&raw=1
    3) multipart:   字段 image/file 为图片，其余字段为 steps/params/...

返回格式:
    return=base64（默认）  JSON，image 字段为 PNG 的 base64
    return=raw 或 raw=1    image/png 二进制（curl -o 直接落盘）
    return=none            只返回处理信息，不返回图像
    return=path            需要同时给 output_path

设计:
    - 纯标准库 http.server，无额外依赖
    - 每个请求独立 Session，互不干扰
    - 推理加锁串行执行，避免 CPU 争抢
    - CORS 全开，方便本地网页/前端调用
    - 输出遵循 AIGC 水印合规（复用 export 服务）
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
from email.parser import BytesParser
from email.policy import default as EMAIL_POLICY
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from ..infra.logging_setup import get_logger

log = get_logger("api.server")

API_VERSION = "1.1"
MAX_BODY = 64 * 1024 * 1024  # 请求体上限 64MB（base64 图片 / 直传图片）
_PROCESS_LOCK = threading.Lock()  # 串行化推理

# 这些 Content-Type 的 body 直接当作图片字节
_BINARY_TYPES = {
    "application/octet-stream",
    "binary/octet-stream",
    "application/x-image",
}
_MIME_BY_EXT = {
    "png": ("png", "image/png"),
    "jpg": ("jpg", "image/jpeg"),
    "jpeg": ("jpg", "image/jpeg"),
    "webp": ("webp", "image/webp"),
    "bmp": ("bmp", "image/bmp"),
}


class ApiError(Exception):
    """带 HTTP 状态码的业务错误。"""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# 请求处理
# --------------------------------------------------------------------------
class ApiHandler(BaseHTTPRequestHandler):
    server_version = f"ImageStudioAPI/{API_VERSION}"
    protocol_version = "HTTP/1.1"

    # ---- 基础设施 ----
    def log_message(self, fmt: str, *args) -> None:
        log.info("%s %s", self.address_string(), fmt % args)

    @property
    def route(self) -> str:
        return urlsplit(self.path).path

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")
        self.send_header("Access-Control-Expose-Headers", "Content-Disposition, X-Elapsed")

    def _send(self, status: int, obj: dict, close: bool = False) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_image(self, data: bytes, media_type: str, ext: str, elapsed: float = 0.0) -> None:
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'inline; filename="result.{ext}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Elapsed", f"{elapsed:.3f}")
        self.end_headers()
        self.wfile.write(data)

    def _send_error_obj(self, status: int, message: str) -> None:
        # 出错时多半没读完请求体，关连接避免 keep-alive 串包
        self._send(status, {"ok": False, "error": message}, close=True)

    def do_OPTIONS(self) -> None:  # CORS 预检
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_GET(self) -> None:
        route = self.route
        try:
            if route in ("/", "/index.html", "/docs"):
                host, port = self.server.server_address[0], int(self.server.server_address[1])
                self._send_html(200, _docs_page(port, host))
            elif route == "/api/health":
                self._send(200, self._health())
            elif route == "/api/operators":
                self._send(200, self._operators())
            else:
                self._send_error_obj(404, f"未知路径: {route}")
        except ApiError as exc:
            self._send_error_obj(exc.status, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("GET %s 失败", route)
            self._send_error_obj(500, str(exc))

    def do_POST(self) -> None:
        route = self.route
        try:
            if route == "/api/process":
                self._handle_process()
            elif route == "/api/batch":
                self._handle_batch()
            else:
                self._send_error_obj(404, f"未知路径: {route}")
        except ApiError as exc:
            self._send_error_obj(exc.status, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("POST %s 失败", route)
            self._send_error_obj(500, str(exc))

    # ---- 请求解析 ----
    def _read_request(self) -> dict:
        """统一解析：JSON / multipart / 图片二进制 / query 参数。

        返回的 dict 里，直传的图片字节放在 '_image_bytes' 键下。
        """
        raw_ctype = self.headers.get("Content-Type") or ""
        ctype = raw_ctype.split(";", 1)[0].strip().lower()

        payload: dict = {
            k: v[-1]
            for k, v in parse_qs(
                urlsplit(self.path).query, keep_blank_values=True
            ).items()
        }

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise ApiError(400, "Content-Length 不合法") from exc
        if length > MAX_BODY:
            raise ApiError(413, "请求体过大（>64MB）")
        body = b""
        if length > 0:
            body = self.rfile.read(length)
            if len(body) != length:
                raise ApiError(400, "请求体不完整")

        if not body:
            if payload:
                return _normalize_payload(payload)
            raise ApiError(400, "缺少请求体")

        if ctype == "multipart/form-data":
            fields, blob = _parse_multipart(body, raw_ctype)
            payload.update(fields)
            if blob:
                payload["_image_bytes"] = blob
        elif ctype in _BINARY_TYPES or ctype.startswith("image/"):
            payload["_image_bytes"] = body
        elif ctype == "application/x-www-form-urlencoded":
            payload.update(
                {
                    k: v[-1]
                    for k, v in parse_qs(
                        body.decode("utf-8", "replace"), keep_blank_values=True
                    ).items()
                }
            )
        else:
            # application/json（含 +json）；其它类型先按 JSON 试一次
            try:
                obj = json.loads(body.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if ctype.endswith("+json"):
                    raise ApiError(400, f"JSON 解析失败: {exc}") from exc
                # 未知 Content-Type 且不是 JSON：按图片二进制处理
                payload["_image_bytes"] = body
                return _normalize_payload(payload)
            if not isinstance(obj, dict):
                raise ApiError(400, "请求体应为 JSON 对象")
            payload.update(obj)

        return _normalize_payload(payload)

    # ---- 端点实现 ----
    def _health(self) -> dict:
        from ..core.operator import registered_operators

        face_ok, face_missing = True, []
        try:
            from ..engine.face import models_ready

            face_ok, face_missing = models_ready()
        except Exception:  # noqa: BLE001 人脸引擎不可用不影响健康检查
            face_ok, face_missing = False, ["face_engine"]

        engines = []
        try:
            from ..engine.inpaint import available_engines

            engines = available_engines()
        except Exception:  # noqa: BLE001
            engines = []

        host, port = self.server.server_address[0], int(self.server.server_address[1])
        return {
            "ok": True,
            "service": "image-studio",
            "api_version": API_VERSION,
            "host": host,
            "port": port,
            "url": f"http://127.0.0.1:{port}",
            "operators": len(registered_operators()),
            "erase_engines": engines,
            "face_models_ready": face_ok,
            "face_models_missing": face_missing,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _operators(self) -> dict:
        from ..core.operator import get_operator, registered_operators

        items = []
        for meta in registered_operators():
            op = get_operator(meta.id)
            params = []
            for p in op.params():
                params.append(
                    {
                        "name": p.name,
                        "label": p.label,
                        "type": p.type,
                        "default": p.default,
                        "min": p.min,
                        "max": p.max,
                        "step": p.step,
                        "choices": [
                            {"value": v, "label": lb}
                            for v, lb in (p.choices or [])
                        ],
                        "help": p.help,
                        "visible_when": p.visible_when,
                    }
                )
            items.append(
                {
                    "id": meta.id,
                    "name": meta.name,
                    "group": meta.group,
                    "description": meta.description,
                    "inputs": list(meta.inputs),
                    "outputs": list(meta.outputs),
                    "slow": meta.slow,
                    "params": params,
                }
            )
        return {"ok": True, "operators": items}

    def _handle_process(self) -> None:
        from ..core.operator import get_operator
        from ..services.pipeline import Pipeline
        from ..services.session import Session

        payload = self._read_request()
        steps = _normalize_steps(payload.get("steps"))

        rgba = _decode_image(payload)
        session = Session()
        session.load_array(rgba)

        pipe = Pipeline(session, queue=None)  # queue 仅批量用，单图不需要
        results = []
        t0 = time.perf_counter()
        with _PROCESS_LOCK:
            for op_id, params in steps:
                op = get_operator(op_id)  # 未注册会在上面抛 ApiError
                opts = _filter_params(op, params)
                try:
                    results.append(pipe.run(op_id, opts))
                except ValueError as exc:
                    raise ApiError(400, f"{op_id}: {exc}") from exc
        elapsed = time.perf_counter() - t0

        image = session.ctx.image
        if image is None:
            raise ApiError(500, "处理结果为空")

        # 可选落盘（走导出服务，含 AIGC 水印合规）
        out_path = payload.get("output_path")
        saved = None
        if out_path:
            from ..services.export import export

            try:
                saved = export(image, str(out_path), fmt=payload.get("format"))
            except (ValueError, IOError, OSError) as exc:
                raise ApiError(400, f"导出失败: {exc}") from exc

        fmt = str(payload.get("format") or "png")
        mode = _return_mode(payload, self.headers.get("Accept"))

        # 直接吐图片二进制，curl -o / 前端 <img> 都能直接用
        if mode == "raw":
            data, media_type = _encode_image(image, fmt)
            self._send_image(data, media_type, _MIME_BY_EXT[fmt][0], elapsed)
            return

        out: dict = {
            "ok": True,
            "steps": results,
            "elapsed": round(elapsed, 3),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
        }
        if saved:
            out["path"] = saved

        if mode == "base64":
            data, media_type = _encode_image(image, fmt)
            out["image"] = base64.b64encode(data).decode("ascii")
            out["media_type"] = media_type
        elif mode == "path" and not saved:
            raise ApiError(400, "return=path 需要同时提供 output_path")

        self._send(200, out)

    def _handle_batch(self) -> None:
        from ..core.operator import get_operator
        from ..services.batch import collect_images, run_batch
        from ..services.session import Session

        payload = self._read_request()
        folder = payload.get("dir")
        op_id = payload.get("op")
        if not folder:
            raise ApiError(400, "缺少 dir")
        if not op_id:
            raise ApiError(400, "缺少 op")
        try:
            op = get_operator(op_id)
        except KeyError as exc:
            raise ApiError(400, f"未注册的算子: {op_id}") from exc

        try:
            files = collect_images(str(folder))
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        if not files:
            raise ApiError(400, "文件夹中没有图片")

        params = _filter_params(op, payload.get("params") or {})
        if payload.get("out_dir"):
            params["output_dir"] = str(payload["out_dir"])
        params.setdefault("resume", bool(payload.get("resume", True)))

        session = Session()
        session.extra["batch_files"] = [str(f) for f in files]

        t0 = time.perf_counter()
        with _PROCESS_LOCK:
            result = run_batch(
                session,
                op_id,
                params,
                lambda p, s: log.info("批量 [%3d%%] %s", p, s),
                lambda: False,
            )
        result["ok"] = True
        result["elapsed"] = round(time.perf_counter() - t0, 3)
        result["total"] = len(files)
        self._send(200, result)


# --------------------------------------------------------------------------
# 请求/响应的工具函数
# --------------------------------------------------------------------------
def _normalize_steps(raw) -> list:
    """steps: ["matting"] 或 [{"op": "matting", "params": {...}}]。"""
    from ..core.operator import get_operator

    if not raw or not isinstance(raw, list):
        raise ApiError(
            400,
            '缺少 steps（数组，如 [{"op":"matting"}]；'
            "直传图片时可用 ?steps=matting）",
        )
    steps = []
    for s in raw:
        if isinstance(s, str):
            op_id, params = s, {}
        elif isinstance(s, dict) and s.get("op"):
            op_id, params = str(s["op"]), s.get("params") or {}
        else:
            raise ApiError(400, f"非法 step: {s!r}")
        try:
            get_operator(op_id)
        except KeyError as exc:
            raise ApiError(400, f"未注册的算子: {op_id}") from exc
        if not isinstance(params, dict):
            raise ApiError(400, f"step.params 应为对象: {op_id}")
        steps.append((op_id, params))
    return steps


def _coerce_steps(value):
    """query/表单里的 steps 是字符串：逗号分隔或 JSON 数组。"""
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        raise ApiError(400, "steps 格式非法")
    text = value.strip()
    if not text:
        raise ApiError(400, "steps 不能为空")
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ApiError(400, f"steps JSON 解析失败: {exc}") from exc
        if not isinstance(parsed, list):
            raise ApiError(400, "steps JSON 应为数组")
        return parsed
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_json_text(value, field: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ApiError(400, f"{field} 不是合法 JSON: {value[:60]}") from exc


def _merge_global_params(steps: list, global_params) -> list:
    """把顶层 params 合并进每个 step（step 内部参数优先）。"""
    if isinstance(global_params, list):
        if len(global_params) != len(steps):
            raise ApiError(400, "params 数组长度需与 steps 一致")
        per_step = global_params
    elif isinstance(global_params, dict):
        per_step = [global_params] * len(steps)
    else:
        raise ApiError(400, "params 应为对象或数组")

    merged_steps = []
    for step, extra in zip(steps, per_step):
        extra = extra if isinstance(extra, dict) else {}
        if isinstance(step, str):
            merged_steps.append({"op": step, "params": dict(extra)})
        else:
            merged = dict(extra)
            merged.update(step.get("params") or {})
            merged_steps.append({**step, "params": merged})
    return merged_steps


def _normalize_payload(payload: dict) -> dict:
    """把 query/表单里的字符串参数转成结构化形式。"""
    if isinstance(payload.get("steps"), str):
        payload["steps"] = _coerce_steps(payload["steps"])
    if isinstance(payload.get("params"), str):
        payload["params"] = _parse_json_text(payload["params"], "params")
    global_params = payload.pop("params", None)
    if global_params is not None and isinstance(payload.get("steps"), list):
        payload["steps"] = _merge_global_params(payload["steps"], global_params)
    return payload


def _filter_params(op, params: dict) -> dict:
    """只保留该算子声明过的参数（防止未知参数污染）。"""
    known = {p.name for p in op.params()}
    return {k: v for k, v in params.items() if k in known}


def _decode_image(payload: dict):
    """base64 / 路径 / 直传字节 -> RGBA ndarray。"""
    import cv2
    import numpy as np

    blob = payload.get("_image_bytes")
    if blob:
        buf = np.frombuffer(blob, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ApiError(400, "无法解码图片（支持 png/jpg/webp/bmp）")
    elif payload.get("image"):
        b64 = str(payload["image"])
        if "," in b64[:128]:  # data URL 前缀
            b64 = b64.split(",", 1)[1]
        try:
            buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        except Exception as exc:  # noqa: BLE001
            raise ApiError(400, f"base64 解码失败: {exc}") from exc
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ApiError(400, "无法解码图片（支持 png/jpg/webp/bmp）")
    elif payload.get("image_path"):
        from ..infra.imgio import imread

        img = imread(str(payload["image_path"]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ApiError(400, f"无法读取图片: {payload['image_path']}")
    else:
        raise ApiError(400, "需要 image(base64)、image_path 或直接上传图片字节")

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    elif img.shape[2] != 4:
        raise ApiError(400, f"不支持的通道数: {img.shape}")
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)


def _encode_image(rgba, fmt: str = "png"):
    """RGBA -> (bytes, mime)。"""
    import cv2

    fmt = (fmt or "png").lower()
    if fmt not in _MIME_BY_EXT:
        raise ApiError(400, f"不支持的格式: {fmt}（png/jpg/webp/bmp）")
    ext, media_type = _MIME_BY_EXT[fmt]
    if ext in ("jpg", "bmp"):  # 这两种不带 alpha
        src = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    else:
        src = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)

    args = []
    if ext == "jpg":
        args = [cv2.IMWRITE_JPEG_QUALITY, 92]
    ok, buf = cv2.imencode(f".{ext}", src, args)
    if not ok:
        raise ApiError(500, f"结果编码失败（{fmt}）")
    return buf.tobytes(), media_type


def _return_mode(payload: dict, accept: str | None) -> str:
    """决定返回形态：base64 / raw / none / path。"""
    raw_flag = payload.get("raw")
    if isinstance(raw_flag, str):
        raw_flag = raw_flag.strip().lower() in ("1", "true", "yes", "on")
    if raw_flag:
        return "raw"

    mode = str(payload.get("return") or "").strip().lower()
    if mode in ("raw", "binary", "image", "file"):
        return "raw"
    if mode in ("none", "path", "base64", "json"):
        return "path" if mode == "path" else ("none" if mode == "none" else "base64")
    if mode:
        raise ApiError(400, f"不支持的 return: {mode}")

    # 没显式指定时看 Accept：浏览器里 <img src> 之类期望直接拿到图片
    accept = (accept or "").lower()
    if accept and "image/" in accept and "json" not in accept and "text/html" not in accept:
        return "raw"
    return "base64"


def _parse_multipart(body: bytes, content_type: str):
    """multipart/form-data -> (文本字段, 图片字节)。"""
    raw = (
        b"Content-Type: " + content_type.encode("latin-1")
        + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
    )
    try:
        msg = BytesParser(policy=EMAIL_POLICY).parsebytes(raw)
    except Exception as exc:  # noqa: BLE001
        raise ApiError(400, f"multipart 解析失败: {exc}") from exc
    if not msg.is_multipart():
        raise ApiError(400, "multipart 解析失败（缺少 boundary）")

    fields: dict = {}
    blob = None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        data = part.get_payload(decode=True) or b""
        if part.get_filename() or name in ("image", "file", "img"):
            if blob is None and data:
                blob = data
        else:
            fields[name] = data.decode("utf-8", "replace").strip()
    if blob is None:
        log.debug("multipart 未找到图片字段，字段: %s", list(fields))
    return fields, blob


# --------------------------------------------------------------------------
# 文档页
# --------------------------------------------------------------------------
_DOCS_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Image Studio · REST API</title>
<style>
  :root {
    --bg:#0f1116; --card:#171c24; --border:#252c39; --text:#e9ecf3;
    --muted:#8a94a6; --dim:#5e6778; --accent:#4d7cfe; --ok:#3ddc97;
    --code:#0b0e13;
  }
  * { box-sizing: border-box; }
  body {
    margin:0; padding:40px 24px 64px; background:var(--bg); color:var(--text);
    font:14px/1.7 "Segoe UI","Microsoft YaHei UI",system-ui,sans-serif;
  }
  .wrap { max-width: 860px; margin: 0 auto; }
  h1 { font-size: 22px; margin:0 0 6px; letter-spacing:.2px; }
  h1 span { color: var(--accent); font-weight: 600; }
  h2 { font-size: 14px; margin: 28px 0 10px; color:#cfd7e6;
       text-transform:none; letter-spacing:.3px; }
  .sub { color: var(--muted); margin:0 0 6px; }
  .pill { display:inline-block; padding:1px 8px; border-radius:999px;
          background:rgba(61,220,151,.12); color:var(--ok); font-size:12px;
          border:1px solid rgba(61,220,151,.28); }
  .warn { color:#f0b64a; }
  table { width:100%; border-collapse: collapse; background:var(--card);
          border:1px solid var(--border); border-radius:10px; overflow:hidden; }
  th, td { text-align:left; padding:9px 12px; border-bottom:1px solid var(--border);
           vertical-align: top; font-size:13px; }
  tr:last-child td { border-bottom:none; }
  th { color:var(--muted); font-weight:600; background:#141922; }
  td code, p code, li code { color:#9dc0ff; }
  code { font-family: "Cascadia Mono",Consolas,monospace; font-size:12.5px; }
  pre { background:var(--code); border:1px solid var(--border); border-radius:10px;
        padding:14px 16px; overflow-x:auto; font-size:12.5px; line-height:1.65;
        color:#d8e0ee; }
  pre .c { color:#6f7a8c; }
  ul { color:var(--muted); padding-left:20px; }
  li { margin: 4px 0; }
  footer { margin-top:40px; color:var(--dim); font-size:12px; }
  a { color: var(--accent); text-decoration:none; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Image Studio <span>REST API</span></h1>
  <p class="sub">服务运行中 · <span class="pill">http://127.0.0.1:__PORT__</span></p>
  <p class="sub">接口与桌面端共用同一进程，模型只加载一份；每个请求独立会话，互不影响。</p>

  <h2>端点</h2>
  <table>
    <tr><th style="width:150px">方法 / 路径</th><th>说明</th></tr>
    <tr><td><code>GET /api/health</code></td><td>服务状态、算子数量、模型就绪情况</td></tr>
    <tr><td><code>GET /api/operators</code></td><td>算子清单 + 参数 schema（含默认值、范围、选项）</td></tr>
    <tr><td><code>POST /api/process</code></td><td>单图处理，支持多步流水线与依赖自动补齐</td></tr>
    <tr><td><code>POST /api/batch</code></td><td>文件夹批量处理（支持断点续传）</td></tr>
  </table>

  <h2>1. 图片直传 + 二进制返回（最短路径）</h2>
  <pre>curl --data-binary "@photo.jpg" -H "Content-Type: image/jpeg" \\
  "http://127.0.0.1:__PORT__/api/process?steps=matting&amp;raw=1" -o cutout.png</pre>
  <p class="sub">多步用逗号串联；params 传 JSON 对象则对所有步骤生效。</p>
  <pre>curl --data-binary "@photo.png" -H "Content-Type: image/png" \\
  "http://127.0.0.1:__PORT__/api/process?steps=object_erase,enhance&amp;raw=1" -o out.png</pre>

  <h2>2. JSON 调用（多步 + 各自参数）</h2>
  <pre>curl -X POST http://127.0.0.1:__PORT__/api/process \\
  -H "Content-Type: application/json" \\
  -d "{\\"image_path\\":\\"D:/in.jpg\\",
       \\"steps\\":[{\\"op\\":\\"background_replace\\",\\"params\\":{\\"color\\":\\"#FFFFFF\\"}},
                  {\\"op\\":\\"id_photo\\",\\"params\\":{\\"spec\\":\\"1inch\\"}}]}"
  <span class="c"># image 也可以是 base64；返回 JSON 时 image 字段为 PNG 的 base64</span></pre>

  <h2>3. 表单上传（浏览器 FormData / Postman）</h2>
  <pre>curl -X POST http://127.0.0.1:__PORT__/api/process \\
  -F "image=@photo.jpg" -F "steps=matting" -F "raw=1" -o cutout.png</pre>

  <h2>4. 查能力</h2>
  <pre>curl http://127.0.0.1:__PORT__/api/health
curl http://127.0.0.1:__PORT__/api/operators</pre>

  <h2>返回形态</h2>
  <ul>
    <li><code>raw=1</code> 或 <code>"return":"raw"</code>：直接返回图片二进制，<code>curl -o</code> 落盘</li>
    <li>默认：JSON，<code>image</code> 字段是 base64</li>
    <li><code>"return":"none"</code>：只返回处理信息，不返回图；配合 <code>output_path</code> 直接存盘</li>
    <li>出错一律返回 JSON <code>{"ok":false,"error":"..."}</code>，状态码 400 / 404 / 413 / 500</li>
  </ul>

  <footer>Image Studio · 只监听本机时外部设备无法访问；切换为「局域网」后同网段设备可用本机 IP 访问。</footer>
</div>
</body>
</html>
"""


def _docs_page(port: int, host: str) -> str:
    html = _DOCS_HTML.replace("__PORT__", str(port))
    if host in ("0.0.0.0", ""):
        try:
            from .service import lan_ip

            ip = lan_ip()
            html = html.replace(
                '<span class="pill">http://127.0.0.1:%d</span>' % port,
                '<span class="pill">http://127.0.0.1:%d</span> '
                '<span class="pill">http://%s:%d</span>' % (port, ip, port),
            )
        except Exception:  # noqa: BLE001
            pass
    return html


# --------------------------------------------------------------------------
# 服务创建
# --------------------------------------------------------------------------
class ApiHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer，但能正确报告端口占用。

    Windows 上 SO_REUSEADDR 语义与 Linux 不同：它允许多个进程绑同一个端口，
    会导致"端口已被占用"被静默吞掉、两个实例抢同一个端口。这里在 Windows 关掉它。
    """

    daemon_threads = True
    allow_reuse_address = os.name != "nt"


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ApiHttpServer:
    """创建（不启动）服务器，便于测试用随机端口。"""
    return ApiHttpServer((host, port), ApiHandler)
