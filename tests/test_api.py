"""M5 测试：HTTP API + CLI 传参 + 批量回归。

- API: health / operators / process(单图多步) / batch / 错误码
- CLI: 单算子 + 参数传入 + 多步流水线
- 批量: run_batch 端到端（回归 Session.extra 修复）
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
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


def make_png(path: Path, w: int = 120, h: int = 80) -> Path:
    """生成渐变测试图。"""
    import cv2

    x = np.linspace(0, 255, w, dtype=np.uint8)
    y = np.linspace(0, 255, h, dtype=np.uint8)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = x[None, :]
    img[:, :, 1] = y[:, None]
    img[:, :, 2] = 128
    cv2.imwrite(str(path), img)
    return path


def http_get(url: str, timeout: float = 30):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


def http_post(url: str, payload: dict, timeout: float = 300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


# ==========================================================================
def test_api_server() -> None:
    print("\n[API 服务器]")
    from app.api.server import create_server
    from app.bootstrap import bootstrap

    bootstrap()

    server = create_server("127.0.0.1", 0)  # 随机端口
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    # 1. health
    status, health = http_get(f"{base}/api/health")
    check("health 200", status == 200, str(status))
    check("health ok", health.get("ok") is True)
    check("算子数 >= 7", health.get("operators", 0) >= 7, f"n={health.get('operators')}")
    check("人脸模型就绪", health.get("face_models_ready") is True,
          str(health.get("face_models_missing")))

    # 2. operators
    status, ops = http_get(f"{base}/api/operators")
    check("operators 200", status == 200)
    items = ops.get("operators", [])
    check("算子清单齐全", len(items) >= 7, f"n={len(items)}")
    matting = next((o for o in items if o["id"] == "matting"), None)
    check("含 matting", matting is not None)
    if matting:
        check("matting 有参数 schema",
              len(matting["params"]) > 0 and "name" in matting["params"][0])
        p0 = matting["params"][0]
        check("参数字段完整",
              all(k in p0 for k in ("name", "label", "type", "default")))
    idp = next((o for o in items if o["id"] == "id_photo"), None)
    check("含证件照", idp is not None)
    if idp:
        spec = next((p for p in idp["params"] if p["name"] == "spec"), None)
        check("证件照 spec 为 choice",
              spec is not None and spec["type"] == "choice" and len(spec["choices"]) >= 6)

    # 3. process: 单算子 + base64 往返
    with tempfile.TemporaryDirectory() as tmp:
        src = make_png(Path(tmp) / "in.png")
        b64 = base64.b64encode(src.read_bytes()).decode("ascii")

        status, res = http_post(
            f"{base}/api/process",
            {"image": b64, "steps": [{"op": "enhance",
                                      "params": {"mode": "auto", "strength": 0.8}}]},
        )
        check("process 200", status == 200, f"status={status} {res.get('error','')}")
        check("process ok", res.get("ok") is True)
        check("返回尺寸", res.get("width") == 120 and res.get("height") == 80,
              f"{res.get('width')}x{res.get('height')}")
        check("有耗时", isinstance(res.get("elapsed"), float))

        if res.get("image"):
            out_bytes = base64.b64decode(res["image"])
            check("base64 图像可解码", len(out_bytes) > 100, f"{len(out_bytes)}B")
            import cv2

            decoded = cv2.imdecode(
                np.frombuffer(out_bytes, np.uint8), cv2.IMREAD_UNCHANGED
            )
            check("解码尺寸一致",
                  decoded is not None and decoded.shape[:2] == (80, 120))
            orig = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
            check(
                "处理确实改变了像素",
                decoded is not None
                and not np.array_equal(decoded[:, :, :3], orig),
            )

        # 4. process: 落盘（走导出服务 = AIGC 水印合规）
        out_path = str(Path(tmp) / "out.png")
        status, res2 = http_post(
            f"{base}/api/process",
            {"image_path": str(src), "steps": ["enhance"],
             "output_path": out_path, "return": "none"},
        )
        check("落盘 200", status == 200, res2.get("error", ""))
        check("输出文件存在", Path(out_path).exists())
        check("return=none 无图像字段", "image" not in res2)

        # 5. 多步流水线（补依赖：换背景缺 mask 自动抠图）
        status, res3 = http_post(
            f"{base}/api/process",
            {"image_path": str(src),
             "steps": [{"op": "background_replace", "params": {"color": "#FF0000"}}]},
        )
        check("多步流水线 200", status == 200, res3.get("error", ""))
        if res3.get("ok"):
            # 依赖补齐在 pipeline 内部执行，steps 只含主算子
            check("主算子为换背景",
                  res3["steps"] and res3["steps"][0]["operator"] == "background_replace",
                  str(res3.get("steps")))
            check("依赖补齐耗时可见(含抠图)",
                  res3.get("elapsed", 0) > 0.05,
                  f"elapsed={res3.get('elapsed')}")

    # 6. 错误处理
    status, err = http_post(f"{base}/api/process", {"steps": ["no_such_op"]})
    check("未注册算子 -> 400", status == 400, f"status={status}")
    check("错误信息含算子名", "no_such_op" in err.get("error", ""), err.get("error", ""))

    status, err = http_post(f"{base}/api/process", {"steps": ["enhance"]})
    check("缺图片 -> 400", status == 400, f"status={status}")

    status, err = http_post(f"{base}/api/process", {})
    check("缺 steps -> 400", status == 400, f"status={status}")

    status, err = http_post(f"{base}/api/batch", {"dir": "/no/such/dir", "op": "enhance"})
    check("非法目录 -> 400", status == 400, f"status={status}")

    status, _ = http_get(f"{base}/api/nope")
    check("404 路径", status == 404, f"status={status}")

    # 7. batch 端点
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "imgs"
        folder.mkdir()
        make_png(folder / "a.png")
        make_png(folder / "b.png", w=64, h=64)
        status, res = http_post(
            f"{base}/api/batch",
            {"dir": str(folder), "op": "enhance", "params": {"mode": "sharpen"}},
            timeout=300,
        )
        check("batch 200", status == 200, res.get("error", ""))
        check("batch 成功 2 张", res.get("done") == 2, str(res.get("done")))
        check("batch 无失败", not res.get("failed"), str(res.get("failed")))
        outs = list((folder / "output").glob("*_processed.png"))
        check("batch 输出文件", len(outs) == 2, f"n={len(outs)}")

    server.shutdown()
    server.server_close()


# ==========================================================================
def test_cli_single_and_params() -> None:
    print("\n[CLI 单图 + 参数]")
    with tempfile.TemporaryDirectory() as tmp:
        src = make_png(Path(tmp) / "in.png")
        out = Path(tmp) / "out.png"
        proc = subprocess.run(
            [sys.executable, "main.py",
             "--input", str(src), "--op", "enhance",
             "--params", '{"mode": "sharpen", "strength": 0.9}',
             "--output", str(out)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
            encoding="utf-8", errors="replace",
        )
        check("CLI exit 0", proc.returncode == 0,
              (proc.stdout + proc.stderr)[-300:] if proc.returncode else "")
        check("CLI 输出文件", out.exists())
        check("CLI 打印输出路径", "输出:" in proc.stdout)

        # 参数生效（strength 越界应被 validate 拦截 -> 非 0 退出）
        proc2 = subprocess.run(
            [sys.executable, "main.py",
             "--input", str(src), "--op", "enhance",
             "--params", '{"strength": 99}'],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
            encoding="utf-8", errors="replace",
        )
        check("非法参数被拦截", proc2.returncode != 0,
              f"exit={proc2.returncode}")

        # 非法 JSON
        proc3 = subprocess.run(
            [sys.executable, "main.py", "--input", str(src),
             "--params", "{bad json}"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace",
        )
        check("坏 JSON 报错退出", proc3.returncode != 0)


def test_cli_chain() -> None:
    print("\n[CLI 多步流水线]")
    with tempfile.TemporaryDirectory() as tmp:
        src = make_png(Path(tmp) / "in.png", w=200, h=150)
        out = Path(tmp) / "chain.png"
        proc = subprocess.run(
            [sys.executable, "main.py",
             "--input", str(src),
             "--op", "enhance",
             "--op", "background_effects",
             "--params", '[{"mode": "auto"}, {"effect": "shadow"}]',
             "--output", str(out)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=600,
            encoding="utf-8", errors="replace",
        )
        check("流水线 exit 0", proc.returncode == 0,
              (proc.stdout + proc.stderr)[-400:] if proc.returncode else "")
        check("流水线输出", out.exists())
        check("打印 2 个步骤", proc.stdout.count("步骤 1/2") == 1
              and proc.stdout.count("步骤 2/2") == 1)
        check("依赖已补齐", "补齐依赖" in proc.stdout)

        # 参数数组长度不匹配
        proc2 = subprocess.run(
            [sys.executable, "main.py", "--input", str(src),
             "--op", "enhance", "--op", "enhance", "--params", "[{}]"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace",
        )
        check("参数数组长度校验", proc2.returncode != 0)


def test_cli_batch() -> None:
    print("\n[CLI 批量 + Session.extra 回归]")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "imgs"
        folder.mkdir()
        make_png(folder / "a.png")
        make_png(folder / "b.png", w=64, h=64)

        proc = subprocess.run(
            [sys.executable, "main.py", "--batch", str(folder),
             "--op", "enhance", "--params", '{"mode": "sharpen"}'],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
            encoding="utf-8", errors="replace",
        )
        check("批量 exit 0", proc.returncode == 0,
              (proc.stdout + proc.stderr)[-400:] if proc.returncode else "")
        check("批量成功 2 张", "成功 2" in proc.stdout, proc.stdout[-200:])
        outs = list((folder / "output").glob("*_processed.png"))
        check("批量输出文件", len(outs) == 2, f"n={len(outs)}")

        # 断点续传：再跑一次应全部 skip
        proc2 = subprocess.run(
            [sys.executable, "main.py", "--batch", str(folder),
             "--op", "enhance"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
            encoding="utf-8", errors="replace",
        )
        check("断点续传 skip 2", "跳过 2" in proc2.stdout, proc2.stdout[-200:])


# ==========================================================================
def main() -> int:
    global PASS, FAIL
    print("=" * 60)
    print("M5 测试: HTTP API + CLI")
    print("=" * 60)

    test_api_server()
    test_cli_single_and_params()
    test_cli_chain()
    test_cli_batch()

    print("=" * 60)
    print(f"通过 {PASS}/{PASS + FAIL}" + ("" if FAIL == 0 else f"，失败 {FAIL}"))
    print("=" * 60)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
