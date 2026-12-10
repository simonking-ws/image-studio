"""一次性脚本：下载 buffalo_l + inswapper 模型（走镜像）。"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.bootstrap import bootstrap  # noqa: E402

bootstrap()
import requests  # noqa: E402

# 1) buffalo_l (github -> gh-proxy 镜像)
def _download_range(url: str, out: str, block: int = 4 << 20, tries: int = 10) -> bool:
    """固定小块 Range 下载（抗长连接卡死）。

    实测：短 Range 请求（几 MB）在镜像上又快又稳，
    但单条长连接传几百 MB 会中途"建立连接但不发数据"死卡。
    因此每次只请求一个 4MB 块，独立连接，卡死只损失当前块。
    文件按序追加，天然支持断点续传。
    """
    import time as _time

    def _size() -> int:
        return os.path.getsize(out) if os.path.exists(out) else 0

    # 1) 探测总大小（用一个字节的 Range 请求，206 响应带 Content-Range）
    total = 0
    for prefix_try in range(3):
        try:
            r = requests.head(url, timeout=(10, 20), allow_redirects=True)
            cl = int(r.headers.get("content-length", 0) or 0)
            if r.status_code == 200 and cl:
                total = cl
                break
            r = requests.get(
                url,
                headers={"Range": "bytes=0-0"},
                timeout=(10, 20),
                stream=True,
            )
            cr = r.headers.get("content-range", "")  # bytes 0-0/277000000
            if "/" in cr:
                total = int(cr.rsplit("/", 1)[1])
                break
            if r.status_code == 200:
                total = int(r.headers.get("content-length", 0) or 0)
                break
            r.close()
        except Exception as e:
            print(f"  探测总大小失败: {type(e).__name__} {str(e)[:60]}")
        _time.sleep(1)
    if not total:
        print("  无法获取文件总大小")
        return False
    print(f"  总大小: {total // 1024 // 1024}MB")

    # 2) 逐块下载
    fails = 0
    while True:
        done = _size()
        if done >= total:
            return True
        end = min(done + block, total) - 1
        headers = {"Range": f"bytes={done}-{end}"}
        try:
            r = requests.get(
                url, headers=headers, timeout=(10, 25), stream=True
            )
            if r.status_code == 200:
                # 服务器忽略 Range 返回全量：只取需要的部分
                need = total - done
                got = 0
                with open(out, "ab") as f:
                    for ch in r.iter_content(1 << 16):
                        f.write(ch)
                        got += len(ch)
                        if got >= need:
                            break
                r.close()
            elif r.status_code == 206:
                with open(out, "ab") as f:
                    for ch in r.iter_content(1 << 16):
                        f.write(ch)
                r.close()
            else:
                raise IOError(f"HTTP {r.status_code}")
            fails = 0
            if done == _size():  # 本块没进展，计一次失败
                fails += 1
                if fails >= tries:
                    return False
        except Exception as e:
            fails += 1
            print(
                f"  块失败({fails}/{tries}): {type(e).__name__} "
                f"{str(e)[:60]} @ {done // 1024 // 1024}MB"
            )
            if fails >= tries:
                return False
            _time.sleep(1)
        # 打印进度（每 16MB 一次）
        if _size() % (16 << 20) < block:
            print(f"  进度 {_size() // 1024 // 1024}/{total // 1024 // 1024}MB")


def download_buffalo():
    from app.infra.config import INSIGHTFACE_DIR

    dst_dir = str(INSIGHTFACE_DIR / "models" / "buffalo_l")
    os.makedirs(dst_dir, exist_ok=True)
    zip_path = str(INSIGHTFACE_DIR / "buffalo_l.zip")
    url = (
        "https://github.com/deepinsight/insightface/"
        "releases/download/v0.7/buffalo_l.zip"
    )
    expected = 270 * 1024 * 1024  # 下限校验（实际约 275MB，以探测 total 为准）

    if os.path.exists(dst_dir) and len(os.listdir(dst_dir)) >= 3:
        print("buffalo_l 已解压，跳过")
        return
    if os.path.exists(zip_path) and os.path.getsize(zip_path) >= expected:
        print("buffalo zip 已完整，跳过下载")
    else:
        for prefix in [
            "https://gh-proxy.com/",
            "https://ghfast.top/",
            "https://ghproxy.net/",
        ]:
            label = prefix
            t = time.time()
            ok = _download_range(prefix + url, zip_path)
            size = os.path.getsize(zip_path) if os.path.exists(zip_path) else 0
            if ok and size >= expected:
                print(
                    f"buffalo_l OK via {label}: {size // 1024 // 1024}MB "
                    f"in {time.time() - t:.0f}s"
                )
                break
            print(f"  {label} 未完成 ({size // 1024 // 1024}MB)，换镜像")
        else:
            raise RuntimeError("所有镜像均未能下载 buffalo_l")

    if os.path.exists(zip_path) and os.path.getsize(zip_path) >= expected:
        import zipfile

        # zip 内文件为平铺结构，按文件名统一解到 buffalo_l/
        with zipfile.ZipFile(zip_path) as z:
            for member in z.namelist():
                name = os.path.basename(member)
                if name.endswith(".onnx"):
                    with z.open(member) as src, open(
                        os.path.join(dst_dir, name), "wb"
                    ) as dst:
                        dst.write(src.read())
        print("解压完成:", os.listdir(dst_dir))
        os.remove(zip_path)


# 2) inswapper (hf-mirror)
def download_inswapper():
    from app.infra.config import INSIGHTFACE_DIR

    ins = str(INSIGHTFACE_DIR / "models" / "inswapper_128.onnx")
    expected = 528 * 1024 * 1024  # 约 528MB
    if os.path.exists(ins) and os.path.getsize(ins) >= expected:
        print("inswapper 已完整，跳过")
        return
    for u in (
        "https://hf-mirror.com/ezioruan/inswapper_128.onnx/"
        "resolve/main/inswapper_128.onnx",
        "https://huggingface.co/ezioruan/inswapper_128.onnx/"
        "resolve/main/inswapper_128.onnx",
    ):
        t = time.time()
        ok = _download_range(u, ins)
        size = os.path.getsize(ins) if os.path.exists(ins) else 0
        if ok and size >= expected:
            print(
                f"inswapper OK: {size // 1024 // 1024}MB in {time.time() - t:.0f}s"
            )
            return
        print(f"  未完成 ({size // 1024 // 1024}MB)，换源")
    raise RuntimeError("inswapper 下载失败")


# 3) LaMa 修补模型（智能擦除的 "AI 生成" 档）
def download_lama():
    from app.engine.lama import MODEL_MIN_BYTES, MODEL_NAME, model_path

    dst = str(model_path())
    expected = MODEL_MIN_BYTES
    if os.path.exists(dst) and os.path.getsize(dst) >= expected:
        print("LaMa 已完整，跳过")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for u in (
        "https://hf-mirror.com/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
    ):
        t = time.time()
        ok = _download_range(u, dst)
        size = os.path.getsize(dst) if os.path.exists(dst) else 0
        if ok and size >= expected:
            print(f"LaMa {MODEL_NAME} OK: {size // 1024 // 1024}MB in {time.time() - t:.0f}s")
            return
        print(f"  未完成 ({size // 1024 // 1024}MB)，换源")
    raise RuntimeError("LaMa 下载失败")


which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("all", "buffalo"):
    download_buffalo()
if which in ("all", "inswapper"):
    download_inswapper()
if which in ("all", "lama"):
    download_lama()
print("ALL_DONE")
