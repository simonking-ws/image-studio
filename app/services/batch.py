"""批量处理：对文件夹内所有图片执行同一算子。

支持断点续传：记录已完成清单，中断后重启跳过。
只支持批量：抠图、换背景、增强、证件照
不支持：换脸（需逐张选源人脸）、换装（太慢）
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..infra.logging_setup import get_logger

log = get_logger("services.batch")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

ProgressFn = Callable[[int, str], None]


def collect_images(folder: str) -> list:
    p = Path(folder)
    if not p.is_dir():
        raise ValueError(f"不是有效目录: {folder}")
    return sorted(
        f for f in p.iterdir()
        if f.suffix.lower() in IMAGE_EXTS and f.is_file()
    )


def run_batch(
    session,
    operator_id: str,
    options: dict,
    progress: ProgressFn,
    should_cancel: Callable[[], bool],
) -> dict:
    """对 session.extra['batch_files'] 列表逐张处理。"""
    from ..core.operator import get_operator
    from .session import Session

    files: list = session.extra.get("batch_files") or []
    if not files:
        raise ValueError("没有待处理的图片列表")

    out_dir = options.get("output_dir") or str(Path(files[0]).parent / "output")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 断点续传清单
    skip = set()
    manifest_path = Path(out_dir) / ".batch_done.json"
    if options.get("resume") and manifest_path.exists():
        try:
            skip = set(json.loads(manifest_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            skip = set()

    op = get_operator(operator_id)
    results = {"done": 0, "skipped": len(skip), "failed": [], "out_dir": out_dir}
    total = len(files)
    manifest: list = []

    for idx, path in enumerate(files):
        if should_cancel():
            break
        if Path(path).name in skip:
            continue

        progress(int(idx / total * 100), f"处理 {Path(path).name} ({idx + 1}/{total})")

        try:
            sub = Session()
            sub.load_image(str(path))
            ctx = sub.ctx

            # 依赖补齐（简化版：只处理 image -> mask 链）
            full_options = {**op.defaults(), **options}
            for dep_id in _deps_for(operator_id, ctx):
                dep_op = get_operator(dep_id)
                ctx = dep_op.run(
                    ctx, dep_op.defaults(), lambda p, s: None, should_cancel
                )

            ctx = op.run(ctx, full_options, lambda p, s: None, should_cancel)

            out_name = Path(path).stem + "_processed.png"
            _save_rgba(Path(out_dir) / out_name, ctx.image)
            manifest.append(Path(path).name)
            results["done"] += 1
        except Exception as exc:
            log.error("批量处理失败 %s: %s", path, exc)
            results["failed"].append({"file": str(path), "error": str(exc)})

        # 每张完成即写清单，支持断点续传
        if manifest:
            try:
                manifest_path.write_text(
                    json.dumps(
                        list(skip | set(manifest)), ensure_ascii=False, indent=1
                    ),
                    encoding="utf-8",
                )
            except OSError as exc:
                log.warning("写入断点清单失败: %s", exc)

    progress(100, f"批量完成: 成功 {results['done']}，失败 {len(results['failed'])}")
    return results


def _deps_for(operator_id: str, ctx) -> list:
    """返回执行该算子前需要补齐的算子 id。"""
    from ..core.dependency import dependency_chain
    from ..core.operator import registered_operators

    for meta in registered_operators():
        if meta.id == operator_id:
            return dependency_chain(ctx, meta)
    return []


def _save_rgba(path: Path, image: Optional[np.ndarray]) -> None:
    if image is None:
        raise ValueError("无图像可保存")
    import cv2

    from ..infra.imgio import imwrite

    bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    if not imwrite(str(path), bgr):
        raise IOError(f"写入失败: {path}")
