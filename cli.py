"""命令行入口：单图/批量处理，复用同一套服务层。

用法:
    python main.py --input in.png --output out.png --op matting
    python main.py --input in.png --op enhance --params '{"mode":"sharpen","strength":0.8}'
    python main.py --input in.png --op matting --op background_replace --params '{"color":"#438EDB"}'
    python main.py --batch ./photos --op background_replace
"""
from __future__ import annotations

import json
from pathlib import Path

from app.bootstrap import bootstrap


def run_cli(args) -> int:
    bootstrap()

    from app.core.operator import get_operator
    from app.services.batch import collect_images, run_batch
    from app.services.export import export
    from app.services.session import Session

    steps = list(args.op or ["matting"])
    step_opts = _parse_params(getattr(args, "params", None), len(steps))

    # ---- 单图（支持多步流水线）----
    if args.input:
        session = Session()
        session.load_image(args.input)
        print(
            f"输入: {args.input} "
            f"{session.ctx.image.shape[1]}x{session.ctx.image.shape[0]}"
        )

        import time

        start = time.perf_counter()
        for i, op_id in enumerate(steps):
            op = get_operator(op_id)
            print(f"步骤 {i + 1}/{len(steps)}: {op.meta.name} ({op.meta.id})")
            _run_pipeline(session, op_id, step_opts[i])
        elapsed = time.perf_counter() - start
        print(f"完成 ({elapsed:.2f}s)")

        out = args.output or str(
            Path(args.input).with_name(Path(args.input).stem + "_out.png")
        )
        path = export(session.ctx.image, out)
        print(f"输出: {path}")
        return 0

    # ---- 批量（仅支持单个算子）----
    if args.batch:
        if len(steps) > 1:
            print("批量处理仅支持单个 --op（流水线请逐张用 --input）")
            return 1
        op_id = steps[0]
        get_operator(op_id)  # 触发未注册报错
        print(f"算子: {op_id}")

        files = collect_images(args.batch)
        if not files:
            print("文件夹中没有图片")
            return 1
        print(f"发现 {len(files)} 张图片")

        session = Session()
        session.extra["batch_files"] = [str(f) for f in files]

        params = dict(step_opts[0])
        params.setdefault("resume", True)  # 默认断点续传
        result = run_batch(
            session, op_id, params, lambda p, s: print(f"  [{p:3d}%] {s}"),
            lambda: False,
        )
        print(
            f"\n完成: 成功 {result['done']}, 跳过 {result['skipped']}, "
            f"失败 {len(result['failed'])}"
        )
        print(f"输出目录: {result['out_dir']}")
        for f in result["failed"]:
            print(f"  失败: {f['file']} -> {f['error']}")
        return 0 if not result["failed"] else 2

    print("请指定 --input 或 --batch（或用 --api 启动 HTTP 服务）")
    return 1


def _parse_params(raw: str | None, step_count: int) -> list:
    """解析 --params JSON。

    - None      -> 每步都用默认值
    - 对象      -> 各步共用（执行时按算子参数表过滤）
    - 数组      -> 与步骤一一对应
    """
    if not raw:
        return [{} for _ in range(step_count)]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--params 不是合法 JSON: {exc}")

    if isinstance(data, dict):
        return [dict(data) for _ in range(step_count)]
    if isinstance(data, list):
        if len(data) != step_count:
            raise SystemExit(
                f"--params 数组长度 {len(data)} 与步骤数 {step_count} 不一致"
            )
        for item in data:
            if not isinstance(item, dict):
                raise SystemExit("--params 数组元素应为对象")
        return [dict(item) for item in data]
    raise SystemExit("--params 应为 JSON 对象或数组")


def _run_pipeline(session, op_id: str, options: dict | None = None) -> dict:
    """CLI 版流水线：同步执行，带控制台进度（依赖自动补齐）。"""
    from app.core.dependency import dependency_chain, missing_inputs
    from app.core.operator import get_operator as _get

    ctx = session.ctx
    op = _get(op_id)
    meta = op.meta
    # 只保留该算子声明过的参数
    known = {p.name for p in op.params()}
    given = {k: v for k, v in (options or {}).items() if k in known}

    def progress(pct: int, stage: str) -> None:
        print(f"  [{pct:3d}%] {stage}")

    # 依赖补齐
    if missing_inputs(ctx, meta):
        for dep_id in dependency_chain(ctx, meta):
            dep_op = _get(dep_id)
            print(f"  补齐依赖: {dep_op.meta.name}")
            ctx = dep_op.run(ctx, dep_op.defaults(), progress, lambda: False)

    full = {**op.defaults(), **given}
    err = op.validate(full)
    if err:
        raise SystemExit(f"参数错误 ({op_id}): {err}")

    ctx = op.run(ctx, full, progress, lambda: False)
    session.ctx = ctx
    return {"operator": op_id}
