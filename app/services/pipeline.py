"""流水线编排：算子依赖补齐 + 执行 + 撤销。

核心逻辑：
  1. 用户选一个算子执行
  2. 检查它的 inputs，缺失的字段自动找生产者算子先跑（拓扑序）
  3. 执行前 push_undo，失败则回滚
  4. 进度通过回调推给 UI
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from ..core.dependency import dependency_chain, missing_inputs
from ..core.operator import OperatorMeta, get_operator, registered_operators
from ..infra.logging_setup import get_logger
from .session import Session
from .task_queue import TaskQueue

log = get_logger("services.pipeline")

ProgressFn = Callable[[int, str], None]


class Pipeline:
    """编排算子执行。同步实现，由 TaskQueue 在工作线程里调用。"""

    def __init__(self, session: Session, queue: TaskQueue) -> None:
        self.session = session
        self.queue = queue

    # ------------------------------------------------------------------
    def run(
        self,
        operator_id: str,
        options: Optional[dict] = None,
        _progress: Optional[ProgressFn] = None,
        _should_cancel: Optional[Callable[[], bool]] = None,
    ) -> dict:
        """执行算子（含依赖补齐）。返回结果摘要，供 UI 刷新。"""
        progress = _progress or (lambda p, s: None)
        should_cancel = _should_cancel or (lambda: False)

        ctx = self.session.ctx
        if ctx.image is None:
            raise ValueError("请先打开一张图片")

        meta = _find_meta(operator_id)
        options = options or {}
        # 用算子默认值补全未设置的参数
        op = get_operator(operator_id)
        full_options = {**op.defaults(), **options}

        err = op.validate(full_options)
        if err:
            raise ValueError(err)

        # ---- 1. 依赖补齐 ----
        missing = missing_inputs(ctx, meta)
        if missing:
            chain = dependency_chain(ctx, meta)
            total_steps = len(chain) + 1
            for idx, dep_id in enumerate(chain):
                if should_cancel():
                    return {"cancelled": True}
                progress(
                    int(idx / total_steps * 60),
                    f"准备依赖: {_find_meta(dep_id).name}",
                )
                self._run_single(dep_id, {}, progress, should_cancel)
                ctx = self.session.ctx
                if should_cancel():
                    return {"cancelled": True}

        if missing_inputs(ctx, meta):
            still = missing_inputs(ctx, meta)
            raise RuntimeError(f"无法补齐依赖字段: {still}")

        # ---- 2. 执行主算子 ----
        def sub_progress(pct: int, stage: str) -> None:
            base = int(len(chain) / total_steps * 60) if missing else 0
            span = 100 - base
            progress(base + int(pct / 100 * span), stage)

        return self._run_single(operator_id, full_options, sub_progress, should_cancel)

    # ------------------------------------------------------------------
    def _run_single(
        self,
        operator_id: str,
        options: dict,
        progress: ProgressFn,
        should_cancel: Callable[[], bool],
    ) -> dict:
        op = get_operator(operator_id)
        session = self.session
        before = session.ctx.snapshot()

        start = time.perf_counter()
        try:
            progress(0, f"执行 {op.meta.name}")
            new_ctx = op.run(session.ctx, options, progress, should_cancel)
            elapsed = time.perf_counter() - start

            if should_cancel():
                session.ctx = before
                return {"cancelled": True}

            # 算子可能返回新 ctx，也可能原地修改
            if new_ctx is not None and new_ctx is not session.ctx:
                session.ctx = new_ctx

            session._undo.append(before)  # 记录撤销点
            if len(session._undo) > session._max_depth:
                session._undo.pop(0)
            session._redo.clear()

            # 只有 mask 产出、没有改写 image 的算子（抠图 / 手动修正），
            # 结果预览要按 mask 变透明，让画布棋盘格透出来
            session.ctx.extra["preview_cutout"] = (
                "mask" in op.meta.outputs and "image" not in op.meta.outputs
            )

            progress(100, f"{op.meta.name} 完成")
            log.info("算子执行: %s (%.2fs)", operator_id, elapsed)
            return {"operator": operator_id, "elapsed": elapsed}
        except Exception:
            # 失败回滚，保持上下文一致
            session.ctx = before
            raise

    # ------------------------------------------------------------------
    def run_batch(
        self,
        operator_id: str,
        options: Optional[dict] = None,
        _progress: Optional[ProgressFn] = None,
        _should_cancel: Optional[Callable[[], bool]] = None,
    ) -> dict:
        """批量处理：对 session 中排队的所有图片执行同一算子。"""
        from .batch import run_batch

        return run_batch(
            self.session,
            operator_id,
            options or {},
            _progress or (lambda p, s: None),
            _should_cancel or (lambda: False),
        )


def _find_meta(operator_id: str) -> OperatorMeta:
    for meta in registered_operators():
        if meta.id == operator_id:
            return meta
    raise KeyError(f"未注册的算子: {operator_id}")
