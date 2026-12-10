"""任务队列：单推理串行（CPU 并行跑两个模型反而更慢）。

基于 QThread 的工作线程，通过 Qt 信号把进度/结果推回 UI 线程。
UI 主线程绝不碰推理。
"""
from __future__ import annotations

import time
import traceback
from typing import Callable, Optional

from PySide6.QtCore import QObject, QThread, Signal

from ..infra.logging_setup import get_logger

log = get_logger("services.task_queue")


class WorkerSignals(QObject):
    progress = Signal(str, int, str)  # job_id, percent, stage
    finished = Signal(str, object)  # job_id, result
    failed = Signal(str, str)  # job_id, error


class _Worker(QThread):
    def __init__(
        self,
        job_id: str,
        fn: Callable,
        args: tuple,
        signals: WorkerSignals,
        parent=None,
    ):
        super().__init__(parent)
        self.job_id = job_id
        self.fn = fn
        self.args = args
        self.signals = signals
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        try:
            start = time.perf_counter()

            def progress(pct: int, stage: str) -> None:
                if not self._cancelled:
                    self.signals.progress.emit(self.job_id, int(pct), stage)

            result = self.fn(*self.args, _progress=progress, _should_cancel=lambda: self._cancelled)
            elapsed = time.perf_counter() - start

            if self._cancelled:
                log.info("任务已取消: %s", self.job_id)
                self.signals.failed.emit(self.job_id, "已取消")
            else:
                log.info("任务完成: %s (%.2fs)", self.job_id, elapsed)
                self.signals.finished.emit(self.job_id, result)
        except Exception as exc:
            log.error("任务失败: %s\n%s", self.job_id, traceback.format_exc())
            self.signals.failed.emit(self.job_id, str(exc))


class TaskQueue(QObject):
    """串行任务队列。同一时刻只跑一个推理任务。"""

    job_progress = Signal(str, int, str)
    job_finished = Signal(str, object)
    job_failed = Signal(str, str)
    queue_changed = Signal(int)  # 队列长度变化

    def __init__(self, parent=None):
        super().__init__(parent)
        self._signals = WorkerSignals()
        self._signals.progress.connect(self.job_progress)
        self._signals.finished.connect(self._on_finished)
        self._signals.failed.connect(self._on_failed)

        self._pending: list = []  # [(job_id, fn, args)]
        self._current: Optional[_Worker] = None
        self._seq = 0

        self._signals.progress.connect(lambda *a: None)

    @property
    def current_job(self) -> Optional[str]:
        return self._current.job_id if self._current else None

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def submit(self, fn: Callable, *args) -> str:
        """提交任务，返回 job_id。"""
        self._seq += 1
        job_id = f"job-{self._seq}"
        self._pending.append((job_id, fn, args))
        self.queue_changed.emit(self.pending_count + (1 if self._current else 0))
        self._pump()
        return job_id

    def cancel_current(self) -> None:
        if self._current and self._current.isRunning():
            self._current.cancel()

    def cancel_all(self) -> None:
        self.cancel_current()
        self._pending.clear()
        self.queue_changed.emit(0)

    def _pump(self) -> None:
        if self._current is not None and self._current.isRunning():
            return
        if not self._pending:
            return

        job_id, fn, args = self._pending.pop(0)
        worker = _Worker(job_id, fn, args, self._signals, parent=self)
        worker.finished.connect(self._cleanup)
        self._current = worker
        worker.start()
        self.queue_changed.emit(self.pending_count + 1)

    def _cleanup(self) -> None:
        self._current = None
        self.queue_changed.emit(self.pending_count)
        # 继续下一个
        if self._pending:
            self._pump()

    def _on_finished(self, job_id: str, result) -> None:
        self.job_finished.emit(job_id, result)

    def _on_failed(self, job_id: str, error: str) -> None:
        self.job_failed.emit(job_id, error)
