"""算子依赖解析。

根据算子声明的 inputs，检查 ctx 中缺失哪些字段，
再查找能产出该字段的算子，递归补齐（拓扑序）。

例：换背景 inputs=[image, mask]，ctx 无 mask
    → 找到抠图算子 outputs 含 mask → 先跑抠图
"""
from __future__ import annotations

from typing import Optional

from .context import ImageCtx
from .operator import OperatorMeta

# 字段 -> 能产出该字段的算子 id（多个时取第一个注册的）
_PRODUCERS: Optional[dict] = None

# 根字段：由用户导入提供，不为其寻找生产者。
# （image 虽被部分算子声明为 outputs，但那表示"就地修改"，
#   若为其找生产者会与自身 inputs 形成自环）
ROOT_FIELDS = {"image"}


def _build_producer_map() -> dict:
    global _PRODUCERS
    if _PRODUCERS is None:
        from .operator import registered_operators

        producers: dict = {}
        for meta in registered_operators():
            for field_name in meta.outputs:
                producers.setdefault(field_name, []).append(meta.id)
        _PRODUCERS = producers
    return _PRODUCERS


def invalidate_cache() -> None:
    global _PRODUCERS
    _PRODUCERS = None


def dependency_chain(ctx: ImageCtx, meta: OperatorMeta) -> list:
    """计算需要补齐的算子执行序列（含 meta.id 自身的依赖，不含自身）。"""
    producers = _build_producer_map()
    chain: list = []
    visited: set = set()

    def visit(field_name: str, stack: tuple) -> None:
        if ctx.has(field_name):
            return
        if field_name in ROOT_FIELDS:
            # 根字段由用户导入提供，无生产者；缺失时由服务层报错
            return
        if field_name in stack:
            raise RuntimeError(f"算子依赖成环: {' -> '.join(stack + (field_name,))}")
        for op_id in producers.get(field_name, []):
            if op_id in visited:
                continue
            dep_meta = _meta_of(op_id)
            # 先补齐这个算子自己的依赖
            for dep_field in dep_meta.inputs:
                visit(dep_field, stack + (field_name,))
            if op_id not in visited:
                visited.add(op_id)
                chain.append(op_id)
            break  # 只取第一个可用生产者

    for input_field in meta.inputs:
        visit(input_field, ())
    return chain


def _meta_of(op_id: str) -> OperatorMeta:
    from .operator import registered_operators

    for meta in registered_operators():
        if meta.id == op_id:
            return meta
    raise KeyError(op_id)


def missing_inputs(ctx: ImageCtx, meta: OperatorMeta) -> list:
    """返回 meta 依赖但 ctx 中缺失的字段名。"""
    return [f for f in meta.inputs if not ctx.has(f)]
