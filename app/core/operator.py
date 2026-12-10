"""插件化算子机制。

新增功能 = 新增一个文件 + 一个 @register_operator，主窗口零改动。

每个算子声明:
  - id / name / group      : 标识与分组（用于左侧导航）
  - inputs / outputs       : 依赖与产出的 ImageCtx 字段
  - params                 : 参数 schema（UI 据此自动生成面板）
  - run()                  : 实际处理逻辑（纯函数式，不碰 UI）

服务层根据 inputs 自动补齐依赖：换背景声明依赖 mask，
若 ctx 中没有 mask 就先触发抠图算子。
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .context import ImageCtx

# progress 回调: (0~100, 阶段描述)
ProgressFn = Callable[[int, str], None]


# --------------------------------------------------------------------------
# 参数 schema —— UI 据此自动生成控件，算子本身完全不依赖 Qt
# --------------------------------------------------------------------------
@dataclass
class ParamSpec:
    name: str
    label: str
    type: str  # int | float | bool | choice | color | str
    default: Any
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[list] = None  # [(value, label), ...]
    help: str = ""
    visible_when: Optional[dict] = None  # {"param": value} 时才显示


@dataclass
class OperatorMeta:
    id: str
    name: str
    group: str  # 导航分组：抠图 / 换背景 / 换脸 / 换装 / 增强 / 证件照
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    description: str = ""
    slow: bool = False  # True 表示耗时任务，走后台队列


class Operator(abc.ABC):
    """算子基类。子类只需实现 params() 与 run()。"""

    meta: OperatorMeta

    @abc.abstractmethod
    def params(self) -> list:
        """返回 ParamSpec 列表。"""
        raise NotImplementedError

    @abc.abstractmethod
    def run(
        self,
        ctx: ImageCtx,
        options: dict,
        progress: ProgressFn,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> ImageCtx:
        """执行处理，返回更新后的 ctx（可原地修改后返回）。"""
        raise NotImplementedError

    # ---- 可选钩子 ----
    def preview_fast(self, ctx: ImageCtx, options: dict) -> Optional[ImageCtx]:
        """快速预览（换装快速档用），默认不实现。"""
        return None

    def validate(self, options: dict) -> Optional[str]:
        """参数校验，返回错误信息或 None。"""
        return None

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params()}


# --------------------------------------------------------------------------
# 注册表
# --------------------------------------------------------------------------
_REGISTRY: dict = {}


def register(cls: type) -> type:
    """类装饰器：注册算子。meta 必须是类属性。"""
    meta = getattr(cls, "meta", None)
    if meta is None or not isinstance(meta, OperatorMeta):
        raise TypeError(f"{cls.__name__} 缺少 meta: OperatorMeta 类属性")
    if meta.id in _REGISTRY:
        raise ValueError(f"算子 id 重复: {meta.id}")
    if not issubclass(cls, Operator):
        raise TypeError(f"{cls.__name__} 必须继承 Operator")
    _REGISTRY[meta.id] = cls
    return cls


def get_operator(op_id: str) -> Operator:
    """获取算子实例（每次新建，无状态）。"""
    if op_id not in _REGISTRY:
        raise KeyError(f"未注册的算子: {op_id}")
    return _REGISTRY[op_id]()


def registered_operators() -> list:
    """返回所有已注册算子的 meta，按注册顺序。"""
    return [cls.meta for cls in _REGISTRY.values()]


def operators_by_group() -> dict:
    """按 group 分组，用于左侧导航。"""
    groups: dict = {}
    for meta in registered_operators():
        groups.setdefault(meta.group, []).append(meta)
    return groups


def load_all_plugins() -> None:
    """导入所有算子模块，触发 @register。"""
    from .. import operators  # noqa: F401  确保包被导入
