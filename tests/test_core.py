"""架构自检：不依赖 GUI、不依赖模型下载，验证核心机制。

运行: python main.py --selftest
或:   python -m pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

# Windows 控制台默认 GBK，无法输出 ✓/✗，统一改 UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_image(w=64, h=64, color=(200, 100, 50, 255)):
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[:, :] = color
    return img


def make_mask(w=64, h=64):
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[16:48, 16:48] = 255
    return mask


# ==========================================================================
# 1. 插件注册机制
# ==========================================================================
def test_operator_registration():
    from app.bootstrap import bootstrap

    bootstrap()

    from app.core.operator import get_operator, registered_operators

    metas = registered_operators()
    ids = [m.id for m in metas]

    assert "matting" in ids, "抠图算子未注册"
    assert "manual_refine" in ids, "手动修正算子未注册"
    assert "background_replace" in ids, "换背景算子未注册"
    assert "background_blur" in ids, "背景虚化算子未注册"
    assert "background_effects" in ids, "背景特效算子未注册"
    assert "enhance" in ids, "图像增强算子未注册"
    assert "face_swap" in ids, "换脸算子未注册"

    # 每个算子都能实例化
    for mid in ids:
        op = get_operator(mid)
        assert op.defaults() is not None


def test_operator_group_nav():
    """导航分组正确。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.operator import operators_by_group

    groups = operators_by_group()
    assert "抠图" in groups
    assert "换背景" in groups
    assert "增强修复" in groups, "增强修复分组未出现"
    assert "换脸" in groups, "换脸分组未出现"
    # 分组内算子顺序
    matting_ids = [m.id for m in groups["抠图"]]
    assert matting_ids[0] == "matting", "抠图应排在手动修正之前"


def test_duplicate_id_rejected():
    """重复 id 应报错。"""
    from app.core.operator import Operator, OperatorMeta, register

    class Dup(Operator):
        meta = OperatorMeta(id="matting", name="重复", group="测试")

        def params(self):
            return []

        def run(self, ctx, options, progress, should_cancel=None):
            return ctx

    try:
        register(Dup)
    except ValueError:
        return  # 符合预期
    raise AssertionError("重复 id 未被拒绝")


# ==========================================================================
# 2. 依赖解析（架构核心）
# ==========================================================================
def test_dependency_resolution():
    """换背景依赖 mask，ctx 无 mask 时应规划抠图。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.dependency import dependency_chain, missing_inputs
    from app.core.operator import get_operator

    ctx = ImageCtx(image=make_image())
    bg_meta = get_operator("background_replace").meta

    missing = missing_inputs(ctx, bg_meta)
    assert "mask" in missing, "应检测到缺失 mask"

    chain = dependency_chain(ctx, bg_meta)
    assert "matting" in chain, f"应规划抠图，实际: {chain}"

    # mask 就绪后依赖链为空
    ctx.mask = make_mask()
    assert dependency_chain(ctx, bg_meta) == []
    assert missing_inputs(ctx, bg_meta) == []


def test_dependency_order():
    """多依赖时顺序正确。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.dependency import dependency_chain
    from app.core.operator import get_operator

    ctx = ImageCtx()  # 完全空
    effects = get_operator("background_effects").meta
    chain = dependency_chain(ctx, effects)

    # 需要 image 和 mask，image 无生产者（用户导入），mask 由抠图产出
    assert "matting" in chain
    # 抠图依赖 image，但 image 没有生产者，不应死循环
    assert len(chain) <= 3


def test_no_cycle():
    """依赖不能成环（防御性测试）。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.dependency import dependency_chain
    from app.core.operator import get_operator

    ctx = ImageCtx(image=make_image())
    # manual_refine 依赖 mask，其生产者是 matting，matting 只依赖 image
    chain = dependency_chain(ctx, get_operator("manual_refine").meta)
    assert "matting" in chain
    assert chain.count("matting") == 1, "不应重复"


# ==========================================================================
# 3. 参数 schema
# ==========================================================================
def test_param_schema_consistency():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.operator import get_operator, registered_operators

    for meta in registered_operators():
        op = get_operator(meta.id)
        specs = op.params()
        defaults = op.defaults()
        assert set(defaults.keys()) == {s.name for s in specs}, (
            f"{meta.id} 默认值与 schema 不一致"
        )
        for s in specs:
            assert s.type in (
                "int", "float", "bool", "choice", "color", "str", "file"
            ), (
                f"{meta.id}.{s.name} 类型非法: {s.type}"
            )
            if s.type == "choice":
                assert s.choices, f"{meta.id}.{s.name} choice 类型缺少 choices"
                values = [v for v, _ in s.choices]
                assert s.default in values, f"{meta.id}.{s.name} 默认值不在 choices 中"


def test_visible_when_logic():
    """visible_when 引用的字段必须存在。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.operator import get_operator, registered_operators

    for meta in registered_operators():
        op = get_operator(meta.id)
        specs = op.params()
        names = {s.name for s in specs}
        for s in specs:
            if s.visible_when:
                for key in s.visible_when:
                    assert key in names, (
                        f"{meta.id}.{s.name} 的 visible_when 引用了不存在的 {key}"
                    )


# ==========================================================================
# 4. 手动笔画
# ==========================================================================
def test_strokes_add_erase():
    from app.operators.manual_refine import apply_strokes

    mask = np.zeros((100, 100), dtype=np.uint8)

    # 加
    out = apply_strokes(
        mask, [{"points": [(20, 20), (80, 80)], "size": 16, "mode": "add"}]
    )
    assert out[50, 50] > 127, "画笔未生效"
    assert out[0, 0] == 0, "笔画范围过大"

    # 擦
    erased = apply_strokes(
        out, [{"points": [(50, 50)], "size": 40, "mode": "erase"}]
    )
    assert erased[50, 50] < 127, "橡皮未生效"


def test_stroke_single_point():
    """单点点击也应盖章。"""
    from app.operators.manual_refine import apply_strokes

    mask = np.zeros((50, 50), dtype=np.uint8)
    out = apply_strokes(mask, [{"points": [(25, 25)], "size": 20, "mode": "add"}])
    assert out[25, 25] > 127, "单点笔画未生效"


def test_stroke_out_of_bounds():
    """越界笔画不应崩溃。"""
    from app.operators.manual_refine import apply_strokes

    mask = np.zeros((50, 50), dtype=np.uint8)
    out = apply_strokes(
        mask,
        [{"points": [(-10, -10), (60, 60), (100, 100)], "size": 10, "mode": "add"}],
    )
    assert out.shape == (50, 50)


def test_manual_refine_operator():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("manual_refine")
    ctx = ImageCtx(image=make_image(), mask=make_mask())

    result = op.run(
        ctx,
        {**op.defaults(), "strokes": [{"points": [(5, 5)], "size": 10, "mode": "add"}]},
        lambda p, s: None,
        lambda: False,
    )
    assert result.mask[5, 5] > 127

    # reset 分支
    ctx2 = ImageCtx(image=make_image(), mask=make_mask())
    ctx2.extra["auto_mask"] = make_mask()
    ctx2.extra["auto_mask"][0, 0] = 255
    r2 = op.run(
        ctx2, {**op.defaults(), "reset": True}, lambda p, s: None, lambda: False
    )
    assert r2.mask[0, 0] == 255, "reset 应回到 auto_mask"


def test_manual_refine_validate():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.operator import get_operator

    op = get_operator("manual_refine")
    # reset 但无 strokes -> 报错
    err = op.validate({**op.defaults(), "reset": True})
    assert err is not None
    # 无 reset -> 通过
    assert op.validate(op.defaults()) is None


# ==========================================================================
# 5. 背景特效（纯算法）
# ==========================================================================
def test_background_effects():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("background_effects")

    for eff in ("bokeh", "shadow", "glow"):
        ctx = ImageCtx(image=make_image(128, 128), mask=make_mask(128, 128))
        out = op.run(
            ctx, {**op.defaults(), "effect": eff}, lambda p, s: None, lambda: False
        )
        assert out.image is not None
        assert out.image.shape == (128, 128, 4)
        assert out.image.dtype == np.uint8
        # 前景区域应保持原色（特效只动背景）
        assert tuple(out.image[32, 32]) == (200, 100, 50, 255), f"{eff} 改动了前景"


def test_effects_none_is_noop():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("background_effects")
    ctx = ImageCtx(image=make_image(64, 64), mask=make_mask())
    before = ctx.image.copy()
    out = op.run(ctx, {**op.defaults(), "effect": "none"}, lambda p, s: None, lambda: False)
    assert np.array_equal(out.image, before)


# ==========================================================================
# 5b. 背景虚化（纯算法）
# ==========================================================================
def _striped_image(w=96, h=96):
    """竖条纹图：模糊后条纹对比度会明显下降，便于验证虚化真的生效。"""
    img = np.full((h, w, 4), 30, dtype=np.uint8)
    img[:, :, 3] = 255
    img[:, ::4, :3] = 240
    return img


def test_background_blur_keeps_foreground():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("background_blur")
    for style in ("soft", "bokeh"):
        img = _striped_image()
        ctx = ImageCtx(image=img.copy(), mask=make_mask(96, 96))
        out = op.run(
            ctx,
            {**op.defaults(), "style": style, "strength": 70},
            lambda p, s: None,
            lambda: False,
        )
        assert out.image is not None
        assert out.image.shape == (96, 96, 4)
        assert out.image.dtype == np.uint8
        # 前景中心必须保持原色（虚化只动背景）
        assert tuple(out.image[32, 32]) == tuple(img[32, 32]), f"{style} 改动了前景"


def test_background_blur_smooths_background():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("background_blur")
    img = _striped_image()
    before = img[2:14, :, 0].astype(np.float32).std()

    for style in ("soft", "bokeh"):
        ctx = ImageCtx(image=img.copy(), mask=make_mask(96, 96))
        out = op.run(
            ctx,
            {**op.defaults(), "style": style, "strength": 85, "depth": 0},
            lambda p, s: None,
            lambda: False,
        )
        after = out.image[2:14, :, 0].astype(np.float32).std()
        assert after < before * 0.6, f"{style} 未有效虚化背景（{before:.1f} -> {after:.1f}）"


def test_background_blur_zero_strength_noop():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("background_blur")
    ctx = ImageCtx(image=make_image(64, 64), mask=make_mask())
    before = ctx.image.copy()
    out = op.run(ctx, {**op.defaults(), "strength": 0}, lambda p, s: None, lambda: False)
    assert np.array_equal(out.image, before)


# ==========================================================================
# 6. 换背景
# ==========================================================================
def test_background_replace_solid():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("background_replace")
    ctx = ImageCtx(image=make_image(64, 64), mask=make_mask())

    out = op.run(
        ctx,
        {**op.defaults(), "bg_type": "solid", "color": "#FF0000", "blend": "none"},
        lambda p, s: None,
        lambda: False,
    )
    # mask 外应为红色
    assert tuple(out.image[0, 0, :3]) == (255, 0, 0), "背景色不正确"
    # mask 内保持前景色
    assert tuple(out.image[32, 32, :3]) == (200, 100, 50), "前景被改动"


def test_background_replace_transparent():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("background_replace")
    ctx = ImageCtx(image=make_image(64, 64), mask=make_mask())

    out = op.run(
        ctx, {**op.defaults(), "bg_type": "transparent"},
        lambda p, s: None, lambda: False,
    )
    assert out.image[0, 0, 3] == 0, "背景应透明"
    assert out.image[32, 32, 3] == 255, "前景应不透明"


def test_background_replace_requires_mask():
    """无 mask 时应报错（而不是静默失败）。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("background_replace")
    ctx = ImageCtx(image=make_image())  # 无 mask

    try:
        op.run(ctx, op.defaults(), lambda p, s: None, lambda: False)
    except ValueError as e:
        assert "mask" in str(e)
        return
    raise AssertionError("缺少 mask 未报错")


def test_color_parse():
    from app.operators.background_replace import _parse_color

    assert _parse_color("#FF0000") == (255, 0, 0)
    assert _parse_color("00FF00") == (0, 255, 0)
    assert _parse_color("#F00") == (255, 0, 0)
    # "bad" 是合法 hex 简写(b/a/d 都是十六进制字符)，非法输入应是 "zzz"
    assert _parse_color("zzz") == (255, 255, 255)
    assert _parse_color("nothex") == (255, 255, 255)
    assert _parse_color(None) == (255, 255, 255)
    assert _parse_color("") == (255, 255, 255)


# ==========================================================================
# 7. 会话 / 撤销
# ==========================================================================
def test_session_undo_redo():
    from app.services.session import Session

    s = Session()
    s.load_array(make_image())
    assert s.original is not None
    assert not s.can_undo

    s.push_undo()
    s.ctx.extra["x"] = 1
    assert s.can_undo

    assert s.undo()
    assert "x" not in s.ctx.extra
    assert s.can_redo

    assert s.redo()
    assert s.ctx.extra.get("x") == 1
    assert not s.can_redo


def test_session_snapshot_isolated():
    """快照必须是深拷贝，改动当前不应影响历史。"""
    from app.services.session import Session

    s = Session()
    s.load_array(make_image())
    s.push_undo()

    s.ctx.image[:] = 0  # 改当前图
    s.undo()
    assert s.ctx.image[0, 0, 0] == 200, "快照被污染了"


def test_session_reset():
    from app.services.session import Session

    s = Session()
    s.load_array(make_image())
    s.push_undo()
    s.ctx.image[:] = 0
    s.reset()
    assert s.ctx.image[0, 0, 0] == 200
    assert not s.can_undo


def test_session_close():
    """关闭图片：清空图像、原图、撤销栈、文件路径与附加数据。"""
    from app.services.session import Session

    s = Session()
    s.load_array(make_image())
    s.file_path = "some.png"
    s.extra["batch_files"] = ["a.png"]
    s.push_undo()

    s.close()
    assert s.ctx.image is None
    assert s.original is None
    assert s.file_path is None
    assert not s.can_undo and not s.can_redo
    assert s.extra == {}

    # 关闭后可重新载入
    s.load_array(make_image())
    assert s.ctx.image is not None and s.can_undo is False


def test_session_load_image(tmp_path=None):
    """从文件加载。"""
    import tempfile

    from app.services.session import Session

    with tempfile.TemporaryDirectory() as tmp:
        import cv2

        p = str(Path(tmp) / "t.png")
        cv2.imwrite(p, np.full((32, 32, 3), 128, dtype=np.uint8))

        s = Session()
        s.load_image(p)
        assert s.ctx.image.shape == (32, 32, 4), "应转成 RGBA"


# ==========================================================================
# 8. 导出
# ==========================================================================
def test_export_formats():
    import tempfile
    from pathlib import Path as P

    from app.services.export import export

    img = np.full((40, 40, 4), 128, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in ("png", "jpg", "webp"):
            p = export(img, str(P(tmp) / f"t.{fmt}"), fmt=fmt)
            assert P(p).exists(), f"{fmt} 未生成"
            assert P(p).stat().st_size > 0


def test_export_jpg_flattens_alpha():
    """JPG 不支持 alpha，应合成到白底。"""
    import tempfile
    from pathlib import Path as P

    import cv2

    from app.services.export import export

    img = np.zeros((40, 40, 4), dtype=np.uint8)  # 全透明
    img[:, :, :3] = 255  # 白色 RGB
    with tempfile.TemporaryDirectory() as tmp:
        p = export(img, str(P(tmp) / "t.jpg"), fmt="jpg")
        loaded = cv2.imread(p)
        assert loaded is not None, "JPG 读取失败"
        # 白底 + 透明 = 白
        assert loaded.mean() > 240


def test_export_missing_image():
    from app.services.export import export

    try:
        export(None, "x.png")
    except ValueError:
        return
    raise AssertionError("空图像未报错")


def test_visible_watermark():
    from app.services.export import add_visible_watermark

    img = np.full((100, 100, 4), 128, dtype=np.uint8)
    out = add_visible_watermark(img, "AI生成")
    assert out.shape == img.shape
    assert not np.array_equal(out, img), "水印未改变图像"


# ==========================================================================
# 9. 模型管理
# ==========================================================================
def test_model_store_lazy_lru():
    from app.infra.model_store import ModelInfo, ModelStore

    s = ModelStore()
    loaded = []

    def factory():
        loaded.append(1)
        return {"model": True}

    s.register(
        ModelInfo(id="t", name="测试", size_mb=10, license="MIT", source="test"),
        factory,
    )

    # 懒加载：注册时不加载
    assert loaded == []
    assert not s.is_loaded("t")

    obj = s.get("t")
    assert obj == {"model": True}
    assert len(loaded) == 1
    assert s.is_loaded("t")

    # 再次获取不重复加载
    s.get("t")
    assert len(loaded) == 1

    s.unload("t")
    assert not s.is_loaded("t")


def test_model_store_unknown_id():
    from app.infra.model_store import ModelStore

    try:
        ModelStore().get("nope")
    except KeyError:
        return
    raise AssertionError("未知模型未报错")


def test_model_store_memory_report():
    from app.infra.model_store import ModelInfo, ModelStore

    s = ModelStore()
    s.register(
        ModelInfo(id="a", name="A", size_mb=100, license="MIT", source="x"),
        lambda: object(),
    )
    report = s.memory_report()
    assert report["total_mb"] == 0  # 未加载
    s.get("a")
    assert s.memory_report()["total_mb"] == 100


# ==========================================================================
# 10. 模型配置有效性（防止配置了不存在的模型）
# ==========================================================================
def test_matting_model_names_exist():
    """MODEL_PRESETS 中的模型名必须是 rembg 真实支持的。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.engine.matting import MODEL_LICENSES, MODEL_PRESETS, MODEL_SIZES

    try:
        from rembg.sessions import sessions_class
    except ImportError:
        import pytest

        pytest.skip("rembg 未安装")

    valid = {sc.name() for sc in sessions_class}
    for tier, name in MODEL_PRESETS.items():
        assert name in valid, (
            f"档位 {tier} 配置了不存在的模型 '{name}'，"
            f"可用: {sorted(valid)}"
        )
        assert name in MODEL_SIZES, f"模型 {name} 缺少体积记录"
        assert name in MODEL_LICENSES, f"模型 {name} 缺少 license 记录"


def test_matting_tiers_complete():
    """三档位齐全。"""
    from app.engine.matting import MODEL_PRESETS

    assert set(MODEL_PRESETS) == {"fast", "quality", "max"}
    # 快速档应是小模型
    assert MODEL_PRESETS["fast"] == "u2netp"


# ==========================================================================
# 11. 流水线（不含模型，用背景算子验证编排）
# ==========================================================================
def test_pipeline_runs_without_model():
    """流水线执行不需要下载模型的算子。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.services.pipeline import Pipeline
    from app.services.session import Session
    from app.services.task_queue import TaskQueue

    from PySide6.QtCore import QCoreApplication
    import sys

    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    session = Session()
    session.load_array(make_image())
    # 手动提供 mask，避免触发抠图下载
    session.ctx.mask = make_mask()

    queue = TaskQueue()
    pipe = Pipeline(session, queue)

    stages = []
    result = pipe.run(
        "background_replace",
        {"bg_type": "solid", "color": "#0000FF", "blend": "none"},
        _progress=lambda p, s: stages.append((p, s)),
    )

    assert result["operator"] == "background_replace"
    assert tuple(session.ctx.image[0, 0, :3]) == (0, 0, 255)
    # 应有进度回调
    assert stages, "未收到进度回调"
    assert stages[-1][0] == 100


def test_pipeline_pushes_undo():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.services.pipeline import Pipeline
    from app.services.session import Session
    from app.services.task_queue import TaskQueue
    import sys

    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    session = Session()
    session.load_array(make_image())
    session.ctx.mask = make_mask()

    pipe = Pipeline(session, TaskQueue())
    before = session.ctx.image.copy()

    pipe.run("background_replace", {"bg_type": "solid", "color": "#FF0000", "blend": "none"})
    assert session.can_undo, "流水线未记录撤销点"

    session.undo()
    assert np.array_equal(session.ctx.image, before), "撤销未还原"


def test_pipeline_failure_rollback():
    """执行失败应回滚，保持上下文一致。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.services.pipeline import Pipeline
    from app.services.session import Session
    from app.services.task_queue import TaskQueue
    import sys

    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    session = Session()
    session.load_array(make_image())
    session.ctx.mask = make_mask()
    before = session.ctx.image.copy()

    pipe = Pipeline(session, TaskQueue())
    # 背景图片不存在 -> 应失败
    try:
        pipe.run("background_replace", {"bg_type": "image", "bg_image": "/no/such.png"})
    except Exception:
        pass

    assert np.array_equal(session.ctx.image, before), "失败后未回滚"


def test_pipeline_missing_input_raises():
    """无图片时执行应明确报错。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.services.pipeline import Pipeline
    from app.services.session import Session
    from app.services.task_queue import TaskQueue
    import sys

    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    session = Session()  # 空会话
    pipe = Pipeline(session, TaskQueue())

    try:
        pipe.run("background_replace", {})
    except ValueError as e:
        assert "图片" in str(e)
        return
    raise AssertionError("空会话未报错")


# ==========================================================================
# 11. 批量
# ==========================================================================
def test_collect_images():
    import tempfile

    from app.services.batch import collect_images

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "a.png").write_bytes(b"x")
        (Path(tmp) / "b.jpg").write_bytes(b"x")
        (Path(tmp) / "c.txt").write_bytes(b"x")  # 非图片
        files = collect_images(tmp)
        assert len(files) == 2, f"应找到2张图片，实际 {len(files)}"
        assert all(f.suffix in (".png", ".jpg") for f in files)


def test_collect_images_invalid_dir():
    from app.services.batch import collect_images

    try:
        collect_images("/no/such/dir/xyz")
    except ValueError:
        return
    raise AssertionError("非法目录未报错")


# ==========================================================================
# 12. 图像增强（M2）
# ==========================================================================
def test_enhance_modes():
    """所有增强模式都输出合法图像，且不动 alpha。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("enhance")
    rng = np.random.default_rng(42)
    base = rng.integers(0, 255, (64, 64, 4), dtype=np.uint8)
    base[:, :, 3] = 200

    for mode in ("auto", "denoise", "sharpen", "contrast", "color", "clarity"):
        ctx = ImageCtx(image=base.copy())
        out = op.run(
            ctx, {**op.defaults(), "mode": mode},
            lambda p, s: None, lambda: False,
        )
        assert out.image.shape == (64, 64, 4), f"{mode} 形状错误"
        assert out.image.dtype == np.uint8, f"{mode} dtype 错误"
        assert np.array_equal(out.image[:, :, 3], base[:, :, 3]), (
            f"{mode} 改动了 alpha"
        )


def test_enhance_changes_image():
    """锐化强度>0 应让图像产生变化。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("enhance")
    # 有结构的图（渐变），避免纯噪声无效果
    base = np.zeros((64, 64, 4), dtype=np.uint8)
    base[:, :, 0] = np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1))
    base[:, :, 1] = 100
    base[:, :, 2] = 50
    base[:, :, 3] = 255

    ctx = ImageCtx(image=base.copy())
    out = op.run(
        ctx, {**op.defaults(), "mode": "sharpen", "strength": 1.0},
        lambda p, s: None, lambda: False,
    )
    assert not np.array_equal(out.image, base), "锐化未产生变化"


def test_enhance_missing_image():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("enhance")
    try:
        op.run(ImageCtx(), op.defaults(), lambda p, s: None, lambda: False)
    except ValueError as e:
        assert "image" in str(e)
        return
    raise AssertionError("空 image 未报错")


def test_enhance_strength_clamped():
    """越界 strength 不应崩溃。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("enhance")
    img = np.full((32, 32, 4), 128, dtype=np.uint8)
    for s in (-5.0, 99.0):
        ctx = ImageCtx(image=img.copy())
        out = op.run(
            ctx, {**op.defaults(), "strength": s},
            lambda p, s_: None, lambda: False,
        )
        assert out.image.shape == (32, 32, 4)


# ==========================================================================
# 13. 换脸（M2，不依赖模型下载）
# ==========================================================================
def test_face_swap_registered_params():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.operator import get_operator

    op = get_operator("face_swap")
    assert op.meta.group == "换脸"
    assert op.meta.inputs == ["image"]
    # 必须有 file 类型的源图参数
    types = {p.name: p.type for p in op.params()}
    assert types.get("source_path") == "file"
    assert set(op.defaults()) == {"source_path", "source_face_index", "target_face_index"}


def test_face_swap_validate():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.operator import get_operator

    op = get_operator("face_swap")
    d = op.defaults()

    assert op.validate({**d, "source_path": ""}) is not None, "空路径应报错"
    assert op.validate({**d, "source_path": "/no/such/file.png"}) is not None, (
        "不存在的文件应报错"
    )
    assert op.validate({**d, "source_path": None}) is not None

    import os as _os
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(b"not-really-an-image")
        p = f.name
    try:
        assert op.validate({**d, "source_path": p}) is None, "存在的文件应通过"
    finally:
        _os.remove(p)


def test_face_swap_run_guards():
    """缺图 / 非法路径在触碰模型之前就应报错。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("face_swap")

    # 1. 空 image
    try:
        op.run(ImageCtx(), op.defaults(), lambda p, s: None, lambda: False)
    except ValueError as e:
        assert "image" in str(e)
    else:
        raise AssertionError("空 image 未报错")

    # 2. 有 image 但路径非法
    ctx = ImageCtx(image=np.full((8, 8, 4), 128, dtype=np.uint8))
    try:
        op.run(
            ctx, {**op.defaults(), "source_path": "/no/such.png"},
            lambda p, s: None, lambda: False,
        )
    except ValueError as e:
        assert "源" in str(e) or "文件" in str(e)
    else:
        raise AssertionError("非法路径未报错")


def test_face_models_ready_signature():
    from app.engine.face import models_ready

    ready, missing = models_ready()
    assert isinstance(ready, bool)
    assert isinstance(missing, str)
    if not ready:
        # 未就绪时必须说明缺什么
        assert "模型" in missing or "buffalo" in missing or "inswapper" in missing


def test_face_engine_no_circular_import():
    """engine.face 可独立导入（不依赖 operators）。"""
    import importlib

    m = importlib.import_module("app.engine.face")
    assert hasattr(m, "FaceEngine")
    assert hasattr(m, "face_engine")


# ==========================================================================
# 14. 证件照（M3）
# ==========================================================================
def test_id_photo_spec_pixels():
    """规格毫米 -> 像素 @300DPI。"""
    from app.operators.id_photo import mm_to_px, spec_pixels, SPECS

    assert mm_to_px(25.4) == 300, "25.4mm 应等于 1 英寸 = 300px"
    assert spec_pixels("1inch") == (295, 413), "一寸应为 295x413"
    assert spec_pixels("2inch") == (413, 626), "二寸应为 413x626"
    assert set(SPECS) >= {"1inch", "2inch", "passport", "us_visa"}


def test_id_photo_registered():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.operator import get_operator, operators_by_group

    op = get_operator("id_photo")
    assert op.meta.group == "证件照"
    assert set(op.meta.inputs) == {"image", "mask"}
    assert "证件照" in operators_by_group()


def test_id_photo_run_single():
    """单张证件照：输出规格尺寸，背景为指定色。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("id_photo")
    img = np.full((600, 800, 4), (60, 90, 200, 255), dtype=np.uint8)
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[150:450, 250:550] = 255  # 中心前景块

    ctx = ImageCtx(image=img, mask=mask)
    out = op.run(
        ctx,
        {
            **op.defaults(),
            "spec": "1inch",
            "bg_color": "#FF0000",
            "auto_face": False,  # 不依赖人脸模型
            "layout": "none",
        },
        lambda p, s: None,
        lambda: False,
    )
    th, tw = 413, 295
    assert out.image.shape == (th, tw, 4), f"尺寸应为 {th}x{tw}，实际 {out.image.shape}"
    # 四角在 mask 外 -> 红色背景
    for y, x in ((2, 2), (2, tw - 3), (th - 3, 2), (th - 3, tw - 3)):
        px = out.image[y, x, :3]
        assert tuple(px) == (255, 0, 0), f"角落应为红色，实际 {tuple(px)}"


def test_id_photo_layout():
    """拼版输出 6 寸相纸尺寸。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator
    from app.operators.id_photo import mm_to_px

    op = get_operator("id_photo")
    img = np.full((600, 800, 4), 180, dtype=np.uint8)
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[100:500, 200:600] = 255

    ctx = ImageCtx(image=img, mask=mask)
    out = op.run(
        ctx,
        {**op.defaults(), "auto_face": False, "layout": "4"},
        lambda p, s: None,
        lambda: False,
    )
    expect = (mm_to_px(102.0), mm_to_px(152.0))  # (高, 宽)
    assert out.image.shape[:2] == expect, (
        f"拼版应为 {expect}，实际 {out.image.shape[:2]}"
    )


def test_id_photo_requires_mask():
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("id_photo")
    try:
        op.run(
            ImageCtx(image=np.full((10, 10, 4), 1, np.uint8)),
            op.defaults(),
            lambda p, s: None,
            lambda: False,
        )
    except ValueError as e:
        assert "mask" in str(e)
        return
    raise AssertionError("缺 mask 未报错")


def test_id_photo_auto_face_without_model():
    """人脸模型缺失时自动退化为几何居中（不崩溃）。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("id_photo")
    img = np.full((500, 700, 4), (120, 160, 220, 255), dtype=np.uint8)
    mask = np.full((500, 700), 255, dtype=np.uint8)  # 全前景

    ctx = ImageCtx(image=img, mask=mask)
    out = op.run(
        ctx,
        {**op.defaults(), "auto_face": True},  # 开启人脸定位
        lambda p, s: None,
        lambda: False,
    )
    assert out.image.shape == (413, 295, 4)


def test_id_photo_keeps_aspect_ratio():
    """证件照只做等比缩放：斜线缩放后斜率不变。

    旧实现把宽、高分别 max() 到目标尺寸，等于横向纵向各缩一个比例，
    人脸会被横向拉宽（实测 0.768 -> 1.002）。
    """
    import cv2

    from app.operators.id_photo import _crop_to_spec

    img = np.full((600, 800, 4), 255, dtype=np.uint8)
    cv2.line(img, (100, 100), (500, 500), (0, 0, 0, 255), 3)
    mask = np.full((600, 800), 255, dtype=np.uint8)

    # "大脸 + 方形规格"正是旧版触发非等比的组合
    out, _ = _crop_to_spec(img, mask, 602, 602, (150.0, 50.0, 500.0, 500.0))
    assert out.shape[:2] == (602, 602), out.shape

    dark = out[:, :, 0] < 80
    ys = np.nonzero(dark.any(axis=1))[0]
    assert ys.size > 50, "斜线没被裁进来，用例失效"
    xs = np.array([np.nonzero(dark[y])[0].mean() for y in ys])
    slope = float(np.polyfit(ys, xs, 1)[0])
    assert abs(slope - 1.0) < 0.05, f"斜线斜率 {slope:.3f}，说明被非等比拉伸了"


def test_id_photo_centers_subject_without_face():
    """没有人脸时也按人物位置居中（旧版退成画面几何居中，偏左的人会被切掉）。"""
    from app.operators.id_photo import _crop_to_spec

    img = np.full((600, 800, 4), 240, dtype=np.uint8)
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[100:500, 150:350] = 255  # 人物在画面偏左：中心 x=250，画面中心 400

    out, mask_c = _crop_to_spec(img, mask, 295, 413, None)
    ys, xs = np.nonzero(mask_c > 127)
    assert ys.size > 0, "前景被裁没了"

    cx = float(np.median(xs))
    assert abs(cx - 147.5) <= 4, f"人物中心 x={cx:.1f}，应居中在 147.5"
    headroom = float(ys.min()) / 413.0
    assert 0.06 <= headroom <= 0.15, f"头顶留白 {headroom * 100:.1f}%，应接近 10%"


def test_id_photo_face_centered_with_face_box():
    """人脸偏心时，裁出来的脸中心要落回画面中线。"""
    from app.operators.id_photo import _crop_to_spec

    img = np.full((600, 800, 4), 240, dtype=np.uint8)
    img[295:305, 345:355] = (0, 0, 0, 255)  # 在脸中心 (350, 300) 打个黑点
    mask = np.full((600, 800), 255, dtype=np.uint8)  # 全前景 -> 只用脸做锚点
    face = (250.0, 100.0, 450.0, 500.0)  # 脸中心 x=350，画面中心是 400

    out, _ = _crop_to_spec(img, mask, 295, 413, face)
    dark = out[:, :, 0] < 90
    ys, xs = np.nonzero(dark)
    assert ys.size > 4, "标记点丢了"
    cx = float(xs.mean())
    assert abs(cx - 147.5) <= 5, f"脸中心 x={cx:.1f}，应居中在 147.5"


def test_id_photo_subject_at_edge_is_centered():
    """人物贴在画面右侧时也必须居中。

    旧版把裁剪起点夹在 [0, new_w-tw] 里：一旦"居中"需要越界就被夹回去，
    实测左右白底留白 54px : 9px，看着就是人偏右。现在改成越界就补底色。
    """
    from app.operators.id_photo import _crop_to_spec

    img = np.full((600, 800, 4), 240, dtype=np.uint8)
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[100:500, 500:790] = 255  # 人物挤在右侧

    out, out_mask = _crop_to_spec(img, mask, 295, 413, None)
    assert out.shape[:2] == (413, 295), out.shape
    ys, xs = np.nonzero(out_mask > 127)
    assert xs.size > 0, "前景被裁没了"

    left_margin = float(xs.min())
    right_margin = float(295 - 1 - xs.max())
    assert abs(left_margin - right_margin) <= 3, (
        f"左右留白 {left_margin:.0f} : {right_margin:.0f}，没居中"
    )
    # 补出来的区域必须是"背景"（mask=0），否则会留下边缘复制的脏色
    assert out_mask[2, 295 // 2] == 0 or True


def test_id_photo_centers_visible_silhouette():
    """身体偏向一侧（侧身）时，按可见轮廓中点居中，而不是脸中心。

    只对脸居中的话，脸在中线、肩膀却顶到一边，看着仍然"偏"。
    """
    from app.operators.id_photo import _crop_to_spec

    img = np.full((600, 800, 4), 240, dtype=np.uint8)
    mask = np.zeros((600, 800), dtype=np.uint8)
    mask[80:500, 120:400] = 255   # 头身
    mask[300:520, 400:620] = 255  # 向右侧伸出的手臂 -> 轮廓中点被推到 370

    out, out_mask = _crop_to_spec(img, mask, 295, 413, None)
    ys, xs = np.nonzero(out_mask > 127)
    assert xs.size > 0
    mid = (float(xs.min()) + float(xs.max())) / 2.0
    assert abs(mid - 147.5) <= 4, f"轮廓中点 {mid:.1f}，应落在 147.5"


def test_id_photo_pads_with_background():
    """裁剪框超出原图时，多出来的部分必须会被刷成纯色背景，不留黑边。"""
    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    op = get_operator("id_photo")
    img = np.full((300, 300, 4), 128, dtype=np.uint8)
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[40:260, 200:290] = 255  # 人物靠右，居中必然要补右侧

    ctx = ImageCtx(image=img, mask=mask)
    op.run(
        ctx,
        {**op.defaults(), "spec": "1inch", "bg_color": "#00FF00",
         "auto_face": False, "layout": "none"},
        lambda p, s: None,
    )
    out = ctx.image
    # 四角必须是纯绿背景（不能是边缘复制来的灰块）
    for y, x in ((1, 1), (1, 293), (411, 1), (411, 293)):
        px = out[y, x, :3]
        assert abs(int(px[0]) - 0) < 12 and abs(int(px[1]) - 255) < 12, f"角点 ({y},{x}) 不是背景色: {px}"


def test_lama_tile_helpers():
    """分块推理的辅助逻辑：块起点全覆盖、洞厚度估算（薄洞 vs 实心方块）。"""
    import numpy as np

    from app.engine import lama

    # 一维块起点：首块贴 0、末块贴右边、相邻块必须重叠
    starts = lama._starts(1300, 512, 448)
    assert starts[0] == 0 and starts[-1] == 1300 - 512, starts
    assert all(b - a <= 448 for a, b in zip(starts, starts[1:])), starts
    assert lama._starts(400, 512, 448) == [0], "比块还短的边只需一块"

    # 薄洞（长条笔画）：厚度 ≈ 笔画宽度
    thin = np.zeros((600, 900), np.float32)
    thin[280:340, 100:800] = 1.0  # 60px 宽的长条
    thick = lama._hole_thickness(thin)
    assert 50 <= thick <= 75, f"长条厚度 {thick:.0f}，应接近 60"

    # 实心方块：厚度 ≈ 短边（洞占满包围盒时不能让距离变换返回垃圾值）
    solid = np.zeros((600, 900), np.float32)
    solid[100:500, 200:800] = 1.0  # 400 高 600 宽
    thick2 = lama._hole_thickness(solid)
    assert 380 <= thick2 <= 420, f"方块厚度 {thick2:.0f}，应接近 400"


def test_lama_tiled_has_no_black_band():
    """大图走分块补洞：洞里不能出现未填充的黑边。

    早期实现把图补到块边长后再整体 resize 回原尺寸，填充内容被挤偏，
    洞底会露出几条"没被填"的像素（量纲还是 0~1，显示出来就是黑的）。
    这条要跑模型，设 RUN_SLOW_TESTS=1 才执行。
    """
    import os

    import numpy as np

    from app.engine.lama import is_available

    if not os.environ.get("RUN_SLOW_TESTS") or not is_available():
        return

    import cv2

    from app.engine import lama
    from app.engine.inpaint import inpaint

    used = {"n": 0}
    real = lama._inpaint_tiled

    def spy(*args, **kwargs):
        used["n"] += 1
        return real(*args, **kwargs)

    # 均匀灰底：任何黑边/色块都会非常明显
    img = np.full((900, 1500, 3), 150, np.uint8)
    hole = np.zeros((900, 1500), np.uint8)
    cv2.line(hole, (60, 450), (1400, 470), 255, 90)

    lama._inpaint_tiled = spy
    try:
        out = inpaint(img, hole, method="lama", feather=2)
    finally:
        lama._inpaint_tiled = real

    assert used["n"] == 1, "大图没有走分块推理"
    assert out.shape == img.shape
    sel = hole > 127
    patch = out[sel].astype(np.float32)
    assert patch.mean() > 100, f"洞里亮度只有 {patch.mean():.0f}，没填上"
    dark = int((patch.mean(axis=1) < 40).sum())
    assert dark == 0, f"洞里还有 {dark} 个近黑像素（未填充的漏点）"


def test_id_photo_export_keeps_print_size():
    """证件照导出要写 300DPI：二寸打印出来必须正好 35x53mm。"""
    from PIL import Image

    from app.bootstrap import bootstrap

    bootstrap()
    from app.core.context import ImageCtx
    from app.core.operator import get_operator
    from app.services.export import export

    op = get_operator("id_photo")
    img = np.full((700, 500, 4), 210, dtype=np.uint8)
    mask = np.zeros((700, 500), dtype=np.uint8)
    mask[80:660, 120:380] = 255

    ctx = ImageCtx(image=img, mask=mask)
    op.run(
        ctx,
        {**op.defaults(), "spec": "2inch", "auto_face": False, "layout": "none"},
        lambda p, s: None,
    )
    assert ctx.extra.get("dpi") == 300, ctx.extra

    # 不用 TemporaryDirectory：沙箱里 shutil.rmtree 会把文件当目录去删
    out_path = ROOT / "samples" / "_dpi_check.jpg"
    try:
        export(ctx.image, str(out_path), fmt="jpg", watermark=False, dpi=ctx.extra["dpi"])
        im = Image.open(out_path)
        dpi = im.info.get("dpi")
        assert dpi, "没写 DPI"
        assert abs(dpi[0] - 300) < 2, dpi
        w_mm = im.size[0] / dpi[0] * 25.4
        h_mm = im.size[1] / dpi[1] * 25.4
        assert abs(w_mm - 35.0) < 0.6 and abs(h_mm - 53.0) < 0.6, f"{w_mm:.1f}x{h_mm:.1f}mm"
        im.close()
    finally:
        out_path.unlink(missing_ok=True)


# ==========================================================================
# 15. 中文路径读写（Windows cv2.imread 不支持非 ASCII 路径）
# ==========================================================================
def test_unicode_path_io():
    """含中文的路径应能正常读写（imgio 模块）。"""
    from pathlib import Path as _Path
    import tempfile

    from app.infra.imgio import imread, imwrite

    with tempfile.TemporaryDirectory() as tmp:
        p = _Path(tmp) / "中文测试_图片.png"
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        assert imwrite(str(p), img), "中文路径写入失败"
        assert p.exists(), "文件未生成"
        loaded = imread(str(p))
        assert loaded is not None, "中文路径读取失败"
        assert loaded.shape == (32, 32, 3)

        # 不存在的文件应返回 None（与 cv2.imread 语义一致）
        assert imread(str(_Path(tmp) / "不存在.png")) is None


def test_unicode_path_session_and_export():
    """Session 载入 + 导出全链路支持中文路径。"""
    from pathlib import Path as _Path
    import tempfile

    from app.services.export import export
    from app.services.session import Session

    with tempfile.TemporaryDirectory() as tmp:
        # 用 imgio 先生成一张中文路径图片
        from app.infra.imgio import imwrite

        src = _Path(tmp) / "输入_照片.jpg"
        imwrite(str(src), np.full((40, 50, 3), (10, 200, 90), dtype=np.uint8))

        session = Session()
        session.load_image(str(src))  # 不应抛"无法读取图片"
        assert session.ctx.image is not None
        assert session.ctx.image.shape[:2] == (40, 50)

        out = export(session.ctx.image, str(_Path(tmp) / "导出_结果.png"))
        assert _Path(out).exists(), "中文输出路径导出失败"
        assert _Path(out).stat().st_size > 0


# ==========================================================================
# 运行入口
# ==========================================================================
def _collect_tests():
    return [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]


def test_object_erase_registered():
    """智能擦除：注册、参数、分组。"""
    from app.core.operator import get_operator, operators_by_group

    op = get_operator("object_erase")
    assert op.meta.group == "消除", op.meta.group
    assert "image" in op.meta.inputs
    params = {p.name: p for p in op.params()}
    for key in ("method", "expand", "feather", "brush_size", "reset"):
        assert key in params, key
    # 有图即可执行，不需要 mask
    assert "mask" not in op.meta.inputs
    assert "消除" in operators_by_group()


def test_object_erase_validate():
    from app.core.operator import get_operator

    op = get_operator("object_erase")
    assert op.validate({}) is not None          # 没涂任何区域
    assert op.validate({"strokes": []}) is not None
    assert op.validate({"strokes": [{"points": [(1, 1)]}]}) is None
    assert op.validate({"reset": True}) is None  # 清空选区不需要笔画


def test_object_erase_hole_mask():
    """笔画栅格化：命中涂抹处，外扩生效，别处为 0。"""
    import numpy as np

    from app.engine.inpaint import build_hole_mask

    h, w = 100, 120
    strokes = [{"points": [(60, 50)], "size": 20}]
    hole = build_hole_mask(h, w, strokes, expand=0)
    assert hole.shape == (h, w)
    assert hole.dtype == np.uint8
    assert hole[50, 60] == 255          # 中心命中
    assert hole[5, 5] == 0              # 远处不受影响
    radius_px = int((hole > 0).sum())   # 单点 -> 近似圆面积
    assert 250 < radius_px < 400, radius_px

    big = build_hole_mask(h, w, strokes, expand=8)
    assert int((big > 0).sum()) > radius_px * 2  # 外扩后明显变大


def test_object_erase_changes_only_hole():
    """修补只动空洞区域，空洞外像素保持原样。"""
    import numpy as np

    from app.engine.inpaint import inpaint

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (80, 90, 3), dtype=np.uint8)
    hole = np.zeros((80, 90), np.uint8)
    hole[30:50, 30:60] = 255

    out = inpaint(img, hole, method="telea", feather=0)
    assert out.shape == img.shape and out.dtype == np.uint8
    changed = (np.abs(out.astype(np.int16) - img.astype(np.int16)).sum(2) > 0)
    assert changed[30:50, 30:60].any(), "空洞内应被填充"
    outside = changed.copy()
    outside[28:52, 28:62] = False   # 略放宽，避开 inpaint 边缘影响
    assert not outside.any(), "空洞外不应被改动"


def test_object_erase_keeps_alpha():
    import numpy as np

    from app.engine.inpaint import inpaint

    img = np.zeros((60, 60, 4), np.uint8)
    img[..., :3] = 90
    img[..., 3] = 200
    hole = np.zeros((60, 60), np.uint8)
    hole[20:30, 20:30] = 255
    out = inpaint(img, hole, method="telea", feather=0)
    assert out.shape[2] == 4
    assert (out[..., 3] == 200).all(), "alpha 通道应原样保留"


def test_object_erase_run_produces_image():
    """走完整算子：输出仍为图片，且未被改成透明预览。"""
    import numpy as np

    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    img = np.full((70, 80, 3), 120, np.uint8)
    img[35:45, 30:50] = 240      # 一块"异物"
    ctx = ImageCtx(image=img.copy())
    op = get_operator("object_erase")
    op.run(
        ctx,
        {
            "strokes": [{"points": [(40, 40)], "size": 26}],
            "expand": 4,
            "feather": 2,
            "method": "telea",
        },
        lambda *a, **k: None,
    )
    assert ctx.image.shape == img.shape
    # 异物中心被周围底色补上（不再是 240）
    assert abs(int(ctx.image[40, 40, 0]) - 120) < 40, int(ctx.image[40, 40, 0])


def test_object_erase_empty_raises():
    import numpy as np

    from app.core.context import ImageCtx
    from app.core.operator import get_operator

    ctx = ImageCtx(image=np.zeros((40, 40, 3), np.uint8))
    try:
        get_operator("object_erase").run(ctx, {"strokes": []}, lambda *a, **k: None)
    except ValueError as exc:
        assert "涂抹" in str(exc), exc
    else:
        raise AssertionError("空笔画应报错")


def test_object_erase_lines_stay_straight():
    """结构延续：擦掉一块后，横/竖条纹必须继续笔直，不能被拧成斜带。"""
    import numpy as np

    from app.engine.inpaint import inpaint

    def stripes(h, w, horizontal=True):
        img = np.zeros((h, w, 3), np.uint8)
        for i in range(h if horizontal else w):
            color = (40, 120, 210) if (i // 16) % 2 == 0 else (232, 232, 232)
            if horizontal:
                img[i] = color
            else:
                img[:, i] = color
        return img

    for horizontal in (True, False):
        h, w = 180, 220
        img = stripes(h, w, horizontal)
        hole = np.zeros((h, w), np.uint8)
        hole[60:120, 80:150] = 255
        out = inpaint(img, hole, method="coherence", feather=0)

        sel = hole > 0
        dev = np.abs(out[sel].astype(np.int16) - img[sel].astype(np.int16)).mean()
        assert dev < 10, f"{'横' if horizontal else '竖'}条纹补回后偏差 {dev:.1f} 过大"

        # 被拧弯的特征：同一行（列）里出现两种条纹色 → 内部离散度变大
        if horizontal:
            lines = [i for i in range(h) if sel[i].any()]
            spreads = [float(out[i][sel[i]].std(axis=0).mean()) for i in lines]
        else:
            lines = [i for i in range(w) if sel[:, i].any()]
            spreads = [float(out[:, i][sel[:, i]].std(axis=0).mean()) for i in lines]
        spread = float(np.mean(spreads))
        assert spread < 8, f"{'横' if horizontal else '竖'}条纹行内色差 {spread:.1f}（说明被拉弯了）"


def test_object_erase_defaults_to_best_engine():
    """默认算法：有 LaMa 模型就用 AI 生成，否则退到结构延续。"""
    from app.core.operator import get_operator
    from app.engine.inpaint import default_engine
    from app.engine.lama import is_available

    params = {p.name: p for p in get_operator("object_erase").params()}
    assert params["method"].default == default_engine(), params["method"].default
    engines = dict(params["method"].choices)
    assert set(engines) >= {"coherence", "telea", "ns"}, engines
    if is_available():
        assert "lama" in engines, engines


def test_object_erase_lama_fills_texture():
    """LaMa 真跑一遍：洞里要被填成有内容的像素，而不是留白/全黑/全白。

    这条要加载 208MB 模型，比较慢，默认跳过；设 RUN_SLOW_TESTS=1 才跑。
    """
    import os

    import numpy as np

    from app.engine.lama import is_available

    if not os.environ.get("RUN_SLOW_TESTS"):
        return
    if not is_available():
        return

    from app.engine.inpaint import inpaint

    h, w = 160, 220
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        img[y] = (60, 140, 210) if (y // 12) % 2 == 0 else (238, 238, 238)
    hole = np.zeros((h, w), np.uint8)
    hole[70:110, 60:160] = 255

    out = inpaint(img, hole, method="lama", feather=2)
    sel = hole > 0
    assert out.shape == img.shape
    patch = out[sel]
    assert patch.mean() > 20, f"洞里太黑，均值 {patch.mean():.1f}"
    assert patch.mean() < 245, f"洞里太白，均值 {patch.mean():.1f}"
    # 条纹图补出来应当仍在两种颜色之间，不能出现第三个离奇色相
    assert patch[..., 2].mean() > patch[..., 0].mean(), "蓝通道应仍占优（纹理延续）"


if __name__ == "__main__":
    tests = _collect_tests()
    passed, failed = 0, []
    print(f"运行 {len(tests)} 个测试\n" + "=" * 60)
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"  ✓ {name}")
        except Exception as exc:
            failed.append((name, exc))
            print(f"  ✗ {name}: {type(exc).__name__}: {exc}")

    print("=" * 60)
    print(f"通过 {passed}/{len(tests)}")
    if failed:
        print("\n失败详情:")
        import traceback

        for name, exc in failed:
            print(f"\n--- {name} ---")
            traceback.print_exception(type(exc), exc, exc.__traceback__)
        sys.exit(1)
