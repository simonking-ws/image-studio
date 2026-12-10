"""主窗口：左侧导航 + 中间画布 + 右侧参数面板 + 底部状态栏。

新增算子后左侧导航自动出现对应入口，主窗口零改动。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app.api.service import DEFAULT_PORT, HOST_LOCAL, ApiService, ServiceError
from app.core.operator import get_operator, operators_by_group
from app.infra import config
from app.infra.logging_setup import get_logger
from app.services.export import export
from app.services.pipeline import Pipeline
from app.services.session import Session
from app.services.task_queue import TaskQueue

from . import theme
from .canvas import Canvas
from .examples import available_examples
from .icons import icon as ui_icon
from .panels.api_dialog import ApiDialog
from .panels.param_panel import ParamPanel
from .theme import apply_theme, app_icon, section_font

log = get_logger("ui.main_window")

# 左侧导航图标：算子 id -> icons.py 中的图标名
OP_ICONS = {
    "matting": "scissors",
    "manual_refine": "brush",
    "background_replace": "image",
    "background_blur": "aperture",
    "background_effects": "sparkles",
    "object_erase": "eraser",
    "enhance": "sliders",
    "face_swap": "users",
    "id_photo": "idcard",
}



class MainWindow(QMainWindow):
    BASE_TITLE = "Image Studio — 智能抠图 / 换背景 / 换脸 / 证件照"

    def __init__(self):
        super().__init__()

        # 主题必须在创建控件前应用（Fusion 基底 + 全局 QSS）
        self._theme_name = self._saved_theme()
        app = QApplication.instance()
        if app is not None:
            apply_theme(app, self._theme_name)

        self.setWindowTitle(self.BASE_TITLE)
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        self.setMinimumSize(1040, 680)
        ic = app_icon()
        if not ic.isNull():
            self.setWindowIcon(ic)

        self.session = Session()
        self.queue = TaskQueue(self)
        self.pipeline = Pipeline(self.session, self.queue)
        self.api = ApiService()              # 界面内可开关的 REST 服务
        self._api_dialog: Optional[ApiDialog] = None

        self._current_op_id: Optional[str] = None
        self._batch_files: list = []
        self._actions: dict = {}
        self._view_mode: str = "result"
        self._building_nav: bool = False

        self._build_ui()
        self._build_toolbar()
        self._build_shortcuts()
        self._connect_signals()
        self._refresh_operator_list()
        self._update_zoom_label()
        self._update_api_chip()

        # 模型空闲卸载定时器
        self._idle_timer = QTimer(self)
        self._idle_timer.timeout.connect(self._unload_idle_models)
        self._idle_timer.start(60_000)

        # 接口自启（配置里勾过才执行，延后到首屏渲染之后）
        if config.settings.get("api_autostart"):
            QTimer.singleShot(700, self._autostart_api)

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(1)
        splitter.addWidget(self._build_nav_panel())
        splitter.addWidget(self._build_center())
        splitter.addWidget(self._build_param_side())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([196, 786, 304])
        self.setCentralWidget(splitter)

        self._build_status_bar()

    # ---- 左侧：算子导航 ----
    def _build_nav_panel(self) -> QWidget:
        nav_host = QFrame()
        nav_host.setObjectName("navPanel")
        nav_host.setMinimumWidth(184)
        nav_host.setMaximumWidth(240)
        lay = QVBoxLayout(nav_host)
        lay.setContentsMargins(8, 14, 8, 10)
        lay.setSpacing(8)

        title = QLabel("工具箱")
        title.setObjectName("sectionLabel")
        title.setFont(section_font(9))
        title.setContentsMargins(14, 0, 0, 2)
        lay.addWidget(title)

        self.nav_list = QListWidget()
        self.nav_list.setObjectName("navList")
        self.nav_list.setFrameShape(QFrame.NoFrame)
        self.nav_list.setIconSize(QSize(18, 18))
        self.nav_list.setSpacing(0)
        self.nav_list.setUniformItemSizes(False)
        self.nav_list.setSelectionRectVisible(False)
        self.nav_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav_list.setCursor(Qt.PointingHandCursor)
        lay.addWidget(self.nav_list, 1)

        hint = QLabel("Ctrl+O 打开  ·  Ctrl+S 保存")
        hint.setObjectName("hintText")
        hint.setContentsMargins(14, 0, 0, 2)
        hint.setWordWrap(True)
        lay.addWidget(hint)
        return nav_host

    # ---- 中间：视图条 + 画布 + 对比条 ----
    def _build_center(self) -> QWidget:
        center = QFrame()
        center.setObjectName("centerHost")
        center.setFrameShape(QFrame.NoFrame)
        lay = QVBoxLayout(center)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # 视图条
        view_bar = QFrame()
        view_bar.setObjectName("viewBar")
        view_bar.setFixedHeight(46)
        vb = QHBoxLayout(view_bar)
        vb.setContentsMargins(14, 8, 12, 8)
        vb.setSpacing(6)

        seg = QFrame()
        seg.setObjectName("segmentGroup")
        sg = QHBoxLayout(seg)
        sg.setContentsMargins(3, 3, 3, 3)
        sg.setSpacing(2)

        self.btn_view_result = QPushButton("结果")
        self.btn_view_compare = QPushButton("对比")
        self.btn_view_mask = QPushButton("遮罩")
        for b in (self.btn_view_result, self.btn_view_compare, self.btn_view_mask):
            b.setCheckable(True)
            b.setObjectName("segment")
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumWidth(56)
            sg.addWidget(b)
        self.btn_view_result.setChecked(True)
        vb.addWidget(seg)

        # 图片元信息：文件名 + 尺寸 + 格式，替代原先挤在状态栏里的长文本
        self.lbl_image_chip = QLabel("")
        self.lbl_image_chip.setObjectName("chip")
        self.lbl_image_chip.setVisible(False)
        vb.addSpacing(8)
        vb.addWidget(self.lbl_image_chip)
        vb.addStretch(1)

        # 缩放：整体收进一个胶囊，避免 - 66% + 三个控件看起来是散的
        zoom_group = QFrame()
        zoom_group.setObjectName("zoomGroup")
        zg = QHBoxLayout(zoom_group)
        zg.setContentsMargins(2, 2, 2, 2)
        zg.setSpacing(0)

        self.btn_zoom_out = QPushButton()
        self.btn_zoom_out.setObjectName("iconBtn")
        self.btn_zoom_out.setIcon(ui_icon("zoom_out", theme.ICON_ZOOM, 16))
        self.btn_zoom_out.setFixedSize(24, 24)
        self.btn_zoom_out.setToolTip("缩小")
        zg.addWidget(self.btn_zoom_out)

        self.lbl_zoom = QLabel("100%")
        self.lbl_zoom.setObjectName("zoomValue")
        self.lbl_zoom.setAlignment(Qt.AlignCenter)
        self.lbl_zoom.setFixedWidth(46)
        zg.addWidget(self.lbl_zoom)

        self.btn_zoom_in = QPushButton()
        self.btn_zoom_in.setObjectName("iconBtn")
        self.btn_zoom_in.setIcon(ui_icon("zoom_in", theme.ICON_ZOOM, 16))
        self.btn_zoom_in.setFixedSize(24, 24)
        self.btn_zoom_in.setToolTip("放大")
        zg.addWidget(self.btn_zoom_in)

        sep = QFrame()
        sep.setObjectName("hLine")
        sep.setFixedSize(1, 16)
        sep.setStyleSheet(f"background: {theme.BORDER};")
        zg.addSpacing(2)
        zg.addWidget(sep)
        zg.addSpacing(2)

        self.btn_fit = QPushButton()
        self.btn_fit.setObjectName("iconBtn")
        self.btn_fit.setIcon(ui_icon("fit", theme.ICON_ZOOM, 16))
        self.btn_fit.setFixedSize(24, 24)
        self.btn_fit.setToolTip("适应窗口（双击画布）")
        zg.addWidget(self.btn_fit)
        vb.addWidget(zoom_group)
        lay.addWidget(view_bar)

        # 画布
        self.canvas = Canvas()
        # 空状态放几张内置示例，点开即可试用
        self.canvas.set_examples(available_examples())
        self.canvas.example_requested.connect(self._load_path)
        canvas_wrap = QWidget()
        cw = QVBoxLayout(canvas_wrap)
        cw.setContentsMargins(14, 14, 14, 12)
        cw.setSpacing(0)
        cw.addWidget(self.canvas)
        lay.addWidget(canvas_wrap, 1)

        # 对比滑块（仅 compare 模式显示）
        self.compare_bar = QFrame()
        self.compare_bar.setObjectName("compareBar")
        self.compare_bar.setVisible(False)
        cb = QHBoxLayout(self.compare_bar)
        cb.setContentsMargins(16, 8, 16, 10)
        cb.setSpacing(10)
        lbl_compare = QLabel("对比位置")
        lbl_compare.setObjectName("hintText")
        cb.addWidget(lbl_compare)
        self.split_slider = QSlider(Qt.Horizontal)
        self.split_slider.setRange(0, 100)
        self.split_slider.setValue(50)
        self.split_slider.setMinimumWidth(180)
        self.split_slider.setMaximumWidth(280)
        self.split_slider.setCursor(Qt.PointingHandCursor)
        cb.addWidget(self.split_slider)
        self.lbl_split = QLabel("50%")
        self.lbl_split.setObjectName("chip")
        self.lbl_split.setAlignment(Qt.AlignCenter)
        self.lbl_split.setFixedWidth(46)
        cb.addWidget(self.lbl_split)
        cb.addStretch(1)
        lay.addWidget(self.compare_bar)
        return center

    # ---- 右侧：算子标题 + 参数 + 执行条 ----
    def _build_param_side(self) -> QWidget:
        right_host = QFrame()
        right_host.setObjectName("rightPanel")
        right_host.setFixedWidth(304)
        right_layout = QVBoxLayout(right_host)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("panelHeader")
        header_lay = QVBoxLayout(header)
        header_lay.setContentsMargins(16, 15, 16, 13)
        header_lay.setSpacing(5)
        self.op_title = QLabel("选择左侧功能")
        self.op_title.setObjectName("opTitle")
        self.op_desc = QLabel("从工具箱选择要使用的功能，参数会显示在这里")
        self.op_desc.setWordWrap(True)
        self.op_desc.setObjectName("opDesc")
        header_lay.addWidget(self.op_title)
        header_lay.addWidget(self.op_desc)
        right_layout.addWidget(header)

        # 依赖提示卡（仅当算子需要自动补齐输入时显示）
        self.info_card = QFrame()
        self.info_card.setObjectName("infoCard")
        info_lay = QVBoxLayout(self.info_card)
        info_lay.setContentsMargins(12, 9, 12, 10)
        info_lay.setSpacing(3)
        self.info_tag = QLabel("自动补齐")
        self.info_tag.setObjectName("infoTag")
        self.info_body = QLabel("")
        self.info_body.setObjectName("infoBody")
        self.info_body.setWordWrap(True)
        info_lay.addWidget(self.info_tag)
        info_lay.addWidget(self.info_body)
        self.info_card.setVisible(False)
        card_row = QHBoxLayout()
        card_row.setContentsMargins(16, 10, 16, 0)
        card_row.addWidget(self.info_card)
        right_layout.addLayout(card_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.param_panel = ParamPanel()
        scroll.setWidget(self.param_panel)
        right_layout.addWidget(scroll, 1)

        run_bar = QFrame()
        run_bar.setObjectName("runBar")
        btn_lay = QVBoxLayout(run_bar)
        btn_lay.setContentsMargins(16, 12, 16, 14)
        btn_lay.setSpacing(7)

        self.btn_run = QPushButton("开始处理")
        self.btn_run.setObjectName("primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setEnabled(False)
        btn_lay.addWidget(self.btn_run)

        self.btn_cancel = QPushButton("取消任务")
        self.btn_cancel.setObjectName("danger")
        self.btn_cancel.setMinimumHeight(32)
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.setVisible(False)
        btn_lay.addWidget(self.btn_cancel)

        self.lbl_shortcut_hint = QLabel("Esc 取消当前任务")
        self.lbl_shortcut_hint.setObjectName("hintText")
        self.lbl_shortcut_hint.setAlignment(Qt.AlignCenter)
        self.lbl_shortcut_hint.setVisible(False)
        btn_lay.addWidget(self.lbl_shortcut_hint)
        right_layout.addWidget(run_bar)
        return right_host

    def _build_status_bar(self) -> None:
        status = QStatusBar()
        status.setSizeGripEnabled(False)
        self.setStatusBar(status)

        self.lbl_status_dot = QLabel("●")
        self.lbl_status_dot.setObjectName("statusDot")
        self.lbl_status_dot.setContentsMargins(12, 0, 0, 0)
        status.addWidget(self.lbl_status_dot)

        self.lbl_status = QLabel("就绪 — 把图片拖到窗口任意位置，或按 Ctrl+O 打开")
        status.addWidget(self.lbl_status, 1)

        self.lbl_queue = QLabel("")
        self.lbl_queue.setObjectName("chip")
        self.lbl_queue.setVisible(False)
        status.addPermanentWidget(self.lbl_queue)

        self.btn_api = QPushButton("● 接口")
        self.btn_api.setObjectName("chip")
        self.btn_api.setCursor(Qt.PointingHandCursor)
        self.btn_api.setToolTip("HTTP 接口未开启")
        self.btn_api.setVisible(False)
        self.btn_api.clicked.connect(self._open_api_dialog)
        status.addPermanentWidget(self.btn_api)

        self.lbl_memory = QLabel("")
        self.lbl_memory.setObjectName("chip")
        self.lbl_memory.setVisible(False)
        status.addPermanentWidget(self.lbl_memory)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(160)
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        status.addPermanentWidget(self.progress)

    # ------------------------------------------------------------------
    def _build_toolbar(self) -> None:
        tb = QToolBar("main")
        tb.setObjectName("mainToolBar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setIconSize(QSize(19, 19))
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(tb)

        tb.addWidget(self._brand_widget())
        tb.addSeparator()

        def act(text: str, icon_name: str, slot, shortcut: str = "", tip: str = ""):
            a = QAction(
                ui_icon(icon_name, theme.ICON_NORMAL, 19, 2.0, theme.ICON_DISABLED), text, self
            )
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            hint = tip or text
            a.setToolTip(f"{hint}（{shortcut}）" if shortcut else hint)
            a.triggered.connect(slot)
            tb.addAction(a)
            self._actions[icon_name] = a
            return a

        act("打开", "open", self._open_image, "Ctrl+O", "打开图片")
        act("保存", "save", self._save_image, "Ctrl+S", "保存")
        act("另存为", "save_as", self._save_image_as, "Ctrl+Shift+S", "另存为指定格式")
        act("关闭", "close", self._close_image, "Ctrl+W", "关闭当前图片")
        tb.addSeparator()
        self.act_undo = act("撤销", "undo", self._undo, "Ctrl+Z", "撤销上一步")
        self.act_redo = act("重做", "redo", self._redo, "Ctrl+Y", "重做")
        tb.addSeparator()
        act("批量", "layers", self._batch_process, "", "对文件夹内图片批量处理")
        act("接口", "plug", self._open_api_dialog, "", "开启本地 HTTP 接口，用 REST 直接调用")
        act("重置", "reset", self._reset_image, "", "恢复为原图")
        tb.addSeparator()
        act("画笔", "brush", lambda: self._set_brush_mode("add"), "", "笔刷：加回前景")
        act("橡皮", "eraser", lambda: self._set_brush_mode("erase"), "", "笔刷：擦除前景")

        # 主题切换（靠右）
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        spacer.setMinimumWidth(12)
        tb.addWidget(spacer)
        self.act_theme = QAction(self)
        self.act_theme.setToolTip("切换深色 / 亮色主题（Ctrl+Shift+T）")
        self.act_theme.setShortcut(QKeySequence("Ctrl+Shift+T"))
        self.act_theme.triggered.connect(self._toggle_theme)
        tb.addAction(self.act_theme)
        self._sync_theme_action()

    # ---- 主题 ----
    @staticmethod
    def _saved_theme() -> str:
        name = str(config.settings.get("ui_theme", "dark"))
        return name if name in theme.PALETTES else "dark"

    def _sync_theme_action(self) -> None:
        """按钮显示"要切到的那一边"：深色主题下显示亮色入口。"""
        light = theme.current_theme() == "light"
        self.act_theme.setText("深色" if light else "亮色")
        self.act_theme.setIcon(
            ui_icon("moon" if light else "sun", theme.ICON_NORMAL, 19, 2.0, theme.ICON_DISABLED)
        )

    def _toggle_theme(self) -> None:
        self._set_theme("dark" if theme.current_theme() == "light" else "light")

    def _set_theme(self, name: str) -> None:
        if name not in theme.PALETTES:
            return
        theme.set_theme(name)
        self._theme_name = name
        config.settings["ui_theme"] = name
        config.save(config.settings)
        self._refresh_theme_assets()
        log.info("主题切换: %s", name)

    def _refresh_theme_assets(self) -> None:
        """样式表由 Qt 自动重刷；图标是位图，需要按新配色重画。"""
        self._refresh_icons()
        self._sync_theme_action()
        if self._current_op_id:
            # 分组标题色、导航图标都变了，重建列表并保持当前算子
            self._refresh_operator_list(self._current_op_id)
        self.canvas.update()
        self.update()
        if self._api_dialog is not None and self._api_dialog.isVisible():
            self._api_dialog.refresh()   # 状态点的颜色跟着主题走

    def _refresh_icons(self) -> None:
        disabled_aware = {"open", "save", "save_as", "close", "undo", "redo",
                          "layers", "reset", "brush", "eraser"}
        for icon_name, action in self._actions.items():
            if icon_name in disabled_aware:
                action.setIcon(
                    ui_icon(icon_name, theme.ICON_NORMAL, 19, 2.0, theme.ICON_DISABLED)
                )
            else:
                action.setIcon(ui_icon(icon_name, theme.ICON_NORMAL, 19, 2.0))
        for btn, icon_name in (
            (self.btn_zoom_out, "zoom_out"),
            (self.btn_zoom_in, "zoom_in"),
            (self.btn_fit, "fit"),
        ):
            btn.setIcon(ui_icon(icon_name, theme.ICON_ZOOM, 16))

    def _brand_widget(self) -> QWidget:
        host = QWidget()
        lay = QHBoxLayout(host)
        lay.setContentsMargins(2, 0, 12, 0)
        lay.setSpacing(9)

        logo = QLabel()
        ic = app_icon()
        if not ic.isNull():
            logo.setPixmap(ic.pixmap(22, 22))
        lay.addWidget(logo)

        text_host = QWidget()
        tl = QVBoxLayout(text_host)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        name = QLabel("Image Studio")
        name.setObjectName("brand")
        sub = QLabel("AI IMAGE TOOLKIT")
        sub.setObjectName("brandSub")
        sub_font = QFont("Microsoft YaHei UI")
        sub_font.setPointSizeF(7)
        sub_font.setBold(True)
        sub_font.setLetterSpacing(QFont.AbsoluteSpacing, 1.4)
        sub.setFont(sub_font)
        tl.addWidget(name)
        tl.addWidget(sub)
        lay.addWidget(text_host)
        return host

    def _build_shortcuts(self) -> None:
        # Esc 取消当前任务（仅运行中有意义）
        from PySide6.QtGui import QShortcut

        esc = QShortcut(QKeySequence("Esc"), self)
        esc.activated.connect(self.queue.cancel_current)

    def _connect_signals(self) -> None:
        self.nav_list.currentItemChanged.connect(self._on_select_operator)
        self.btn_run.clicked.connect(self._run_current)
        self.btn_cancel.clicked.connect(self.queue.cancel_current)

        self.split_slider.valueChanged.connect(self._on_split_changed)

        self.btn_view_result.clicked.connect(lambda: self._set_view("result"))
        self.btn_view_compare.clicked.connect(lambda: self._set_view("compare"))
        self.btn_view_mask.clicked.connect(lambda: self._set_view("mask"))

        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_by(1.25))
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_by(1 / 1.25))
        self.btn_fit.clicked.connect(self.canvas.fit_view)
        self.canvas.zoom_changed.connect(lambda _z: self._update_zoom_label())

        self.canvas.stroke_finished.connect(self._on_stroke_finished)

        self.queue.job_progress.connect(self._on_progress)
        self.queue.job_finished.connect(self._on_finished)
        self.queue.job_failed.connect(self._on_failed)
        self.queue.queue_changed.connect(self._on_queue_changed)

        self.param_panel.values_changed.connect(self._on_params_changed)

    def _on_split_changed(self, value: int) -> None:
        self.canvas.set_split(value / 100)
        self.lbl_split.setText(f"{value}%")

    # ------------------------------------------------------------------
    # 算子导航（插件自动发现）
    # ------------------------------------------------------------------
    def _refresh_operator_list(self, prefer: Optional[str] = None) -> None:
        # 重建期间屏蔽选中信号：clear()/addItem() 都会触发 currentItemChanged，
        # 若不放行会把"列表重建"误判成用户切了算子，进而清空画布涂抹标记。
        self._building_nav = True
        try:
            self._rebuild_nav_items(prefer)
        finally:
            self._building_nav = False
        current = self.nav_list.currentItem()
        if current is not None:
            self._on_select_operator(current)

    def _rebuild_nav_items(self, prefer: Optional[str] = None) -> None:
        self.nav_list.clear()
        groups = operators_by_group()

        header_font = QFont("Microsoft YaHei UI")
        header_font.setPixelSize(10)
        header_font.setBold(True)
        header_font.setLetterSpacing(QFont.AbsoluteSpacing, 1.2)

        item_font = QFont("Microsoft YaHei UI")
        item_font.setPixelSize(12)

        for group, metas in groups.items():
            header = QListWidgetItem(group)
            header.setFlags(Qt.NoItemFlags)
            header.setSizeHint(QSize(0, 34))
            header.setFont(header_font)
            header.setForeground(QColor(theme.TEXT_DIM))
            header.setTextAlignment(Qt.AlignLeft | Qt.AlignBottom)
            self.nav_list.addItem(header)

            for meta in metas:
                item = QListWidgetItem(
                    ui_icon(OP_ICONS.get(meta.id, "image"), theme.ICON_NAV, 18, 2.0),
                    meta.name,
                )
                item.setData(Qt.UserRole, meta.id)
                item.setFont(item_font)
                item.setToolTip(meta.description)
                item.setSizeHint(QSize(0, 34))
                self.nav_list.addItem(item)

        # 优先保持原来选中的算子，否则选第一个可用算子
        target = None
        first = None
        for i in range(self.nav_list.count()):
            item = self.nav_list.item(i)
            if not (item.flags() & Qt.ItemIsSelectable):
                continue
            if first is None:
                first = item
            if prefer and item.data(Qt.UserRole) == prefer:
                target = item
                break

        self.nav_list.setCurrentItem(target or first)

    def _on_select_operator(self, current, _previous=None) -> None:
        if current is None or self._building_nav:
            return
        op_id = current.data(Qt.UserRole)
        if not op_id:
            return
        if op_id != self._current_op_id:
            # 换算子时丢弃上一个算子的涂抹标记，避免误用
            self.canvas.clear_pending_strokes()
        self._current_op_id = op_id
        op = get_operator(op_id)
        self.op_title.setText(op.meta.name)
        self.op_desc.setText(op.meta.description)
        self._update_dependency_hint(op.meta)
        self.param_panel.build(op.params())
        self.btn_run.setText(f"执行：{op.meta.name}")
        self.btn_run.setEnabled(self.session.ctx.image is not None)
        self.lbl_status.setText(f"已选择 {op.meta.name}")

        # 手动修正：直接切到遮罩视图，笔刷悬停即显示圆形笔尖
        if op_id == "manual_refine":
            self._set_view("mask")
            if self.session.ctx.mask is None:
                self.lbl_status.setText("还没有遮罩 — 先执行「智能抠图」，再来补擦边缘")
            else:
                self.lbl_status.setText(
                    "在画布上按住左键涂抹：画笔补回前景，橡皮擦掉多余部分（即时生效）"
                )
        elif op_id == "object_erase":
            self._set_view("result")
            self._sync_brush_active()
            self.lbl_status.setText(
                "在画布上涂抹要擦掉的物体（红色标记），再点「执行：智能擦除」"
            )
        else:
            self._sync_brush_active()

        self._update_undo_actions()

    def _update_dependency_hint(self, meta) -> None:
        """根据算子输入声明展示"会自动先执行什么"。"""
        deps = [f for f in getattr(meta, "inputs", []) if f != "image"]
        if not deps:
            self.info_card.setVisible(False)
            return

        names = {"mask": "抠图遮罩", "face": "人脸", "id_photo": "证件照"}
        labels = "、".join(names.get(d, d) for d in deps)
        self.info_body.setText(
            f"该功能需要{labels}。若当前图片还没有，会先自动执行一次预处理。"
        )
        self.info_card.setVisible(True)

    def _on_params_changed(self, values: dict) -> None:
        # 参数变化时同步笔刷设置
        if self._current_op_id == "manual_refine":
            self.canvas.set_brush(
                values.get("brush_mode", "add"),
                int(values.get("brush_size", 24)),
                int(values.get("brush_hardness", 70)),
            )
            self.canvas.update()
        elif self._current_op_id == "object_erase":
            # 擦除模式固定用"红色标记"笔（预览里红=会被抹掉）
            self.canvas.set_brush(
                "erase",
                int(values.get("brush_size", 48)),
                100,
            )

    # ------------------------------------------------------------------
    # 图片打开/保存
    # ------------------------------------------------------------------
    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "",
            "图片 (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)"
        )
        log.info("打开对话框返回: %r", path)
        if path:
            self._load_path(path)

    def _load_path(self, path: str) -> None:
        try:
            self.session.load_image(path)
            self._after_load()
            log.info("UI 载入成功: %s", path)
        except Exception as exc:
            log.exception("UI 载入失败: %s", path)
            QMessageBox.critical(self, "打开失败", str(exc))

    def _after_load(self) -> None:
        ctx = self.session.ctx
        self.canvas.set_image(ctx.image)
        self.canvas.set_original(self.session.original)
        self.canvas.set_mask(ctx.mask)
        self.canvas.set_cutout(bool(ctx.extra.get("preview_cutout")))
        self._set_view("result")
        self.btn_run.setEnabled(self._current_op_id is not None)
        name = Path(self.session.file_path or "").name
        self.lbl_status.setText(f"已打开 {name}")
        self._update_image_chip()
        self.setWindowTitle(f"Image Studio — {name}" if name else self.BASE_TITLE)
        self._update_undo_actions()
        self._sync_brush_active()

    def _update_image_chip(self) -> None:
        """视图条上的图片元信息：文件名 · 尺寸 · 格式。"""
        ctx = self.session.ctx
        if ctx.image is None:
            self.lbl_image_chip.setVisible(False)
            return
        h, w = ctx.image.shape[:2]
        suffix = Path(self.session.file_path or "").suffix.lstrip(".").upper()
        name = Path(self.session.file_path or "").name
        fmt = f" · {suffix}" if suffix else ""
        self.lbl_image_chip.setText(f"{name}{fmt}   {w} × {h}")
        self.lbl_image_chip.setVisible(True)

    def _close_image(self) -> None:
        """关闭当前图片，回到空画布状态。"""
        if self.session.ctx.image is None:
            self.lbl_status.setText("当前没有打开的图片")
            return

        # 有未导出的编辑时二次确认
        if self.session.extra_has_edit() or self.session.ctx.mask is not None:
            reply = QMessageBox.question(
                self, "关闭图片",
                "关闭后未导出的编辑会丢失，确定关闭当前图片？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        # 有任务在跑先取消，避免后台结果写回已清空的会话
        if self.btn_cancel.isVisible():
            self.queue.cancel_current()
            self._set_running(False)

        name = Path(self.session.file_path).name if self.session.file_path else ""
        self.session.close()
        self.canvas.clear()
        self.lbl_image_chip.setVisible(False)
        self._set_view("result")
        self.split_slider.setValue(50)
        self.btn_run.setEnabled(False)
        self.setWindowTitle(self.BASE_TITLE)
        self.lbl_status.setText(
            "已关闭图片 — 把图片拖到窗口任意位置，或按 Ctrl+O 打开"
        )
        self._update_undo_actions()
        log.info("关闭图片: %s", name or "(无文件名)")

    def _save_image(self) -> None:
        if self.session.ctx.image is None:
            return
        default = self.session.file_path or "output.png"
        self._do_save(default)

    def _save_image_as(self) -> None:
        if self.session.ctx.image is None:
            return
        path, selected = QFileDialog.getSaveFileName(
            self, "导出图片", self.session.file_path or "output.png",
            "PNG (*.png);;JPEG (*.jpg);;WebP (*.webp)"
        )
        if path:
            self._do_save(path, selected)

    def _do_save(self, path: str, selected: str = "") -> None:
        try:
            fmt = None
            if "JPEG" in selected:
                fmt = "jpg"
            elif "WebP" in selected:
                fmt = "webp"
            elif "PNG" in selected:
                fmt = "png"

            ctx = self.session.ctx
            image = ctx.image
            if config.settings["aigc_watermark"]:
                from app.services.export import add_visible_watermark

                # 仅 AI 修改过的图加可见水印
                if self.session.extra_has_edit():
                    image = add_visible_watermark(image)

            # 抠图结果导出为透明 PNG：alpha 取 mask
            if ctx.extra.get("preview_cutout") and ctx.mask is not None:
                from app.services.export import with_alpha

                image = with_alpha(image, ctx.mask)

            out = export(image, path, fmt=fmt, dpi=ctx.extra.get("dpi"))
            self.lbl_status.setText(f"已导出: {out}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))

    def _reset_image(self) -> None:
        if self.session.original is None:
            return
        self.session.reset()
        self._after_load()
        self.lbl_status.setText("已重置为原图")

    # ------------------------------------------------------------------
    # 视图切换
    # ------------------------------------------------------------------
    def _set_view(self, mode: str) -> None:
        self._view_mode = mode
        self.canvas.set_view_mode(mode)
        self.btn_view_result.setChecked(mode == "result")
        self.btn_view_compare.setChecked(mode == "compare")
        self.btn_view_mask.setChecked(mode == "mask")
        self.compare_bar.setVisible(mode == "compare")
        self._sync_brush_active()

    def _sync_brush_active(self) -> None:
        """决定画布是否进入绘制态。

        - 手动修正：必须已有 mask 且在看遮罩视图（否则画了看不见，容易误操作）
        - 智能擦除：只要有图就能涂，涂抹标出的是"要填掉的洞"
        """
        op = self._current_op_id
        if op == "manual_refine":
            active = self._view_mode == "mask" and self.session.ctx.mask is not None
        elif op == "object_erase":
            active = self.session.ctx.image is not None
        else:
            active = False
        self.canvas.set_brush_active(active)

    def _select_operator(self, op_id: str) -> bool:
        """按 id 选中左侧导航里的算子（供工具栏快捷入口使用）。"""
        for i in range(self.nav_list.count()):
            item = self.nav_list.item(i)
            if item.data(Qt.UserRole) == op_id:
                self.nav_list.setCurrentItem(item)
                return True
        return False

    def _set_brush_mode(self, mode: str) -> None:
        """工具栏的画笔/橡皮：没在「手动修正」下就自动切过去，并进入遮罩绘制态。"""
        if self.session.ctx.image is None:
            self.lbl_status.setText("请先打开图片")
            return
        if self._current_op_id == "object_erase":
            self.lbl_status.setText(
                "智能擦除模式下直接在画布上涂抹要擦掉的物体即可，笔刷颜色固定为红色标记"
            )
            return
        if self.session.ctx.mask is None:
            self.lbl_status.setText("请先执行一次「智能抠图」，再手工修边")
            return

        if self._current_op_id != "manual_refine" and not self._select_operator(
            "manual_refine"
        ):
            return

        self.param_panel.set_values({"brush_mode": mode})
        self.canvas.set_brush(
            mode,
            int(self.param_panel.values().get("brush_size", 24)),
            int(self.param_panel.values().get("brush_hardness", 70)),
        )
        self._set_view("mask")
        label = "画笔（补回前景）" if mode == "add" else "橡皮（擦掉多余部分）"
        self.lbl_status.setText(f"{label} — 在画布上按住左键涂抹，笔画即时生效")

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def _run_current(self) -> None:
        if not self._current_op_id or self.session.ctx.image is None:
            return

        op_id = self._current_op_id
        options = self.param_panel.values()

        if op_id == "manual_refine":
            # 笔画在落笔时已写入 mask，这里的 strokes 只用于「重置」时的校验
            pending = list(self.canvas._pending_strokes) or list(
                self.session.ctx.extra.get("strokes", [])
            )
            options["strokes"] = pending
            if self.session.ctx.mask is None:
                self.lbl_status.setText("还没有遮罩 — 先执行「智能抠图」，再来手工修边")
                return
            if not options.get("reset"):
                self.lbl_status.setText(
                    "笔刷改动已即时生效，无需点执行；勾选「重置为自动结果」可回到自动抠图"
                )
                return
            if not pending:
                self.lbl_status.setText(
                    "当前没有手工修正可重置 — 画几笔再重置，或直接用 Ctrl+Z 撤销"
                )
                return

        if op_id == "object_erase":
            marks = list(self.canvas._pending_strokes)
            options["strokes"] = marks
            if options.get("reset"):
                options["strokes"] = []
            elif not marks:
                self.lbl_status.setText("请先在画布上涂抹要擦除的物体（按住左键拖动）")
                return

        self._set_running(True)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.lbl_status.setText("排队中...")

        # 工作线程签名: fn(*args, _progress=, _should_cancel=)
        self.queue.submit(self.pipeline.run, op_id, options)

    def _set_running(self, running: bool) -> None:
        self.btn_run.setEnabled(not running and self._current_op_id is not None)
        self.btn_cancel.setVisible(running)
        # 运行中锁定导航，避免切算子导致状态错乱
        self.nav_list.setEnabled(not running)
        self.lbl_shortcut_hint.setVisible(running)
        if running:
            self.canvas.setCursor(Qt.BusyCursor)
            self.progress.setVisible(True)
        else:
            self.canvas.unsetCursor()
            self.progress.setVisible(False)

    # ------------------------------------------------------------------
    # 笔画
    # ------------------------------------------------------------------
    def _on_stroke_finished(self, strokes: list) -> None:
        """笔画完成：手动修正立即写 mask；智能擦除只累计标记，等执行时再填。"""
        if not strokes:
            return

        if self._current_op_id == "object_erase":
            n = len(self.canvas._pending_strokes)
            self.lbl_status.setText(
                f"已标记 {n} 笔 — 继续涂抹或点「执行：智能擦除」开始填充"
            )
            self.btn_run.setEnabled(True)
            self._update_undo_actions()
            return

        if self.session.ctx.mask is None:
            return
        from app.operators.manual_refine import apply_strokes

        vals = self.param_panel.values()
        self.session.push_undo()
        self.session.ctx.mask = apply_strokes(
            self.session.ctx.mask,
            strokes,
            mode=vals.get("brush_mode", "add"),
            default_size=int(vals.get("brush_size", 24)),
            hardness=int(vals.get("brush_hardness", 70)),
        )
        self.session.ctx.extra["strokes"] = list(
            self.session.ctx.extra.get("strokes", [])
        ) + strokes
        self.canvas.set_mask(self.session.ctx.mask)
        self.canvas.set_cutout(bool(self.session.ctx.extra.get("preview_cutout")))
        self.canvas.clear_pending_strokes()
        self.lbl_status.setText("遮罩已修正")
        self._update_undo_actions()

    # ------------------------------------------------------------------
    # 任务回调
    # ------------------------------------------------------------------
    def _on_progress(self, job_id: str, pct: int, stage: str) -> None:
        self.progress.setValue(pct)
        self.lbl_status.setText(f"{stage}  {pct}%")

    def _on_finished(self, job_id: str, result) -> None:
        self._set_running(False)
        if isinstance(result, dict) and result.get("cancelled"):
            self.lbl_status.setText("已取消")
            return

        ctx = self.session.ctx
        cutout = bool(ctx.extra.get("preview_cutout"))
        self.canvas.set_image(ctx.image)
        self.canvas.set_mask(ctx.mask)
        self.canvas.set_cutout(cutout)

        # 抠图后直接看"背景已移除"的结果，需要修边再切遮罩视图
        if self._current_op_id == "matting":
            self._set_view("result")
            self.lbl_status.setText(
                "抠图完成 — 背景已移除（导出为透明 PNG），需要修边可切「遮罩」"
            )
        elif self._current_op_id == "manual_refine":
            # 重置执行完把勾选取消，避免下次误触
            self.param_panel.set_values({"reset": False})
            self.lbl_status.setText("已重置为自动抠图结果")
            self._sync_brush_active()
        elif self._current_op_id == "object_erase":
            # 涂完就清掉标记，否则会重复擦同一块
            self.canvas.clear_pending_strokes()
            if self.param_panel.values().get("reset"):
                self.param_panel.set_values({"reset": False})
                self.lbl_status.setText("选区已清空")
            else:
                elapsed = result.get("elapsed", 0) if isinstance(result, dict) else 0
                self.lbl_status.setText(
                    f"擦除完成 ({elapsed:.2f}s) — 可继续涂抹别处，或 Ctrl+Z 撤销"
                )
        else:
            elapsed = result.get("elapsed", 0) if isinstance(result, dict) else 0
            self.lbl_status.setText(f"完成 ({elapsed:.2f}s)")

        # 刷新可用算子（依赖已补齐）
        self.btn_run.setEnabled(self._current_op_id is not None)
        self._update_undo_actions()
        self._sync_brush_active()

    def _on_failed(self, job_id: str, error: str) -> None:
        self._set_running(False)
        if error == "已取消":
            self.lbl_status.setText("任务已取消")
            return
        self.lbl_status.setText(f"失败: {error}")
        QMessageBox.warning(self, "处理失败", error)

    def _on_queue_changed(self, count: int) -> None:
        self.lbl_queue.setText(f"队列 {count}" if count else "")
        self.lbl_queue.setVisible(bool(count))

    # ------------------------------------------------------------------
    # 撤销/重做
    # ------------------------------------------------------------------
    def _undo(self) -> None:
        # 智能擦除：优先撤掉画布上的涂抹标记（它们还没进撤销栈）
        if self._current_op_id == "object_erase" and self.canvas.pop_pending_stroke():
            n = self.canvas.stroke_count()
            self.lbl_status.setText(
                f"已撤回一笔标记（剩 {n} 笔）" if n else "已清空涂抹标记"
            )
            return
        if self.session.undo():
            self._refresh_from_session()
            self.lbl_status.setText("已撤销")

    def _redo(self) -> None:
        if self.session.redo():
            self._refresh_from_session()
            self.lbl_status.setText("已重做")

    def _refresh_from_session(self) -> None:
        ctx = self.session.ctx
        self.canvas.set_image(ctx.image)
        self.canvas.set_mask(ctx.mask)
        self.canvas.set_cutout(bool(ctx.extra.get("preview_cutout")))
        self._update_undo_actions()

    def _update_undo_actions(self) -> None:
        if "undo" in self._actions:
            pending = (
                self._current_op_id == "object_erase" and self.canvas.stroke_count() > 0
            )
            self._actions["undo"].setEnabled(self.session.can_undo or pending)
        if "redo" in self._actions:
            self._actions["redo"].setEnabled(self.session.can_redo)

    # ------------------------------------------------------------------
    # 批量
    # ------------------------------------------------------------------
    def _batch_process(self) -> None:
        if self._current_op_id is None:
            QMessageBox.information(self, "批量处理", "请先选择一个功能")
            return
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not folder:
            return
        from app.services.batch import collect_images

        try:
            files = collect_images(folder)
        except Exception as exc:
            QMessageBox.critical(self, "错误", str(exc))
            return
        if not files:
            QMessageBox.information(self, "批量处理", "该文件夹没有图片")
            return

        reply = QMessageBox.question(
            self, "批量处理",
            f"将对 {len(files)} 张图片执行「{get_operator(self._current_op_id).meta.name}」，继续？",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self.session.extra["batch_files"] = [str(f) for f in files]
        options = self.param_panel.values()
        self._set_running(True)
        self.progress.setVisible(True)
        self.queue.submit(self.pipeline.run_batch, self._current_op_id, options)

    # ------------------------------------------------------------------
    # 其他
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # HTTP 接口
    # ------------------------------------------------------------------
    def _open_api_dialog(self) -> None:
        if self._api_dialog is None:
            self._api_dialog = ApiDialog(self.api, self)
            self._api_dialog.state_changed.connect(self._on_api_state_changed)
        self._api_dialog.show()
        self._api_dialog.raise_()
        self._api_dialog.activateWindow()

    def _on_api_state_changed(self, running: bool) -> None:
        self._update_api_chip()
        if running:
            self.lbl_status.setText(f"HTTP 接口已开启 — {self.api.local_url}")
        else:
            self.lbl_status.setText("HTTP 接口已关闭")

    def _update_api_chip(self) -> None:
        running = self.api.running
        self.btn_api.setVisible(running)
        if running:
            self.btn_api.setText(f"● 接口 {self.api.port}")
            self.btn_api.setToolTip(f"{self.api.local_url}\n点击管理 HTTP 接口")

    def _autostart_api(self) -> None:
        port = int(config.settings.get("api_port", DEFAULT_PORT))
        host = str(config.settings.get("api_host", HOST_LOCAL))
        try:
            self.api.start(port, host)
        except ServiceError as exc:
            log.warning("接口自启动失败: %s", exc)
            self.lbl_status.setText(f"接口自启动失败：{exc}")
            return
        self._update_api_chip()
        log.info("接口已随界面启动: %s", self.api.local_url)

    def closeEvent(self, event) -> None:  # noqa: N802
        # 退出时必须把监听端口放掉，否则下次启动会被自己的残留端口挡住
        try:
            self.api.stop()
        except Exception:  # noqa: BLE001 关闭流程不能被服务异常拦住
            log.exception("关闭 HTTP 接口失败")
        if self._api_dialog is not None:
            self._api_dialog.close()
        super().closeEvent(event)

    def _unload_idle_models(self) -> None:
        from app.infra.model_store import store

        freed = store.unload_idle()
        report = store.memory_report()
        if report["loaded"]:
            self.lbl_memory.setText(f"模型 {report['total_mb']:.0f}MB")
            self.lbl_memory.setVisible(True)
        elif freed:
            self.lbl_memory.setText("")
            self.lbl_memory.setVisible(False)

    def _update_zoom_label(self) -> None:
        self.lbl_zoom.setText(f"{int(round(self.canvas.zoom_level() * 100))}%")

    # ---- 拖拽 ----
    IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            log.info("拖拽进入 (含 URL)")
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        log.info("拖放事件到达")
        if event.mimeData().hasUrls():
            self.handle_drop_urls(event.mimeData().urls())
            event.acceptProposedAction()

    def handle_drop_urls(self, urls) -> None:
        """统一处理拖入/画布转发来的文件列表。"""
        paths = [u.toLocalFile() for u in urls if u.isLocalFile() and u.toLocalFile()]
        log.info("拖入文件: %s", paths)
        if not paths:
            self.lbl_status.setText("拖入的内容不是文件")
            return
        images = [p for p in paths if Path(p).suffix.lower() in self.IMAGE_SUFFIXES]
        if not images:
            self.lbl_status.setText("拖入的不是支持的图片格式")
            return
        self._load_path(images[0])
        if len(images) > 1:
            self.lbl_status.setText(
                self.lbl_status.text() + f"（另有 {len(images) - 1} 张未处理）"
            )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_zoom_label()
