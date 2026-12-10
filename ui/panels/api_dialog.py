"""HTTP 接口开关对话框。

开启后界面进程本身就是一个 REST 服务：curl / 前端 fetch 直接调用，
模型只加载一份，处理在后台线程串行执行，不卡界面。
关闭对话框不会停服务 —— 只有点「停止接口」或退出程序才会停。
"""
from __future__ import annotations

from PySide6.QtCore import QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from app.api.service import (
    DEFAULT_PORT,
    HOST_LAN,
    HOST_LOCAL,
    ApiService,
    ServiceError,
)
from app.infra import config

from .. import theme


def _host_label(host: str) -> str:
    return "仅本机，外部设备无法访问" if host == HOST_LOCAL else "监听所有网卡，同网段设备可访问"


def _fmt_uptime(seconds: float) -> str:
    sec = int(max(0.0, seconds))
    if sec < 5:
        return "刚刚"
    if sec < 60:
        return f"{sec} 秒"
    if sec < 3600:
        return f"{sec // 60} 分 {sec % 60} 秒"
    return f"{sec // 3600} 小时 {(sec % 3600) // 60} 分"


class ApiDialog(QDialog):
    """接口开关 + 端口设置。"""

    state_changed = Signal(bool)

    def __init__(self, service: ApiService, parent=None) -> None:
        super().__init__(parent)
        self.service = service
        self.setWindowTitle("HTTP 接口")
        self.setMinimumWidth(572)
        self.setSizeGripEnabled(False)
        self._build()
        self.refresh()

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(11)

        title = QLabel("HTTP 接口")
        title.setObjectName("opTitle")
        lay.addWidget(title)

        desc = QLabel(
            "开启后，本程序就是一个本地 REST 服务：脚本、前端页面或局域网内的"
            "其它设备都能直接调用这里的图片处理能力。与界面共用同一进程，"
            "模型只加载一份。"
        )
        desc.setObjectName("opDesc")
        desc.setWordWrap(True)
        lay.addWidget(desc)

        lay.addWidget(self._build_status_card())
        lay.addLayout(self._build_form())

        self.chk_auto = QCheckBox("下次启动界面时自动开启")
        self.chk_auto.setChecked(bool(config.settings.get("api_autostart")))
        self.chk_auto.toggled.connect(self._on_auto_toggled)
        lay.addWidget(self.chk_auto)

        ex_title = QLabel("调用示例")
        ex_title.setObjectName("sectionLabel")
        ex_title.setFont(theme.section_font(9))
        lay.addWidget(ex_title)

        self.txt_example = QPlainTextEdit()
        self.txt_example.setObjectName("codeBox")
        self.txt_example.setReadOnly(True)
        self.txt_example.setFixedHeight(128)
        self.txt_example.setLineWrapMode(QPlainTextEdit.NoWrap)
        lay.addWidget(self.txt_example)

        lay.addLayout(self._build_buttons())

        # 运行时长每秒走一格，让用户一眼确认服务还活着
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._tick)

    def _build_status_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("infoCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 11, 14, 12)
        cl.setSpacing(5)

        row = QHBoxLayout()
        row.setSpacing(7)
        self.lbl_dot = QLabel("●")
        self.lbl_dot.setStyleSheet(f"font-size: 12px; color: {theme.TEXT_DIM};")
        row.addWidget(self.lbl_dot)

        self.lbl_state = QLabel("未启动")
        self.lbl_state.setStyleSheet(
            f"font-size: 10.5px; font-weight: 700; color: {theme.TEXT_DIM};"
        )
        row.addWidget(self.lbl_state)
        row.addStretch(1)

        self.btn_copy = QPushButton("复制地址")
        self.btn_copy.setToolTip("把接口地址复制到剪贴板")
        self.btn_copy.clicked.connect(self._copy_url)
        row.addWidget(self.btn_copy)

        self.btn_open = QPushButton("接口文档")
        self.btn_open.setToolTip("在浏览器中打开接口说明页")
        self.btn_open.clicked.connect(self._open_docs)
        row.addWidget(self.btn_open)
        cl.addLayout(row)

        self.lbl_url = QLabel("")
        self.lbl_url.setObjectName("apiUrl")
        self.lbl_url.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cl.addWidget(self.lbl_url)

        self.lbl_detail = QLabel("")
        self.lbl_detail.setObjectName("hintText")
        self.lbl_detail.setWordWrap(True)
        cl.addWidget(self.lbl_detail)
        return card

    def _build_form(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(9)

        lbl_port = QLabel("端口")
        lbl_port.setObjectName("paramLabel")
        row.addWidget(lbl_port)

        self.spin_port = QSpinBox()
        self.spin_port.setRange(1024, 65535)
        self.spin_port.setValue(int(config.settings.get("api_port", DEFAULT_PORT)))
        self.spin_port.setFixedWidth(104)
        self.spin_port.setToolTip("1024–65535；被占用时换一个即可")
        self.spin_port.valueChanged.connect(self._sync_preview)
        row.addWidget(self.spin_port)

        lbl_host = QLabel("监听范围")
        lbl_host.setObjectName("paramLabel")
        row.addSpacing(10)
        row.addWidget(lbl_host)

        self.cmb_host = QComboBox()
        self.cmb_host.addItem("仅本机（127.0.0.1）", HOST_LOCAL)
        self.cmb_host.addItem("局域网（0.0.0.0）", HOST_LAN)
        saved_host = str(config.settings.get("api_host", HOST_LOCAL))
        idx = self.cmb_host.findData(saved_host)
        self.cmb_host.setCurrentIndex(max(0, idx))
        self.cmb_host.setMinimumWidth(190)
        self.cmb_host.currentIndexChanged.connect(self._sync_preview)
        row.addWidget(self.cmb_host)
        row.addStretch(1)
        return row

    def _build_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(9)

        self.btn_start = QPushButton("开启接口")
        self.btn_start.setObjectName("primary")
        self.btn_start.setMinimumWidth(120)
        self.btn_start.clicked.connect(self._start)
        row.addWidget(self.btn_start)

        self.btn_stop = QPushButton("停止接口")
        self.btn_stop.setObjectName("danger")
        self.btn_stop.setMinimumWidth(104)
        self.btn_stop.clicked.connect(self._stop)
        row.addWidget(self.btn_stop)

        row.addStretch(1)
        btn_close = QPushButton("关闭")
        btn_close.setMinimumWidth(84)
        btn_close.clicked.connect(self.close)
        row.addWidget(btn_close)
        return row

    # ------------------------------------------------------------------
    # 状态同步
    # ------------------------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        st = self.service.status()
        running = bool(st["running"])

        if running:
            # 服务可能在别处被启动（如自启动），回填真实端口/网卡
            self.spin_port.blockSignals(True)
            self.spin_port.setValue(int(st["port"]))
            self.spin_port.blockSignals(False)
            idx = self.cmb_host.findData(st["host"])
            if idx >= 0:
                self.cmb_host.blockSignals(True)
                self.cmb_host.setCurrentIndex(idx)
                self.cmb_host.blockSignals(False)

        self.spin_port.setEnabled(not running)
        self.cmb_host.setEnabled(not running)
        self.btn_start.setVisible(not running)
        self.btn_stop.setVisible(running)
        self.btn_copy.setEnabled(running)
        self.btn_open.setEnabled(running)

        if running:
            self.lbl_dot.setStyleSheet(f"font-size: 12px; color: {theme.OK};")
            self.lbl_state.setText("运行中")
            self.lbl_state.setStyleSheet(
                f"font-size: 10.5px; font-weight: 700; color: {theme.OK};"
            )
            self.lbl_url.setText(st["local_url"])
        else:
            error = str(st.get("error") or "")
            self.lbl_dot.setStyleSheet(f"font-size: 12px; color: {theme.TEXT_DIM};")
            self.lbl_state.setText("启动失败" if error else "未启动")
            self.lbl_state.setStyleSheet(
                f"font-size: 10.5px; font-weight: 700; color: "
                f"{theme.DANGER if error else theme.TEXT_DIM};"
            )
            self.lbl_url.setText(f"http://{HOST_LOCAL}:{self.spin_port.value()}")

        self._apply_detail(st)
        self._sync_preview()

    def _apply_detail(self, st: dict) -> None:
        """状态卡第二行：运行时长 / 错误原因。"""
        if st["running"]:
            detail = f"已运行 {_fmt_uptime(st['uptime'])} · {_host_label(st['host'])}"
            if st["host"] == HOST_LAN:
                detail += f" · 局域网 {st['lan_url']}"
            self.lbl_detail.setStyleSheet("")
            self.lbl_detail.setText(detail)
            if not self._tick_timer.isActive():
                self._tick_timer.start()
        else:
            error = str(st.get("error") or "")
            if error:
                self.lbl_detail.setStyleSheet(f"color: {theme.DANGER};")
                self.lbl_detail.setText(error)
            else:
                self.lbl_detail.setStyleSheet("")
                self.lbl_detail.setText("开启后接口常驻，关闭本窗口不影响服务")
            self._tick_timer.stop()

    def _tick(self) -> None:
        if not self.service.running:
            self._tick_timer.stop()
            self.refresh()
            return
        self._apply_detail(self.service.status())

    def _sync_preview(self) -> None:
        """未运行时，地址与示例跟随端口/网卡变化。"""
        st = self.service.status()
        if not st["running"]:
            self.lbl_url.setText(f"http://{HOST_LOCAL}:{self.spin_port.value()}")
        self.txt_example.setPlainText(_examples(self.spin_port.value()))

    # ------------------------------------------------------------------
    # 行为
    # ------------------------------------------------------------------
    def _start(self) -> None:
        port = self.spin_port.value()
        host = self.cmb_host.currentData()
        try:
            self.service.start(port, host)
        except ServiceError as exc:
            self.lbl_state.setText("启动失败")
            self.lbl_detail.setStyleSheet(f"color: {theme.DANGER};")
            self.lbl_detail.setText(str(exc))
            QMessageBox.warning(self, "无法开启接口", str(exc))
            return

        config.settings["api_port"] = int(self.service.port)
        config.settings["api_host"] = self.service.host
        config.save(config.settings)
        self.refresh()
        self.state_changed.emit(True)

    def _stop(self) -> None:
        self.service.stop()
        self.refresh()
        self.state_changed.emit(False)

    def _copy_url(self) -> None:
        url = self.service.local_url or self.lbl_url.text()
        QGuiApplication.clipboard().setText(url)
        self.btn_copy.setText("已复制")
        QTimer.singleShot(1400, lambda: self.btn_copy.setText("复制地址"))

    def _open_docs(self) -> None:
        url = self.service.local_url
        if url:
            QDesktopServices.openUrl(QUrl(url + "/"))

    def _on_auto_toggled(self, checked: bool) -> None:
        config.settings["api_autostart"] = bool(checked)
        config.save(config.settings)


def _examples(port: int) -> str:
    base = f"http://{HOST_LOCAL}:{port}"
    return (
        "# 图片直传，直接拿回 PNG（多步用逗号串联）\n"
        f'curl --data-binary "@photo.jpg" -H "Content-Type: image/jpeg" \\\n'
        f'  "{base}/api/process?steps=matting&raw=1" -o cutout.png\n'
        "\n"
        "# 查算子与参数 schema\n"
        f"curl {base}/api/operators"
    )
