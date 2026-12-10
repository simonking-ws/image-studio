"""参数面板：根据算子的 ParamSpec 自动生成控件。

算子完全不依赖 Qt，只声明数据结构；UI 据此渲染。
新增算子无需写任何 UI 代码。
"""
from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.operator import ParamSpec

from .. import theme

LABEL_WIDTH = 72
CONTROL_HEIGHT = 28


class ParamPanel(QWidget):
    """由 ParamSpec 列表生成的参数面板。"""

    values_changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._specs: list = []
        self._widgets: dict = {}
        self._suppress = False

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(16, 14, 16, 16)
        self._root.setSpacing(0)

        self._caption = QLabel("参数")
        self._caption.setObjectName("panelCaption")
        self._caption.setContentsMargins(2, 0, 0, 8)
        self._caption.setVisible(False)
        self._root.addWidget(self._caption)

        # 参数收进一张浅色分组卡：参数少时面板不会显得空散
        self._card = QFrame()
        self._card.setObjectName("sectionCard")
        card_lay = QVBoxLayout(self._card)
        card_lay.setContentsMargins(12, 14, 12, 14)
        card_lay.setSpacing(0)

        self._form_host = QWidget()
        self._form = QFormLayout(self._form_host)
        self._form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._form.setFormAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self._form.setRowWrapPolicy(QFormLayout.DontWrapRows)
        self._form.setHorizontalSpacing(10)
        self._form.setVerticalSpacing(13)
        self._form.setContentsMargins(0, 0, 0, 0)
        card_lay.addWidget(self._form_host)
        self._root.addWidget(self._card)
        self._root.addStretch(1)

        self._labels: dict = {}  # param name -> QLabel

    # ------------------------------------------------------------------
    def build(self, specs: list, values: Optional[dict] = None) -> None:
        """根据 specs 重建面板。"""
        self._suppress = True
        # 清空旧控件
        while self._form.rowCount():
            self._form.removeRow(0)
        self._widgets.clear()
        self._labels.clear()
        self._specs = specs or []

        values = values or {}
        for spec in self._specs:
            widget = self._make_widget(spec, values.get(spec.name, spec.default))
            self._widgets[spec.name] = widget

            label = QLabel(spec.label)
            label.setObjectName("paramLabel")
            label.setFixedWidth(LABEL_WIDTH)
            if spec.help:
                label.setToolTip(spec.help)
                widget.setToolTip(spec.help)
            self._labels[spec.name] = label
            self._form.addRow(label, widget)

        self._suppress = False
        self._caption.setVisible(bool(self._specs))
        self._card.setVisible(bool(self._specs))
        self._apply_visibility()
        self.values_changed.emit(self.values())

    def _make_widget(self, spec: ParamSpec, value: Any) -> QWidget:
        if spec.type == "bool":
            host = QWidget()
            lay = QHBoxLayout(host)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(0)
            w = QCheckBox()
            w.setCursor(Qt.PointingHandCursor)
            w.setChecked(bool(value))
            w.toggled.connect(self._on_changed)
            lay.addWidget(w)
            lay.addStretch(1)
            return host

        if spec.type == "choice":
            w = QComboBox()
            w.setCursor(Qt.PointingHandCursor)
            w.setMinimumHeight(CONTROL_HEIGHT)
            for v, label in spec.choices or []:
                w.addItem(label, v)
            idx = w.findData(value)
            w.setCurrentIndex(max(0, idx))
            w.currentIndexChanged.connect(self._on_changed)
            return w

        if spec.type in ("int", "float"):
            # 用滑块 + 数值框组合，操作更直观
            container = QWidget()
            lay = QHBoxLayout(container)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(8)

            is_int = spec.type == "int"
            lo = spec.min if spec.min is not None else (0 if is_int else 0.0)
            hi = spec.max if spec.max is not None else (100 if is_int else 100.0)
            step = spec.step or (1 if is_int else 0.1)

            slider = QSlider(Qt.Horizontal)
            slider.setCursor(Qt.PointingHandCursor)
            slider.setRange(0, int((hi - lo) / step))
            spin = QSpinBox() if is_int else QDoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setFixedWidth(56)
            spin.setMinimumHeight(CONTROL_HEIGHT)
            spin.setAlignment(Qt.AlignCenter)
            if not is_int:
                spin.setDecimals(2)

            val = float(value)
            val = max(lo, min(hi, val))
            slider.setValue(int((val - lo) / step))
            spin.setValue(val)

            def on_slider(v, _lo=lo, _step=step, _spin=spin, _is=is_int):
                if self._suppress:
                    return
                real = _lo + v * _step
                _spin.blockSignals(True)
                _spin.setValue(int(real) if _is else round(real, 2))
                _spin.blockSignals(False)
                self._on_changed()

            def on_spin(v, _slider=slider, _lo=lo, _step=step, _is=is_int):
                if self._suppress:
                    return
                _slider.blockSignals(True)
                _slider.setValue(int((v - _lo) / _step))
                _slider.blockSignals(False)
                self._on_changed()

            slider.valueChanged.connect(on_slider)
            spin.valueChanged.connect(on_spin)
            lay.addWidget(slider, 1)
            lay.addWidget(spin)
            container._spin = spin
            return container

        if spec.type == "color":
            w = QPushButton()
            w.setCursor(Qt.PointingHandCursor)
            w.setFixedHeight(CONTROL_HEIGHT)
            color = str(value or "#FFFFFF")
            w.setStyleSheet(self._color_style(color))
            w.setProperty("_color", color)
            w.clicked.connect(lambda checked=False, _w=w, _s=spec: self._pick_color(_w, _s))
            return w

        if spec.type == "file":
            # 文件路径：输入框 + 浏览按钮
            container = QWidget()
            lay = QHBoxLayout(container)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(6)
            edit = QLineEdit(str(value or ""))
            edit.setMinimumHeight(CONTROL_HEIGHT)
            edit.setPlaceholderText(spec.help or "文件路径")
            edit.textChanged.connect(self._on_changed)
            btn = QPushButton("浏览")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedSize(44, CONTROL_HEIGHT)
            btn.clicked.connect(
                lambda checked=False, _e=edit, _s=spec: self._pick_file(_e, _s)
            )
            lay.addWidget(edit, 1)
            lay.addWidget(btn)
            container._edit = edit
            return container

        # str
        w = QLineEdit(str(value or ""))
        w.setMinimumHeight(CONTROL_HEIGHT)
        w.textChanged.connect(self._on_changed)
        return w

    @staticmethod
    def _color_style(color: str) -> str:
        border = theme.COLOR_SWATCH_BORDER
        hover = theme.ACCENT
        return (
            f"QPushButton{{background-color:{color};"
            f" border:1px solid {border};"
            f" border-radius:7px; color:transparent;}}"
            f" QPushButton:hover{{border:1px solid {hover};}}"
        )

    def _pick_color(self, button: QPushButton, spec: ParamSpec) -> None:
        current = button.property("_color") or "#FFFFFF"
        from PySide6.QtGui import QColor

        color = QColorDialog.getColor(QColor(current), self, f"选择{spec.label}")
        if color.isValid():
            hex_color = color.name()
            button.setProperty("_color", hex_color)
            button.setStyleSheet(self._color_style(hex_color))
            self._on_changed()

    def _pick_file(self, edit: QLineEdit, spec: ParamSpec) -> None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(
            self,
            f"选择{spec.label}",
            edit.text() or "",
            "图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;所有文件 (*)",
        )
        if path:
            edit.setText(path)

    # ------------------------------------------------------------------
    def _on_changed(self, *_args) -> None:
        if self._suppress:
            return
        self._apply_visibility()
        self.values_changed.emit(self.values())

    def _apply_visibility(self) -> None:
        """根据 visible_when 显隐控件。"""
        current = self.values()
        for spec in self._specs:
            widget = self._widgets.get(spec.name)
            if widget is None:
                continue
            visible = True
            if spec.visible_when:
                for key, expected in spec.visible_when.items():
                    if current.get(key) != expected:
                        visible = False
                        break
            widget.setVisible(visible)
            label = self._labels.get(spec.name)
            if label is not None:
                label.setVisible(visible)

    # ------------------------------------------------------------------
    def values(self) -> dict:
        out: dict = {}
        for spec in self._specs:
            w = self._widgets.get(spec.name)
            if w is None:
                continue
            if spec.type == "bool":
                box = w.findChild(QCheckBox) or w
                out[spec.name] = box.isChecked()
            elif spec.type == "choice":
                out[spec.name] = w.currentData()
            elif spec.type in ("int", "float"):
                spin = getattr(w, "_spin", None)
                if spin is None:
                    spin = w
                val = spin.value()
                out[spec.name] = int(val) if spec.type == "int" else float(val)
            elif spec.type == "color":
                out[spec.name] = w.property("_color")
            elif spec.type == "file":
                out[spec.name] = w._edit.text()
            else:
                out[spec.name] = w.text()
        return out

    def set_values(self, values: dict) -> None:
        self._suppress = True
        for name, value in values.items():
            w = self._widgets.get(name)
            if w is None:
                continue
            spec = next((s for s in self._specs if s.name == name), None)
            if spec is None:
                continue
            if spec.type == "bool":
                box = w.findChild(QCheckBox) or w
                box.setChecked(bool(value))
            elif spec.type == "choice":
                idx = w.findData(value)
                if idx >= 0:
                    w.setCurrentIndex(idx)
            elif spec.type in ("int", "float"):
                spin = getattr(w, "_spin", w)
                spin.setValue(value)
            elif spec.type == "color":
                c = str(value)
                w.setProperty("_color", c)
                w.setStyleSheet(self._color_style(c))
            elif spec.type == "file":
                w._edit.setText(str(value))
            else:
                w.setText(str(value))
        self._suppress = False
        self._apply_visibility()
