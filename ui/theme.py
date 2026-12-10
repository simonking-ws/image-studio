"""统一界面主题：双套配色（深色 / 亮色）+ 全局 QSS。

设计取向：专业修图工具
- 三级分层：窗口 < 面板 < 卡片，画布独立底色，让图像成为视觉焦点
- 单一强调色（蓝），只用于主操作与选中态
- 大圆角 + 细边框 + 充足留白，弱化"系统控件"感

两套主题共用同一份 QSS 模板，差异全部收敛到 PALETTES 里的语义色。
运行时 set_theme() 会更新本模块的全局名字并重新 setStyleSheet，
其它模块统一用 `theme.XXX` 读取，不要 `from .theme import XXX`（否则拿到旧值）。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QIcon

ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ----------------------------------------------------------------------
# 深色调色板
# ----------------------------------------------------------------------
_DARK = {
    # 层次
    "BG": "#0F1116",
    "BG_ELEV": "#14171D",
    "BG_CARD": "#1A1E26",
    "BG_INPUT": "#0B0E13",
    "BG_RAISED": "#1D222C",
    "BG_RAISED_ALT": "#252C39",
    "BORDER": "#222833",
    "BORDER_STRONG": "#2E3644",
    "CANVAS_BG": "#08090D",
    # 文字
    "TEXT": "#E9ECF3",
    "TEXT_MUTED": "#8A94A6",
    "TEXT_DIM": "#5E6778",
    "TITLE_FG": "#F4F7FC",
    "DESC_FG": "#7E8999",
    "LABEL_FG": "#A3ADBD",
    "CAPTION_FG": "#66707F",
    "BRAND_FG": "#F2F5FA",
    # 强调色
    "ACCENT": "#4D7CFE",
    "ACCENT_HOVER": "#6B95FF",
    "ACCENT_PRESSED": "#3D69E8",
    "ACCENT_DIM": "#233150",
    "ACCENT_FG": "#FFFFFF",
    "SEGMENT_BG": "#101319",
    "SEGMENT_SEL_FG": "#FFFFFF",
    # 状态色
    "DANGER": "#FF6B6B",
    "DANGER_BG": "#2A1C20",
    "DANGER_BORDER": "#4A2F34",
    "DANGER_BORDER_HOVER": "#6E3B43",
    "OK": "#3DDC97",
    # 按钮
    "CTRL_FG": "#E9ECF3",
    "CTRL_FG_HOVER": "#FFFFFF",
    "CTRL_BG_HOVER": "#252C39",
    "CTRL_BG_PRESSED": "#2C3442",
    "CTRL_BORDER_HOVER": "#3A4457",
    "CTRL_FG_DISABLED": "#525A6A",
    "CTRL_BG_DISABLED": "#171B22",
    "CTRL_BORDER_DISABLED": "#222833",
    "TOOL_FG": "#B7C0CF",
    "TOOL_FG_HOVER": "#FFFFFF",
    "TOOL_FG_DISABLED": "#4C5464",
    # 输入控件
    "INPUT_BORDER": "#262D39",
    "INPUT_BORDER_HOVER": "#333C4C",
    "INPUT_FG_DISABLED": "#5A6272",
    "INPUT_BORDER_DISABLED": "#222833",
    "SELECTION_BG": "#2C3B5C",
    "SELECTION_FG": "#FFFFFF",
    "SLIDER_GROOVE": "#232A36",
    "SLIDER_HANDLE": "#E9EDF7",
    "SLIDER_HANDLE_HOVER": "#FFFFFF",
    "CHECK_BORDER": "#39424F",
    "CHECK_BG": "#0B0E13",
    "COLOR_SWATCH_BORDER": "#4B5464",
    "CHEVRON": "chevron-down.png",
    # 导航
    "NAV_FG": "#AFB8C7",
    "NAV_SEL_BG": "#243250",
    "NAV_SEL_FG": "#FFFFFF",
    "NAV_SEL_BORDER": "#4D7CFE",
    # 面板
    "SECTION_BG": "#171C24",
    "SECTION_BORDER": "#242B38",
    "CHIP_BG": "#1A1F29",
    "CHIP_FG": "#8A94A6",
    "INFO_BG": "#12161D",
    "INFO_BORDER": "#212836",
    "INFO_TAG_FG": "#6B95FF",
    "INFO_BODY_FG": "#7E8999",
    "SCROLL_HANDLE": "#2C3442",
    "SCROLL_HANDLE_HOVER": "#3A4353",
    "PROGRESS_TRACK": "#1B212B",
    "PROGRESS_1": "#4D7CFE",
    "PROGRESS_2": "#7FA1FF",
    # 主按钮
    "PRIMARY_1": "#5C8BFF",
    "PRIMARY_2": "#4472F2",
    "PRIMARY_BORDER": "#6E9AFF",
    "PRIMARY_HOVER_1": "#6E9BFF",
    "PRIMARY_HOVER_2": "#5181F5",
    "PRIMARY_DISABLED_BG": "#1E2433",
    "PRIMARY_DISABLED_FG": "#5B6373",
    "PRIMARY_DISABLED_BORDER": "#2A3242",
    # 画布：透明棋盘格（深灰，避免抢图像焦点）
    "CHECKER_A": "#262C36",
    "CHECKER_B": "#1F242C",
    "CHECKER_TILE": 14,
    # 画布：空状态
    "EMPTY_BORDER": "#2A3140",
    "EMPTY_ICON": "#39404F",
    "EMPTY_TITLE": "#AEB7C6",
    "EMPTY_SUB": "#5F6878",
    "EMPTY_OR": "#5A6474",
    # 画布：示例卡片
    "CARD_BORDER": "#333D4E",
    "CARD_BG": "#1E2634",
    "CARD_BG_HOVER": "#273143",
    "CARD_TITLE": "#C7D0DE",
    "CARD_TITLE_HOVER": "#FFFFFF",
    "CARD_NOTE": "#7A8497",
    "CARD_NOTE_HOVER": "#A3AFC2",
    # 画布：浮层标签 / 对比线
    "TAG_BG": (8, 9, 13, 175),
    "TAG_BG_SMALL": (8, 9, 13, 140),
    "TAG_FG": "#E9ECF3",
    "TAG_FG_SMALL": (233, 236, 243, 190),
    "SPLIT_LINE": "#F3F6FC",
    "SPLIT_SHADOW": (0, 0, 0, 90),
    # 图标着色
    "ICON_NORMAL": "#B7C0CF",
    "ICON_NAV": "#98A2B5",
    "ICON_DISABLED": "#4C5464",
    "ICON_ZOOM": "#9AA4B5",
}

# ----------------------------------------------------------------------
# 亮色调色板
# ----------------------------------------------------------------------
_LIGHT = {
    # 层次
    "BG": "#F4F6F9",
    "BG_ELEV": "#FFFFFF",
    "BG_CARD": "#FFFFFF",
    "BG_INPUT": "#FFFFFF",
    "BG_RAISED": "#EDF0F5",
    "BG_RAISED_ALT": "#E2E7F0",
    "BORDER": "#E4E8EF",
    "BORDER_STRONG": "#CDD5E1",
    "CANVAS_BG": "#E9ECF2",
    # 文字
    "TEXT": "#1A1F27",
    "TEXT_MUTED": "#5C6674",
    "TEXT_DIM": "#8B95A5",
    "TITLE_FG": "#12171F",
    "DESC_FG": "#6E7987",
    "LABEL_FG": "#4F5A69",
    "CAPTION_FG": "#98A1B0",
    "BRAND_FG": "#12171F",
    # 强调色
    "ACCENT": "#2F6BEA",
    "ACCENT_HOVER": "#1F58D6",
    "ACCENT_PRESSED": "#1B4DBB",
    "ACCENT_DIM": "#E3EBFD",
    "ACCENT_FG": "#FFFFFF",
    "SEGMENT_BG": "#FFFFFF",
    "SEGMENT_SEL_FG": "#1B4DBB",
    # 状态色
    "DANGER": "#C93A3A",
    "DANGER_BG": "#FDF1F1",
    "DANGER_BORDER": "#E8C4C4",
    "DANGER_BORDER_HOVER": "#D89A9A",
    "OK": "#128A5C",
    # 按钮
    "CTRL_FG": "#3C4553",
    "CTRL_FG_HOVER": "#12171F",
    "CTRL_BG_HOVER": "#EDF0F5",
    "CTRL_BG_PRESSED": "#E1E6EF",
    "CTRL_BORDER_HOVER": "#B9C3D2",
    "CTRL_FG_DISABLED": "#AEB6C2",
    "CTRL_BG_DISABLED": "#F7F8FA",
    "CTRL_BORDER_DISABLED": "#E8EBF1",
    "TOOL_FG": "#4A5462",
    "TOOL_FG_HOVER": "#12171F",
    "TOOL_FG_DISABLED": "#BCC4D0",
    # 输入控件
    "INPUT_BORDER": "#DDE2EA",
    "INPUT_BORDER_HOVER": "#C3CCDA",
    "INPUT_FG_DISABLED": "#A8B0BC",
    "INPUT_BORDER_DISABLED": "#E8EBF1",
    "SELECTION_BG": "#D8E3FF",
    "SELECTION_FG": "#12213F",
    "SLIDER_GROOVE": "#DDE2EA",
    "SLIDER_HANDLE": "#FFFFFF",
    "SLIDER_HANDLE_HOVER": "#FFFFFF",
    "CHECK_BORDER": "#BFC8D6",
    "CHECK_BG": "#FFFFFF",
    "COLOR_SWATCH_BORDER": "#A6B1C1",
    "CHEVRON": "chevron-light.png",
    # 导航
    "NAV_FG": "#4B5563",
    "NAV_SEL_BG": "#E1E9FB",
    "NAV_SEL_FG": "#1B4DBB",
    "NAV_SEL_BORDER": "#2F6BEA",
    # 面板
    "SECTION_BG": "#F7F9FC",
    "SECTION_BORDER": "#EBEFF5",
    "CHIP_BG": "#F2F4F8",
    "CHIP_FG": "#66707F",
    "INFO_BG": "#F4F7FE",
    "INFO_BORDER": "#DCE5F7",
    "INFO_TAG_FG": "#2C63D6",
    "INFO_BODY_FG": "#5E6B7C",
    "SCROLL_HANDLE": "#C9D1DD",
    "SCROLL_HANDLE_HOVER": "#B2BCCB",
    "PROGRESS_TRACK": "#E3E7EE",
    "PROGRESS_1": "#3D79F2",
    "PROGRESS_2": "#7FA6FF",
    # 主按钮
    "PRIMARY_1": "#4A86FF",
    "PRIMARY_2": "#2F68EF",
    "PRIMARY_BORDER": "#2F68EF",
    "PRIMARY_HOVER_1": "#5E95FF",
    "PRIMARY_HOVER_2": "#3B74F5",
    "PRIMARY_DISABLED_BG": "#E7EBF2",
    "PRIMARY_DISABLED_FG": "#A6AEBB",
    "PRIMARY_DISABLED_BORDER": "#DCE0E8",
    # 画布：透明棋盘格（与参考图一致：10px 方格，白 + #EEEEEE）
    "CHECKER_A": "#FFFFFF",
    "CHECKER_B": "#EEEEEE",
    "CHECKER_TILE": 10,
    # 画布：空状态
    "EMPTY_BORDER": "#D7DDE7",
    "EMPTY_ICON": "#B9C2CF",
    "EMPTY_TITLE": "#3C4553",
    "EMPTY_SUB": "#8B95A5",
    "EMPTY_OR": "#A7B0BE",
    # 画布：示例卡片
    "CARD_BORDER": "#DCE2EA",
    "CARD_BG": "#FFFFFF",
    "CARD_BG_HOVER": "#F4F8FF",
    "CARD_TITLE": "#2A323D",
    "CARD_TITLE_HOVER": "#12213F",
    "CARD_NOTE": "#79838F",
    "CARD_NOTE_HOVER": "#4F5A69",
    # 画布：浮层标签 / 对比线
    "TAG_BG": (255, 255, 255, 232),
    "TAG_BG_SMALL": (255, 255, 255, 205),
    "TAG_FG": "#1B2029",
    "TAG_FG_SMALL": (27, 32, 41, 205),
    "SPLIT_LINE": "#FFFFFF",
    "SPLIT_SHADOW": (0, 0, 0, 120),
    # 图标着色
    "ICON_NORMAL": "#4A5462",
    "ICON_NAV": "#5A6472",
    "ICON_DISABLED": "#BCC4D0",
    "ICON_ZOOM": "#5E6875",
}

PALETTES = {"dark": _DARK, "light": _LIGHT}

# 两套调色板必须键一致，否则切主题时会 NameError / 静默不一致
_missing = set(_DARK) ^ set(_LIGHT)
if _missing:
    raise RuntimeError(f"深色/亮色调色板键不一致: {sorted(_missing)}")

_current = "dark"

# 把深色作为默认值铺到模块全局，其它模块可在 import 时安全读取
globals().update(_DARK)


def _url(name: str) -> str:
    """QSS 里的图片 URL（统一正斜杠；文件缺失时返回空串）。"""
    path = ASSETS / name
    if not path.exists():
        return ""
    return path.as_posix()


def build_qss() -> str:
    """按当前调色板生成全局样式表（每次调用都读最新全局值）。"""
    chevron = _url(CHEVRON)
    return f"""
/* ---------- 全局 ---------- */
* {{
    font-family: "Microsoft YaHei UI", "Segoe UI", "PingFang SC", sans-serif;
    outline: none;
}}
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ color: {TEXT}; font-size: 13px; }}
QToolTip {{
    background: {BG_CARD}; color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px; padding: 6px 9px;
}}

/* ---------- 顶部工具栏 ---------- */
QToolBar#mainToolBar {{
    background: {BG_ELEV};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 6px 10px;
    spacing: 1px;
}}
QToolBar#mainToolBar::separator {{
    background: {BORDER_STRONG}; width: 1px; margin: 8px 9px;
}}
QToolBar QToolButton {{
    background: transparent;
    color: {TOOL_FG};
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 5px 8px;
    font-size: 12px;
}}
QToolBar QToolButton:hover {{ background: {BG_RAISED}; color: {TOOL_FG_HOVER}; }}
QToolBar QToolButton:pressed {{ background: {CTRL_BG_PRESSED}; }}
QToolBar QToolButton:disabled {{ color: {TOOL_FG_DISABLED}; }}

QLabel#brand {{ color: {BRAND_FG}; font-size: 13px; font-weight: 600; }}
QLabel#brandSub {{ color: {TEXT_DIM}; font-size: 10px; font-weight: 600; }}

/* ---------- 通用按钮 ---------- */
QPushButton {{
    background: {BG_RAISED}; color: {CTRL_FG};
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 5px 11px;
    font-size: 12px;
}}
QPushButton:hover {{ background: {CTRL_BG_HOVER}; border-color: {CTRL_BORDER_HOVER}; }}
QPushButton:pressed {{ background: {CTRL_BG_PRESSED}; }}
QPushButton:disabled {{
    color: {CTRL_FG_DISABLED}; background: {CTRL_BG_DISABLED};
    border-color: {CTRL_BORDER_DISABLED};
}}

QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {PRIMARY_1}, stop:1 {PRIMARY_2});
    color: #FFFFFF;
    border: 1px solid {PRIMARY_BORDER};
    border-radius: 9px;
    padding: 9px 14px;
    font-size: 13px; font-weight: 600;
}}
QPushButton#primary:hover {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {PRIMARY_HOVER_1}, stop:1 {PRIMARY_HOVER_2});
}}
QPushButton#primary:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton#primary:disabled {{
    background: {PRIMARY_DISABLED_BG}; color: {PRIMARY_DISABLED_FG};
    border-color: {PRIMARY_DISABLED_BORDER};
}}

QPushButton#danger {{
    background: transparent; color: {DANGER};
    border: 1px solid {DANGER_BORDER};
    padding: 7px 12px;
}}
QPushButton#danger:hover {{ background: {DANGER_BG}; border-color: {DANGER_BORDER_HOVER}; }}

/* 图标按钮（缩放等） */
QPushButton#iconBtn {{
    background: transparent; border: none;
    border-radius: 6px; padding: 4px;
}}
QPushButton#iconBtn:hover {{ background: {BG_RAISED}; }}
QPushButton#iconBtn:pressed {{ background: {CTRL_BG_PRESSED}; }}
QPushButton#iconBtn:disabled {{ background: transparent; }}

/* 视图切换：分段控件 */
QFrame#segmentGroup {{
    background: {SEGMENT_BG};
    border: 1px solid {BORDER};
    border-radius: 9px;
}}
QPushButton#segment {{
    background: transparent; color: {TEXT_MUTED};
    border: none;
    border-radius: 7px;
    padding: 5px 15px;
    font-size: 12px;
}}
QPushButton#segment:hover {{ color: {TEXT}; background: {BG_RAISED}; }}
QPushButton#segment:checked {{
    background: {ACCENT_DIM}; color: {SEGMENT_SEL_FG}; font-weight: 600;
}}

/* ---------- 输入控件 ---------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {BG_INPUT}; color: {TEXT};
    border: 1px solid {INPUT_BORDER};
    border-radius: 7px;
    padding: 4px 8px;
    min-height: 21px;
    font-size: 12px;
    selection-background-color: {SELECTION_BG};
    selection-color: {SELECTION_FG};
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {INPUT_BORDER_HOVER};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {ACCENT};
}}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {INPUT_FG_DISABLED}; border-color: {INPUT_BORDER_DISABLED};
}}
QComboBox {{ padding-right: 22px; }}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 20px; border: none; background: transparent;
}}
QComboBox::down-arrow {{
    image: url({chevron});
    width: 10px; height: 10px;
}}
QComboBox QAbstractItemView {{
    background: {BG_CARD}; color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    border-radius: 8px;
    padding: 4px;
    outline: none;
    selection-background-color: {ACCENT_DIM};
    selection-color: {SEGMENT_SEL_FG};
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 0; border: none; background: transparent;
}}

/* 滑块 */
QSlider::groove:horizontal {{
    height: 4px; background: {SLIDER_GROOVE}; border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 6px; height: 6px; margin: -5px 0;
    border-radius: 8px;
    border: 2px solid {ACCENT};
    background: {SLIDER_HANDLE};
}}
QSlider::handle:horizontal:hover {{
    background: {SLIDER_HANDLE_HOVER}; border-color: {ACCENT_HOVER};
}}

QCheckBox {{ spacing: 8px; font-size: 12px; color: {TEXT}; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border-radius: 4px;
    border: 1px solid {CHECK_BORDER}; background: {CHECK_BG};
}}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{
    background: {ACCENT}; border-color: {ACCENT};
    image: url({_url("check.png")});
}}

/* ---------- 左侧导航 ---------- */
QFrame#navPanel {{ background: {BG_ELEV}; border-right: 1px solid {BORDER}; }}
QListWidget#navList {{
    background: transparent; border: none;
    outline: none;
    padding: 0 4px;
}}
QListWidget#navList::item {{
    color: {NAV_FG};
    padding: 5px 8px;
    border-radius: 7px;
    margin: 1px 0px;
    border-left: 2px solid transparent;
}}
QListWidget#navList::item:hover {{ background: {BG_RAISED}; }}
QListWidget#navList::item:selected {{
    background: {NAV_SEL_BG}; color: {NAV_SEL_FG};
    border-left: 2px solid {NAV_SEL_BORDER};
}}
QListWidget#navList::item:disabled {{ color: {TOOL_FG_DISABLED}; }}

/* ---------- 右侧面板 ---------- */
QFrame#rightPanel {{ background: {BG_ELEV}; border-left: 1px solid {BORDER}; }}
QFrame#panelHeader {{ background: {BG_ELEV}; border-bottom: 1px solid {BORDER}; }}
QLabel#opTitle {{ font-size: 15px; font-weight: 700; color: {TITLE_FG}; }}
QLabel#opDesc {{ color: {DESC_FG}; font-size: 11.5px; }}
QLabel#sectionLabel {{
    color: {TEXT_DIM}; font-size: 10px; font-weight: 700;
}}
QLabel#paramLabel {{ color: {LABEL_FG}; font-size: 11.5px; }}
QLabel#hintText {{ color: {TEXT_DIM}; font-size: 11px; }}
QLabel#chip {{
    background: {BG_CARD}; color: {TEXT_MUTED};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
}}
/* 状态栏上可点击的胶囊（接口状态等） */
QPushButton#chip {{
    background: {BG_CARD}; color: {TEXT_MUTED};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 1px 9px;
    margin: 0 2px;
    font-size: 11px;
    text-align: left;
}}
QPushButton#chip:hover {{ color: {TEXT}; border-color: {ACCENT}; }}
QPushButton#chip:pressed {{ background: {BG_RAISED}; }}
QFrame#runBar {{ background: {BG_ELEV}; border-top: 1px solid {BORDER}; }}
QFrame#hLine {{ background: {BORDER}; max-height: 1px; border: none; }}

/* 参数分组卡：把一组参数收进一张浅色卡里，避免面板看起来空 */
QFrame#sectionCard {{
    background: {SECTION_BG};
    border: 1px solid {SECTION_BORDER};
    border-radius: 10px;
}}

/* 视图条右侧缩放簇 */
QFrame#zoomGroup {{
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QLabel#zoomValue {{
    background: transparent; color: {TEXT};
    font-size: 11.5px; font-weight: 600;
}}

QLabel#panelCaption {{
    color: {CAPTION_FG}; font-size: 11px; font-weight: 600;
}}
QFrame#infoCard {{
    background: {INFO_BG};
    border: 1px solid {INFO_BORDER};
    border-radius: 8px;
}}
QLabel#infoTag {{ color: {INFO_TAG_FG}; font-size: 10.5px; font-weight: 700; }}
QLabel#infoBody {{ color: {INFO_BODY_FG}; font-size: 11.5px; }}

/* ---------- 中央区域 ---------- */
QFrame#centerHost {{ background: {BG}; }}
QFrame#viewBar {{ background: {BG}; border-bottom: 1px solid {BORDER}; }}
QFrame#compareBar {{ background: {BG}; border-top: 1px solid {BORDER}; }}

/* ---------- 滚动区 ---------- */
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{
    background: transparent; width: 10px; margin: 2px 2px 2px 1px;
}}
QScrollBar::handle:vertical {{
    background: {SCROLL_HANDLE}; border-radius: 4px; min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{ background: {SCROLL_HANDLE_HOVER}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 1px 2px 2px 2px; }}
QScrollBar::handle:horizontal {{
    background: {SCROLL_HANDLE}; border-radius: 4px; min-width: 30px;
}}
QScrollBar::handle:horizontal:hover {{ background: {SCROLL_HANDLE_HOVER}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}

/* ---------- 分隔条 / 状态栏 / 进度 ---------- */
QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:hover {{ background: {BORDER_STRONG}; }}

QStatusBar {{
    background: {BG_ELEV};
    border-top: 1px solid {BORDER};
    padding: 0 6px 0 0;
}}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {TEXT_MUTED}; font-size: 11.5px; }}
QLabel#statusDot {{ color: {OK}; font-size: 10px; }}
QLabel#statusFile {{ color: {TEXT}; font-size: 11.5px; font-weight: 600; }}

QProgressBar {{
    background: {PROGRESS_TRACK}; border: none; border-radius: 3px;
    height: 6px; max-height: 6px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {PROGRESS_1}, stop:1 {PROGRESS_2});
    border-radius: 3px;
}}

/* ---------- 对话框 ---------- */
QMessageBox {{ background: {BG_CARD}; }}
QMessageBox QLabel {{ color: {TEXT}; font-size: 12.5px; }}
QMessageBox QPushButton {{ min-width: 68px; }}

/* ---------- HTTP 接口对话框 ---------- */
QLabel#apiUrl {{
    color: {ACCENT}; font-size: 12.5px; font-weight: 600;
    font-family: "Cascadia Mono", Consolas, monospace;
}}
QPlainTextEdit#codeBox {{
    background: {BG_INPUT}; color: {TEXT_MUTED};
    border: 1px solid {INPUT_BORDER}; border-radius: 8px;
    padding: 8px 10px;
    font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 11px;
}}
"""


# 兼容旧引用
APP_QSS = build_qss()

_app = None


def assets_dir() -> Path:
    return ASSETS


def app_icon() -> QIcon:
    """应用图标：assets/icon.png，缺失时返回空图标。"""
    path = ASSETS / "icon.png"
    if path.exists():
        return QIcon(str(path))
    return QIcon()


def theme_names() -> tuple:
    return tuple(PALETTES)


def current_theme() -> str:
    return _current


def palette(name: str | None = None) -> dict:
    return PALETTES[name or _current]


def set_theme(name: str) -> None:
    """切换调色板：更新模块全局名 + 重新应用样式表。"""
    global _current, APP_QSS
    if name not in PALETTES:
        name = "dark"
    globals().update(PALETTES[name])
    _current = name
    APP_QSS = build_qss()
    if _app is not None:
        _app.setStyleSheet(APP_QSS)


def apply_theme(app, name: str | None = None) -> None:
    """给 QApplication 应用 Fusion 基底、字体、调色板与全局样式表。"""
    global _app
    if app is None:
        return
    _app = app

    app.setStyle("Fusion")

    font = QFont("Microsoft YaHei UI")
    font.setPointSizeF(9)
    font.setHintingPreference(QFont.PreferFullHinting)
    app.setFont(font)

    ic = app_icon()
    if not ic.isNull():
        app.setWindowIcon(ic)

    set_theme(name or _current)


def section_font(size: float = 9.5) -> QFont:
    """分组小标题字体（字距拉开，弱化成"标签"而非"内容"）。"""
    f = QFont("Microsoft YaHei UI")
    f.setPointSizeF(size)
    f.setBold(True)
    f.setLetterSpacing(QFont.AbsoluteSpacing, 1.2)
    return f


def accent_color() -> QColor:
    return QColor(ACCENT)


def tag_color(small: bool = False) -> QColor:
    """画布浮层标签底色。"""
    return QColor(*(TAG_BG_SMALL if small else TAG_BG))


def tag_text_color(small: bool = False) -> QColor:
    """画布浮层标签文字色。"""
    return QColor(*TAG_FG_SMALL) if small else QColor(TAG_FG)
