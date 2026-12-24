"""Theme styling, dark/light palettes, and macOS/CJK font configuration."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any

import matplotlib
import matplotlib.font_manager as fm
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication


# Ordered by cleanest CJK + scientific Unicode glyph coverage on macOS/Windows/Linux
PREFERRED_CJK_FONTS: list[str] = [
    "PingFang SC",
    "Heiti SC",
    "STHeiti",
    "Arial Unicode MS",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
]


@dataclass(frozen=True)
class ThemePalette:
    """Unified color tokens shared by Qt QSS, QPainter widgets, and Matplotlib."""

    name: str
    is_dark: bool
    bg_window: str
    bg_panel: str
    bg_card: str
    bg_input: str
    bg_hover: str
    bg_selected: str
    border: str
    border_subtle: str
    border_focus: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_text: str
    success: str
    warning: str
    danger: str
    # Matplotlib / Canvas tokens
    mpl_fig_bg: str
    mpl_ax_bg: str
    mpl_text: str
    mpl_grid: str
    mpl_spine: str
    badge_bg: str
    badge_border: str


DARK_PALETTE = ThemePalette(
    name="dark",
    is_dark=True,
    bg_window="#12151E",
    bg_panel="#181C27",
    bg_card="#202534",
    bg_input="#131722",
    bg_hover="#283044",
    bg_selected="#1E3A5F",
    border="#2E364B",
    border_subtle="#242B3D",
    border_focus="#38BDF8",
    text_primary="#E6EDF7",
    text_secondary="#9FB0C7",
    text_muted="#6B7B93",
    accent="#38BDF8",
    accent_hover="#0EA5E9",
    accent_text="#0B1220",
    success="#22C55E",
    warning="#F59E0B",
    danger="#EF4444",
    mpl_fig_bg="#141822",
    mpl_ax_bg="#1A1F2C",
    mpl_text="#E2E8F0",
    mpl_grid="#2D3548",
    mpl_spine="#3E4963",
    badge_bg="#0F172ACC",
    badge_border="#38BDF866",
)

LIGHT_PALETTE = ThemePalette(
    name="light",
    is_dark=False,
    bg_window="#EEF2F7",
    bg_panel="#FFFFFF",
    bg_card="#F8FAFC",
    bg_input="#FFFFFF",
    bg_hover="#E6EFF9",
    bg_selected="#DBEAFE",
    border="#CBD5E1",
    border_subtle="#E2E8F0",
    border_focus="#0284C7",
    text_primary="#0F172A",
    text_secondary="#475569",
    text_muted="#64748B",
    accent="#0284C7",
    accent_hover="#0369A1",
    accent_text="#FFFFFF",
    success="#16A34A",
    warning="#D97706",
    danger="#DC2626",
    mpl_fig_bg="#FFFFFF",
    mpl_ax_bg="#F8FAFC",
    mpl_text="#0F172A",
    mpl_grid="#CBD5E1",
    mpl_spine="#94A3B8",
    badge_bg="#FFFFFFD8",
    badge_border="#0284C766",
)

_ACTIVE_FONT_FAMILY: str = "PingFang SC"


def get_palette(mode: str = "dark") -> ThemePalette:
    """Return Dark or Light ThemePalette."""
    return DARK_PALETTE if mode.lower() == "dark" else LIGHT_PALETTE


def detect_cjk_fonts() -> list[str]:
    """Detect installed CJK fonts usable by Matplotlib without tofu glyphs."""
    installed = {f.name for f in fm.fontManager.ttflist}
    found = [name for name in PREFERRED_CJK_FONTS if name in installed]
    if not found:
        # Fallback partial match for Noto/PingFang/Hiragino variants
        for name in sorted(installed):
            if any(k in name for k in ("PingFang", "Heiti", "Hiragino Sans GB", "Noto Sans CJK", "Arial Unicode")):
                found.append(name)
                if len(found) >= 3:
                    break
    return found


def configure_fonts(app: QApplication | None = None) -> str:
    """Configure crisp CJK + scientific Unicode fonts for both Qt and Matplotlib."""
    global _ACTIVE_FONT_FAMILY

    mpl_cjk = detect_cjk_fonts()
    sans_chain = mpl_cjk + ["DejaVu Sans", "Arial", "sans-serif"]

    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = sans_chain
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
    matplotlib.rcParams["figure.dpi"] = 110
    matplotlib.rcParams["savefig.dpi"] = 300
    matplotlib.rcParams["axes.titlesize"] = 10.5
    matplotlib.rcParams["axes.labelsize"] = 9.5
    matplotlib.rcParams["xtick.labelsize"] = 8.5
    matplotlib.rcParams["ytick.labelsize"] = 8.5
    matplotlib.rcParams["legend.fontsize"] = 8.5
    # Silence benign PingFang SC bold->600 fallback notices from matplotlib.font_manager
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

    chosen_qt = mpl_cjk[0] if mpl_cjk else "PingFang SC"
    if app is not None:
        qt_families = set(QFontDatabase.families())
        for candidate in PREFERRED_CJK_FONTS:
            if candidate in qt_families:
                chosen_qt = candidate
                break
        font = QFont(chosen_qt)
        # 12px looks crisp and compact across macOS Retina and offscreen Linux/macOS renders
        font.setPixelSize(12)
        app.setFont(font)

    _ACTIVE_FONT_FAMILY = chosen_qt
    return chosen_qt


def get_active_font_family() -> str:
    """Return the detected CJK font family name."""
    return _ACTIVE_FONT_FAMILY


def apply_matplotlib_theme(palette: ThemePalette) -> None:
    """Apply matching Matplotlib rcParams for the active palette."""
    matplotlib.rcParams["figure.facecolor"] = palette.mpl_fig_bg
    matplotlib.rcParams["figure.edgecolor"] = palette.mpl_fig_bg
    matplotlib.rcParams["axes.facecolor"] = palette.mpl_ax_bg
    matplotlib.rcParams["axes.edgecolor"] = palette.mpl_spine
    matplotlib.rcParams["axes.labelcolor"] = palette.mpl_text
    matplotlib.rcParams["axes.titlecolor"] = palette.mpl_text
    matplotlib.rcParams["xtick.color"] = palette.text_secondary
    matplotlib.rcParams["ytick.color"] = palette.text_secondary
    matplotlib.rcParams["text.color"] = palette.mpl_text
    matplotlib.rcParams["grid.color"] = palette.mpl_grid
    matplotlib.rcParams["grid.alpha"] = 0.55
    matplotlib.rcParams["legend.facecolor"] = palette.bg_card
    matplotlib.rcParams["legend.edgecolor"] = palette.border
    matplotlib.rcParams["savefig.facecolor"] = palette.mpl_fig_bg


def style_matplotlib_axes(ax: Any, palette: ThemePalette, grid: bool = True) -> None:
    """Style a single Matplotlib Axes to match the active theme palette."""
    ax.set_facecolor(palette.mpl_ax_bg)
    ax.set_axisbelow(True)
    ax.title.set_color(palette.mpl_text)
    ax.xaxis.label.set_color(palette.mpl_text)
    ax.yaxis.label.set_color(palette.mpl_text)
    ax.tick_params(colors=palette.text_secondary, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(palette.mpl_spine)
        spine.set_linewidth(0.85)
    if grid:
        ax.grid(True, color=palette.mpl_grid, linestyle="--", linewidth=0.6, alpha=0.65)
    else:
        ax.grid(False)


def build_qss(palette: ThemePalette) -> str:
    """Build the AZtecCrystal-inspired scientific QSS stylesheet."""
    p = palette
    return f"""
    QMainWindow, QDialog {{
        background-color: {p.bg_window};
        color: {p.text_primary};
    }}
    QWidget {{
        color: {p.text_primary};
        selection-background-color: {p.bg_selected};
        selection-color: {p.text_primary};
    }}
    QMenuBar {{
        background-color: {p.bg_panel};
        border-bottom: 1px solid {p.border};
        padding: 2px 6px;
        spacing: 4px;
    }}
    QMenuBar::item {{
        background: transparent;
        padding: 4px 10px;
        border-radius: 4px;
    }}
    QMenuBar::item:selected {{
        background-color: {p.bg_hover};
    }}
    QMenu {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 6px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 24px 6px 12px;
        border-radius: 4px;
    }}
    QMenu::item:selected {{
        background-color: {p.bg_selected};
        color: {p.text_primary};
    }}
    QMenu::separator {{
        height: 1px;
        background: {p.border_subtle};
        margin: 4px 8px;
    }}
    QToolBar {{
        background-color: {p.bg_panel};
        border-bottom: 1px solid {p.border};
        spacing: 5px;
        padding: 4px 8px;
    }}
    QToolBar::separator {{
        width: 1px;
        background: {p.border};
        margin: 4px 6px;
    }}
    QToolButton, QPushButton {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 5px;
        padding: 4px 10px;
        min-height: 22px;
    }}
    QToolButton:hover, QPushButton:hover {{
        background-color: {p.bg_hover};
        border-color: {p.accent};
    }}
    QToolButton:pressed, QPushButton:pressed {{
        background-color: {p.bg_selected};
    }}
    QToolButton:checked, QPushButton:checked {{
        background-color: {p.accent};
        color: {p.accent_text};
        border-color: {p.accent};
        font-weight: 600;
    }}
    QToolButton[popupMode="1"] {{
        padding-right: 19px;
    }}
    QToolButton[popupMode="2"] {{
        padding-right: 16px;
    }}
    QToolButton::menu-button {{
        border: none;
        border-left: 1px solid {p.border};
        border-top-right-radius: 4px;
        border-bottom-right-radius: 4px;
        width: 16px;
        background-color: transparent;
    }}
    QToolButton::menu-button:hover {{
        background-color: {p.bg_hover};
    }}
    QFrame#ToggleStrip {{
        background-color: {p.bg_card};
        border: 1px solid {p.border_subtle};
        border-radius: 5px;
    }}
    QCheckBox#CompactToggle {{
        spacing: 4px;
        font-size: 11px;
        color: {p.text_primary};
    }}
    QCheckBox#CompactToggle::indicator {{
        width: 13px;
        height: 13px;
    }}
    QPushButton#PrimaryButton {{
        background-color: {p.accent};
        color: {p.accent_text};
        border: 1px solid {p.accent};
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: {p.accent_hover};
        border-color: {p.accent_hover};
    }}
    QPushButton#ColorSwatch {{
        min-width: 14px;
        max-width: 14px;
        min-height: 14px;
        max-height: 14px;
        padding: 0px;
        border-radius: 3px;
    }}
    QPushButton:disabled, QToolButton:disabled {{
        color: {p.text_muted};
        background-color: {p.bg_panel};
        border-color: {p.border_subtle};
    }}
    QSplitter::handle {{
        background-color: {p.border_subtle};
    }}
    QSplitter::handle:horizontal {{
        width: 3px;
    }}
    QSplitter::handle:vertical {{
        height: 3px;
    }}
    QSplitter::handle:hover {{
        background-color: {p.accent};
    }}
    QFrame#PanelContainer, QWidget#LeftPanel, QWidget#RightPanel, QWidget#CenterPanel {{
        background-color: {p.bg_panel};
    }}
    QFrame#CardFrame {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 7px;
    }}
    QGroupBox {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 7px;
        margin-top: 10px;
        padding: 10px 8px 8px 8px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px;
        padding: 0 5px;
        color: {p.accent};
    }}
    QTabWidget::pane {{
        border: 1px solid {p.border};
        border-radius: 6px;
        background-color: {p.bg_panel};
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: {p.bg_card};
        color: {p.text_secondary};
        border: 1px solid {p.border};
        border-bottom: none;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
        padding: 6px 12px;
        margin-right: 2px;
    }}
    QTabBar::tab:hover {{
        background-color: {p.bg_hover};
        color: {p.text_primary};
    }}
    QTabBar::tab:selected {{
        background-color: {p.bg_panel};
        color: {p.accent};
        border-bottom: 2px solid {p.accent};
        font-weight: 600;
    }}
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
        background-color: {p.bg_input};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 5px;
        padding: 3px 7px;
        min-height: 22px;
    }}
    QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
        border-color: {p.accent};
    }}
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
        border-color: {p.border_focus};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 20px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border};
        selection-background-color: {p.bg_selected};
        outline: none;
    }}
    QSlider::groove:horizontal {{
        border: 1px solid {p.border};
        height: 5px;
        background: {p.bg_input};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: {p.accent};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {p.text_primary};
        border: 2px solid {p.accent};
        width: 13px;
        height: 13px;
        margin: -5px 0;
        border-radius: 7px;
    }}
    QCheckBox {{
        spacing: 6px;
        color: {p.text_primary};
    }}
    QCheckBox::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 3px;
        border: 1px solid {p.border};
        background-color: {p.bg_input};
    }}
    QCheckBox::indicator:checked {{
        background-color: {p.accent};
        border-color: {p.accent};
    }}
    QLabel#SectionHeader {{
        color: {p.accent};
        font-weight: 700;
        font-size: 12px;
    }}
    QLabel#MutedLabel {{
        color: {p.text_secondary};
    }}
    QLabel#KpiValue {{
        color: {p.text_primary};
        font-weight: 700;
        font-size: 13px;
    }}
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollBar:vertical {{
        background: {p.bg_panel};
        width: 8px;
        margin: 0;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical {{
        background: {p.border};
        min-height: 24px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p.accent};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QScrollBar:horizontal {{
        background: {p.bg_panel};
        height: 8px;
        margin: 0;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p.border};
        min-width: 24px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {p.accent};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0;
    }}
    QTableWidget {{
        background-color: {p.bg_input};
        alternate-background-color: {p.bg_card};
        gridline-color: {p.border_subtle};
        border: 1px solid {p.border};
        border-radius: 5px;
        outline: none;
    }}
    QTableWidget::item {{
        padding: 2px 4px;
    }}
    QTableWidget::item:selected {{
        background-color: {p.bg_selected};
        color: {p.text_primary};
    }}
    QHeaderView::section {{
        background-color: {p.bg_card};
        color: {p.text_secondary};
        border: none;
        border-right: 1px solid {p.border_subtle};
        border-bottom: 1px solid {p.border};
        padding: 4px 4px;
        font-weight: 600;
    }}
    QStatusBar {{
        background-color: {p.bg_panel};
        border-top: 1px solid {p.border};
        color: {p.text_secondary};
    }}
    QStatusBar::item {{
        border: none;
    }}
    QProgressBar {{
        background-color: {p.bg_input};
        border: 1px solid {p.border};
        border-radius: 4px;
        text-align: center;
        color: {p.text_primary};
        max-height: 14px;
        font-size: 10px;
    }}
    QProgressBar::chunk {{
        background-color: {p.accent};
        border-radius: 3px;
    }}
    """


def apply_theme(app: QApplication, mode: str = "dark") -> ThemePalette:
    """Apply Dark or Light scientific theme to Qt application and Matplotlib."""
    palette = get_palette(mode)

    # Set Qt base QPalette so native dialogs/widgets align with QSS
    qpal = QPalette()
    qpal.setColor(QPalette.ColorRole.Window, QColor(palette.bg_window))
    qpal.setColor(QPalette.ColorRole.WindowText, QColor(palette.text_primary))
    qpal.setColor(QPalette.ColorRole.Base, QColor(palette.bg_input))
    qpal.setColor(QPalette.ColorRole.AlternateBase, QColor(palette.bg_card))
    qpal.setColor(QPalette.ColorRole.Text, QColor(palette.text_primary))
    qpal.setColor(QPalette.ColorRole.Button, QColor(palette.bg_card))
    qpal.setColor(QPalette.ColorRole.ButtonText, QColor(palette.text_primary))
    qpal.setColor(QPalette.ColorRole.Highlight, QColor(palette.accent))
    qpal.setColor(QPalette.ColorRole.HighlightedText, QColor(palette.accent_text))
    app.setPalette(qpal)

    app.setStyleSheet(build_qss(palette))
    apply_matplotlib_theme(palette)
    return palette


def ensure_writable_mplconfig() -> None:
    """Ensure MPLCONFIGDIR points to a writable folder to speed up font caching."""
    if os.environ.get("MPLCONFIGDIR"):
        return
    default_dir = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(default_dir) and os.access(default_dir, os.W_OK)):
        tmp_dir = str(Path(tempfile.gettempdir()) / "opencrystal_mpl_cache")
        os.makedirs(tmp_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = tmp_dir


def ensure_qt_plugins_visible() -> str | None:
    """Work around macOS UF_HIDDEN on dot-folder .venv Qt plugins.

    On macOS, virtual environments named `.venv` inside `~/Documents` can inherit
    the BSD `UF_HIDDEN` flag on all contained `.dylib` files, causing Qt 6's
    `QFactoryLoader` (`QDir::Files` without `QDir::Hidden`) to see an empty
    plugins directory. Mirroring plugin `.dylib` files via lightweight symlinks
    in a non-hidden temp directory makes both `cocoa` and `offscreen` plugins
    reliably discoverable without duplicating binaries.
    """
    if sys.platform != "darwin":
        return None
    try:
        import PySide6

        src_plugins = Path(PySide6.__file__).resolve().parent / "Qt" / "plugins"
        if not src_plugins.is_dir():
            return None

        # Check if any platform plugin carries UF_HIDDEN
        uf_hidden = getattr(stat, "UF_HIDDEN", 0x8000)
        plat_dir = src_plugins / "platforms"
        needs_mirror = False
        if plat_dir.is_dir():
            for entry in plat_dir.iterdir():
                st_flags = getattr(entry.stat(), "st_flags", 0)
                if st_flags & uf_hidden:
                    needs_mirror = True
                    break
        if not needs_mirror:
            return str(src_plugins)

        key = hashlib.md5(str(src_plugins).encode("utf-8")).hexdigest()[:10]
        mirror_root = Path(tempfile.gettempdir()) / f"opencrystal_qt_plugins_{key}"
        mirror_root.mkdir(parents=True, exist_ok=True)

        for sub in src_plugins.iterdir():
            if not sub.is_dir():
                continue
            dst_sub = mirror_root / sub.name
            dst_sub.mkdir(exist_ok=True)
            for item in sub.iterdir():
                if item.is_file():
                    link = dst_sub / item.name
                    if link.is_symlink():
                        if link.resolve() != item.resolve():
                            link.unlink()
                            link.symlink_to(item)
                    elif not link.exists():
                        link.symlink_to(item)

        os.environ["QT_PLUGIN_PATH"] = str(mirror_root)
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(mirror_root / "platforms")
        return str(mirror_root)
    except Exception:
        return None
