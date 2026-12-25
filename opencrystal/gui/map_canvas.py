"""Interactive high-DPI EBSD Map Canvas with BC blending, vector boundaries, and annotations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib import patheffects as pe
import matplotlib
import matplotlib.cm as cm
from PySide6.QtCore import QEvent, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from opencrystal.core.dataset import EBSDDataset

from .theme import DARK_PALETTE, ThemePalette


MAP_MODES: list[tuple[str, str]] = [
    ("IPF-Z", "IPF-Z (反极图 ND)"),
    ("IPF-X", "IPF-X (反极图 RD)"),
    ("IPF-Y", "IPF-Y (反极图 TD)"),
    ("BC", "BC (带衬度 Band Contrast)"),
    ("BS", "BS (带斜率 Band Slope)"),
    ("MAD", "MAD (平均角偏差)"),
    ("Phase", "相分布图 (Phase Map)"),
    ("Grain", "晶粒唯一色图 (Unique Grain)"),
    ("GB", "晶界与孪晶界 (GB / TB 白底)"),
    ("KAM", "KAM (核平均取向差)"),
    ("GROD", "GROD (晶粒参考取向偏差)"),
    ("GOS", "GOS (晶粒取向扩展)"),
    ("GND", "GND (几何必须位错密度)"),
    ("Rex", "再结晶分布 (Rex / Sub / Def)"),
    ("Schmid", "施密特因子 (Schmid Factor)"),
]

SCALAR_MAP_SPECS: dict[str, dict[str, Any]] = {
    "BC": {"cmap": "gray", "unit": "BC (a.u.)", "title": "带衬度 (Band Contrast)", "vmin": None, "vmax": None, "dark_bg": True},
    "BS": {"cmap": "gray", "unit": "BS (a.u.)", "title": "带斜率 (Band Slope)", "vmin": None, "vmax": None, "dark_bg": True},
    "MAD": {"cmap": "magma", "unit": "MAD (°)", "title": "平均角偏差 MAD (°)", "vmin": 0.0, "vmax": 2.0, "dark_bg": True},
    "KAM": {"cmap": "turbo", "unit": "KAM (°)", "title": "核平均取向差 KAM (°)", "vmin": 0.0, "vmax": 5.0, "dark_bg": True},
    "GROD": {"cmap": "plasma", "unit": "GROD (°)", "title": "晶粒参考取向偏差 GROD (°)", "vmin": 0.0, "vmax": 10.0, "dark_bg": True},
    "GOS": {"cmap": "viridis", "unit": "GOS (°)", "title": "晶粒取向扩展 GOS (°)", "vmin": 0.0, "vmax": 6.0, "dark_bg": True},
    "GND": {"cmap": "inferno", "unit": r"$\log_{10}(\mathrm{GND}\;/\;\mathrm{m}^{-2})$", "title": r"几何必须位错密度 $\log_{10}(\mathrm{GND}\;/\;\mathrm{m}^{-2})$", "vmin": 13.0, "vmax": 15.8, "dark_bg": True},
    "Schmid": {"cmap": "RdYlBu_r", "unit": "Schmid m", "title": "施密特因子 Schmid Factor", "vmin": 0.25, "vmax": 0.50, "dark_bg": False},
}


@dataclass
class OverlayStyle:
    """Configuration for a single boundary vector overlay."""

    key: str
    label: str
    enabled: bool
    color: str
    linewidth: float
    sigma: int | None = None
    is_custom_color: bool = False


def default_overlay_styles() -> dict[str, OverlayStyle]:
    """Return default AZtecCrystal-like boundary overlay styling."""
    return {
        "LAGB": OverlayStyle("LAGB", "LAGB 2–15°", True, "#EAB308", 0.70),
        "HAGB": OverlayStyle("HAGB", "HAGB >15°", True, "#0B0F19", 0.95),
        "Phase": OverlayStyle("Phase", "相界 Phase", True, "#22D3EE", 1.25),
        "CSL3": OverlayStyle("CSL3", "CSL Σ3", True, "#FF2A5F", 1.45, sigma=3),
        "CSL5": OverlayStyle("CSL5", "CSL Σ5", False, "#A855F7", 1.35, sigma=5),
        "CSL7": OverlayStyle("CSL7", "CSL Σ7", False, "#FB923C", 1.35, sigma=7),
        "CSL9": OverlayStyle("CSL9", "CSL Σ9", False, "#06B6D4", 1.35, sigma=9),
        "CSL11": OverlayStyle("CSL11", "CSL Σ11", False, "#EC4899", 1.35, sigma=11),
        "CSL27": OverlayStyle("CSL27", "CSL Σ27", False, "#84CC16", 1.35, sigma=27),
    }


def _extract_mask_outline_segments(mask: np.ndarray) -> np.ndarray:
    """Extract pixel-edge boundary segments around a 2D boolean mask."""
    ny, nx = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    segs: list[np.ndarray] = []

    # Horizontal edges: between row r-1 and row r (y = r - 0.5, x from c-0.5 to c+0.5)
    h_diff = padded[:-1, 1:-1] != padded[1:, 1:-1]
    ry, cx = np.nonzero(h_diff)
    if ry.size > 0:
        x0 = cx.astype(np.float32) - 0.5
        x1 = cx.astype(np.float32) + 0.5
        y = ry.astype(np.float32) - 0.5
        h_segs = np.stack([np.stack([x0, y], axis=-1), np.stack([x1, y], axis=-1)], axis=1)
        segs.append(h_segs)

    # Vertical edges: between col c-1 and col c (x = c - 0.5, y from r-0.5 to r+0.5)
    v_diff = padded[1:-1, :-1] != padded[1:-1, 1:]
    ry, cx = np.nonzero(v_diff)
    if ry.size > 0:
        x = cx.astype(np.float32) - 0.5
        y0 = ry.astype(np.float32) - 0.5
        y1 = ry.astype(np.float32) + 0.5
        v_segs = np.stack([np.stack([x, y0], axis=-1), np.stack([x, y1], axis=-1)], axis=1)
        segs.append(v_segs)

    if not segs:
        return np.empty((0, 2, 2), dtype=np.float32)
    return np.concatenate(segs, axis=0)


HUD_NAMES: tuple[str, ...] = ("scalebar", "triad", "ipf_key", "legend", "colorbar")
_HUD_DEFAULT_SIZES: dict[str, tuple[float, float]] = {
    "scalebar": (0.20, 0.072),
    "triad": (0.115, 0.125),
    "ipf_key": (0.235, 0.25),
    "legend": (0.275, 0.16),
    "colorbar": (0.56, 0.025),
}
DEFAULT_HUD_SCALES: dict[str, float] = {k: 1.0 for k in HUD_NAMES}
DEFAULT_HUD_BG_ALPHAS: dict[str, float] = {
    "scalebar": 0.78,
    "triad": 0.78,
    "ipf_key": 0.90,
    "legend": 0.90,
    "colorbar": 0.88,
}
_HUD_LABELS_CN: dict[str, str] = {
    "scalebar": "比例尺",
    "triad": "坐标轴",
    "ipf_key": "IPF 色键",
    "legend": "离散图例",
    "colorbar": "标量色条",
}


class _HudDragOverlay(QWidget):
    """Lightweight native Qt overlay that glides a grabbed HUD pixmap at 60-120 FPS with zero Matplotlib redraws."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._pixmap: QPixmap | None = None
        self._rect: QRectF | None = None
        self._label: str = ""
        self.hide()
        parent.installEventFilter(self)

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        if watched is self.parent() and event.type() == QEvent.Type.Resize:
            self.setGeometry(self.parent().rect())
        return super().eventFilter(watched, event)

    def begin_drag(self, pixmap: QPixmap | None, rect: QRectF, label: str = "") -> None:
        parent = self.parentWidget()
        if parent is not None:
            self.setGeometry(parent.rect())
        self._pixmap = pixmap if (pixmap is not None and not pixmap.isNull()) else None
        self._rect = QRectF(rect)
        self._label = label
        self.show()
        self.raise_()
        self.update()

    def move_to(self, rect: QRectF) -> None:
        self._rect = QRectF(rect)
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self._rect = None
        self._label = ""
        self.hide()

    def paintEvent(self, _event: Any) -> None:
        if self._rect is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        r = self._rect
        # Subtle drop shadow
        shadow_r = r.translated(2.0, 3.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 72))
        painter.drawRoundedRect(shadow_r, 5.0, 5.0)

        if self._pixmap is not None:
            painter.setOpacity(0.92)
            painter.drawPixmap(r, self._pixmap, QRectF(self._pixmap.rect()))
            painter.setOpacity(1.0)
        else:
            painter.setBrush(QColor(15, 23, 42, 165))
            painter.drawRoundedRect(r, 5.0, 5.0)
            if self._label:
                painter.setPen(QColor("#E2E8F0"))
                painter.drawText(r, Qt.AlignmentFlag.AlignCenter, self._label)

        pen = QPen(QColor("#38BDF8"), 1.6, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(r, 5.0, 5.0)
        painter.end()


class MapCanvasWidget(QWidget):
    """High-DPI interactive EBSD map viewport with overlays, annotations, and tools."""

    pixel_clicked = Signal(int, int)  # (row, col)
    cursor_moved = Signal(int, int)   # (row, col)
    line_drawn = Signal(float, float, float, float)  # (x0, y0, x1, y1)
    roi_selected = Signal(int, int, int, int)        # (x0, y0, x1, y1)
    export_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._palette: ThemePalette = DARK_PALETTE
        self._dataset: EBSDDataset | None = None
        self._mode: str = "IPF-Z"
        self._bc_blend: float = 0.35
        self._tool_mode: str = "inspect"  # 'inspect', 'line', 'crop', 'pan'

        # Cached analysis layers
        self._ipf_cache: dict[str, np.ndarray] = {}
        self._grain_result: Any = None
        self._boundary_result: Any = None
        self._kam_map: np.ndarray | None = None
        self._gnd_map: np.ndarray | None = None
        self._rex_result: Any = None
        self._schmid_result: Any = None

        # Overlay and annotation settings
        self._overlays: dict[str, OverlayStyle] = default_overlay_styles()
        self._show_scalebar: bool = True
        self._show_triad: bool = True
        self._show_key: bool = True
        self._show_title: bool = True
        self._lagb_min: float = 2.0
        self._hagb_min: float = 15.0

        # Interactive marker states
        self._crosshair_rc: tuple[int, int] | None = None
        self._selected_grain_id: int | None = None
        self._line_coords: tuple[float, float, float, float] | None = None

        # Movable & stylable HUD element state (None = default corner/bottom position)
        self._hud_positions: dict[str, tuple[float, float] | None] = {k: None for k in HUD_NAMES}
        self._hud_scales: dict[str, float] = dict(DEFAULT_HUD_SCALES)
        self._hud_bg_alphas: dict[str, float] = dict(DEFAULT_HUD_BG_ALPHAS)
        self._colorbar_alpha_customized: bool = False
        self._hud_rects: dict[str, tuple[float, float, float, float]] = {}
        self._dragging_hud: str | None = None
        self._hud_drag_start_px: tuple[float, float] | None = None
        self._hud_drag_start_pos: tuple[float, float] | None = None
        self._hud_drag_grab_offset: tuple[float, float, float, float] | None = None
        self._cbar_bg_patch: Any = None
        self._hovering_hud: bool = False
        self._hud_style_timer = QTimer(self)
        self._hud_style_timer.setSingleShot(True)
        self._hud_style_timer.setInterval(35)
        self._hud_style_timer.timeout.connect(self.render)

        # Drag interaction state
        self._panning: bool = False
        self._pan_start_px: tuple[float, float] | None = None
        self._pan_start_lim: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._drag_origin: tuple[float, float] | None = None
        self._temp_artist: Any = None
        self._temp_text: Any = None
        self._current_xlim: tuple[float, float] | None = None
        self._current_ylim: tuple[float, float] | None = None

        # Figure & UI construction
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Compact interactive tool strip above canvas
        bar = QFrame()
        bar.setObjectName("PanelContainer")
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(6, 5, 6, 5)
        bar_lay.setSpacing(4)

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)

        tools = [
            ("inspect", "点查询", "点击地图任意像素，查看欧拉角、米勒指数、3D晶胞与晶粒属性"),
            ("line", "线扫", "线扫剖面：按住左键拖拽绘制剖面线，分析点对点/点对起点取向差"),
            ("crop", "裁剪", "矩形裁剪：按住左键框选感兴趣区域 (ROI) 裁剪数据集"),
            ("pan", "平移", "平移视图：按住左键平移地图（任意模式下均可用滚轮缩放、中键/右键平移）"),
        ]
        self._tool_buttons: dict[str, QToolButton] = {}
        for key, label, tip in tools:
            btn = QToolButton()
            btn.setText(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            if key == "inspect":
                btn.setChecked(True)
            btn.clicked.connect(lambda _chk=False, k=key: self.set_tool_mode(k))
            self._tool_group.addButton(btn)
            self._tool_buttons[key] = btn
            bar_lay.addWidget(btn)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFixedWidth(1)
        bar_lay.addWidget(sep)

        btn_fit = QToolButton()
        btn_fit.setText("适配")
        btn_fit.setToolTip("适配视图：重置缩放与平移，使完整地图适配视口 (F)")
        btn_fit.clicked.connect(self.fit_to_view)
        bar_lay.addWidget(btn_fit)

        btn_clear_mark = QToolButton()
        btn_clear_mark.setText("清标记")
        btn_clear_mark.setToolTip("清除点查询十字标、高亮晶粒与线扫线段")
        btn_clear_mark.clicked.connect(self.clear_markers)
        bar_lay.addWidget(btn_clear_mark)

        self.btn_hud_style = QToolButton()
        self.btn_hud_style.setText("标注样式")
        self.btn_hud_style.setToolTip("调节色条、IPF 色键、比例尺、坐标轴与图例的缩放比例和背景不透明度（也可悬停标注后按 Shift+滚轮 缩放）")
        self.btn_hud_style.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._build_hud_style_menu()
        bar_lay.addWidget(self.btn_hud_style)

        self.btn_reset_hud = QToolButton()
        self.btn_reset_hud.setText("重置标注")
        self.btn_reset_hud.setToolTip("恢复比例尺、色条/色键、图例与坐标轴的默认位置、大小与透明度")
        self.btn_reset_hud.clicked.connect(self.reset_hud_all)
        bar_lay.addWidget(self.btn_reset_hud)

        bar_lay.addStretch(1)

        self.lbl_readout = QLabel("就绪 — 请加载 .ctf 文件或使用演示数据")
        self.lbl_readout.setObjectName("MutedLabel")
        bar_lay.addWidget(self.lbl_readout)

        btn_export = QToolButton()
        btn_export.setText("导出图像")
        btn_export.setToolTip("导出当前地图为出版级 PNG / TIFF / SVG")
        btn_export.clicked.connect(self.export_requested.emit)
        bar_lay.addWidget(btn_export)

        root.addWidget(bar)

        # Matplotlib Figure Canvas
        self.figure = Figure(figsize=(7.5, 6.2), dpi=110)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        root.addWidget(self.canvas, 1)

        self._ax = self.figure.add_axes([0.02, 0.04, 0.96, 0.91])
        self._cax: Any = None
        self._key_ax: Any = None
        self._drag_overlay = _HudDragOverlay(self.canvas)

        # Connect Matplotlib events
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("resize_event", self._on_canvas_resize)

        self._render_placeholder()

    def _build_hud_style_menu(self) -> None:
        menu = QMenu(self.btn_hud_style)
        card = QFrame()
        card.setObjectName("CardFrame")
        card.setMinimumWidth(258)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(7)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)

        self.combo_hud_target = QComboBox()
        for key, label in [
            ("all", "全部标注"),
            ("colorbar", "标量色条 (Colorbar)"),
            ("ipf_key", "IPF 色键"),
            ("scalebar", "比例尺"),
            ("triad", "坐标轴 (RD/TD/ND)"),
            ("legend", "离散图例"),
        ]:
            self.combo_hud_target.addItem(label, key)
        self.combo_hud_target.currentIndexChanged.connect(self._sync_hud_style_sliders)
        form.addRow("对象:", self.combo_hud_target)

        # Scale slider (50% - 200%)
        scale_row = QHBoxLayout()
        scale_row.setSpacing(6)
        self.slider_hud_scale = QSlider(Qt.Orientation.Horizontal)
        self.slider_hud_scale.setRange(50, 200)
        self.slider_hud_scale.setSingleStep(5)
        self.slider_hud_scale.setValue(100)
        self.slider_hud_scale.valueChanged.connect(self._on_hud_scale_slider)
        self.lbl_hud_scale = QLabel("100%")
        self.lbl_hud_scale.setFixedWidth(38)
        self.lbl_hud_scale.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        scale_row.addWidget(self.slider_hud_scale, 1)
        scale_row.addWidget(self.lbl_hud_scale)
        form.addRow("缩放比例:", scale_row)

        # Background opacity slider (0% - 100%)
        alpha_row = QHBoxLayout()
        alpha_row.setSpacing(6)
        self.slider_hud_alpha = QSlider(Qt.Orientation.Horizontal)
        self.slider_hud_alpha.setRange(0, 100)
        self.slider_hud_alpha.setSingleStep(5)
        self.slider_hud_alpha.setValue(85)
        self.slider_hud_alpha.valueChanged.connect(self._on_hud_alpha_slider)
        self.lbl_hud_alpha = QLabel("85%")
        self.lbl_hud_alpha.setFixedWidth(38)
        self.lbl_hud_alpha.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        alpha_row.addWidget(self.slider_hud_alpha, 1)
        alpha_row.addWidget(self.lbl_hud_alpha)
        form.addRow("背景透明:", alpha_row)

        lay.addLayout(form)

        hint = QLabel("提示：0% 为全透明；悬停任意标注按 Shift+滚轮 可快速缩放")
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 10px;")
        lay.addWidget(hint)

        btn_reset = QPushButton("恢复默认样式与位置")
        btn_reset.clicked.connect(self.reset_hud_all)
        lay.addWidget(btn_reset)

        act = QWidgetAction(menu)
        act.setDefaultWidget(card)
        menu.addAction(act)
        menu.aboutToShow.connect(self._sync_hud_style_sliders)
        self.btn_hud_style.setMenu(menu)
        self._hud_style_menu = menu

    def _sync_hud_style_sliders(self) -> None:
        target = str(self.combo_hud_target.currentData() or "all")
        if target == "all":
            scale_val = float(np.mean([self._hud_scales[k] for k in HUD_NAMES]))
            alpha_val = float(np.mean([self._hud_bg_alphas[k] for k in HUD_NAMES]))
        else:
            scale_val = self._hud_scales.get(target, 1.0)
            alpha_val = self._hud_bg_alphas.get(target, 0.85)
        sp = int(round(scale_val * 100))
        ap = int(round(alpha_val * 100))
        self.slider_hud_scale.blockSignals(True)
        self.slider_hud_scale.setValue(sp)
        self.slider_hud_scale.blockSignals(False)
        self.lbl_hud_scale.setText(f"{sp}%")

        self.slider_hud_alpha.blockSignals(True)
        self.slider_hud_alpha.setValue(ap)
        self.slider_hud_alpha.blockSignals(False)
        self.lbl_hud_alpha.setText(f"{ap}%")

    def _on_hud_scale_slider(self, value: int) -> None:
        self.lbl_hud_scale.setText(f"{value}%")
        scale = float(np.clip(value / 100.0, 0.5, 2.0))
        target = str(self.combo_hud_target.currentData() or "all")
        targets = HUD_NAMES if target == "all" else (target,)
        for k in targets:
            self._hud_scales[k] = scale
        self._hud_style_timer.start()

    def _on_hud_alpha_slider(self, value: int) -> None:
        self.lbl_hud_alpha.setText(f"{value}%")
        alpha = float(np.clip(value / 100.0, 0.0, 1.0))
        target = str(self.combo_hud_target.currentData() or "all")
        targets = HUD_NAMES if target == "all" else (target,)
        for k in targets:
            self._hud_bg_alphas[k] = alpha
            if k == "colorbar":
                self._colorbar_alpha_customized = True
        self._hud_style_timer.start()

    def _on_canvas_resize(self, _event: Any) -> None:
        if self._ax is not None:
            try:
                self._ax.apply_aspect()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Public setters & state management
    # ------------------------------------------------------------------
    def set_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.figure.set_facecolor(palette.mpl_fig_bg)
        self.render()

    def set_tool_mode(self, mode: str) -> None:
        self._tool_mode = mode
        if mode in self._tool_buttons:
            self._tool_buttons[mode].setChecked(True)
        cursors = {
            "inspect": Qt.CursorShape.CrossCursor,
            "line": Qt.CursorShape.CrossCursor,
            "crop": Qt.CursorShape.CrossCursor,
            "pan": Qt.CursorShape.OpenHandCursor,
        }
        self.canvas.setCursor(cursors.get(mode, Qt.CursorShape.ArrowCursor))

    def set_dataset(self, dataset: EBSDDataset | None, reset_view: bool = True) -> None:
        self._dataset = dataset
        self._ipf_cache.clear()
        self._grain_result = None
        self._boundary_result = None
        self._kam_map = None
        self._gnd_map = None
        self._rex_result = None
        self._schmid_result = None
        self._crosshair_rc = None
        self._selected_grain_id = None
        self._line_coords = None
        if reset_view:
            self._current_xlim = None
            self._current_ylim = None
        self.render()

    def set_analysis_data(
        self,
        *,
        grain_result: Any = None,
        boundary_result: Any = None,
        kam_map: np.ndarray | None = None,
        gnd_map: np.ndarray | None = None,
        rex_result: Any = None,
        schmid_result: Any = None,
        ipf_maps: dict[str, np.ndarray] | None = None,
    ) -> None:
        if grain_result is not None:
            self._grain_result = grain_result
        if boundary_result is not None:
            self._boundary_result = boundary_result
        if kam_map is not None:
            self._kam_map = kam_map
        if gnd_map is not None:
            self._gnd_map = gnd_map
        if rex_result is not None:
            self._rex_result = rex_result
        if schmid_result is not None:
            self._schmid_result = schmid_result
        if ipf_maps:
            self._ipf_cache.update(ipf_maps)

    def set_map_mode(self, mode: str) -> None:
        self._mode = mode
        self.render()

    def set_bc_blend(self, blend: float) -> None:
        self._bc_blend = float(np.clip(blend, 0.0, 0.85))
        self.render()

    def set_overlay_enabled(self, key: str, enabled: bool) -> None:
        if key in self._overlays:
            self._overlays[key].enabled = bool(enabled)
            self.render()

    def set_overlay_style(
        self,
        key: str,
        *,
        enabled: bool | None = None,
        color: str | None = None,
        linewidth: float | None = None,
    ) -> None:
        if key not in self._overlays:
            return
        st = self._overlays[key]
        if enabled is not None:
            st.enabled = bool(enabled)
        if color is not None:
            st.color = color
            st.is_custom_color = True
        if linewidth is not None:
            st.linewidth = float(linewidth)
        self.render()

    def set_boundary_thresholds(self, lagb_min: float, hagb_min: float) -> None:
        self._lagb_min = float(lagb_min)
        self._hagb_min = float(hagb_min)
        self.render()

    def get_overlay_styles(self) -> dict[str, OverlayStyle]:
        return self._overlays

    def set_annotations(
        self,
        *,
        scalebar: bool | None = None,
        triad: bool | None = None,
        key: bool | None = None,
        title: bool | None = None,
    ) -> None:
        if scalebar is not None:
            self._show_scalebar = scalebar
        if triad is not None:
            self._show_triad = triad
        if key is not None:
            self._show_key = key
        if title is not None:
            self._show_title = title
        self.render()

    def set_crosshair(self, row: int, col: int, grain_id: int | None = None) -> None:
        self._crosshair_rc = (int(row), int(col))
        self._selected_grain_id = grain_id
        self.render()

    def set_selected_grain(self, grain_id: int | None) -> None:
        self._selected_grain_id = grain_id
        self.render()

    def set_line_overlay(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self._line_coords = (float(x0), float(y0), float(x1), float(y1))
        self.render()

    def clear_markers(self) -> None:
        self._crosshair_rc = None
        self._selected_grain_id = None
        self._line_coords = None
        self.render()

    def fit_to_view(self) -> None:
        if self._dataset is None:
            return
        self._current_xlim = (-0.5, self._dataset.nx - 0.5)
        self._current_ylim = (self._dataset.ny - 0.5, -0.5)
        self.render()

    def set_readout_text(self, text: str) -> None:
        self.lbl_readout.setText(text)

    # ------------------------------------------------------------------
    # Movable HUD Element API & Hit Testing
    # ------------------------------------------------------------------
    @staticmethod
    def _clamp_hud_position(name: str, x: float, y: float, w: float, h: float) -> tuple[float, float]:
        if name == "colorbar":
            cx = float(np.clip(x, 0.04, max(0.04, 1.0 - w - 0.04)))
            cy = float(np.clip(y, 0.04, max(0.04, 0.92 - h)))
            return (cx, cy)
        pad = 0.008
        cx = float(np.clip(x, pad, max(pad, 1.0 - w - pad)))
        cy = float(np.clip(y, pad, max(pad, 1.0 - h - pad)))
        return (cx, cy)

    def set_hud_position(self, name: str, x: float, y: float) -> None:
        """Set custom normalized position for a movable HUD element ('scalebar', 'triad', 'ipf_key', 'legend', 'colorbar')."""
        if name not in HUD_NAMES:
            raise ValueError(f"Unknown HUD element '{name}'. Expected one of {HUD_NAMES}")
        rect = self._hud_rects.get(name)
        w, h = (rect[2], rect[3]) if rect is not None else _HUD_DEFAULT_SIZES[name]
        self._hud_positions[name] = self._clamp_hud_position(name, float(x), float(y), w, h)
        self.render()

    def get_hud_position(self, name: str) -> tuple[float, float] | None:
        """Return custom normalized (x, y) position for a HUD element, or None if using default layout."""
        if name not in HUD_NAMES:
            raise ValueError(f"Unknown HUD element '{name}'. Expected one of {HUD_NAMES}")
        return self._hud_positions.get(name)

    def set_hud_scale(self, name: str, scale: float) -> None:
        """Set scaling factor in [0.5, 2.0] for a movable HUD element."""
        if name not in HUD_NAMES:
            raise ValueError(f"Unknown HUD element '{name}'. Expected one of {HUD_NAMES}")
        self._hud_scales[name] = float(np.clip(scale, 0.5, 2.0))
        self._sync_hud_style_sliders()
        self.render()

    def get_hud_scale(self, name: str) -> float:
        """Return scaling factor for a movable HUD element."""
        if name not in HUD_NAMES:
            raise ValueError(f"Unknown HUD element '{name}'. Expected one of {HUD_NAMES}")
        return float(self._hud_scales[name])

    def set_hud_bg_alpha(self, name: str, alpha: float) -> None:
        """Set background opacity in [0.0, 1.0] for a movable HUD element (0.0 = fully transparent)."""
        if name not in HUD_NAMES:
            raise ValueError(f"Unknown HUD element '{name}'. Expected one of {HUD_NAMES}")
        self._hud_bg_alphas[name] = float(np.clip(alpha, 0.0, 1.0))
        if name == "colorbar":
            self._colorbar_alpha_customized = True
        self._sync_hud_style_sliders()
        self.render()

    def get_hud_bg_alpha(self, name: str) -> float:
        """Return background opacity for a movable HUD element."""
        if name not in HUD_NAMES:
            raise ValueError(f"Unknown HUD element '{name}'. Expected one of {HUD_NAMES}")
        return float(self._hud_bg_alphas[name])

    def reset_hud_positions(self) -> None:
        """Reset all movable HUD annotations back to their default corner/bottom positions."""
        for k in HUD_NAMES:
            self._hud_positions[k] = None
        self.render()

    def reset_hud_all(self) -> None:
        """Reset all HUD positions, scales (1.0), and background opacities to defaults."""
        for k in HUD_NAMES:
            self._hud_positions[k] = None
            self._hud_scales[k] = DEFAULT_HUD_SCALES[k]
            self._hud_bg_alphas[k] = DEFAULT_HUD_BG_ALPHAS[k]
        self._colorbar_alpha_customized = False
        self._sync_hud_style_sliders()
        self.render()

    def _hud_display_bbox(self, name: str, rect: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
        """Return Matplotlib display-pixel (px0, py0, px1, py1) bbox for a HUD normalized rect."""
        rx, ry, rw, rh = rect
        dpr = max(1.0, float(self.canvas.devicePixelRatioF()))
        if name == "colorbar":
            pts = self.figure.transFigure.transform(
                np.array([[rx, ry], [rx + rw, ry + rh]], dtype=np.float64)
            )
            s = self._hud_scales.get("colorbar", 1.0)
            px0 = float(pts[0, 0]) - 14.0 * dpr
            py0 = float(pts[0, 1]) - (28.0 * s + 4.0) * dpr
            px1 = float(pts[1, 0]) + 14.0 * dpr
            py1 = float(pts[1, 1]) + 8.0 * dpr
            return (px0, py0, px1, py1)
        if self._ax is None:
            return None
        pts = self._ax.transAxes.transform(
            np.array([[rx, ry], [rx + rw, ry + rh]], dtype=np.float64)
        )
        pad = 4.0 * dpr
        return (float(pts[0, 0]) - pad, float(pts[0, 1]) - pad, float(pts[1, 0]) + pad, float(pts[1, 1]) + pad)

    def _mpl_bbox_to_qt_rectf(self, px0: float, py0: float, px1: float, py1: float) -> QRectF:
        """Convert Matplotlib display pixel bbox (Y-up, device px) to Qt logical QRectF (Y-down)."""
        dpr = max(1.0, float(self.canvas.devicePixelRatioF()))
        ch = float(self.canvas.height())
        qt_x = px0 / dpr
        qt_y = ch - (py1 / dpr)
        qt_w = max(8.0, (px1 - px0) / dpr)
        qt_h = max(8.0, (py1 - py0) / dpr)
        return QRectF(qt_x, qt_y, qt_w, qt_h)

    def hud_hit_test(self, display_x: float, display_y: float) -> str | None:
        """Return the topmost movable HUD element name under display pixel coordinates, or None."""
        if self._dataset is None or not self._hud_rects:
            return None

        for name in ("ipf_key", "colorbar", "legend", "scalebar", "triad"):
            rect = self._hud_rects.get(name)
            if rect is None:
                continue
            bbox = self._hud_display_bbox(name, rect)
            if bbox is None:
                continue
            px0, py0, px1, py1 = bbox
            if px0 <= display_x <= px1 and py0 <= display_y <= py1:
                return name
        return None

    # ------------------------------------------------------------------
    # Image composition helpers
    # ------------------------------------------------------------------
    def _normalized_bc(self) -> np.ndarray:
        assert self._dataset is not None
        bc = self._dataset.bc.astype(np.float32)
        valid = bc[bc > 0]
        if valid.size < 10:
            valid = bc.ravel()
        lo = float(np.percentile(valid, 2.0)) if valid.size else 0.0
        hi = float(np.percentile(valid, 98.5)) if valid.size else 255.0
        if hi <= lo + 1e-6:
            hi = lo + 1.0
        norm = np.clip((bc - lo) / (hi - lo), 0.0, 1.0)
        return 0.14 + 0.86 * norm

    def _blend_with_bc(self, rgb_u8: np.ndarray, indexed_mask: np.ndarray | None = None) -> np.ndarray:
        """Apply AZtecCrystal-style Band Contrast luminance blending."""
        rgb = rgb_u8.astype(np.float32) / 255.0
        bc_norm = self._normalized_bc()
        if self._bc_blend > 1e-4:
            factor = (1.0 - self._bc_blend) + self._bc_blend * bc_norm
            rgb = np.clip(rgb * factor[..., None], 0.0, 1.0)
        # Render unindexed zero-solution pixels with muted BC grayscale so pores/GBs look natural
        if indexed_mask is not None and not np.all(indexed_mask):
            unidx = ~indexed_mask
            gray = bc_norm[unidx] * 0.38
            rgb[unidx, 0] = gray
            rgb[unidx, 1] = gray
            rgb[unidx, 2] = gray
        return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    def _get_ipf_rgb(self, ref_dir: str) -> np.ndarray:
        assert self._dataset is not None
        if ref_dir not in self._ipf_cache:
            from opencrystal.core.crystallography import ipf_color_map

            self._ipf_cache[ref_dir] = ipf_color_map(
                self._dataset.euler_array,
                self._dataset.phase,
                self._dataset.phases,
                ref_dir=ref_dir,
            )
        return self._ipf_cache[ref_dir]

    def _get_phase_rgb(self) -> np.ndarray:
        assert self._dataset is not None
        ny, nx = self._dataset.shape
        rgb = np.zeros((ny, nx, 3), dtype=np.uint8)
        for pid, pinfo in self._dataset.phases.items():
            mask = self._dataset.phase == pid
            rgb[mask] = pinfo.color
        return rgb

    def _build_display_layer(self) -> tuple[np.ndarray, dict[str, Any]]:
        """Build final display RGB uint8 image + metadata (scalar norm/cmap/title/legend)."""
        assert self._dataset is not None
        ds = self._dataset
        mode = self._mode
        meta: dict[str, Any] = {
            "is_scalar": False,
            "dark_bg": False,
            "title": mode,
            "cmap": None,
            "norm": None,
            "unit": "",
            "ipf_ref": None,
            "legend_items": None,
        }

        if mode in ("IPF-X", "IPF-Y", "IPF-Z"):
            ref = mode.split("-")[1]
            raw_rgb = self._get_ipf_rgb(ref)
            rgb = self._blend_with_bc(raw_rgb, ds.indexed_mask)
            meta["title"] = f"{mode} 反极图 (BC 叠加 {int(round(self._bc_blend * 100))}%)" if self._bc_blend > 0 else f"{mode} 反极图"
            meta["ipf_ref"] = ref
            return rgb, meta

        if mode == "Phase":
            raw_rgb = self._get_phase_rgb()
            rgb = self._blend_with_bc(raw_rgb, ds.indexed_mask)
            fracs = ds.phase_fractions(of_indexed=False)
            items = []
            for pid in sorted(ds.phases.keys()):
                p = ds.phases[pid]
                items.append((p.color, f"{p.name}: {fracs.get(pid, 0.0) * 100:.1f}%"))
            if fracs.get(0, 0.0) > 0.001:
                items.append(((70, 75, 88), f"未标定: {fracs.get(0, 0.0) * 100:.1f}%"))
            meta["title"] = "相分布图 (Phase Map)"
            meta["legend_items"] = items
            return rgb, meta

        if mode == "Grain":
            if self._grain_result is not None:
                raw_rgb = self._grain_result.unique_grain_rgb(seed=42)
                mask = self._grain_result.grain_id_map > 0
                rgb = self._blend_with_bc(raw_rgb, mask)
                meta["title"] = f"晶粒唯一色图 (共 {self._grain_result.n_grains} 个晶粒)"
            else:
                rgb = self._blend_with_bc(self._get_ipf_rgb("Z"), ds.indexed_mask)
                meta["title"] = "晶粒唯一色图 (计算中...)"
            return rgb, meta

        if mode == "GB":
            # Pure crisp white background showing only enabled grain / twin / CSL boundaries
            rgb = np.full((ds.ny, ds.nx, 3), 255, dtype=np.uint8)
            items: list[tuple[tuple[int, int, int], str]] = []
            title = "晶界与孪晶界分布 (GB / TB)"

            def _to_rgb255(color_str: str) -> tuple[int, int, int]:
                r_f, g_f, b_f = matplotlib.colors.to_rgb(color_str)
                return (int(round(r_f * 255)), int(round(g_f * 255)), int(round(b_f * 255)))

            bs = (
                self._boundary_result.summary_stats(lagb_min=self._lagb_min, hagb_min=self._hagb_min)
                if self._boundary_result is not None
                else None
            )
            csl_dict = bs.get("csl", {}) if isinstance(bs, dict) else {}

            st_hagb = self._overlays["HAGB"]
            if st_hagb.enabled:
                pct_txt = f": {bs['hagb_pct']:.1f}%" if bs is not None else ""
                items.append((_to_rgb255(st_hagb.color), f"GB (≥{self._hagb_min:g}°){pct_txt}"))

            st_csl3 = self._overlays["CSL3"]
            if st_csl3.enabled:
                c3 = csl_dict.get(3, {}) if isinstance(csl_dict, dict) else {}
                c3_pct = float(c3.get("pct_of_hagb", 0.0)) if isinstance(c3, dict) else 0.0
                pct_txt = f": {c3_pct:.1f}%" if bs is not None else ""
                items.append((_to_rgb255(st_csl3.color), f"TB (Σ3){pct_txt}"))
                if bs is not None:
                    title = f"晶界与孪晶界分布 (GB / TB | Σ3: {c3_pct:.1f}%)"

            st_lagb = self._overlays["LAGB"]
            if st_lagb.enabled:
                pct_txt = f": {bs['lagb_pct']:.1f}%" if bs is not None else ""
                items.append((_to_rgb255(st_lagb.color), f"LAGB ({self._lagb_min:g}–{self._hagb_min:g}°){pct_txt}"))

            st_phase = self._overlays["Phase"]
            if st_phase.enabled and bs is not None and bs.get("phase_boundary_length_um", 0.0) > 0.0:
                items.append((_to_rgb255(st_phase.color), f"相界: {bs['phase_boundary_pct']:.1f}%"))

            for sig in (5, 7, 9, 11, 27):
                st_sig = self._overlays.get(f"CSL{sig}")
                if st_sig is not None and st_sig.enabled:
                    cs = csl_dict.get(sig, {}) if isinstance(csl_dict, dict) else {}
                    cs_pct = float(cs.get("pct_of_hagb", 0.0)) if isinstance(cs, dict) else 0.0
                    pct_txt = f": {cs_pct:.1f}%" if bs is not None else ""
                    items.append((_to_rgb255(st_sig.color), f"CSL Σ{sig}{pct_txt}"))

            meta["title"] = title
            meta["dark_bg"] = False
            meta["legend_items"] = items or None
            return rgb, meta

        if mode == "Rex":
            if self._rex_result is not None:
                raw_rgb = self._rex_result.rgb_map
                mask = self._rex_result.class_map > 0
                rgb = self._blend_with_bc(raw_rgb, mask)
                f = self._rex_result.fractions
                meta["title"] = (
                    f"再结晶分布 (GOS < {self._rex_result.rex_threshold:.1f}° / "
                    f"≥ {self._rex_result.def_threshold:.1f}°)"
                )
                meta["legend_items"] = [
                    ((46, 125, 246), f"再结晶 Rex: {f.get('Recrystallized', 0.0) * 100:.1f}%"),
                    ((250, 204, 21), f"亚结构 Sub: {f.get('Substructured', 0.0) * 100:.1f}%"),
                    ((239, 68, 68), f"变形 Def: {f.get('Deformed', 0.0) * 100:.1f}%"),
                ]
            else:
                rgb = self._blend_with_bc(self._get_ipf_rgb("Z"), ds.indexed_mask)
                meta["title"] = "再结晶分布 (计算中...)"
            return rgb, meta

        # Scalar modes
        spec = SCALAR_MAP_SPECS.get(mode, SCALAR_MAP_SPECS["BC"])
        scalar: np.ndarray | None = None
        title = spec["title"]

        if mode == "BC":
            scalar = ds.bc.astype(np.float64)
        elif mode == "BS":
            scalar = ds.bs.astype(np.float64)
        elif mode == "MAD":
            scalar = np.where(ds.indexed_mask, ds.mad.astype(np.float64), np.nan)
        elif mode == "KAM":
            scalar = self._kam_map.astype(np.float64) if self._kam_map is not None else np.full(ds.shape, np.nan)
        elif mode == "GROD":
            scalar = (
                self._grain_result.grod_map.astype(np.float64)
                if self._grain_result is not None
                else np.full(ds.shape, np.nan)
            )
        elif mode == "GOS":
            scalar = (
                self._grain_result.gos_map.astype(np.float64)
                if self._grain_result is not None
                else np.full(ds.shape, np.nan)
            )
        elif mode == "GND":
            if self._gnd_map is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    scalar = np.where(
                        np.isfinite(self._gnd_map) & (self._gnd_map > 0),
                        np.log10(np.maximum(self._gnd_map, 1e10)),
                        np.nan,
                    )
            else:
                scalar = np.full(ds.shape, np.nan)
        elif mode == "Schmid":
            if self._schmid_result is not None:
                scalar = self._schmid_result.schmid_map.astype(np.float64)
                ld = self._schmid_result.loading_dir
                title = f"施密特因子 — {self._schmid_result.system_name} | 载荷 [{ld[0]:.0f},{ld[1]:.0f},{ld[2]:.0f}]"
            else:
                scalar = np.full(ds.shape, np.nan)

        assert scalar is not None
        finite = scalar[np.isfinite(scalar)]
        vmin = spec["vmin"]
        vmax = spec["vmax"]
        if finite.size > 0:
            if vmin is None:
                vmin = float(np.percentile(finite, 1.5))
            if vmax is None:
                vmax = float(np.percentile(finite, 98.5))
            if mode == "GND":
                vmin = float(max(12.0, np.percentile(finite, 2.0)))
                vmax = float(min(16.5, max(vmin + 0.8, np.percentile(finite, 99.0))))
            elif mode in ("GROD", "GOS"):
                vmax = float(max(2.0, np.percentile(finite, 98.5)))
            elif mode == "KAM":
                vmax = float(max(1.5, min(5.0, np.percentile(finite, 99.0))))
            elif mode == "MAD":
                vmax = float(max(1.0, np.percentile(finite, 99.0)))
        else:
            vmin = 0.0 if vmin is None else vmin
            vmax = 1.0 if vmax is None else vmax
        if vmax <= vmin + 1e-6:
            vmax = vmin + 1.0

        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
        cmap = matplotlib.colormaps[spec["cmap"]]
        valid_mask = np.isfinite(scalar)
        safe_vals = np.where(valid_mask, scalar, vmin)
        rgba = cmap(norm(safe_vals))
        rgb_u8 = np.clip(rgba[..., :3] * 255.0, 0, 255).astype(np.uint8)

        # Blend BC gently for non-BC/BS scalar maps
        if mode in ("BC", "BS"):
            display_rgb = rgb_u8
        else:
            display_rgb = self._blend_with_bc(rgb_u8, valid_mask)

        meta.update(
            {
                "is_scalar": True,
                "dark_bg": spec["dark_bg"],
                "title": title,
                "cmap": cmap,
                "norm": norm,
                "unit": spec["unit"],
            }
        )
        return display_rgb, meta

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _render_placeholder(self) -> None:
        self.figure.clear()
        self.figure.set_facecolor(self._palette.mpl_fig_bg)
        ax = self.figure.add_axes([0.04, 0.04, 0.92, 0.92])
        ax.set_facecolor(self._palette.mpl_ax_bg)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(self._palette.mpl_spine)
        ax.text(
            0.5,
            0.52,
            "OpenCrystal — EBSD 数据分析平台",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color=self._palette.accent,
        )
        ax.text(
            0.5,
            0.44,
            "请通过“文件 → 打开 .ctf”加载 AZtec EBSD 数据，或点击“生成示例数据”立即体验",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            color=self._palette.text_secondary,
        )
        self._ax = ax
        self.canvas.draw_idle()

    def render(self) -> None:
        """Re-render map image, vector boundary overlays, markers, and annotations."""
        if self._dataset is None:
            self._render_placeholder()
            return

        ds = self._dataset
        rgb, meta = self._build_display_layer()
        self._render_into_figure(
            fig=self.figure,
            rgb=rgb,
            meta=meta,
            include_title=self._show_title,
            include_scalebar=self._show_scalebar,
            include_triad=self._show_triad,
            include_key=self._show_key,
            include_overlays=True,
            include_markers=True,
            title_override=None,
        )
        self.canvas.draw_idle()

    def _render_into_figure(
        self,
        *,
        fig: Figure,
        rgb: np.ndarray,
        meta: dict[str, Any],
        include_title: bool,
        include_scalebar: bool,
        include_triad: bool,
        include_key: bool,
        include_overlays: bool,
        include_markers: bool,
        title_override: str | None,
    ) -> None:
        assert self._dataset is not None
        ds = self._dataset
        pal = self._palette

        fig.clear()
        fig.set_facecolor(pal.mpl_fig_bg)
        if fig is self.figure:
            self._cax = None
            self._key_ax = None
            self._cbar_bg_patch = None
            self._hud_rects.clear()

        is_scalar = bool(meta["is_scalar"])
        has_cbar = is_scalar and include_key and meta["cmap"] is not None

        # Explicit z-order hierarchy:
        #   0      : main map axes `ax`
        #   1      : base map image (`imshow`)
        #   3..6.5 : boundary LineCollections (LAGB=3, HAGB=4, Phase=5, CSL27..CSL3=6.0..6.5), clip_on=True
        #   8..9   : selected grain highlight LineCollections, clip_on=True
        #   11..14 : crosshair & Line Profile A–B markers/labels, clip_on=True
        #   15..16 : interactive drag previews, clip_on=True
        #   20..24 : in-axes HUD pills (scalebar, RD/TD/ND triad, discrete legend)
        #   30     : floating IPF Color Key inset & horizontal scalar colorbar `cax`
        top_margin = 0.065 if include_title else 0.025
        bot_margin = 0.145 if has_cbar else 0.03
        ax_height = max(0.2, 1.0 - top_margin - bot_margin)
        ax = fig.add_axes([0.02, bot_margin, 0.96, ax_height], zorder=0)
        ax.set_facecolor(pal.mpl_ax_bg)

        ax.imshow(rgb, origin="upper", interpolation="nearest", aspect="equal", zorder=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(pal.mpl_spine)
            sp.set_linewidth(0.9)

        # Preserve pan/zoom limits if set
        if self._current_xlim is not None and self._current_ylim is not None:
            ax.set_xlim(self._current_xlim)
            ax.set_ylim(self._current_ylim)
        else:
            ax.set_xlim(-0.5, ds.nx - 0.5)
            ax.set_ylim(ds.ny - 0.5, -0.5)
            self._current_xlim = ax.get_xlim()
            self._current_ylim = ax.get_ylim()

        # Vector Boundary Overlays
        if include_overlays and self._boundary_result is not None:
            self._draw_boundaries(ax, dark_bg=bool(meta["dark_bg"]))

        # Highlighted grain outline
        if include_markers and self._selected_grain_id and self._grain_result is not None:
            mask = self._grain_result.grain_id_map == self._selected_grain_id
            segs = _extract_mask_outline_segments(mask)
            if segs.shape[0] > 0:
                ax.add_collection(LineCollection(segs, colors="#000000", linewidths=3.0, zorder=8, clip_on=True))
                ax.add_collection(LineCollection(segs, colors="#38BDF8", linewidths=1.6, zorder=9, clip_on=True))

        # Crosshair marker
        if include_markers and self._crosshair_rc is not None:
            r, c = self._crosshair_rc
            arm = max(3.5, min(ds.nx, ds.ny) * 0.028)
            ax.plot([c - arm, c + arm], [r, r], color="#000000", lw=2.4, zorder=11, clip_on=True)
            ax.plot([c, c], [r - arm, r + arm], color="#000000", lw=2.4, zorder=11, clip_on=True)
            ax.plot([c - arm, c + arm], [r, r], color="#38BDF8", lw=1.25, zorder=12, clip_on=True)
            ax.plot([c, c], [r - arm, r + arm], color="#38BDF8", lw=1.25, zorder=12, clip_on=True)
            ax.add_patch(
                Circle((c, r), radius=max(1.5, arm * 0.32), fill=False, edgecolor="#FDE047", lw=1.3, zorder=13, clip_on=True)
            )

        # Line Profile overlay
        if include_markers and self._line_coords is not None:
            x0, y0, x1, y1 = self._line_coords
            ax.plot([x0, x1], [y0, y1], color="#000000", lw=2.8, linestyle="-", zorder=11, clip_on=True)
            ax.plot([x0, x1], [y0, y1], color="#FACC15", lw=1.6, linestyle="--", zorder=12, clip_on=True)
            ax.scatter([x0, x1], [y0, y1], s=32, c=["#22C55E", "#EF4444"], edgecolors="#000000", linewidths=0.8, zorder=13, clip_on=True)
            ax.text(x0 + 1.5, y0 - 2.0, "A", color="#22C55E", fontsize=9, fontweight="bold", zorder=14, clip_on=True,
                    bbox={"facecolor": "#0F172ACC", "edgecolor": "none", "pad": 1.2})
            ax.text(x1 + 1.5, y1 - 2.0, "B", color="#EF4444", fontsize=9, fontweight="bold", zorder=14, clip_on=True,
                    bbox={"facecolor": "#0F172ACC", "edgecolor": "none", "pad": 1.2})

        # Title
        if include_title:
            title_txt = title_override if title_override else str(meta["title"])
            fig.text(
                0.5,
                0.968,
                title_txt,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=pal.mpl_text,
            )

        # Scale Bar (bottom-right)
        if include_scalebar:
            self._draw_scalebar(ax)

        # RD / TD / ND Triad (bottom-left)
        if include_triad:
            self._draw_triad(ax)

        # Floating IPF Key Inset (top-right)
        if include_key and meta["ipf_ref"] is not None:
            self._draw_ipf_key_inset(ax, str(meta["ipf_ref"]))

        # Discrete Legend Pill (top-right) for Phase / Recrystallization
        if include_key and meta["legend_items"]:
            self._draw_discrete_legend(ax, meta["legend_items"])

        # Horizontal Colorbar (bottom default, freely movable & scalable in figure coordinates)
        if has_cbar:
            s_cb = self._hud_scales["colorbar"]
            alpha_cb = self._hud_bg_alphas["colorbar"]
            cw = float(np.clip(0.56 * s_cb, 0.22, 0.90))
            ch = float(np.clip(0.025 * s_cb, 0.014, 0.055))
            custom_cb = self._hud_positions.get("colorbar")
            if custom_cb is not None:
                cx, cy = self._clamp_hud_position("colorbar", custom_cb[0], custom_cb[1], cw, ch)
            else:
                cx = 0.5 - 0.5 * cw
                cy = 0.072

            over_map = cy > 0.13
            show_pill = (over_map or self._colorbar_alpha_customized) and (alpha_cb > 0.01)
            cbar_bg = None
            if show_pill:
                pad_x = 0.026
                pad_bot = 0.044 + 0.012 * s_cb
                pad_top = 0.014 + 0.004 * s_cb
                cbar_bg = FancyBboxPatch(
                    (cx - pad_x, cy - pad_bot),
                    cw + 2.0 * pad_x,
                    ch + pad_bot + pad_top,
                    boxstyle="round,pad=0.004,rounding_size=0.012",
                    transform=fig.transFigure,
                    facecolor=(0.06, 0.09, 0.14, alpha_cb),
                    edgecolor=(0.45, 0.58, 0.75, min(0.65, alpha_cb * 0.72)),
                    linewidth=0.85,
                    zorder=29,
                )
                fig.patches.append(cbar_bg)

            cax = fig.add_axes([cx, cy, cw, ch], zorder=30)
            sm = cm.ScalarMappable(norm=meta["norm"], cmap=meta["cmap"])
            sm.set_array([])
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            use_light_ink = (show_pill and alpha_cb >= 0.30) or (over_map and alpha_cb < 0.30)
            cb.outline.set_edgecolor("#94A3B8" if use_light_ink else pal.mpl_spine)
            cb.outline.set_linewidth(0.8)
            tick_col = "#E2E8F0" if use_light_ink else pal.text_secondary
            lbl_col = "#F8FAFC" if use_light_ink else pal.mpl_text
            tick_fs = float(np.clip(8.5 * s_cb, 6.2, 13.5))
            lbl_fs = float(np.clip(9.0 * s_cb, 6.5, 14.5))
            cb.ax.tick_params(colors=tick_col, labelsize=tick_fs, length=3, pad=2)
            unit = meta.get("unit", "")
            if unit:
                cb.set_label(unit, color=lbl_col, fontsize=lbl_fs, labelpad=3)
            if over_map and alpha_cb < 0.30:
                stroke = [pe.withStroke(linewidth=2.4, foreground=(0.05, 0.08, 0.13, 0.92))]
                for t in cb.ax.get_xticklabels():
                    t.set_path_effects(stroke)
                cb.ax.xaxis.label.set_path_effects(stroke)
            if fig is self.figure:
                self._cax = cax
                self._cbar_bg_patch = cbar_bg
                self._hud_rects["colorbar"] = (cx, cy, cw, ch)

        if fig is self.figure:
            self._ax = ax
            try:
                ax.apply_aspect()
            except Exception:
                pass

    def _draw_boundaries(self, ax: Any, dark_bg: bool) -> None:
        br = self._boundary_result
        if br is None:
            return

        # 1. LAGB
        st_lagb = self._overlays["LAGB"]
        if st_lagb.enabled:
            segs = br.get_segments(min_angle=self._lagb_min, max_angle=self._hagb_min)
            if segs.shape[0] > 0:
                ax.add_collection(
                    LineCollection(segs, colors=st_lagb.color, linewidths=st_lagb.linewidth, alpha=0.88, zorder=3.0, clip_on=True)
                )

        # 2. HAGB
        st_hagb = self._overlays["HAGB"]
        if st_hagb.enabled:
            segs = br.get_segments(min_angle=self._hagb_min)
            if segs.shape[0] > 0:
                col = st_hagb.color
                if dark_bg and not st_hagb.is_custom_color:
                    col = "#E2E8F0"
                ax.add_collection(
                    LineCollection(segs, colors=col, linewidths=st_hagb.linewidth, alpha=0.92, zorder=4.0, clip_on=True)
                )

        # 3. Phase boundaries
        st_phase = self._overlays["Phase"]
        if st_phase.enabled:
            segs = br.get_segments(phase_boundary=True)
            if segs.shape[0] > 0:
                ax.add_collection(
                    LineCollection(segs, colors=st_phase.color, linewidths=st_phase.linewidth, alpha=0.95, zorder=5.0, clip_on=True)
                )

        # 4. CSL Sigma boundaries (staggered 6.0..6.5 so Sigma 3 cleanly tops other CSLs while staying below markers/HUD/IPF key)
        for offset, key in enumerate(("CSL27", "CSL11", "CSL9", "CSL7", "CSL5", "CSL3")):
            st = self._overlays[key]
            if st.enabled and st.sigma is not None:
                segs = br.get_segments(csl_sigma=st.sigma)
                if segs.shape[0] > 0:
                    ax.add_collection(
                        LineCollection(
                            segs,
                            colors=st.color,
                            linewidths=st.linewidth,
                            alpha=0.98,
                            zorder=6.0 + 0.1 * offset,
                            clip_on=True,
                        )
                    )

    def _draw_scalebar(self, ax: Any) -> None:
        assert self._dataset is not None
        s = self._hud_scales["scalebar"]
        alpha = self._hud_bg_alphas["scalebar"]
        x0, x1 = ax.get_xlim()
        vis_px = abs(x1 - x0)
        vis_um = max(1e-6, vis_px * self._dataset.x_step)
        target_um = vis_um * float(np.clip(0.20 * s, 0.08, 0.42))

        nice_vals = [0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000]
        bar_um = nice_vals[0]
        for v in nice_vals:
            if v <= target_um * 1.25:
                bar_um = v
        frac_w = min(0.65, max(0.05, bar_um / vis_um))

        # Place pill in bottom-right of axes by default, or at user-dragged position
        pad_x = 0.025
        pad_y = 0.03
        box_w = min(0.85, max(frac_w + 0.04 * s, 0.13 * s))
        box_h = float(np.clip(0.072 * s, 0.042, 0.16))
        custom = self._hud_positions.get("scalebar")
        if custom is not None:
            bx, by = self._clamp_hud_position("scalebar", custom[0], custom[1], box_w, box_h)
        else:
            bx = 1.0 - pad_x - box_w
            by = pad_y
        if ax.figure is self.figure:
            self._hud_rects["scalebar"] = (bx, by, box_w, box_h)

        if alpha > 0.01:
            pill = FancyBboxPatch(
                (bx, by),
                box_w,
                box_h,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                transform=ax.transAxes,
                facecolor=(0.06, 0.09, 0.14, alpha),
                edgecolor=(0.45, 0.55, 0.70, min(0.65, alpha * 0.65)),
                linewidth=0.75,
                zorder=20,
            )
            ax.add_patch(pill)

        stroke = [pe.withStroke(linewidth=2.6, foreground=(0.05, 0.08, 0.13, 0.92))] if alpha < 0.30 else None
        bar_x0 = bx + 0.5 * (box_w - frac_w)
        bar_x1 = bar_x0 + frac_w
        bar_y = by + 0.30 * box_h
        tick_h = 0.11 * box_h
        l1 = ax.plot([bar_x0, bar_x1], [bar_y, bar_y], transform=ax.transAxes, color="#FFFFFF", lw=2.5 * s, solid_capstyle="butt", zorder=21)
        l2 = ax.plot([bar_x0, bar_x0], [bar_y - tick_h, bar_y + tick_h], transform=ax.transAxes, color="#FFFFFF", lw=1.4 * s, zorder=21)
        l3 = ax.plot([bar_x1, bar_x1], [bar_y - tick_h, bar_y + tick_h], transform=ax.transAxes, color="#FFFFFF", lw=1.4 * s, zorder=21)
        if stroke:
            for ln in l1 + l2 + l3:
                ln.set_path_effects(stroke)

        lbl = f"{bar_um:g} µm"
        txt = ax.text(
            0.5 * (bar_x0 + bar_x1),
            bar_y + 0.22 * box_h,
            lbl,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color="#F8FAFC",
            fontsize=float(np.clip(8.5 * s, 6.0, 16.0)),
            fontweight="bold",
            zorder=22,
        )
        if stroke:
            txt.set_path_effects(stroke)

    def _draw_triad(self, ax: Any) -> None:
        # Bottom-left RD (right), TD (down), ND (out of plane) by default, or at user-dragged position
        s = self._hud_scales["triad"]
        alpha = self._hud_bg_alphas["triad"]
        bw = float(np.clip(0.115 * s, 0.065, 0.28))
        bh = float(np.clip(0.125 * s, 0.072, 0.30))
        custom = self._hud_positions.get("triad")
        if custom is not None:
            bx, by = self._clamp_hud_position("triad", custom[0], custom[1], bw, bh)
        else:
            bx, by = 0.022, 0.028
        if ax.figure is self.figure:
            self._hud_rects["triad"] = (bx, by, bw, bh)

        if alpha > 0.01:
            pill = FancyBboxPatch(
                (bx, by),
                bw,
                bh,
                boxstyle="round,pad=0.006,rounding_size=0.015",
                transform=ax.transAxes,
                facecolor=(0.06, 0.09, 0.14, alpha),
                edgecolor=(0.45, 0.55, 0.70, min(0.65, alpha * 0.65)),
                linewidth=0.75,
                zorder=20,
            )
            ax.add_patch(pill)

        stroke = [pe.withStroke(linewidth=2.4, foreground=(0.05, 0.08, 0.13, 0.92))] if alpha < 0.30 else None
        ox, oy = bx + 0.21 * bw, by + bh - 0.22 * bh
        hl = 4.5 * s
        hw = 2.6 * s
        fs = float(np.clip(7.5 * s, 5.5, 14.0))

        # RD (+X right)
        ax.add_patch(
            FancyArrowPatch(
                (ox, oy),
                (ox + 0.49 * bw, oy),
                transform=ax.transAxes,
                arrowstyle=f"-|>,head_length={hl:.1f},head_width={hw:.1f}",
                color="#F87171",
                linewidth=1.5 * s,
                zorder=21,
            )
        )
        t_rd = ax.text(ox + 0.52 * bw, oy, "RD", transform=ax.transAxes, color="#FCA5A5", fontsize=fs, fontweight="bold", va="center", ha="left", zorder=22)

        # TD (+Y down)
        ax.add_patch(
            FancyArrowPatch(
                (ox, oy),
                (ox, oy - 0.54 * bh),
                transform=ax.transAxes,
                arrowstyle=f"-|>,head_length={hl:.1f},head_width={hw:.1f}",
                color="#4ADE80",
                linewidth=1.5 * s,
                zorder=21,
            )
        )
        t_td = ax.text(ox + 0.08 * bw, oy - 0.58 * bh, "TD", transform=ax.transAxes, color="#86EFAC", fontsize=fs, fontweight="bold", va="top", ha="left", zorder=22)

        # ND out of page dot
        ax.plot([ox], [oy], marker="o", markersize=4.5 * s, markerfacecolor="#38BDF8", markeredgecolor="#FFFFFF", markeredgewidth=0.7, transform=ax.transAxes, zorder=23)
        t_nd = ax.text(ox + 0.38 * bw, oy - 0.34 * bh, "ND⊙", transform=ax.transAxes, color="#7DD3FC", fontsize=float(np.clip(7.2 * s, 5.2, 13.5)), fontweight="bold", va="center", ha="left", zorder=22)
        if stroke:
            for t in (t_rd, t_td, t_nd):
                t.set_path_effects(stroke)

    def _draw_ipf_key_inset(self, ax: Any, ref_dir: str) -> None:
        assert self._dataset is not None
        dom_pid = self._dataset.dominant_phase_id()
        pinfo = self._dataset.phases.get(dom_pid)
        csys = pinfo.crystal_system if pinfo is not None else "cubic"
        try:
            from opencrystal.core.crystallography import render_ipf_key

            rgba, info = render_ipf_key(crystal_system=csys, size=220)
        except Exception:
            return

        # Floating card in top-right corner of map axes (zorder=30 strictly above all boundaries, markers & HUD)
        s = self._hud_scales["ipf_key"]
        alpha = self._hud_bg_alphas["ipf_key"]
        iw = float(np.clip(0.235 * s, 0.12, 0.50))
        ih = float(np.clip(0.25 * s, 0.13, 0.52))
        custom = self._hud_positions.get("ipf_key")
        if custom is not None:
            ix, iy = self._clamp_hud_position("ipf_key", custom[0], custom[1], iw, ih)
        else:
            ix = max(0.008, 1.0 - 0.02 - iw)
            iy = max(0.008, 1.0 - 0.025 - ih)
        if ax.figure is self.figure:
            self._hud_rects["ipf_key"] = (ix, iy, iw, ih)
        iax = ax.inset_axes([ix, iy, iw, ih], zorder=30)

        if alpha <= 0.01:
            iax.set_facecolor((0.0, 0.0, 0.0, 0.0))
            iax.patch.set_alpha(0.0)
            for sp in iax.spines.values():
                sp.set_visible(False)
        else:
            iax.set_facecolor((0.06, 0.09, 0.14, alpha))
            for sp in iax.spines.values():
                sp.set_visible(True)
                sp.set_color((0.45, 0.58, 0.75, min(0.70, alpha * 0.75)))
                sp.set_linewidth(0.85)
        iax.set_xticks([])
        iax.set_yticks([])

        h, w = rgba.shape[:2]
        iax.imshow(rgba, origin="upper", zorder=1)
        pad_x_l = w * 0.22
        pad_x_r = w * 0.25
        pad_y_t = h * 0.25
        pad_y_b = h * 0.24
        iax.set_xlim(-pad_x_l, w + pad_x_r)
        iax.set_ylim(h + pad_y_b, -pad_y_t)

        stroke = [pe.withStroke(linewidth=2.4, foreground=(0.05, 0.08, 0.13, 0.94))] if alpha < 0.30 else None

        # Label IPF title in top-left of inset card (clear of triangle)
        t_hdr = iax.text(
            0.05,
            0.94,
            f"IPF-{ref_dir}",
            transform=iax.transAxes,
            color="#F8FAFC",
            fontsize=float(np.clip(7.6 * s, 5.8, 14.0)),
            fontweight="bold",
            ha="left",
            va="top",
            zorder=3,
        )
        if stroke:
            t_hdr.set_path_effects(stroke)

        verts = info.get("vertices", []) if isinstance(info, dict) else []
        v_fs = float(np.clip(7.0 * s, 5.4, 13.0))
        for item in verts:
            vx, vy, vlabel = item[0], item[1], str(item[2])
            if max(abs(vx), abs(vy)) <= 1.5:
                px = vx * w
                py = vy * h
            else:
                px, py = float(vx), float(vy)
            if py < h * 0.4:
                tx, ty, ha, va = px, py - h * 0.06, "center", "bottom"
            elif px < w * 0.5:
                tx, ty, ha, va = px - w * 0.04, py + h * 0.06, "left", "top"
            else:
                tx, ty, ha, va = px + w * 0.04, py + h * 0.06, "right", "top"
            tv = iax.text(
                tx,
                ty,
                vlabel,
                color="#F8FAFC",
                fontsize=v_fs,
                fontweight="bold",
                ha=ha,
                va=va,
                zorder=3,
            )
            if stroke:
                tv.set_path_effects(stroke)
        if ax.figure is self.figure:
            self._key_ax = iax

    def _draw_discrete_legend(self, ax: Any, items: list[tuple[tuple[int, int, int], str]]) -> None:
        if not items:
            return
        s = self._hud_scales["legend"]
        alpha = self._hud_bg_alphas["legend"]
        n = len(items)
        line_h = 0.044 * s
        box_h = min(0.75, n * line_h + 0.028 * s)
        box_w = float(np.clip(0.275 * s, 0.15, 0.58))
        custom = self._hud_positions.get("legend")
        if custom is not None:
            bx, by = self._clamp_hud_position("legend", custom[0], custom[1], box_w, box_h)
        else:
            bx = max(0.008, 1.0 - 0.022 - box_w)
            by = max(0.008, 1.0 - 0.025 - box_h)
        if ax.figure is self.figure:
            self._hud_rects["legend"] = (bx, by, box_w, box_h)

        if alpha > 0.01:
            pill = FancyBboxPatch(
                (bx, by),
                box_w,
                box_h,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                transform=ax.transAxes,
                facecolor=(0.06, 0.09, 0.14, alpha),
                edgecolor=(0.45, 0.55, 0.70, min(0.65, alpha * 0.65)),
                linewidth=0.8,
                zorder=20,
            )
            ax.add_patch(pill)

        stroke = [pe.withStroke(linewidth=2.4, foreground=(0.05, 0.08, 0.13, 0.92))] if alpha < 0.30 else None
        sw_w = 0.020 * s
        sw_h = 0.022 * s
        fs = float(np.clip(7.8 * s, 5.8, 14.0))
        for idx, (rgb_t, label) in enumerate(items):
            yy = by + box_h - 0.026 * s - idx * line_h
            sw_col = (rgb_t[0] / 255.0, rgb_t[1] / 255.0, rgb_t[2] / 255.0)
            ax.add_patch(
                Rectangle(
                    (bx + 0.014 * s, yy - 0.5 * sw_h),
                    sw_w,
                    sw_h,
                    transform=ax.transAxes,
                    facecolor=sw_col,
                    edgecolor="#FFFFFF",
                    linewidth=0.5,
                    zorder=21,
                )
            )
            tl = ax.text(
                bx + 0.042 * s,
                yy,
                label,
                transform=ax.transAxes,
                color="#F8FAFC",
                fontsize=fs,
                va="center",
                ha="left",
                zorder=22,
            )
            if stroke:
                tl.set_path_effects(stroke)

    # ------------------------------------------------------------------
    # Publication Figure Export
    # ------------------------------------------------------------------
    def export_figure(
        self,
        path: str,
        dpi: int = 300,
        *,
        include_title: bool = True,
        include_scalebar: bool = True,
        include_triad: bool = True,
        include_key: bool = True,
        include_overlays: bool = True,
        title_text: str | None = None,
    ) -> None:
        """Render and save a clean publication-ready PNG/TIFF/SVG figure."""
        if self._dataset is None:
            raise RuntimeError("没有可导出的 EBSD 数据集")

        rgb, meta = self._build_display_layer()
        ds = self._dataset
        aspect = ds.nx / max(1, ds.ny)
        fig_w = 8.0
        fig_h = max(4.6, min(9.0, fig_w / max(0.5, aspect) + (1.05 if meta["is_scalar"] else 0.55)))
        export_fig = Figure(figsize=(fig_w, fig_h), dpi=dpi)

        self._render_into_figure(
            fig=export_fig,
            rgb=rgb,
            meta=meta,
            include_title=include_title,
            include_scalebar=include_scalebar,
            include_triad=include_triad,
            include_key=include_key,
            include_overlays=include_overlays,
            include_markers=False,
            title_override=title_text if title_text else None,
        )
        export_fig.savefig(path, dpi=dpi, facecolor=self._palette.mpl_fig_bg, bbox_inches="tight", pad_inches=0.08)

    # ------------------------------------------------------------------
    # Mouse & Wheel Event Handlers
    # ------------------------------------------------------------------
    def _clear_temp_drag(self) -> None:
        if self._temp_artist is not None:
            try:
                self._temp_artist.remove()
            except Exception:
                pass
            self._temp_artist = None
        if self._temp_text is not None:
            try:
                self._temp_text.remove()
            except Exception:
                pass
            self._temp_text = None

    def _on_scroll(self, event: Any) -> None:
        if self._dataset is None:
            return

        # Shift + Mouse Wheel over any movable HUD element resizes it smoothly
        mods = QApplication.keyboardModifiers()
        is_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier) or (
            str(getattr(event, "key", "") or "").lower() == "shift"
        )
        if is_shift and event.x is not None and event.y is not None:
            hit = self.hud_hit_test(float(event.x), float(event.y))
            if hit is not None:
                factor = 1.10 if event.button == "up" else (1.0 / 1.10)
                self.set_hud_scale(hit, self._hud_scales[hit] * factor)
                return

        if event.inaxes is not self._ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        scale = 1.0 / 1.18 if event.button == "up" else 1.18
        x0, x1 = self._ax.get_xlim()
        y0, y1 = self._ax.get_ylim()
        cx, cy = float(event.xdata), float(event.ydata)

        new_w = (x1 - x0) * scale
        new_h = (y0 - y1) * scale  # note y0 > y1 in image coords
        min_span = 8.0
        max_w = self._dataset.nx * 1.4
        max_h = self._dataset.ny * 1.4
        if abs(new_w) < min_span or abs(new_h) < min_span:
            return
        if abs(new_w) > max_w or abs(new_h) > max_h:
            self.fit_to_view()
            return

        rx = (cx - x0) / (x1 - x0)
        ry = (cy - y1) / (y0 - y1)
        nx0 = cx - rx * new_w
        nx1 = nx0 + new_w
        ny1 = cy - ry * new_h
        ny0 = ny1 + new_h
        self._current_xlim = (nx0, nx1)
        self._current_ylim = (ny0, ny1)
        self.render()

    def _on_press(self, event: Any) -> None:
        if self._dataset is None:
            return

        # 1. Check movable HUD elements FIRST (before inaxes check so colorbar & IPF inset are always draggable!)
        if event.button == 1 and event.x is not None and event.y is not None:
            hit = self.hud_hit_test(float(event.x), float(event.y))
            if hit is not None and hit in self._hud_rects:
                rx, ry, rw, rh = self._hud_rects[hit]
                self._dragging_hud = hit
                self._hud_drag_start_px = (float(event.x), float(event.y))
                self._hud_drag_start_pos = (rx, ry)

                # Grab live Qt pixmap snapshot of HUD for 60-120 FPS native overlay dragging (0 Matplotlib redraws!)
                bbox = self._hud_display_bbox(hit, (rx, ry, rw, rh))
                if bbox is not None:
                    qrectf = self._mpl_bbox_to_qt_rectf(*bbox)
                    clamped_qrect = qrectf.toAlignedRect().intersected(self.canvas.rect())
                    pix: QPixmap | None = None
                    if clamped_qrect.width() >= 4 and clamped_qrect.height() >= 4:
                        try:
                            pix = self.canvas.grab(clamped_qrect)
                        except Exception:
                            pix = None
                    self._drag_overlay.begin_drag(pix, qrectf, _HUD_LABELS_CN.get(hit, hit))
                self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
                return

        if event.inaxes is not self._ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        # Middle or right button OR left button in 'pan' mode -> pan
        if event.button in (2, 3) or (event.button == 1 and self._tool_mode == "pan"):
            self._panning = True
            self._pan_start_px = (float(event.x), float(event.y))
            self._pan_start_lim = (self._ax.get_xlim(), self._ax.get_ylim())
            self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button != 1:
            return

        x, y = float(event.xdata), float(event.ydata)
        if self._tool_mode == "inspect":
            col = int(np.clip(round(x), 0, self._dataset.nx - 1))
            row = int(np.clip(round(y), 0, self._dataset.ny - 1))
            self.pixel_clicked.emit(row, col)
        elif self._tool_mode in ("line", "crop"):
            self._clear_temp_drag()
            self._drag_origin = (x, y)

    def _on_motion(self, event: Any) -> None:
        if self._dataset is None:
            return

        # Active HUD drag -> update native Qt _HudDragOverlay ONLY (ZERO Matplotlib redraws during motion!)
        if (
            self._dragging_hud is not None
            and self._hud_drag_start_px is not None
            and self._hud_drag_start_pos is not None
            and event.x is not None
            and event.y is not None
        ):
            name = self._dragging_hud
            rect = self._hud_rects.get(name)
            if rect is None:
                return
            _rx, _ry, w, h = rect
            dx_px = float(event.x) - self._hud_drag_start_px[0]
            dy_px = float(event.y) - self._hud_drag_start_px[1]
            sx, sy = self._hud_drag_start_pos

            if name == "colorbar":
                fb = self.figure.bbox
                if fb.width > 1 and fb.height > 1:
                    nx, ny = self._clamp_hud_position(
                        name, sx + dx_px / fb.width, sy + dy_px / fb.height, w, h
                    )
                    self._hud_positions[name] = (nx, ny)
                    self._hud_rects[name] = (nx, ny, w, h)
                    bbox = self._hud_display_bbox(name, (nx, ny, w, h))
                    if bbox is not None:
                        self._drag_overlay.move_to(self._mpl_bbox_to_qt_rectf(*bbox))
            else:
                ab = self._ax.get_window_extent()
                if ab.width > 1 and ab.height > 1:
                    nx, ny = self._clamp_hud_position(
                        name, sx + dx_px / ab.width, sy + dy_px / ab.height, w, h
                    )
                    self._hud_positions[name] = (nx, ny)
                    self._hud_rects[name] = (nx, ny, w, h)
                    bbox = self._hud_display_bbox(name, (nx, ny, w, h))
                    if bbox is not None:
                        self._drag_overlay.move_to(self._mpl_bbox_to_qt_rectf(*bbox))
            return

        if self._panning and self._pan_start_px is not None and self._pan_start_lim is not None:
            bbox = self._ax.get_window_extent()
            if bbox.width > 1 and bbox.height > 1:
                dx_px = float(event.x) - self._pan_start_px[0]
                dy_px = float(event.y) - self._pan_start_px[1]
                (ox0, ox1), (oy0, oy1) = self._pan_start_lim
                dx_data = -dx_px / bbox.width * (ox1 - ox0)
                dy_data = dy_px / bbox.height * (oy0 - oy1)
                self._current_xlim = (ox0 + dx_data, ox1 + dx_data)
                self._current_ylim = (oy0 + dy_data, oy1 + dy_data)
                self._ax.set_xlim(self._current_xlim)
                self._ax.set_ylim(self._current_ylim)
                self.canvas.draw_idle()
            return

        # Hover cursor feedback over movable HUD elements when not dragging anything
        if self._drag_origin is None and event.x is not None and event.y is not None:
            hit = self.hud_hit_test(float(event.x), float(event.y))
            if hit is not None:
                if not self._hovering_hud:
                    self._hovering_hud = True
                    self.canvas.setCursor(Qt.CursorShape.OpenHandCursor)
                return
            if self._hovering_hud:
                self._hovering_hud = False
                self.set_tool_mode(self._tool_mode)

        if event.inaxes is not self._ax or event.xdata is None or event.ydata is None:
            return

        x, y = float(event.xdata), float(event.ydata)
        col = int(np.clip(round(x), 0, self._dataset.nx - 1))
        row = int(np.clip(round(y), 0, self._dataset.ny - 1))
        self.cursor_moved.emit(row, col)

        if self._drag_origin is not None:
            x0, y0 = self._drag_origin
            self._clear_temp_drag()
            if self._tool_mode == "line":
                (line_art,) = self._ax.plot(
                    [x0, x], [y0, y], color="#FACC15", lw=1.8, linestyle="--", zorder=15, clip_on=True
                )
                self._temp_artist = line_art
                dist_um = math.hypot((x - x0) * self._dataset.x_step, (y - y0) * self._dataset.y_step)
                self._temp_text = self._ax.text(
                    x + 2.0,
                    y - 2.0,
                    f"{dist_um:.1f} µm",
                    color="#FEF08A",
                    fontsize=8.5,
                    fontweight="bold",
                    bbox={"facecolor": "#0F172ACC", "edgecolor": "none", "pad": 1.5},
                    zorder=16,
                    clip_on=True,
                )
                self.canvas.draw_idle()
            elif self._tool_mode == "crop":
                rx, ry = min(x0, x), min(y0, y)
                rw, rh = abs(x - x0), abs(y - y0)
                rect = Rectangle(
                    (rx, ry),
                    rw,
                    rh,
                    fill=True,
                    facecolor=(0.22, 0.74, 0.97, 0.16),
                    edgecolor="#38BDF8",
                    linewidth=1.5,
                    linestyle="--",
                    zorder=15,
                    clip_on=True,
                )
                self._ax.add_patch(rect)
                self._temp_artist = rect
                self.canvas.draw_idle()

    def _on_release(self, event: Any) -> None:
        if self._dragging_hud is not None:
            self._dragging_hud = None
            self._hud_drag_start_px = None
            self._hud_drag_start_pos = None
            self._hovering_hud = False
            self._drag_overlay.clear()
            self.set_tool_mode(self._tool_mode)
            self.render()
            return

        if self._panning:
            self._panning = False
            self._pan_start_px = None
            self._pan_start_lim = None
            self.set_tool_mode(self._tool_mode)
            self.render()
            return

        if self._dataset is None or self._drag_origin is None:
            return

        x0, y0 = self._drag_origin
        self._drag_origin = None
        self._clear_temp_drag()

        x1 = float(event.xdata) if event.xdata is not None else x0
        y1 = float(event.ydata) if event.ydata is not None else y0

        x0 = float(np.clip(x0, 0, self._dataset.nx - 1))
        y0 = float(np.clip(y0, 0, self._dataset.ny - 1))
        x1 = float(np.clip(x1, 0, self._dataset.nx - 1))
        y1 = float(np.clip(y1, 0, self._dataset.ny - 1))

        if self._tool_mode == "line":
            if math.hypot(x1 - x0, y1 - y0) >= 2.0:
                self._line_coords = (x0, y0, x1, y1)
                self.render()
                self.line_drawn.emit(x0, y0, x1, y1)
        elif self._tool_mode == "crop":
            ix0, ix1 = int(round(min(x0, x1))), int(round(max(x0, x1))) + 1
            iy0, iy1 = int(round(min(y0, y1))), int(round(max(y0, y1))) + 1
            if (ix1 - ix0) >= 5 and (iy1 - iy0) >= 5:
                self.roi_selected.emit(ix0, iy0, ix1, iy1)
            else:
                self.render()
