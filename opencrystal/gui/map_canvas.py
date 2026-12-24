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
import matplotlib
import matplotlib.cm as cm
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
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
    "colorbar": (0.70, 0.025),
}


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

        # Movable HUD element state (None = default corner/bottom position)
        self._hud_positions: dict[str, tuple[float, float] | None] = {k: None for k in HUD_NAMES}
        self._hud_rects: dict[str, tuple[float, float, float, float]] = {}
        self._dragging_hud: str | None = None
        self._hud_drag_start_px: tuple[float, float] | None = None
        self._hud_drag_start_pos: tuple[float, float] | None = None
        self._hud_ghost: Any = None
        self._cbar_bg_patch: Any = None
        self._hovering_hud: bool = False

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

        self.btn_reset_hud = QToolButton()
        self.btn_reset_hud.setText("重置标注")
        self.btn_reset_hud.setToolTip("恢复比例尺、色条/色键、图例与坐标轴的默认位置")
        self.btn_reset_hud.clicked.connect(self.reset_hud_positions)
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

        # Connect Matplotlib events
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

        self._render_placeholder()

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

    def reset_hud_positions(self) -> None:
        """Reset all movable HUD annotations back to their default corner/bottom positions."""
        for k in HUD_NAMES:
            self._hud_positions[k] = None
        self.render()

    def hud_hit_test(self, display_x: float, display_y: float) -> str | None:
        """Return the topmost movable HUD element name under display pixel coordinates, or None."""
        if self._dataset is None or not self._hud_rects:
            return None

        # Ensure axes aspect position is up-to-date even before first paint in headless runs
        if self._ax is not None:
            try:
                self._ax.apply_aspect()
            except Exception:
                pass

        for name in ("ipf_key", "colorbar", "legend", "scalebar", "triad"):
            rect = self._hud_rects.get(name)
            if rect is None:
                continue
            rx, ry, rw, rh = rect
            if name == "colorbar":
                pts = self.figure.transFigure.transform(
                    np.array([[rx, ry], [rx + rw, ry + rh]], dtype=np.float64)
                )
                px0, py0 = float(pts[0, 0]) - 8.0, float(pts[0, 1]) - 28.0
                px1, py1 = float(pts[1, 0]) + 8.0, float(pts[1, 1]) + 6.0
            else:
                if self._ax is None:
                    continue
                pts = self._ax.transAxes.transform(
                    np.array([[rx, ry], [rx + rw, ry + rh]], dtype=np.float64)
                )
                px0, py0 = float(pts[0, 0]) - 4.0, float(pts[0, 1]) - 4.0
                px1, py1 = float(pts[1, 0]) + 4.0, float(pts[1, 1]) + 4.0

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
            self._hud_ghost = None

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

        # Horizontal Colorbar (bottom default, freely movable in figure coordinates)
        if has_cbar:
            cw, ch = 0.70, 0.025
            custom_cb = self._hud_positions.get("colorbar")
            if custom_cb is not None:
                cx, cy = self._clamp_hud_position("colorbar", custom_cb[0], custom_cb[1], cw, ch)
            else:
                cx, cy = 0.15, 0.072

            over_map = cy > 0.13
            cbar_bg = None
            if over_map:
                # Translucent dark pill behind colorbar when dragged over map so ticks & unit label stay crisp
                cbar_bg = FancyBboxPatch(
                    (cx - 0.028, cy - 0.056),
                    cw + 0.056,
                    ch + 0.070,
                    boxstyle="round,pad=0.004,rounding_size=0.012",
                    transform=fig.transFigure,
                    facecolor=(0.06, 0.09, 0.14, 0.88),
                    edgecolor=(0.45, 0.58, 0.75, 0.60),
                    linewidth=0.85,
                    zorder=29,
                )
                fig.patches.append(cbar_bg)

            cax = fig.add_axes([cx, cy, cw, ch], zorder=30)
            sm = cm.ScalarMappable(norm=meta["norm"], cmap=meta["cmap"])
            sm.set_array([])
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            cb.outline.set_edgecolor("#94A3B8" if over_map else pal.mpl_spine)
            cb.outline.set_linewidth(0.8)
            tick_col = "#E2E8F0" if over_map else pal.text_secondary
            lbl_col = "#F8FAFC" if over_map else pal.mpl_text
            cb.ax.tick_params(colors=tick_col, labelsize=8.5, length=3, pad=2)
            unit = meta.get("unit", "")
            if unit:
                cb.set_label(unit, color=lbl_col, fontsize=9.0, labelpad=3)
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
        x0, x1 = ax.get_xlim()
        vis_px = abs(x1 - x0)
        vis_um = max(1e-6, vis_px * self._dataset.x_step)
        target_um = vis_um * 0.20

        nice_vals = [0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000]
        bar_um = nice_vals[0]
        for v in nice_vals:
            if v <= target_um * 1.25:
                bar_um = v
        frac_w = min(0.36, max(0.06, bar_um / vis_um))

        # Place pill in bottom-right of axes by default, or at user-dragged position
        pad_x = 0.025
        pad_y = 0.03
        box_w = max(frac_w + 0.04, 0.13)
        box_h = 0.072
        custom = self._hud_positions.get("scalebar")
        if custom is not None:
            bx, by = self._clamp_hud_position("scalebar", custom[0], custom[1], box_w, box_h)
        else:
            bx = 1.0 - pad_x - box_w
            by = pad_y
        if ax.figure is self.figure:
            self._hud_rects["scalebar"] = (bx, by, box_w, box_h)

        pill = FancyBboxPatch(
            (bx, by),
            box_w,
            box_h,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            transform=ax.transAxes,
            facecolor=(0.06, 0.09, 0.14, 0.78),
            edgecolor=(0.45, 0.55, 0.70, 0.45),
            linewidth=0.75,
            zorder=20,
        )
        ax.add_patch(pill)

        bar_x0 = bx + 0.5 * (box_w - frac_w)
        bar_x1 = bar_x0 + frac_w
        bar_y = by + 0.022
        ax.plot([bar_x0, bar_x1], [bar_y, bar_y], transform=ax.transAxes, color="#FFFFFF", lw=2.5, solid_capstyle="butt", zorder=21)
        ax.plot([bar_x0, bar_x0], [bar_y - 0.008, bar_y + 0.008], transform=ax.transAxes, color="#FFFFFF", lw=1.4, zorder=21)
        ax.plot([bar_x1, bar_x1], [bar_y - 0.008, bar_y + 0.008], transform=ax.transAxes, color="#FFFFFF", lw=1.4, zorder=21)

        lbl = f"{bar_um:g} µm"
        ax.text(
            0.5 * (bar_x0 + bar_x1),
            bar_y + 0.016,
            lbl,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color="#F8FAFC",
            fontsize=8.5,
            fontweight="bold",
            zorder=22,
        )

    def _draw_triad(self, ax: Any) -> None:
        # Bottom-left RD (right), TD (down), ND (out of plane) by default, or at user-dragged position
        bw, bh = 0.115, 0.125
        custom = self._hud_positions.get("triad")
        if custom is not None:
            bx, by = self._clamp_hud_position("triad", custom[0], custom[1], bw, bh)
        else:
            bx, by = 0.022, 0.028
        if ax.figure is self.figure:
            self._hud_rects["triad"] = (bx, by, bw, bh)
        pill = FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.006,rounding_size=0.015",
            transform=ax.transAxes,
            facecolor=(0.06, 0.09, 0.14, 0.78),
            edgecolor=(0.45, 0.55, 0.70, 0.45),
            linewidth=0.75,
            zorder=20,
        )
        ax.add_patch(pill)

        ox, oy = bx + 0.024, by + bh - 0.028
        # RD (+X right)
        ax.add_patch(
            FancyArrowPatch(
                (ox, oy),
                (ox + 0.056, oy),
                transform=ax.transAxes,
                arrowstyle="-|>,head_length=4.5,head_width=2.6",
                color="#F87171",
                linewidth=1.5,
                zorder=21,
            )
        )
        ax.text(ox + 0.060, oy, "RD", transform=ax.transAxes, color="#FCA5A5", fontsize=7.5, fontweight="bold", va="center", ha="left", zorder=22)

        # TD (+Y down)
        ax.add_patch(
            FancyArrowPatch(
                (ox, oy),
                (ox, oy - 0.068),
                transform=ax.transAxes,
                arrowstyle="-|>,head_length=4.5,head_width=2.6",
                color="#4ADE80",
                linewidth=1.5,
                zorder=21,
            )
        )
        ax.text(ox + 0.009, oy - 0.072, "TD", transform=ax.transAxes, color="#86EFAC", fontsize=7.5, fontweight="bold", va="top", ha="left", zorder=22)

        # ND out of page dot
        ax.plot([ox], [oy], marker="o", markersize=4.5, markerfacecolor="#38BDF8", markeredgecolor="#FFFFFF", markeredgewidth=0.7, transform=ax.transAxes, zorder=23)
        ax.text(ox + 0.044, oy - 0.042, "ND⊙", transform=ax.transAxes, color="#7DD3FC", fontsize=7.2, fontweight="bold", va="center", ha="left", zorder=22)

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
        iw, ih = 0.235, 0.25
        custom = self._hud_positions.get("ipf_key")
        if custom is not None:
            ix, iy = self._clamp_hud_position("ipf_key", custom[0], custom[1], iw, ih)
        else:
            ix, iy = 0.745, 0.725
        if ax.figure is self.figure:
            self._hud_rects["ipf_key"] = (ix, iy, iw, ih)
        iax = ax.inset_axes([ix, iy, iw, ih], zorder=30)
        iax.set_facecolor((0.06, 0.09, 0.14, 0.90))
        for sp in iax.spines.values():
            sp.set_color((0.45, 0.58, 0.75, 0.65))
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

        # Label IPF title in top-left of inset card (clear of triangle)
        iax.text(
            0.05,
            0.94,
            f"IPF-{ref_dir}",
            transform=iax.transAxes,
            color="#F8FAFC",
            fontsize=7.6,
            fontweight="bold",
            ha="left",
            va="top",
            zorder=3,
        )

        verts = info.get("vertices", []) if isinstance(info, dict) else []
        for item in verts:
            vx, vy, vlabel = item[0], item[1], str(item[2])
            if max(abs(vx), abs(vy)) <= 1.5:
                px = vx * w
                py = vy * h
            else:
                px, py = float(vx), float(vy)
            # Position labels neatly outside bottom-left, bottom-right, and top-right vertices
            if py < h * 0.4:
                tx, ty, ha, va = px, py - h * 0.06, "center", "bottom"
            elif px < w * 0.5:
                tx, ty, ha, va = px - w * 0.04, py + h * 0.06, "left", "top"
            else:
                tx, ty, ha, va = px + w * 0.04, py + h * 0.06, "right", "top"
            iax.text(
                tx,
                ty,
                vlabel,
                color="#F8FAFC",
                fontsize=7.0,
                fontweight="bold",
                ha=ha,
                va=va,
                zorder=3,
            )
        if ax.figure is self.figure:
            self._key_ax = iax

    def _draw_discrete_legend(self, ax: Any, items: list[tuple[tuple[int, int, int], str]]) -> None:
        if not items:
            return
        n = len(items)
        line_h = 0.044
        box_h = n * line_h + 0.028
        box_w = 0.275
        custom = self._hud_positions.get("legend")
        if custom is not None:
            bx, by = self._clamp_hud_position("legend", custom[0], custom[1], box_w, box_h)
        else:
            bx = 1.0 - 0.022 - box_w
            by = 1.0 - 0.025 - box_h
        if ax.figure is self.figure:
            self._hud_rects["legend"] = (bx, by, box_w, box_h)

        pill = FancyBboxPatch(
            (bx, by),
            box_w,
            box_h,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            transform=ax.transAxes,
            facecolor=(0.06, 0.09, 0.14, 0.90),
            edgecolor=(0.45, 0.55, 0.70, 0.55),
            linewidth=0.8,
            zorder=20,
        )
        ax.add_patch(pill)

        for idx, (rgb_t, label) in enumerate(items):
            yy = by + box_h - 0.026 - idx * line_h
            sw_col = (rgb_t[0] / 255.0, rgb_t[1] / 255.0, rgb_t[2] / 255.0)
            ax.add_patch(
                Rectangle(
                    (bx + 0.014, yy - 0.012),
                    0.020,
                    0.022,
                    transform=ax.transAxes,
                    facecolor=sw_col,
                    edgecolor="#FFFFFF",
                    linewidth=0.5,
                    zorder=21,
                )
            )
            ax.text(
                bx + 0.042,
                yy,
                label,
                transform=ax.transAxes,
                color="#F8FAFC",
                fontsize=7.8,
                va="center",
                ha="left",
                zorder=22,
            )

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
        if self._dataset is None or event.inaxes is not self._ax:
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

    def _clear_hud_ghost(self) -> None:
        if self._hud_ghost is not None:
            try:
                self._hud_ghost.remove()
            except Exception:
                pass
            self._hud_ghost = None

    def _on_press(self, event: Any) -> None:
        if self._dataset is None:
            return

        # 1. Check movable HUD elements FIRST (before inaxes check so colorbar & IPF inset are always draggable!)
        if event.button == 1 and event.x is not None and event.y is not None:
            hit = self.hud_hit_test(float(event.x), float(event.y))
            if hit is not None and hit in self._hud_rects:
                rx, ry, _rw, _rh = self._hud_rects[hit]
                self._dragging_hud = hit
                self._hud_drag_start_px = (float(event.x), float(event.y))
                self._hud_drag_start_pos = (rx, ry)
                self._clear_hud_ghost()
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

        # Active HUD drag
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
                    if self._cax is not None:
                        self._cax.set_position([nx, ny, w, h])
                    if self._cbar_bg_patch is not None:
                        self._cbar_bg_patch.set_bounds(nx - 0.028, ny - 0.056, w + 0.056, h + 0.070)
                    self.canvas.draw_idle()
            else:
                ab = self._ax.get_window_extent()
                if ab.width > 1 and ab.height > 1:
                    nx, ny = self._clamp_hud_position(
                        name, sx + dx_px / ab.width, sy + dy_px / ab.height, w, h
                    )
                    self._hud_positions[name] = (nx, ny)
                    self._hud_rects[name] = (nx, ny, w, h)
                    if name == "ipf_key" and self._key_ax is not None:
                        ap = self._ax.get_position()
                        self._key_ax.set_position(
                            [ap.x0 + nx * ap.width, ap.y0 + ny * ap.height, w * ap.width, h * ap.height]
                        )
                    else:
                        self._clear_hud_ghost()
                        ghost = Rectangle(
                            (nx, ny),
                            w,
                            h,
                            transform=self._ax.transAxes,
                            facecolor=(0.22, 0.74, 0.97, 0.20),
                            edgecolor="#38BDF8",
                            linewidth=1.6,
                            linestyle="--",
                            zorder=35,
                        )
                        self._ax.add_patch(ghost)
                        self._hud_ghost = ghost
                    self.canvas.draw_idle()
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
            self._clear_hud_ghost()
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
