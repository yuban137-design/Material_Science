"""Right-dock scientific analytics panel: Statistics, Texture (PF/IPF/ODF), Line Profile, Grain Table."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import matplotlib
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from opencrystal.core.dataset import EBSDDataset

from .theme import DARK_PALETTE, ThemePalette, style_matplotlib_axes


class _NumericTableItem(QTableWidgetItem):
    """QTableWidgetItem supporting proper numeric sorting."""

    def __init__(self, text: str, sort_value: float | int) -> None:
        super().__init__(text)
        self._sort_value = float(sort_value)
        self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if isinstance(other, _NumericTableItem):
            return self._sort_value < other._sort_value
        return super().__lt__(other)


class PlotsPanelWidget(QWidget):
    """Multi-tab scientific analytics panel for EBSD statistics, texture, line profiles, and grain table."""

    grain_selected = Signal(int)
    texture_compute_requested = Signal(dict)  # params dict

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._palette: ThemePalette = DARK_PALETTE
        self._dataset: EBSDDataset | None = None
        self._grain_result: Any = None
        self._boundary_result: Any = None
        self._misorientation_data: dict[str, Any] | None = None
        self._kam_map: np.ndarray | None = None
        self._gnd_map: np.ndarray | None = None
        self._rex_result: Any = None
        self._schmid_result: Any = None

        # Texture cache
        self._pf_results: list[dict[str, Any]] | None = None
        self._ipf_results: list[dict[str, Any]] | None = None
        self._odf_result: dict[str, Any] | None = None

        # Line profile data
        self._line_profile_data: dict[str, Any] | None = None

        # Current submodes
        self._stats_submode: str = "overview"  # 'overview', 'boundaries', 'scalar'
        self._texture_submode: str = "pf"      # 'pf', 'ipf', 'odf'

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_stats_tab()
        self._build_texture_tab()
        self._build_line_tab()
        self._build_grain_table_tab()

    # ------------------------------------------------------------------
    # Tab 1: Statistics
    # ------------------------------------------------------------------
    def _build_stats_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # Compact KPI strip (2 x 3)
        kpi_card = QFrame()
        kpi_card.setObjectName("CardFrame")
        kpi_grid = QGridLayout(kpi_card)
        kpi_grid.setContentsMargins(8, 6, 8, 6)
        kpi_grid.setHorizontalSpacing(10)
        kpi_grid.setVerticalSpacing(3)

        self._kpi_labels: dict[str, QLabel] = {}
        kpi_defs = [
            ("n_grains", "晶粒数", 0, 0),
            ("mean_ecd", "平均 ECD", 0, 1),
            ("astm_g", "ASTM G", 0, 2),
            ("hagb_pct", "HAGB 占比", 1, 0),
            ("csl3_pct", "CSL Σ3", 1, 1),
            ("mean_gos", "平均 GOS", 1, 2),
        ]
        for key, caption, r, c in kpi_defs:
            box = QVBoxLayout()
            box.setSpacing(0)
            lbl_cap = QLabel(caption)
            lbl_cap.setObjectName("MutedLabel")
            lbl_cap.setStyleSheet("font-size: 10px;")
            lbl_val = QLabel("—")
            lbl_val.setObjectName("KpiValue")
            self._kpi_labels[key] = lbl_val
            box.addWidget(lbl_cap)
            box.addWidget(lbl_val)
            kpi_grid.addLayout(box, r, c)
        lay.addWidget(kpi_card)

        # Sub-view selector row
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(4)
        self._stats_btn_group = QButtonGroup(self)
        self._stats_btn_group.setExclusive(True)
        self._stats_buttons: dict[str, QToolButton] = {}

        for key, label in [
            ("overview", "尺寸 / 取向差"),
            ("boundaries", "晶界 / CSL"),
            ("scalar", "标量分布"),
        ]:
            btn = QToolButton()
            btn.setText(label)
            btn.setCheckable(True)
            if key == "overview":
                btn.setChecked(True)
            btn.clicked.connect(lambda _chk=False, k=key: self.set_stats_submode(k))
            self._stats_btn_group.addButton(btn)
            self._stats_buttons[key] = btn
            ctrl_row.addWidget(btn)

        ctrl_row.addStretch(1)

        self.combo_scalar_hist = QComboBox()
        self.combo_scalar_hist.addItems(["KAM (°)", "GOS (°)", "GROD (°)", "Schmid m", "GND (log10)", "MAD (°)"])
        self.combo_scalar_hist.setVisible(False)
        self.combo_scalar_hist.currentIndexChanged.connect(lambda _i: self.render_statistics())
        ctrl_row.addWidget(self.combo_scalar_hist)
        lay.addLayout(ctrl_row)

        self.stats_fig = Figure(figsize=(4.6, 6.0), dpi=105)
        self.stats_canvas = FigureCanvasQTAgg(self.stats_fig)
        self.stats_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay.addWidget(self.stats_canvas, 1)

        self.tabs.addTab(tab, "统计")

    # ------------------------------------------------------------------
    # Tab 2: Texture (PF / IPF / ODF)
    # ------------------------------------------------------------------
    def _build_texture_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        ctrl_card = QFrame()
        ctrl_card.setObjectName("CardFrame")
        ctrl_grid = QGridLayout(ctrl_card)
        ctrl_grid.setContentsMargins(8, 6, 8, 6)
        ctrl_grid.setHorizontalSpacing(6)
        ctrl_grid.setVerticalSpacing(5)

        self.combo_tex_phase = QComboBox()
        self.combo_tex_phase.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_tex_phase.setMinimumContentsLength(12)
        self.combo_tex_proj = QComboBox()
        self.combo_tex_proj.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_tex_proj.setMinimumContentsLength(6)
        self.combo_tex_proj.addItem("等面积", "equal_area")
        self.combo_tex_proj.addItem("赤平投影", "stereographic")
        self.combo_tex_proj.setToolTip("投影方式：等面积 (Lambert Equal-Area) / 赤平投影 (Wulff Stereographic)")

        self.spin_tex_hw = QDoubleSpinBox()
        self.spin_tex_hw.setRange(3.0, 20.0)
        self.spin_tex_hw.setSingleStep(1.0)
        self.spin_tex_hw.setValue(8.0)
        self.spin_tex_hw.setSuffix(" °")

        self.combo_tex_style = QComboBox()
        self.combo_tex_style.addItem("MUD 等值线", "contour")
        self.combo_tex_style.addItem("极点散点", "scatter")
        self.combo_tex_style.currentIndexChanged.connect(lambda _i: self.render_texture())

        ctrl_grid.addWidget(QLabel("相:"), 0, 0)
        ctrl_grid.addWidget(self.combo_tex_phase, 0, 1)
        ctrl_grid.addWidget(QLabel("投影:"), 0, 2)
        ctrl_grid.addWidget(self.combo_tex_proj, 0, 3)

        ctrl_grid.addWidget(QLabel("半高宽:"), 1, 0)
        ctrl_grid.addWidget(self.spin_tex_hw, 1, 1)
        ctrl_grid.addWidget(QLabel("显示:"), 1, 2)
        ctrl_grid.addWidget(self.combo_tex_style, 1, 3)
        ctrl_grid.setColumnStretch(1, 3)
        ctrl_grid.setColumnStretch(3, 2)
        lay.addWidget(ctrl_card)

        # Sub-selector row + Compute button
        mode_row = QHBoxLayout()
        mode_row.setSpacing(4)
        self._tex_btn_group = QButtonGroup(self)
        self._tex_btn_group.setExclusive(True)
        self._tex_buttons: dict[str, QToolButton] = {}
        for key, label in [("pf", "极图 PF"), ("ipf", "反极图 IPF"), ("odf", "ODF 截面")]:
            btn = QToolButton()
            btn.setText(label)
            btn.setCheckable(True)
            if key == "pf":
                btn.setChecked(True)
            btn.clicked.connect(lambda _chk=False, k=key: self.set_texture_submode(k))
            self._tex_btn_group.addButton(btn)
            self._tex_buttons[key] = btn
            mode_row.addWidget(btn)

        mode_row.addStretch(1)
        self.btn_calc_texture = QPushButton("计算织构")
        self.btn_calc_texture.setObjectName("PrimaryButton")
        self.btn_calc_texture.clicked.connect(self._emit_texture_request)
        mode_row.addWidget(self.btn_calc_texture)
        lay.addLayout(mode_row)

        self.tex_fig = Figure(figsize=(4.6, 5.4), dpi=105)
        self.tex_canvas = FigureCanvasQTAgg(self.tex_fig)
        self.tex_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay.addWidget(self.tex_canvas, 1)

        self.tabs.addTab(tab, "织构")

    # ------------------------------------------------------------------
    # Tab 3: Line Profile
    # ------------------------------------------------------------------
    def _build_line_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        self.lbl_line_info = QLabel("未绘制线扫 — 请选择“线扫剖面”工具在地图上拖拽")
        self.lbl_line_info.setObjectName("MutedLabel")
        self.lbl_line_info.setWordWrap(True)
        self.btn_export_line_csv = QPushButton("导出 CSV")
        self.btn_export_line_csv.setEnabled(False)
        self.btn_export_line_csv.clicked.connect(self._export_line_csv)
        hdr.addWidget(self.lbl_line_info, 1)
        hdr.addWidget(self.btn_export_line_csv)
        lay.addLayout(hdr)

        self.line_fig = Figure(figsize=(4.6, 5.6), dpi=105)
        self.line_canvas = FigureCanvasQTAgg(self.line_fig)
        self.line_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay.addWidget(self.line_canvas, 1)

        self.tabs.addTab(tab, "线扫")

    # ------------------------------------------------------------------
    # Tab 4: Grain Table
    # ------------------------------------------------------------------
    def _build_grain_table_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        self.lbl_grain_summary = QLabel("点击任意晶粒行可在地图高亮并更新 3D 晶胞")
        self.lbl_grain_summary.setObjectName("MutedLabel")
        self.btn_export_grains_csv = QPushButton("导出 CSV")
        self.btn_export_grains_csv.setEnabled(False)
        self.btn_export_grains_csv.clicked.connect(self._export_grains_csv)
        hdr.addWidget(self.lbl_grain_summary, 1)
        hdr.addWidget(self.btn_export_grains_csv)
        lay.addLayout(hdr)

        self.grain_table = QTableWidget(0, 8)
        self.grain_table.setHorizontalHeaderLabels(
            ["ID", "相", "面积", "ECD", "长宽比", "GOS", "欧拉角", "状态"]
        )
        header_tips = [
            "晶粒编号", "物相名称", "晶粒面积 (µm²)", "等效圆直径 ECD (µm)",
            "长宽比 (Aspect Ratio)", "晶粒取向扩展 GOS (°)", "平均欧拉角 (φ₁, Φ, φ₂)°", "再结晶状态 (Rex/Sub/Def)"
        ]
        for idx, tip in enumerate(header_tips):
            hitem = self.grain_table.horizontalHeaderItem(idx)
            if hitem is not None:
                hitem.setToolTip(tip)
        self.grain_table.setAlternatingRowColors(True)
        self.grain_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.grain_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.grain_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.grain_table.setSortingEnabled(True)
        self.grain_table.verticalHeader().setVisible(False)
        self.grain_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.grain_table.horizontalHeader().setStretchLastSection(True)
        col_widths = [40, 128, 56, 54, 48, 48, 86, 58]
        for idx, w in enumerate(col_widths):
            self.grain_table.setColumnWidth(idx, w)

        self.grain_table.itemSelectionChanged.connect(self._on_grain_row_selected)
        lay.addWidget(self.grain_table, 1)

        self.tabs.addTab(tab, "晶粒表")

    # ------------------------------------------------------------------
    # Public Data & Mode Setters
    # ------------------------------------------------------------------
    def set_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.render_statistics()
        self.render_texture()
        self.render_line_profile()

    def set_dataset(self, dataset: EBSDDataset | None) -> None:
        self._dataset = dataset
        self._grain_result = None
        self._boundary_result = None
        self._misorientation_data = None
        self._kam_map = None
        self._gnd_map = None
        self._rex_result = None
        self._schmid_result = None
        self._pf_results = None
        self._ipf_results = None
        self._odf_result = None
        self._line_profile_data = None

        self.combo_tex_phase.blockSignals(True)
        self.combo_tex_phase.clear()
        if dataset is not None:
            for pid in sorted(dataset.phases.keys()):
                p = dataset.phases[pid]
                self.combo_tex_phase.addItem(p.name, pid)
            dom = dataset.dominant_phase_id()
            idx = self.combo_tex_phase.findData(dom)
            if idx >= 0:
                self.combo_tex_phase.setCurrentIndex(idx)
        self.combo_tex_phase.blockSignals(False)

        self.grain_table.setRowCount(0)
        self.btn_export_grains_csv.setEnabled(False)
        self.btn_export_line_csv.setEnabled(False)
        self.render_statistics()
        self.render_texture()
        self.render_line_profile()

    def set_analysis_results(
        self,
        *,
        grain_result: Any = None,
        boundary_result: Any = None,
        misorientation_data: dict[str, Any] | None = None,
        kam_map: np.ndarray | None = None,
        gnd_map: np.ndarray | None = None,
        rex_result: Any = None,
        schmid_result: Any = None,
    ) -> None:
        if grain_result is not None:
            self._grain_result = grain_result
        if boundary_result is not None:
            self._boundary_result = boundary_result
        if misorientation_data is not None:
            self._misorientation_data = misorientation_data
        if kam_map is not None:
            self._kam_map = kam_map
        if gnd_map is not None:
            self._gnd_map = gnd_map
        if rex_result is not None:
            self._rex_result = rex_result
        if schmid_result is not None:
            self._schmid_result = schmid_result

        self._update_kpis()
        self.render_statistics()
        self._populate_grain_table()

    def set_texture_results(
        self,
        *,
        pf_results: list[dict[str, Any]] | None = None,
        ipf_results: list[dict[str, Any]] | None = None,
        odf_result: dict[str, Any] | None = None,
    ) -> None:
        if pf_results is not None:
            self._pf_results = pf_results
        if ipf_results is not None:
            self._ipf_results = ipf_results
        if odf_result is not None:
            self._odf_result = odf_result
        self.render_texture()

    def set_line_profile(self, data: dict[str, Any] | None) -> None:
        self._line_profile_data = data
        self.btn_export_line_csv.setEnabled(data is not None and len(data.get("distance_um", [])) > 0)
        self.render_line_profile()

    def set_stats_submode(self, mode: str) -> None:
        self._stats_submode = mode
        if mode in self._stats_buttons:
            self._stats_buttons[mode].setChecked(True)
        self.combo_scalar_hist.setVisible(mode == "scalar")
        self.render_statistics()

    def set_texture_submode(self, mode: str) -> None:
        self._texture_submode = mode
        if mode in self._tex_buttons:
            self._tex_buttons[mode].setChecked(True)
        self.render_texture()

    def get_texture_params(self) -> dict[str, Any]:
        pid = self.combo_tex_phase.currentData()
        return {
            "phase_id": int(pid) if pid is not None else None,
            "projection": str(self.combo_tex_proj.currentData() or "equal_area"),
            "half_width_deg": float(self.spin_tex_hw.value()),
            "submode": self._texture_submode,
        }

    def _emit_texture_request(self) -> None:
        self.texture_compute_requested.emit(self.get_texture_params())

    # ------------------------------------------------------------------
    # KPI Updates
    # ------------------------------------------------------------------
    def _update_kpis(self) -> None:
        if self._grain_result is not None:
            gs = self._grain_result.summary_stats()
            self._kpi_labels["n_grains"].setText(f"{gs.get('n_grains', 0)}")
            self._kpi_labels["mean_ecd"].setText(f"{gs.get('mean_ecd_um', 0.0):.2f} µm")
            self._kpi_labels["astm_g"].setText(f"{gs.get('astm_g', 0.0):.2f}")
            self._kpi_labels["mean_gos"].setText(f"{gs.get('mean_gos_deg', 0.0):.2f}°")
        else:
            for k in ("n_grains", "mean_ecd", "astm_g", "mean_gos"):
                self._kpi_labels[k].setText("—")

        if self._boundary_result is not None:
            bs = self._boundary_result.summary_stats()
            hagb_pct = self._extract_boundary_pct(bs, "hagb")
            csl3_pct = self._extract_csl_pct(bs, 3)
            self._kpi_labels["hagb_pct"].setText(f"{hagb_pct:.1f}%")
            self._kpi_labels["csl3_pct"].setText(f"{csl3_pct:.1f}%")
        else:
            self._kpi_labels["hagb_pct"].setText("—")
            self._kpi_labels["csl3_pct"].setText("—")

    @staticmethod
    def _extract_boundary_pct(bs: dict[str, Any], kind: str) -> float:
        # Resilient extraction regardless of slight key naming variations
        for key in (f"{kind}_fraction", f"{kind}_pct", f"{kind}_percent"):
            if key in bs:
                v = float(bs[key])
                return v * 100.0 if ("fraction" in key and v <= 1.0001) else v
        total = float(bs.get("total_gb_length_um", bs.get("total_length_um", 0.0)))
        length = float(bs.get(f"{kind}_length_um", 0.0))
        return (length / total * 100.0) if total > 0 else 0.0

    @staticmethod
    def _extract_csl_pct(bs: dict[str, Any], sigma: int) -> float:
        csl_dict = bs.get("csl", bs.get("csl_stats", {}))
        if isinstance(csl_dict, dict):
            entry = csl_dict.get(sigma, csl_dict.get(str(sigma), csl_dict.get(f"Sigma{sigma}")))
            if isinstance(entry, dict):
                for k in ("fraction_of_hagb", "pct_of_hagb", "hagb_pct", "fraction_of_total", "pct_of_total", "pct"):
                    if k in entry:
                        v = float(entry[k])
                        return v * 100.0 if ("fraction" in k and v <= 1.0001) else v
            elif isinstance(entry, (int, float)):
                v = float(entry)
                return v * 100.0 if v <= 1.0001 else v
        for key in (f"csl_{sigma}_pct", f"sigma{sigma}_pct", f"csl{sigma}_hagb_pct"):
            if key in bs:
                return float(bs[key])
        return 0.0

    # ------------------------------------------------------------------
    # Render Tab 1: Statistics
    # ------------------------------------------------------------------
    def render_statistics(self) -> None:
        fig = self.stats_fig
        pal = self._palette
        fig.clear()
        fig.set_facecolor(pal.mpl_fig_bg)

        if self._dataset is None:
            ax = fig.add_subplot(111)
            style_matplotlib_axes(ax, pal, grid=False)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "加载数据后显示显微组织统计分析", ha="center", va="center", color=pal.text_muted)
            self.stats_canvas.draw_idle()
            return

        if self._stats_submode == "overview":
            ax1 = fig.add_subplot(211)
            ax2 = fig.add_subplot(212)
            self._plot_grain_size(ax1)
            self._plot_misorientation(ax2)
            fig.subplots_adjust(left=0.175, right=0.96, top=0.93, bottom=0.09, hspace=0.42)
        elif self._stats_submode == "boundaries":
            ax1 = fig.add_subplot(211)
            ax2 = fig.add_subplot(212)
            self._plot_gb_fractions(ax1)
            self._plot_csl_bars(ax2)
            fig.subplots_adjust(left=0.165, right=0.95, top=0.93, bottom=0.10, hspace=0.42)
        else:
            ax = fig.add_subplot(111)
            self._plot_scalar_distribution(ax)
            fig.subplots_adjust(left=0.165, right=0.95, top=0.91, bottom=0.12)

        self.stats_canvas.draw_idle()

    def _plot_grain_size(self, ax: Any) -> None:
        pal = self._palette
        style_matplotlib_axes(ax, pal, grid=True)
        if self._grain_result is None or self._grain_result.n_grains == 0:
            ax.set_title("晶粒尺寸分布 (ECD)", fontsize=10, fontweight="bold")
            ax.text(0.5, 0.5, "等待晶粒重构...", transform=ax.transAxes, ha="center", va="center", color=pal.text_muted)
            return

        ecd = np.asarray(self._grain_result.grain_ecd_um, dtype=np.float64)
        stats = self._grain_result.summary_stats()
        n_bins = min(24, max(8, int(np.sqrt(ecd.size) * 2.2)))

        ax.hist(ecd, bins=n_bins, color="#38BDF8", alpha=0.78, edgecolor=pal.mpl_fig_bg, linewidth=0.8)
        mean_ecd = float(stats.get("mean_ecd_um", np.mean(ecd)))
        aw_ecd = float(stats.get("area_weighted_ecd_um", mean_ecd))
        astm = float(stats.get("astm_g", 0.0))

        ax.axvline(mean_ecd, color="#FACC15", lw=1.6, ls="--", label=f"均值 {mean_ecd:.2f} µm")
        ax.axvline(aw_ecd, color="#F472B6", lw=1.6, ls="-.", label=f"面积加权 {aw_ecd:.2f} µm")
        ax.set_title(f"晶粒尺寸分布 (N={stats.get('n_grains', len(ecd))}, ASTM G={astm:.2f})", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("等效圆直径 ECD (µm)", fontsize=8.8)
        ax.set_ylabel("晶粒数", fontsize=8.8)
        leg = ax.legend(loc="upper right", fontsize=7.8, framealpha=0.90)
        leg.set_zorder(20)

    def _plot_misorientation(self, ax: Any) -> None:
        pal = self._palette
        style_matplotlib_axes(ax, pal, grid=True)
        ax.set_title("取向差角分布 (Misorientation)", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("取向差角 (°)", fontsize=8.8)
        ax.set_ylabel("概率密度 (1/°)", fontsize=8.8)

        data = self._misorientation_data
        if data is None:
            ax.text(0.5, 0.5, "等待取向差统计...", transform=ax.transAxes, ha="center", va="center", color=pal.text_muted)
            return

        centers = np.asarray(data["bin_centers"], dtype=np.float64)
        edges = np.asarray(data["bin_edges"], dtype=np.float64)
        widths = np.diff(edges) if edges.size > 1 else np.full_like(centers, 2.0)
        corr = np.asarray(data["correlated_density"], dtype=np.float64)
        uncorr = np.asarray(data["uncorrelated_density"], dtype=np.float64)
        mack = data.get("mackenzie_pdf")

        ax.bar(centers, corr, width=widths * 0.88, color="#38BDF8", alpha=0.68, label="相邻点 (Correlated)")
        ax.plot(centers, uncorr, color="#F59E0B", lw=1.7, marker="o", markersize=2.5, label="非相邻 (Uncorrelated)")
        if mack is not None:
            mack_arr = np.asarray(mack, dtype=np.float64)
            if mack_arr.size == centers.size and np.any(mack_arr > 0):
                ax.plot(centers, mack_arr, color="#F43F5E", lw=1.7, ls="--", label="Mackenzie 随机曲线")

        max_ang = float(data.get("max_angle", 65.0))
        ax.set_xlim(0.0, max(64.0, max_ang + 1.5))
        leg = ax.legend(loc="upper left", fontsize=7.6, framealpha=0.90)
        leg.set_zorder(20)

    def _plot_gb_fractions(self, ax: Any) -> None:
        pal = self._palette
        style_matplotlib_axes(ax, pal, grid=True)
        ax.set_title("晶界类型占比 (LAGB / HAGB / 相界)", fontsize=9.8, fontweight="bold")

        if self._boundary_result is None:
            ax.text(0.5, 0.5, "等待晶界分析...", transform=ax.transAxes, ha="center", va="center", color=pal.text_muted)
            return

        bs = self._boundary_result.summary_stats()
        lagb = self._extract_boundary_pct(bs, "lagb")
        hagb = self._extract_boundary_pct(bs, "hagb")
        phase_len = float(bs.get("phase_length_um", bs.get("phase_boundary_length_um", 0.0)))
        total_len = float(bs.get("total_gb_length_um", bs.get("total_length_um", 1.0)))
        phase_pct = (phase_len / max(total_len + phase_len, 1e-6)) * 100.0 if phase_len > 0 else 0.0

        labels = ["LAGB\n(2–15°)", "HAGB\n(>15°)", "相界\n(Phase)"]
        vals = [lagb, hagb, phase_pct]
        colors = ["#EAB308", "#38BDF8", "#22D3EE"]
        bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor=pal.mpl_fig_bg)
        ax.set_ylabel("长度占比 (%)", fontsize=8.8)
        ax.set_ylim(0, max(105.0, max(vals) * 1.18))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=pal.mpl_text)

    def _plot_csl_bars(self, ax: Any) -> None:
        pal = self._palette
        style_matplotlib_axes(ax, pal, grid=True)
        ax.set_title("特殊重合位置点阵晶界 CSL 占比 (占 HAGB %)", fontsize=9.8, fontweight="bold")

        if self._boundary_result is None:
            ax.text(0.5, 0.5, "等待 CSL 分析...", transform=ax.transAxes, ha="center", va="center", color=pal.text_muted)
            return

        bs = self._boundary_result.summary_stats()
        sigmas = [3, 5, 7, 9, 11, 27]
        vals = [self._extract_csl_pct(bs, s) for s in sigmas]
        labels = [f"Σ{s}" for s in sigmas]
        colors = ["#FF2A5F", "#A855F7", "#FB923C", "#06B6D4", "#EC4899", "#84CC16"]

        bars = ax.bar(labels, vals, color=colors, width=0.58, edgecolor=pal.mpl_fig_bg)
        ax.set_ylabel("占 HAGB 比例 (%)", fontsize=8.8)
        ymax = max(10.0, max(vals) * 1.25)
        ax.set_ylim(0, ymax)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + ymax * 0.025, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, color=pal.mpl_text)

    def _plot_scalar_distribution(self, ax: Any) -> None:
        pal = self._palette
        style_matplotlib_axes(ax, pal, grid=True)
        choice = self.combo_scalar_hist.currentText()

        arr: np.ndarray | None = None
        xlabel = choice
        color = "#38BDF8"
        if choice.startswith("KAM") and self._kam_map is not None:
            arr = self._kam_map
            color = "#22D3EE"
        elif choice.startswith("GOS") and self._grain_result is not None:
            arr = self._grain_result.grain_gos
            color = "#34D399"
        elif choice.startswith("GROD") and self._grain_result is not None:
            arr = self._grain_result.grod_map
            color = "#A855F7"
        elif choice.startswith("Schmid") and self._schmid_result is not None:
            arr = self._schmid_result.schmid_map
            color = "#F97316"
        elif choice.startswith("GND") and self._gnd_map is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                arr = np.where(np.isfinite(self._gnd_map) & (self._gnd_map > 0), np.log10(self._gnd_map), np.nan)
            color = "#F43F5E"
        elif choice.startswith("MAD") and self._dataset is not None:
            arr = np.where(self._dataset.indexed_mask, self._dataset.mad, np.nan)
            color = "#EAB308"

        if arr is None:
            ax.set_title(f"{choice} 分布统计", fontsize=10, fontweight="bold")
            ax.text(0.5, 0.5, "当前标量尚未计算", transform=ax.transAxes, ha="center", va="center", color=pal.text_muted)
            return

        vals = arr[np.isfinite(arr)]
        if vals.size == 0:
            ax.set_title(f"{choice} 分布统计", fontsize=10, fontweight="bold")
            ax.text(0.5, 0.5, "无有效数据点", transform=ax.transAxes, ha="center", va="center", color=pal.text_muted)
            return

        ax.hist(vals, bins=32, density=True, color=color, alpha=0.75, edgecolor=pal.mpl_fig_bg, linewidth=0.6)
        mean_v = float(np.mean(vals))
        med_v = float(np.median(vals))
        p90_v = float(np.percentile(vals, 90))
        ax.axvline(mean_v, color="#FACC15", lw=1.7, ls="--", label=f"均值: {mean_v:.3g}")
        ax.axvline(med_v, color="#FFFFFF" if pal.is_dark else "#0F172A", lw=1.4, ls=":", label=f"中位数: {med_v:.3g}")
        ax.axvline(p90_v, color="#F43F5E", lw=1.4, ls="-.", label=f"P90: {p90_v:.3g}")
        ax.set_title(f"{choice} 概率密度分布 (N={vals.size:,})", fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("概率密度", fontsize=9)
        leg = ax.legend(loc="upper right", fontsize=8.2, framealpha=0.90)
        leg.set_zorder(20)

    # ------------------------------------------------------------------
    # Render Tab 2: Texture (PF / IPF / ODF)
    # ------------------------------------------------------------------
    def render_texture(self) -> None:
        fig = self.tex_fig
        pal = self._palette
        fig.clear()
        fig.set_facecolor(pal.mpl_fig_bg)

        style = str(self.combo_tex_style.currentData() or "contour")

        if self._texture_submode == "pf":
            self._render_pf(fig, style)
        elif self._texture_submode == "ipf":
            self._render_ipf(fig, style)
        else:
            self._render_odf(fig)

        self.tex_canvas.draw_idle()

    def _render_empty_texture(self, fig: Figure, msg: str) -> None:
        ax = fig.add_subplot(111)
        style_matplotlib_axes(ax, self._palette, grid=False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, msg, ha="center", va="center", color=self._palette.text_muted, fontsize=10)

    def _render_pf(self, fig: Figure, style: str) -> None:
        pal = self._palette
        if not self._pf_results:
            self._render_empty_texture(fig, "点击上方“计算织构”生成 {100} / {110} / {111} 极图 (PF)")
            return

        n = len(self._pf_results)
        global_max = max(float(r.get("max_mud", 1.0)) for r in self._pf_results)
        global_max = max(global_max, 1.2)
        cmap = matplotlib.colormaps["turbo"]
        norm = Normalize(vmin=0.0, vmax=global_max)
        theta = np.linspace(0.0, 2.0 * np.pi, 180)
        cx, cy = np.cos(theta), np.sin(theta)

        phase_name = self._pf_results[0].get("phase_name", "")
        proj = self._pf_results[0].get("projection", "equal_area")
        proj_cn = "等面积" if proj == "equal_area" else "赤平投影"
        fig.text(
            0.5,
            0.84,
            f"极图 PF — {phase_name}\n({proj_cn}, Max = {global_max:.2f} MUD)",
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color=pal.mpl_text,
            linespacing=1.35,
        )

        panel_w = 0.285
        gap = 0.040
        start_x = 0.5 - (n * panel_w + (n - 1) * gap) * 0.5

        for idx, res in enumerate(self._pf_results):
            ax = fig.add_axes([start_x + idx * (panel_w + gap), 0.24, panel_w, 0.50])
            ax.set_facecolor(pal.mpl_fig_bg)
            ax.set_aspect("equal")
            ax.set_xlim(-1.18, 1.18)
            ax.set_ylim(-1.18, 1.18)
            ax.axis("off")

            if style == "scatter":
                sx = np.asarray(res.get("scatter_x", []))
                sy = np.asarray(res.get("scatter_y", []))
                ax.scatter(sx, sy, s=2.2, c="#38BDF8", alpha=0.45, linewidths=0)
            else:
                gx = np.asarray(res["grid_x"])
                gy = np.asarray(res["grid_y"])
                mud = np.asarray(res["mud_grid"])
                levels = np.linspace(0.0, global_max, 14)
                ax.contourf(gx, gy, mud, levels=levels, cmap=cmap, norm=norm, extend="max")
                ax.contour(gx, gy, mud, levels=levels[::2], colors="#0F172A" if not pal.is_dark else "#FFFFFF", linewidths=0.35, alpha=0.38)

            # Unit circle & reference crosshairs (above contours/scatter)
            ax.plot(cx, cy, color=pal.mpl_text, lw=1.15, zorder=10)
            ax.plot([-1.0, 1.0], [0.0, 0.0], color=pal.text_muted, lw=0.6, ls=":", zorder=9)
            ax.plot([0.0, 0.0], [-1.0, 1.0], color=pal.text_muted, lw=0.6, ls=":", zorder=9)
            ax.text(1.06, 0.0, "RD", color=pal.text_secondary, fontsize=7.5, va="center", ha="left", zorder=11)
            ax.text(0.0, 1.06, "TD", color=pal.text_secondary, fontsize=7.5, va="bottom", ha="center", zorder=11)

            lbl = str(res.get("hkl_label", res.get("hkl", "")))
            ax.set_title(lbl, fontsize=10, fontweight="bold", color=pal.mpl_text, pad=8)

        if style == "contour":
            cax = fig.add_axes([0.16, 0.12, 0.68, 0.032], zorder=20)
            sm = cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            cb.outline.set_edgecolor(pal.mpl_spine)
            cb.ax.tick_params(colors=pal.text_secondary, labelsize=8.0)
            cb.set_label("极密度 (MUD)", color=pal.mpl_text, fontsize=8.5, labelpad=2)

    def _render_ipf(self, fig: Figure, style: str) -> None:
        pal = self._palette
        if not self._ipf_results:
            self._render_empty_texture(fig, "点击上方“计算织构”生成 X0 / Y0 / Z0 反极图 (IPF)")
            return

        n = len(self._ipf_results)
        global_max = max(float(r.get("max_mud", 1.0)) for r in self._ipf_results)
        global_max = max(global_max, 1.2)
        cmap = matplotlib.colormaps["turbo"]
        norm = Normalize(vmin=0.0, vmax=global_max)

        phase_name = self._ipf_results[0].get("phase_name", "")
        fig.text(
            0.5,
            0.84,
            f"反极图 IPF — {phase_name}\n(Max = {global_max:.2f} MUD)",
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color=pal.mpl_text,
            linespacing=1.35,
        )

        panel_w = 0.260
        gap = 0.068
        start_x = 0.5 - (n * panel_w + (n - 1) * gap) * 0.5
        dir_names = {"X": "RD (X0)", "Y": "TD (Y0)", "Z": "ND (Z0)"}

        for idx, res in enumerate(self._ipf_results):
            ax = fig.add_axes([start_x + idx * (panel_w + gap), 0.24, panel_w, 0.48])
            ax.set_facecolor(pal.mpl_fig_bg)
            ax.set_aspect("equal")
            ax.axis("off")

            bx = np.asarray(res["boundary_x"], dtype=np.float64)
            by = np.asarray(res["boundary_y"], dtype=np.float64)

            if style == "scatter":
                sx = np.asarray(res.get("scatter_x", []))
                sy = np.asarray(res.get("scatter_y", []))
                ax.scatter(sx, sy, s=2.4, c="#38BDF8", alpha=0.5, linewidths=0)
            else:
                gx = np.asarray(res["grid_x"])
                gy = np.asarray(res["grid_y"])
                mud = np.asarray(res["mud_grid"])
                levels = np.linspace(0.0, global_max, 14)
                ax.contourf(gx, gy, mud, levels=levels, cmap=cmap, norm=norm, extend="max")
                ax.contour(gx, gy, mud, levels=levels[::2], colors="#0F172A" if not pal.is_dark else "#FFFFFF", linewidths=0.35, alpha=0.38)

            ax.plot(bx, by, color=pal.mpl_text, lw=1.25, zorder=10)

            xmin, xmax = float(np.min(bx)), float(np.max(bx))
            ymin, ymax = float(np.min(by)), float(np.max(by))
            span = max(xmax - xmin, ymax - ymin, 0.2)
            ax.set_xlim(xmin - 0.14 * span, xmax + 0.14 * span)
            ax.set_ylim(ymin - 0.24 * span, ymax + 0.24 * span)

            ymid = 0.5 * (ymin + ymax)
            xmid = 0.5 * (xmin + xmax)
            for vx, vy, vlbl in res.get("vertices", []):
                fx, fy = float(vx), float(vy)
                if fy > ymid:
                    tx, ty, ha, va = fx, fy + span * 0.07, "center", "bottom"
                elif fx < xmid:
                    tx, ty, ha, va = fx, fy - span * 0.08, "left", "top"
                else:
                    tx, ty, ha, va = fx, fy - span * 0.08, "right", "top"
                ax.text(tx, ty, str(vlbl), color=pal.mpl_text, fontsize=7.2, fontweight="bold", ha=ha, va=va, zorder=11)

            rdir = str(res.get("ref_dir", ""))
            ax.set_title(dir_names.get(rdir, rdir), fontsize=9.5, fontweight="bold", color=pal.mpl_text, pad=10)

        if style == "contour":
            cax = fig.add_axes([0.16, 0.12, 0.68, 0.032], zorder=20)
            sm = cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            cb.outline.set_edgecolor(pal.mpl_spine)
            cb.ax.tick_params(colors=pal.text_secondary, labelsize=8.0)
            cb.set_label("反极图密度 (MUD)", color=pal.mpl_text, fontsize=8.5, labelpad=2)

    def _render_odf(self, fig: Figure) -> None:
        pal = self._palette
        if not self._odf_result or not self._odf_result.get("sections"):
            self._render_empty_texture(fig, "点击上方“计算织构”生成 Bunge ODF 截面 (φ₂ = 0°, 45°, 65°)")
            return

        res = self._odf_result
        phi1 = np.asarray(res["phi1_deg"], dtype=np.float64)
        Phi = np.asarray(res["Phi_deg"], dtype=np.float64)
        sections: dict[float, np.ndarray] = res["sections"]
        sec_keys = sorted(sections.keys())
        n = len(sec_keys)
        global_max = max(float(res.get("max_mud", 1.0)), 1.5)
        cmap = matplotlib.colormaps["turbo"]
        norm = Normalize(vmin=0.0, vmax=global_max)

        fig.text(
            0.5,
            0.84,
            f"ODF 截面 — {res.get('phase_name', '')}\n(Bunge φ₂ 切片, Max = {global_max:.2f} MUD)",
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color=pal.mpl_text,
            linespacing=1.35,
        )

        P1, PP = np.meshgrid(phi1, Phi)
        panel_w = 0.240
        gap = 0.052
        start_x = 0.140

        for idx, phi2_val in enumerate(sec_keys):
            ax = fig.add_axes([start_x + idx * (panel_w + gap), 0.24, panel_w, 0.48])
            style_matplotlib_axes(ax, pal, grid=False)
            grid_vals = np.asarray(sections[phi2_val], dtype=np.float64)
            levels = np.linspace(0.0, global_max, 14)
            ax.contourf(P1, PP, grid_vals, levels=levels, cmap=cmap, norm=norm, extend="max")
            ax.contour(P1, PP, grid_vals, levels=levels[::2], colors="#FFFFFF" if pal.is_dark else "#0F172A", linewidths=0.35, alpha=0.45)

            ax.set_xlim(float(phi1.min()), float(phi1.max()))
            ax.set_ylim(float(Phi.max()), float(Phi.min()))  # Bunge convention: Phi=0 at top
            ax.set_aspect("equal")
            ax.set_xticks([0, 45, 90])
            ax.set_yticks([0, 45, 90])
            ax.set_xlabel("φ₁ (°)", fontsize=8.4)
            if idx == 0:
                ax.set_ylabel("Φ (°)", fontsize=8.6, labelpad=4)
            else:
                ax.set_yticklabels([])
            ax.set_title(f"φ₂ = {phi2_val:g}°", fontsize=9.8, fontweight="bold", color=pal.mpl_text, pad=6)

        cax = fig.add_axes([0.16, 0.11, 0.68, 0.032], zorder=20)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.outline.set_edgecolor(pal.mpl_spine)
        cb.ax.tick_params(colors=pal.text_secondary, labelsize=8.0)
        cb.set_label("ODF 取向密度 f(g) (MUD)", color=pal.mpl_text, fontsize=8.5, labelpad=2)

    # ------------------------------------------------------------------
    # Render Tab 3: Line Profile
    # ------------------------------------------------------------------
    def render_line_profile(self) -> None:
        fig = self.line_fig
        pal = self._palette
        fig.clear()
        fig.set_facecolor(pal.mpl_fig_bg)

        data = self._line_profile_data
        if not data or len(data.get("distance_um", [])) == 0:
            ax = fig.add_subplot(111)
            style_matplotlib_axes(ax, pal, grid=False)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "尚无线扫剖面数据\n\n请在地图上方切换至“线扫剖面”工具\n在地图上按住左键拖拽画线",
                ha="center",
                va="center",
                color=pal.text_muted,
                fontsize=9.8,
            )
            self.line_canvas.draw_idle()
            return

        dist = np.asarray(data["distance_um"], dtype=np.float64)
        p2p = np.asarray(data["p2p_deg"], dtype=np.float64)
        p2o = np.asarray(data["p2o_deg"], dtype=np.float64)
        bc = np.asarray(data["bc"], dtype=np.float64)

        max_p2p = float(np.nanmax(p2p)) if np.any(np.isfinite(p2p)) else 0.0
        max_p2o = float(np.nanmax(p2o)) if np.any(np.isfinite(p2o)) else 0.0
        self.lbl_line_info.setText(
            f"总长度: {dist[-1]:.2f} µm ({len(dist)} 采样点) | 最大点对点: {max_p2p:.1f}° | 最大累积: {max_p2o:.1f}°"
        )

        ax = fig.add_axes([0.13, 0.12, 0.73, 0.74])
        style_matplotlib_axes(ax, pal, grid=True)

        l1 = ax.plot(dist, p2p, color="#38BDF8", lw=1.7, label="点对点取向差 (P2P)", zorder=6)
        l2 = ax.plot(dist, p2o, color="#F59E0B", lw=1.6, ls="--", label="相对起点取向差 (P2O)", zorder=7)
        ax.set_xlabel("沿剖面线距离 (µm)", fontsize=9.0)
        ax.set_ylabel("取向差角 (°)", fontsize=9.0, color=pal.mpl_text)
        ax.set_xlim(0.0, max(float(dist[-1]), 1e-3))
        ymax = max(15.0, min(68.0, max(max_p2p, max_p2o) * 1.15))
        ax.set_ylim(0.0, ymax)

        # Reference Σ3 line if data crosses ~60 deg
        if max_p2p >= 50.0 or max_p2o >= 50.0:
            ax.axhline(60.0, color="#FF2A5F", lw=0.95, ls=":", alpha=0.85, zorder=8)
            ax.text(
                dist[-1] * 0.94,
                60.9,
                "Σ3 (60°)",
                color="#FF2A5F",
                fontsize=7.8,
                fontweight="bold",
                ha="right",
                va="bottom",
                zorder=15,
                bbox={"facecolor": pal.mpl_ax_bg, "edgecolor": "none", "alpha": 0.85, "pad": 1.4},
            )

        ax2 = ax.twinx()
        ax2.spines["right"].set_color(pal.mpl_spine)
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["bottom"].set_visible(False)
        l3 = ax2.plot(dist, bc, color="#94A3B8", lw=1.1, alpha=0.65, label="带衬度 (BC)", zorder=3)
        ax2.fill_between(dist, bc, np.nanmin(bc) if np.any(np.isfinite(bc)) else 0, color="#94A3B8", alpha=0.10, zorder=2)
        ax2.set_ylabel("带衬度 BC", fontsize=8.8, color="#94A3B8")
        ax2.tick_params(axis="y", colors="#94A3B8", labelsize=8.0)

        # Keep primary misorientation axes (P2P/P2O, Σ3 badge, legend) strictly above secondary BC axes
        ax2.set_zorder(1)
        ax2.patch.set_visible(True)
        ax2.patch.set_facecolor(pal.mpl_ax_bg)
        ax.set_zorder(2)
        ax.patch.set_visible(False)

        lines = l1 + l2 + l3
        labels = [ln.get_label() for ln in lines]
        leg = ax.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=7.8, framealpha=0.90)
        leg.set_zorder(20)
        self.line_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Tab 4: Grain Table
    # ------------------------------------------------------------------
    def _populate_grain_table(self) -> None:
        gr = self._grain_result
        ds = self._dataset
        self.grain_table.setSortingEnabled(False)
        self.grain_table.setRowCount(0)

        if gr is None or ds is None or gr.n_grains == 0:
            self.lbl_grain_summary.setText("尚无晶粒数据")
            self.btn_export_grains_csv.setEnabled(False)
            self.grain_table.setSortingEnabled(True)
            return

        n = gr.n_grains
        self.grain_table.setRowCount(n)

        rex_thr = self._rex_result.rex_threshold if self._rex_result is not None else 1.5
        def_thr = self._rex_result.def_threshold if self._rex_result is not None else 5.0

        for idx in range(n):
            gid = int(gr.grain_ids[idx])
            pid = int(gr.grain_phase[idx])
            pname = ds.phases[pid].name if pid in ds.phases else f"Phase {pid}"
            area = float(gr.grain_area_um2[idx])
            ecd = float(gr.grain_ecd_um[idx])
            ar = float(gr.grain_aspect_ratio[idx])
            gos = float(gr.grain_gos[idx])
            e1, e2, e3 = gr.grain_mean_euler[idx]
            euler_txt = f"{e1:.0f}/{e2:.0f}/{e3:.0f}"

            if gos < rex_thr:
                state_txt, state_col = "再结晶", QColor("#60A5FA")
            elif gos < def_thr:
                state_txt, state_col = "亚结构", QColor("#FACC15")
            else:
                state_txt, state_col = "变形", QColor("#F87171")

            id_item = _NumericTableItem(str(gid), gid)
            id_item.setData(Qt.ItemDataRole.UserRole, gid)
            phase_item = QTableWidgetItem(pname)
            area_item = _NumericTableItem(f"{area:.1f}", area)
            ecd_item = _NumericTableItem(f"{ecd:.2f}", ecd)
            ar_item = _NumericTableItem(f"{ar:.2f}", ar)
            gos_item = _NumericTableItem(f"{gos:.2f}", gos)
            euler_item = QTableWidgetItem(euler_txt)
            state_item = QTableWidgetItem(state_txt)
            state_item.setForeground(state_col)
            state_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.grain_table.setItem(idx, 0, id_item)
            self.grain_table.setItem(idx, 1, phase_item)
            self.grain_table.setItem(idx, 2, area_item)
            self.grain_table.setItem(idx, 3, ecd_item)
            self.grain_table.setItem(idx, 4, ar_item)
            self.grain_table.setItem(idx, 5, gos_item)
            self.grain_table.setItem(idx, 6, euler_item)
            self.grain_table.setItem(idx, 7, state_item)

        self.grain_table.setSortingEnabled(True)
        self.grain_table.sortItems(2, Qt.SortOrder.DescendingOrder)
        self.lbl_grain_summary.setText(f"共 {n} 个晶粒（点击表头排序，点击行高亮地图晶粒）")
        self.btn_export_grains_csv.setEnabled(True)

    def _on_grain_row_selected(self) -> None:
        items = self.grain_table.selectedItems()
        if not items:
            return
        row = items[0].row()
        id_item = self.grain_table.item(row, 0)
        if id_item is None:
            return
        gid = id_item.data(Qt.ItemDataRole.UserRole)
        if gid is not None:
            self.grain_selected.emit(int(gid))

    # ------------------------------------------------------------------
    # CSV Exporters
    # ------------------------------------------------------------------
    def _export_line_csv(self) -> None:
        if not self._line_profile_data:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出线扫剖面 CSV", "line_profile.csv", "CSV 文件 (*.csv)")
        if not path:
            return
        d = self._line_profile_data
        dist = d["distance_um"]
        p2p = d["p2p_deg"]
        p2o = d["p2o_deg"]
        bc = d["bc"]
        phase = d["phase"]
        euler = d["euler"]
        try:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Distance_um", "P2P_deg", "P2O_deg", "BC", "Phase", "Euler1_deg", "Euler2_deg", "Euler3_deg"])
                for i in range(len(dist)):
                    writer.writerow(
                        [
                            f"{float(dist[i]):.4f}",
                            f"{float(p2p[i]):.4f}" if np.isfinite(p2p[i]) else "",
                            f"{float(p2o[i]):.4f}" if np.isfinite(p2o[i]) else "",
                            f"{float(bc[i]):.2f}",
                            int(phase[i]),
                            f"{float(euler[i, 0]):.3f}",
                            f"{float(euler[i, 1]):.3f}",
                            f"{float(euler[i, 2]):.3f}",
                        ]
                    )
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", f"保存 CSV 失败：\n{exc}")

    def _export_grains_csv(self) -> None:
        gr = self._grain_result
        ds = self._dataset
        if gr is None or ds is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出晶粒统计表 CSV", "grains_table.csv", "CSV 文件 (*.csv)")
        if not path:
            return
        rex_thr = self._rex_result.rex_threshold if self._rex_result is not None else 1.5
        def_thr = self._rex_result.def_threshold if self._rex_result is not None else 5.0
        try:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    ["GrainID", "Phase", "Pixels", "Area_um2", "ECD_um", "AspectRatio", "GOS_deg", "MeanEuler1", "MeanEuler2", "MeanEuler3", "State"]
                )
                for idx in range(gr.n_grains):
                    pid = int(gr.grain_phase[idx])
                    pname = ds.phases[pid].name if pid in ds.phases else f"Phase {pid}"
                    gos = float(gr.grain_gos[idx])
                    state = "Recrystallized" if gos < rex_thr else ("Substructured" if gos < def_thr else "Deformed")
                    e1, e2, e3 = gr.grain_mean_euler[idx]
                    writer.writerow(
                        [
                            int(gr.grain_ids[idx]),
                            pname,
                            int(gr.grain_area_px[idx]),
                            f"{float(gr.grain_area_um2[idx]):.4f}",
                            f"{float(gr.grain_ecd_um[idx]):.4f}",
                            f"{float(gr.grain_aspect_ratio[idx]):.4f}",
                            f"{gos:.4f}",
                            f"{float(e1):.3f}",
                            f"{float(e2):.3f}",
                            f"{float(e3):.3f}",
                            state,
                        ]
                    )
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", f"保存 CSV 失败：\n{exc}")
