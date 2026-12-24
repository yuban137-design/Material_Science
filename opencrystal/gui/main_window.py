"""Main desktop application window for OpenCrystal — AZtecCrystal-inspired EBSD analysis suite."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable
import time

import numpy as np
from PySide6.QtCore import QCoreApplication, Qt, QThread, Signal
from PySide6.QtGui import QAction, QCloseEvent, QColor, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from opencrystal import __app_name__, __version__
from opencrystal.core.ctf_io import read_ctf, write_ctf
from opencrystal.core.dataset import EBSDDataset

from .crystal3d import Crystal3DWidget
from .dialogs import (
    CleanUpDialog,
    ExportFigureDialog,
    OrientationRotateDialog,
    SampleGeneratorDialog,
)
from .map_canvas import MAP_MODES, MapCanvasWidget
from .plots_panel import PlotsPanelWidget
from .theme import DARK_PALETTE, ThemePalette, apply_theme, get_palette


class _TaskWorker(QThread):
    """Generic background QThread executing a callable without blocking the Qt UI."""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            result = self._fn(*self._args, **self._kwargs)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """OpenCrystal main desktop window with 3-panel AZtecCrystal layout."""

    def __init__(self, theme_mode: str = "dark", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{__app_name__} v{__version__} — EBSD 数据分析平台")
        self.resize(1520, 920)
        self.setMinimumSize(1180, 740)

        self._theme_mode: str = theme_mode
        self._palette: ThemePalette = get_palette(theme_mode)

        # Core dataset & undo/redo stacks
        self._dataset: EBSDDataset | None = None
        self._undo_stack: list[EBSDDataset] = []
        self._redo_stack: list[EBSDDataset] = []

        # Computed analysis caches
        self._grain_result: Any = None
        self._boundary_result: Any = None
        self._misorientation_data: dict[str, Any] | None = None
        self._kam_map: np.ndarray | None = None
        self._gnd_map: np.ndarray | None = None
        self._rex_result: Any = None
        self._schmid_result: Any = None

        # Background worker tracking
        self._workers: set[_TaskWorker] = set()
        self._analysis_gen: int = 0
        self._texture_gen: int = 0

        # Overlay widget refs
        self._overlay_checks: dict[str, QCheckBox] = {}
        self._overlay_swatches: dict[str, QPushButton] = {}
        self._quick_map_buttons: dict[str, QPushButton] = {}

        self._build_menu_and_toolbar()
        self._build_central_layout()
        self._build_statusbar()
        self.plots_panel.status_message.connect(self.lbl_status_msg.setText)
        self._apply_current_theme()
        self._update_undo_redo_actions()

    # ------------------------------------------------------------------
    # Menus & Toolbar
    # ------------------------------------------------------------------
    def _build_menu_and_toolbar(self) -> None:
        mb = self.menuBar()

        # File menu
        m_file = mb.addMenu("文件(&F)")
        self.act_open = QAction("打开 .ctf", self)
        self.act_open.setToolTip("打开 Oxford Instruments / AZtec .ctf EBSD 文件 (Ctrl+O)")
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.triggered.connect(self._on_open_ctf)

        self.act_demo = QAction("示例数据", self)
        self.act_demo.setToolTip("生成仿真 EBSD 示例数据集 (FCC HEA / 双相钢 / 轧制 BCC 织构)")
        self.act_demo.setShortcut("Ctrl+G")
        self.act_demo.triggered.connect(self._on_generate_demo)

        self.act_export_ctf = QAction("导出清洗后 .ctf...", self)
        self.act_export_ctf.triggered.connect(self._on_export_ctf)

        self.act_export_fig = QAction("导出图像", self)
        self.act_export_fig.setToolTip("导出出版级高清地图 (PNG / TIFF / SVG, 150–600 DPI)")
        self.act_export_fig.setShortcut("Ctrl+E")
        self.act_export_fig.triggered.connect(self._on_export_figure)

        self.act_export_report = QAction("导出报告", self)
        self.act_export_report.setToolTip("导出晶粒、晶界、CSL、应变与施密特因子综合报告 (CSV)")
        self.act_export_report.triggered.connect(self._on_export_report_csv)

        self.act_quit = QAction("退出", self)
        self.act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        self.act_quit.triggered.connect(self.close)

        m_file.addAction(self.act_open)
        m_file.addAction(self.act_demo)
        m_file.addSeparator()
        m_file.addAction(self.act_export_ctf)
        m_file.addAction(self.act_export_fig)
        m_file.addAction(self.act_export_report)
        m_file.addSeparator()
        m_file.addAction(self.act_quit)

        # Edit menu
        m_edit = mb.addMenu("编辑(&E)")
        self.act_undo = QAction("撤销", self)
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_undo.triggered.connect(self.undo)

        self.act_redo = QAction("重做", self)
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.act_redo.triggered.connect(self.redo)

        self.act_cleanup = QAction("数据清理", self)
        self.act_cleanup.setToolTip("AZtecCrystal 数据清理向导：MAD 过滤 / Wild Spike 剔除 / 零解外推")
        self.act_cleanup.triggered.connect(self._on_cleanup_dialog)

        self.act_rotate = QAction("旋转取向", self)
        self.act_rotate.setToolTip("旋转样品坐标系欧拉角参考系 (X/Y/Z)")
        self.act_rotate.triggered.connect(self._on_rotate_dialog)

        m_edit.addAction(self.act_undo)
        m_edit.addAction(self.act_redo)
        m_edit.addSeparator()
        m_edit.addAction(self.act_cleanup)
        m_edit.addAction(self.act_rotate)

        # View menu
        m_view = mb.addMenu("视图(&V)")
        self.act_theme = QAction("浅色主题", self)
        self.act_theme.setToolTip("切换深色 / 浅色科学界面主题 (Ctrl+T)")
        self.act_theme.setShortcut("Ctrl+T")
        self.act_theme.triggered.connect(self.toggle_theme)

        self.act_fit = QAction("适配地图视口", self)
        self.act_fit.setShortcut("F")
        self.act_fit.triggered.connect(lambda: self.map_canvas.fit_to_view())

        m_view.addAction(self.act_theme)
        m_view.addAction(self.act_fit)

        # Analysis menu
        m_ana = mb.addMenu("分析(&A)")
        self.act_recompute = QAction("重新运行全部分析 (晶粒/晶界/KAM/GND)", self)
        self.act_recompute.triggered.connect(self._on_recompute_all)

        self.act_calc_tex = QAction("计算织构", self)
        self.act_calc_tex.setToolTip("计算极图 (PF)、反极图 (IPF) 与 Bunge ODF 截面")
        self.act_calc_tex.triggered.connect(self._on_trigger_texture)

        m_ana.addAction(self.act_recompute)
        m_ana.addAction(self.act_calc_tex)

        # Help menu
        m_help = mb.addMenu("帮助(&H)")
        act_about = QAction(f"关于 {__app_name__}", self)
        act_about.triggered.connect(self._on_about)
        m_help.addAction(act_about)

        # Compact Top Toolbar
        tb = QToolBar("主工具栏")
        tb.setMovable(False)
        tb.setFloatable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        tb.addAction(self.act_open)
        tb.addAction(self.act_demo)
        tb.addSeparator()
        tb.addAction(self.act_cleanup)
        tb.addAction(self.act_rotate)
        tb.addAction(self.act_undo)
        tb.addAction(self.act_redo)
        tb.addSeparator()
        tb.addAction(self.act_calc_tex)
        tb.addAction(self.act_export_fig)
        tb.addAction(self.act_export_report)
        tb.addSeparator()
        tb.addAction(self.act_theme)

    # ------------------------------------------------------------------
    # 3-Panel Splitter Layout
    # ------------------------------------------------------------------
    def _build_central_layout(self) -> None:
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)

        self.map_canvas = MapCanvasWidget()
        self.map_canvas.setObjectName("CenterPanel")
        self.plots_panel = PlotsPanelWidget()
        self.plots_panel.setObjectName("RightPanel")
        self._left_panel = self._build_left_panel()

        self.splitter.addWidget(self._left_panel)
        self.splitter.addWidget(self.map_canvas)
        self.splitter.addWidget(self.plots_panel)

        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.setStretchFactor(2, 2)
        self.splitter.setSizes([320, 710, 490])

        self.setCentralWidget(self.splitter)

        # Wire signals
        self.map_canvas.pixel_clicked.connect(self.inspect_pixel)
        self.map_canvas.cursor_moved.connect(self._on_cursor_moved)
        self.map_canvas.line_drawn.connect(self.draw_line_profile)
        self.map_canvas.roi_selected.connect(self._on_roi_selected)
        self.map_canvas.export_requested.connect(self._on_export_figure)

        self.plots_panel.grain_selected.connect(self._on_grain_selected)
        self.plots_panel.texture_compute_requested.connect(self._on_texture_requested)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("LeftPanel")
        panel.setMinimumWidth(305)
        panel.setMaximumWidth(390)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # Top scrollable controls region
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(7)

        # 1. Dataset Summary Group
        ds_group = QGroupBox("数据集信息")
        ds_lay = QVBoxLayout(ds_group)
        ds_lay.setSpacing(3)
        self.lbl_ds_name = QLabel("未加载数据集")
        self.lbl_ds_name.setStyleSheet("font-weight: 700;")
        self.lbl_ds_name.setWordWrap(True)
        self.lbl_ds_meta = QLabel("尺寸: — | 步长: — | 标定率: —")
        self.lbl_ds_meta.setObjectName("MutedLabel")
        self.lbl_ds_meta.setWordWrap(True)
        self.lbl_ds_phases = QLabel("相组成: —")
        self.lbl_ds_phases.setWordWrap(True)
        ds_lay.addWidget(self.lbl_ds_name)
        ds_lay.addWidget(self.lbl_ds_meta)
        ds_lay.addWidget(self.lbl_ds_phases)
        lay.addWidget(ds_group)

        # 2. Map Layer & BC Blend
        map_group = QGroupBox("地图图层与 BC 衬度混合")
        map_lay = QVBoxLayout(map_group)
        map_lay.setSpacing(6)

        self.combo_map_mode = QComboBox()
        self.combo_map_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_map_mode.setMinimumContentsLength(12)
        for key, label in MAP_MODES:
            self.combo_map_mode.addItem(label, key)
        self.combo_map_mode.currentIndexChanged.connect(self._on_map_combo_changed)
        map_lay.addWidget(self.combo_map_mode)

        # Quick-switch buttons for the 6 flagship maps
        quick_grid = QGridLayout()
        quick_grid.setSpacing(4)
        for idx, (mkey, mlabel) in enumerate(
            [
                ("IPF-Z", "IPF-Z"),
                ("KAM", "KAM"),
                ("GND", "GND"),
                ("Rex", "再结晶"),
                ("Schmid", "Schmid"),
                ("BC", "BC"),
            ]
        ):
            btn = QPushButton(mlabel)
            btn.setCheckable(True)
            if mkey == "IPF-Z":
                btn.setChecked(True)
            btn.clicked.connect(lambda _chk=False, k=mkey: self.set_map_mode(k))
            self._quick_map_buttons[mkey] = btn
            quick_grid.addWidget(btn, idx // 3, idx % 3)
        map_lay.addLayout(quick_grid)

        blend_row = QHBoxLayout()
        blend_row.addWidget(QLabel("BC 叠加:"))
        self.slider_bc = QSlider(Qt.Orientation.Horizontal)
        self.slider_bc.setRange(0, 80)
        self.slider_bc.setValue(35)
        self.slider_bc.valueChanged.connect(self._on_bc_blend_changed)
        self.lbl_bc_val = QLabel("35%")
        self.lbl_bc_val.setFixedWidth(34)
        self.lbl_bc_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        blend_row.addWidget(self.slider_bc, 1)
        blend_row.addWidget(self.lbl_bc_val)
        map_lay.addLayout(blend_row)
        lay.addWidget(map_group)

        # 3. Boundary & CSL Overlays
        ov_group = QGroupBox("晶界与 CSL 叠加层")
        ov_lay = QVBoxLayout(ov_group)
        ov_lay.setSpacing(5)
        ov_grid = QGridLayout()
        ov_grid.setHorizontalSpacing(6)
        ov_grid.setVerticalSpacing(4)

        ov_order = ["LAGB", "HAGB", "Phase", "CSL3", "CSL5", "CSL7", "CSL9", "CSL11", "CSL27"]
        styles = self.map_canvas.get_overlay_styles()
        for idx, key in enumerate(ov_order):
            st = styles[key]
            cell = QHBoxLayout()
            cell.setContentsMargins(0, 0, 0, 0)
            cell.setSpacing(4)
            chk = QCheckBox(st.label)
            chk.setChecked(st.enabled)
            chk.toggled.connect(lambda checked, k=key: self.map_canvas.set_overlay_enabled(k, checked))

            sw = QPushButton()
            sw.setObjectName("ColorSwatch")
            sw.setFixedSize(14, 14)
            sw.setToolTip(f"点击自定义 {st.label} 颜色")
            sw.setStyleSheet(f"background-color: {st.color}; border: 1px solid #94A3B8;")
            sw.clicked.connect(lambda _chk=False, k=key: self._pick_overlay_color(k))

            cell.addWidget(sw)
            cell.addWidget(chk, 1)
            self._overlay_checks[key] = chk
            self._overlay_swatches[key] = sw
            ov_grid.addLayout(cell, idx // 2, idx % 2)
        ov_lay.addLayout(ov_grid)

        # Annotation toggles row
        ann_row = QHBoxLayout()
        self.chk_scalebar = QCheckBox("比例尺")
        self.chk_scalebar.setChecked(True)
        self.chk_scalebar.toggled.connect(lambda v: self.map_canvas.set_annotations(scalebar=v))
        self.chk_triad = QCheckBox("坐标系")
        self.chk_triad.setChecked(True)
        self.chk_triad.toggled.connect(lambda v: self.map_canvas.set_annotations(triad=v))
        self.chk_key = QCheckBox("色标/色条")
        self.chk_key.setChecked(True)
        self.chk_key.toggled.connect(lambda v: self.map_canvas.set_annotations(key=v))
        ann_row.addWidget(self.chk_scalebar)
        ann_row.addWidget(self.chk_triad)
        ann_row.addWidget(self.chk_key)
        ov_lay.addLayout(ann_row)
        lay.addWidget(ov_group)

        # 4. Analysis Parameter Tabs (compact!)
        param_tabs = QTabWidget()
        param_tabs.setDocumentMode(False)

        # 4a. Grain & Rex params
        t_grain = QWidget()
        fg = QFormLayout(t_grain)
        fg.setContentsMargins(6, 6, 6, 6)
        fg.setSpacing(5)
        self.spin_grain_thr = QDoubleSpinBox()
        self.spin_grain_thr.setRange(2.0, 30.0)
        self.spin_grain_thr.setValue(10.0)
        self.spin_grain_thr.setSuffix(" °")
        self.spin_min_px = QSpinBox()
        self.spin_min_px.setRange(1, 200)
        self.spin_min_px.setValue(5)
        self.spin_rex_thr = QDoubleSpinBox()
        self.spin_rex_thr.setRange(0.2, 10.0)
        self.spin_rex_thr.setSingleStep(0.2)
        self.spin_rex_thr.setValue(1.5)
        self.spin_rex_thr.setSuffix(" °")
        self.spin_def_thr = QDoubleSpinBox()
        self.spin_def_thr.setRange(1.0, 20.0)
        self.spin_def_thr.setSingleStep(0.5)
        self.spin_def_thr.setValue(5.0)
        self.spin_def_thr.setSuffix(" °")
        self.spin_brandon = QDoubleSpinBox()
        self.spin_brandon.setRange(0.5, 2.0)
        self.spin_brandon.setSingleStep(0.1)
        self.spin_brandon.setValue(1.0)
        btn_regrain = QPushButton("更新晶粒/晶界/再结晶")
        btn_regrain.setObjectName("PrimaryButton")
        btn_regrain.clicked.connect(self._on_recompute_all)

        fg.addRow("晶粒容差:", self.spin_grain_thr)
        fg.addRow("最小像素:", self.spin_min_px)
        fg.addRow("Rex GOS<:", self.spin_rex_thr)
        fg.addRow("Def GOS≥:", self.spin_def_thr)
        fg.addRow("Brandon:", self.spin_brandon)
        fg.addRow(btn_regrain)
        param_tabs.addTab(t_grain, "晶粒/CSL")

        # 4b. KAM / GND params
        t_strain = QWidget()
        fs = QFormLayout(t_strain)
        fs.setContentsMargins(6, 6, 6, 6)
        fs.setSpacing(5)
        self.combo_kam_kernel = QComboBox()
        self.combo_kam_kernel.addItem("3 × 3 (1st 邻域)", 3)
        self.combo_kam_kernel.addItem("5 × 5 (2nd 邻域)", 5)
        self.combo_kam_kernel.addItem("7 × 7 (3rd 邻域)", 7)
        self.spin_kam_max = QDoubleSpinBox()
        self.spin_kam_max.setRange(1.0, 15.0)
        self.spin_kam_max.setValue(5.0)
        self.spin_kam_max.setSuffix(" °")
        self.chk_kam_perim = QCheckBox("仅使用外圈邻域 (Perimeter)")
        self.spin_gnd_alpha = QDoubleSpinBox()
        self.spin_gnd_alpha.setRange(1.0, 4.0)
        self.spin_gnd_alpha.setSingleStep(0.5)
        self.spin_gnd_alpha.setValue(2.0)
        btn_strain = QPushButton("重新计算 KAM / GND")
        btn_strain.setObjectName("PrimaryButton")
        btn_strain.clicked.connect(self._on_recompute_strain)

        fs.addRow("核尺寸:", self.combo_kam_kernel)
        fs.addRow("截断角:", self.spin_kam_max)
        fs.addRow("", self.chk_kam_perim)
        fs.addRow("GND α:", self.spin_gnd_alpha)
        fs.addRow(btn_strain)
        param_tabs.addTab(t_strain, "KAM/GND")

        # 4c. Schmid params
        t_mech = QWidget()
        fm = QFormLayout(t_mech)
        fm.setContentsMargins(6, 6, 6, 6)
        fm.setSpacing(5)
        self.combo_slip = QComboBox()
        self.combo_slip.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_slip.setMinimumContentsLength(12)
        try:
            from opencrystal.core.mechanics import SLIP_SYSTEMS

            for name in SLIP_SYSTEMS.keys():
                self.combo_slip.addItem(name, name)
        except Exception:
            self.combo_slip.addItem("FCC {111}<110>", "FCC {111}<110>")

        self.combo_load_dir = QComboBox()
        self.combo_load_dir.addItem("RD [1, 0, 0]", (1.0, 0.0, 0.0))
        self.combo_load_dir.addItem("TD [0, 1, 0]", (0.0, 1.0, 0.0))
        self.combo_load_dir.addItem("ND [0, 0, 1]", (0.0, 0.0, 1.0))
        self.combo_load_dir.addItem("45° RD-TD [1, 1, 0]", (1.0, 1.0, 0.0))

        btn_schmid = QPushButton("计算施密特因子")
        btn_schmid.setObjectName("PrimaryButton")
        btn_schmid.clicked.connect(self._on_recompute_schmid)

        fm.addRow("滑移系:", self.combo_slip)
        fm.addRow("载荷轴:", self.combo_load_dir)
        fm.addRow(btn_schmid)
        param_tabs.addTab(t_mech, "施密特")

        lay.addWidget(param_tabs)
        lay.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        # Pinned Bottom Section: 3D Unit Cell + Inspector Readout (always visible!)
        cell_group = QGroupBox("3D 晶胞取向与点查询")
        cell_lay = QVBoxLayout(cell_group)
        cell_lay.setContentsMargins(6, 8, 6, 6)
        cell_lay.setSpacing(5)

        self.crystal3d = Crystal3DWidget()
        self.crystal3d.setFixedHeight(168)
        cell_lay.addWidget(self.crystal3d)

        self.lbl_inspector = QLabel("点击地图任意像素或右侧晶粒表查看详细晶体学信息")
        self.lbl_inspector.setWordWrap(True)
        self.lbl_inspector.setObjectName("MutedLabel")
        self.lbl_inspector.setStyleSheet("font-size: 11px;")
        cell_lay.addWidget(self.lbl_inspector)

        outer.addWidget(cell_group, 0)
        return panel

    def _build_statusbar(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)

        self.lbl_status_msg = QLabel("就绪")
        self.lbl_cursor_info = QLabel("位置: —")
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(150)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)

        sb.addWidget(self.lbl_status_msg, 1)
        sb.addPermanentWidget(self.lbl_cursor_info)
        sb.addPermanentWidget(self.progress_bar)

    # ------------------------------------------------------------------
    # Theme management
    # ------------------------------------------------------------------
    def _apply_current_theme(self) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            self._palette = apply_theme(app, self._theme_mode)
        else:
            self._palette = get_palette(self._theme_mode)
        self.map_canvas.set_theme(self._palette)
        self.plots_panel.set_theme(self._palette)
        self.crystal3d.set_theme(self._palette)
        self.act_theme.setText("浅色主题" if self._palette.is_dark else "深色主题")

    def set_theme(self, mode: str) -> None:
        self._theme_mode = "light" if mode.lower() == "light" else "dark"
        self._apply_current_theme()

    def toggle_theme(self) -> None:
        self.set_theme("light" if self._theme_mode == "dark" else "dark")

    # ------------------------------------------------------------------
    # Worker management
    # ------------------------------------------------------------------
    def _set_busy(self, busy: bool, message: str = "") -> None:
        self.progress_bar.setVisible(busy)
        if message:
            self.lbl_status_msg.setText(message)

    def _launch_worker(
        self,
        fn: Callable[..., Any],
        on_success: Callable[[Any], None],
        busy_msg: str,
        *args: Any,
        **kwargs: Any,
    ) -> _TaskWorker:
        self._set_busy(True, busy_msg)
        worker = _TaskWorker(fn, *args, **kwargs)
        self._workers.add(worker)

        def _done(res: Any) -> None:
            self._workers.discard(worker)
            if not self._workers:
                self._set_busy(False)
            on_success(res)

        def _err(msg: str) -> None:
            self._workers.discard(worker)
            if not self._workers:
                self._set_busy(False, f"操作失败: {msg}")
            QMessageBox.warning(self, "计算错误", f"执行任务时发生错误：\n{msg}")

        worker.succeeded.connect(_done)
        worker.failed.connect(_err)
        worker.start()
        return worker

    def wait_for_workers(self, timeout_ms: int = 30000) -> bool:
        """Pump Qt events until all active background workers finish (for tests & scripts)."""
        deadline = time.monotonic() + timeout_ms / 1000.0
        while self._workers and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        QCoreApplication.processEvents()
        return len(self._workers) == 0

    def closeEvent(self, event: QCloseEvent) -> None:
        for w in list(self._workers):
            if w.isRunning():
                w.wait(3000)
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Core Dataset Loading & Full Analysis Pipeline
    # ------------------------------------------------------------------
    def _compute_full_analysis(self, ds: EBSDDataset) -> dict[str, Any]:
        """Run full vectorized EBSD microstructure, boundary/CSL, strain, and Schmid pipeline."""
        from opencrystal.core.crystallography import ipf_color_map
        from opencrystal.core.grains import analyze_boundaries, reconstruct_grains
        from opencrystal.core.mechanics import SLIP_SYSTEMS, compute_schmid_factor
        from opencrystal.core.strain import compute_gnd, compute_kam, compute_recrystallization
        from opencrystal.core.texture import compute_misorientation_distribution

        ipf_z = ipf_color_map(ds.euler_array, ds.phase, ds.phases, ref_dir="Z")
        grain_res = reconstruct_grains(
            ds,
            threshold_deg=float(self.spin_grain_thr.value()),
            min_pixels=int(self.spin_min_px.value()),
            connectivity=4,
        )
        bound_res = analyze_boundaries(
            ds,
            csl_sigmas=(3, 5, 7, 9, 11, 27),
            brandon_factor=float(self.spin_brandon.value()),
            min_angle_deg=2.0,
        )
        kam_k = int(self.combo_kam_kernel.currentData() or 3)
        kam_max = float(self.spin_kam_max.value())
        kam = compute_kam(
            ds,
            kernel_size=kam_k,
            max_angle_deg=kam_max,
            perimeter_only=bool(self.chk_kam_perim.isChecked()),
        )
        gnd = compute_gnd(
            ds,
            kam_deg=kam,
            kernel_size=kam_k,
            max_angle_deg=kam_max,
            alpha=float(self.spin_gnd_alpha.value()),
        )
        rex = compute_recrystallization(
            ds,
            grain_res,
            rex_threshold=float(self.spin_rex_thr.value()),
            def_threshold=float(self.spin_def_thr.value()),
        )

        # Pick slip family matching dominant phase if currently default
        slip_family = str(self.combo_slip.currentData() or "FCC {111}<110>")
        if slip_family not in SLIP_SYSTEMS:
            slip_family = "FCC {111}<110>"
        load_dir = self.combo_load_dir.currentData() or (1.0, 0.0, 0.0)
        schmid = compute_schmid_factor(ds, loading_dir=load_dir, slip_family=slip_family)

        misori = compute_misorientation_distribution(ds, phase_id=None, bins=32)

        return {
            "ipf_z": ipf_z,
            "grain": grain_res,
            "boundary": bound_res,
            "kam": kam,
            "gnd": gnd,
            "rex": rex,
            "schmid": schmid,
            "misori": misori,
        }

    @staticmethod
    def _effective_lattice_hint(pinfo: Any) -> str:
        """Accurate FCC/BCC/HCP hint checking space group 225/229 and FCC/BCC tokens cleanly."""
        if pinfo is None:
            return "FCC"
        if pinfo.crystal_system == "cubic":
            name_u = pinfo.name.upper()
            if pinfo.space_group in (225, 227) or any(k in name_u for k in ("FCC", "AUSTENITE", "GAMMA")):
                return "FCC"
            if pinfo.space_group in (229, 221, 217, 204) or any(k in name_u for k in ("BCC", "FERRITE", "MARTENSITE", "ALPHA-FE")):
                return "BCC"
        return str(pinfo.lattice_type_hint)

    def _auto_select_slip_for_dataset(self, ds: EBSDDataset) -> None:
        dom_pid = ds.dominant_phase_id()
        pinfo = ds.phases.get(dom_pid)
        if pinfo is None:
            return
        hint = self._effective_lattice_hint(pinfo)
        target = "FCC {111}<110>"
        if hint == "BCC":
            target = "BCC {110}<111>"
        elif hint == "HCP":
            target = "HCP Basal {0001}<11-20>"
        idx = self.combo_slip.findData(target)
        if idx >= 0:
            self.combo_slip.setCurrentIndex(idx)

    def _update_dataset_summary_ui(self, ds: EBSDDataset) -> None:
        name = Path(ds.file_path).name if ds.file_path else ds.project
        self.lbl_ds_name.setText(name or "未命名数据集")
        self.lbl_ds_meta.setText(
            f"网格: {ds.nx}×{ds.ny} ({ds.width_um:.1f}×{ds.height_um:.1f} µm) | "
            f"步长: {ds.x_step:.3g} µm | 标定率: {ds.indexing_rate * 100:.2f}%"
        )
        fracs = ds.phase_fractions(of_indexed=False)
        parts = []
        for pid in sorted(ds.phases.keys()):
            p = ds.phases[pid]
            parts.append(f"{p.name} ({self._effective_lattice_hint(p)}): {fracs.get(pid, 0.0) * 100:.1f}%")
        if fracs.get(0, 0.0) > 0.0005:
            parts.append(f"零解: {fracs[0] * 100:.1f}%")
        self.lbl_ds_phases.setText("相组成: " + " | ".join(parts))

    def _apply_analysis_bundle(self, bundle: dict[str, Any]) -> None:
        self._grain_result = bundle["grain"]
        self._boundary_result = bundle["boundary"]
        self._kam_map = bundle["kam"]
        self._gnd_map = bundle["gnd"]
        self._rex_result = bundle["rex"]
        self._schmid_result = bundle["schmid"]
        self._misorientation_data = bundle["misori"]

        self.map_canvas.set_analysis_data(
            grain_result=self._grain_result,
            boundary_result=self._boundary_result,
            kam_map=self._kam_map,
            gnd_map=self._gnd_map,
            rex_result=self._rex_result,
            schmid_result=self._schmid_result,
            ipf_maps={"Z": bundle["ipf_z"]},
        )
        self.plots_panel.set_analysis_results(
            grain_result=self._grain_result,
            boundary_result=self._boundary_result,
            misorientation_data=self._misorientation_data,
            kam_map=self._kam_map,
            gnd_map=self._gnd_map,
            rex_result=self._rex_result,
            schmid_result=self._schmid_result,
        )
        self.map_canvas.render()

        # Auto-inspect the largest grain's centroid so the 3D crystal cell immediately displays a live grain!
        if self._dataset is not None and self._grain_result is not None and self._grain_result.n_grains > 0:
            largest_idx = int(np.argmax(self._grain_result.grain_area_px))
            cy, cx = self._grain_result.grain_centroid_yx[largest_idx]
            r = int(np.clip(round(cy), 0, self._dataset.ny - 1))
            c = int(np.clip(round(cx), 0, self._dataset.nx - 1))
            if self._dataset.phase[r, c] > 0:
                self.inspect_pixel(r, c, highlight_grain=False)

        gs = self._grain_result.summary_stats()
        self.lbl_status_msg.setText(
            f"分析完成 — {gs['n_grains']} 个晶粒 | 平均 ECD {gs['mean_ecd_um']:.2f} µm | ASTM G={gs['astm_g']:.2f}"
        )

    def load_dataset(
        self,
        dataset: EBSDDataset,
        *,
        push_undo: bool = False,
        sync: bool = False,
        reset_view: bool = True,
    ) -> None:
        """Load an EBSDDataset and run full microstructure analysis."""
        if push_undo and self._dataset is not None:
            self._undo_stack.append(self._dataset.copy())
            if len(self._undo_stack) > 15:
                self._undo_stack.pop(0)
            self._redo_stack.clear()
            self._update_undo_redo_actions()

        self._dataset = dataset
        self._auto_select_slip_for_dataset(dataset)
        self._update_dataset_summary_ui(dataset)
        self.map_canvas.set_dataset(dataset, reset_view=reset_view)
        self.plots_panel.set_dataset(dataset)
        self.map_canvas.set_readout_text(
            f"{dataset.nx}×{dataset.ny} · {dataset.x_step:.3g} µm · {dataset.indexing_rate * 100:.1f}%"
        )

        self._analysis_gen += 1
        gen = self._analysis_gen
        if sync:
            bundle = self._compute_full_analysis(dataset)
            self._apply_analysis_bundle(bundle)
        else:
            def _finish(bundle: dict[str, Any]) -> None:
                if gen == self._analysis_gen:
                    self._apply_analysis_bundle(bundle)

            self._launch_worker(
                self._compute_full_analysis,
                _finish,
                "正在重构晶粒、识别 CSL 晶界并计算 KAM / GND / Schmid...",
                dataset,
            )

    def load_dataset_sync(self, dataset: EBSDDataset, push_undo: bool = False) -> None:
        self.load_dataset(dataset, push_undo=push_undo, sync=True)

    def load_ctf(self, path: str | Path, sync: bool = False) -> None:
        """Load an AZtec .ctf file from disk (asynchronously by default, or sync=True for scripts/tests)."""
        p = Path(path)
        if not p.exists():
            QMessageBox.warning(self, "文件不存在", f"找不到文件：\n{p}")
            return

        if sync:
            ds = read_ctf(p)
            self.load_dataset(ds, push_undo=False, sync=True)
            return

        def _read_and_analyze(file_path: Path) -> tuple[EBSDDataset, dict[str, Any]]:
            ds_loaded = read_ctf(file_path)
            return ds_loaded, self._compute_full_analysis(ds_loaded)

        self._analysis_gen += 1
        gen = self._analysis_gen

        def _on_loaded(pair: tuple[EBSDDataset, dict[str, Any]]) -> None:
            if gen != self._analysis_gen:
                return
            ds_loaded, bundle = pair
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._update_undo_redo_actions()
            self._dataset = ds_loaded
            self._auto_select_slip_for_dataset(ds_loaded)
            self._update_dataset_summary_ui(ds_loaded)
            self.map_canvas.set_dataset(ds_loaded, reset_view=True)
            self.plots_panel.set_dataset(ds_loaded)
            self.map_canvas.set_readout_text(
                f"{ds_loaded.nx}×{ds_loaded.ny} · {ds_loaded.x_step:.3g} µm · {ds_loaded.indexing_rate * 100:.1f}%"
            )
            self._apply_analysis_bundle(bundle)

        self._launch_worker(
            _read_and_analyze,
            _on_loaded,
            f"正在加载 {p.name} 并运行显微组织分析...",
            p,
        )

    def load_ctf_sync(self, path: str | Path) -> None:
        self.load_ctf(path, sync=True)

    # ------------------------------------------------------------------
    # Programmatic & Interactive View Controls
    # ------------------------------------------------------------------
    def set_map_mode(self, mode: str) -> None:
        idx = self.combo_map_mode.findData(mode)
        if idx >= 0:
            self.combo_map_mode.blockSignals(True)
            self.combo_map_mode.setCurrentIndex(idx)
            self.combo_map_mode.blockSignals(False)
        for k, btn in self._quick_map_buttons.items():
            btn.setChecked(k == mode)
        self.map_canvas.set_map_mode(mode)

    def set_bc_blend(self, blend: float) -> None:
        pct = int(round(np.clip(blend, 0.0, 0.8) * 100))
        self.slider_bc.setValue(pct)

    def set_overlay_enabled(self, key: str, enabled: bool) -> None:
        if key in self._overlay_checks:
            self._overlay_checks[key].setChecked(bool(enabled))
        else:
            self.map_canvas.set_overlay_enabled(key, enabled)

    def _on_map_combo_changed(self, idx: int) -> None:
        mode = self.combo_map_mode.itemData(idx)
        if mode:
            for k, btn in self._quick_map_buttons.items():
                btn.setChecked(k == mode)
            self.map_canvas.set_map_mode(str(mode))

    def _on_bc_blend_changed(self, value: int) -> None:
        self.lbl_bc_val.setText(f"{value}%")
        self.map_canvas.set_bc_blend(value / 100.0)

    def _pick_overlay_color(self, key: str) -> None:
        st = self.map_canvas.get_overlay_styles().get(key)
        if st is None:
            return
        col = QColorDialog.getColor(QColor(st.color), self, f"选择 {st.label} 颜色")
        if col.isValid():
            hx = col.name()
            self._overlay_swatches[key].setStyleSheet(
                f"background-color: {hx}; border: 1px solid #94A3B8;"
            )
            self.map_canvas.set_overlay_style(key, color=hx)

    # ------------------------------------------------------------------
    # Point Inspector, Line Profile, ROI Crop, Grain Highlight
    # ------------------------------------------------------------------
    def _on_cursor_moved(self, row: int, col: int) -> None:
        ds = self._dataset
        if ds is None:
            return
        pid = int(ds.phase[row, col])
        x_um = col * ds.x_step
        y_um = row * ds.y_step
        if pid > 0:
            pname = ds.phases[pid].name if pid in ds.phases else f"P{pid}"
            e1, e2, e3 = float(ds.euler1[row, col]), float(ds.euler2[row, col]), float(ds.euler3[row, col])
            bc = float(ds.bc[row, col])
            mad = float(ds.mad[row, col])
            self.lbl_cursor_info.setText(
                f"({col}, {row}) | X={x_um:.1f} Y={y_um:.1f} µm | {pname} | "
                f"Euler=({e1:.1f}°, {e2:.1f}°, {e3:.1f}°) | BC={bc:.0f} | MAD={mad:.2f}°"
            )
        else:
            self.lbl_cursor_info.setText(
                f"({col}, {row}) | X={x_um:.1f} Y={y_um:.1f} µm | 未标定 (零解) | BC={float(ds.bc[row, col]):.0f}"
            )

    def inspect_pixel(self, row: int, col: int, highlight_grain: bool = True) -> None:
        """Inspect crystallographic properties of pixel (row, col) and update 3D unit cell."""
        ds = self._dataset
        if ds is None:
            return
        row = int(np.clip(row, 0, ds.ny - 1))
        col = int(np.clip(col, 0, ds.nx - 1))
        pid = int(ds.phase[row, col])

        gid: int | None = None
        if self._grain_result is not None:
            g_val = int(self._grain_result.grain_id_map[row, col])
            if g_val > 0:
                gid = g_val

        self.map_canvas.set_crosshair(row, col, grain_id=gid if highlight_grain else None)

        if pid <= 0:
            self.crystal3d.clear_orientation()
            self.lbl_inspector.setText(
                f"像素 ({col}, {row}) | X={col * ds.x_step:.1f} µm, Y={row * ds.y_step:.1f} µm\n"
                f"状态: 未标定 (零解) | BC={float(ds.bc[row, col]):.0f}"
            )
            return

        pinfo = ds.phases.get(pid)
        pname = pinfo.name if pinfo else f"Phase {pid}"
        csys = pinfo.crystal_system if pinfo else "cubic"
        abc = (pinfo.a, pinfo.b, pinfo.c) if pinfo else (3.6, 3.6, 3.6)
        pcolor = pinfo.color if pinfo else (56, 189, 248)

        euler = (float(ds.euler1[row, col]), float(ds.euler2[row, col]), float(ds.euler3[row, col]))
        miller_txt = ""
        try:
            from opencrystal.core.crystallography import euler_to_hkl_uvw

            hkl, uvw = euler_to_hkl_uvw(euler)
            miller_txt = f"({hkl[0]} {hkl[1]} {hkl[2]})[{uvw[0]} {uvw[1]} {uvw[2]}]"
        except Exception:
            pass

        self.crystal3d.set_orientation(
            euler_deg=euler,
            crystal_system=csys,
            lattice_abc=abc,
            phase_name=pname,
            miller_text=miller_txt,
            accent_rgb=pcolor,
        )

        lines = [
            f"坐标: ({col}, {row}) → ({col * ds.x_step:.1f}, {row * ds.y_step:.1f}) µm | {pname}",
            f"欧拉角: ({euler[0]:.1f}°, {euler[1]:.1f}°, {euler[2]:.1f}°) | {miller_txt}",
        ]
        extras = [f"BC={float(ds.bc[row, col]):.0f}", f"MAD={float(ds.mad[row, col]):.2f}°"]
        if self._kam_map is not None and np.isfinite(self._kam_map[row, col]):
            extras.append(f"KAM={float(self._kam_map[row, col]):.2f}°")
        if self._schmid_result is not None and np.isfinite(self._schmid_result.schmid_map[row, col]):
            extras.append(f"Schmid={float(self._schmid_result.schmid_map[row, col]):.3f}")
        lines.append(" | ".join(extras))

        if gid is not None and self._grain_result is not None:
            gidx = gid - 1
            if 0 <= gidx < self._grain_result.n_grains:
                ecd = float(self._grain_result.grain_ecd_um[gidx])
                gos = float(self._grain_result.grain_gos[gidx])
                lines.append(f"所属晶粒 #{gid} | ECD={ecd:.2f} µm | GOS={gos:.2f}°")

        self.lbl_inspector.setText("\n".join(lines))

    def _on_grain_selected(self, grain_id: int) -> None:
        ds = self._dataset
        gr = self._grain_result
        if ds is None or gr is None or grain_id <= 0 or grain_id > gr.n_grains:
            return
        idx = grain_id - 1
        cy, cx = gr.grain_centroid_yx[idx]
        r = int(np.clip(round(cy), 0, ds.ny - 1))
        c = int(np.clip(round(cx), 0, ds.nx - 1))
        self.map_canvas.set_crosshair(r, c, grain_id=grain_id)

        pid = int(gr.grain_phase[idx])
        pinfo = ds.phases.get(pid)
        pname = pinfo.name if pinfo else f"Phase {pid}"
        csys = pinfo.crystal_system if pinfo else "cubic"
        abc = (pinfo.a, pinfo.b, pinfo.c) if pinfo else (3.6, 3.6, 3.6)
        pcolor = pinfo.color if pinfo else (56, 189, 248)
        euler = tuple(float(v) for v in gr.grain_mean_euler[idx])

        miller_txt = ""
        try:
            from opencrystal.core.crystallography import euler_to_hkl_uvw

            hkl, uvw = euler_to_hkl_uvw(euler)
            miller_txt = f"({hkl[0]} {hkl[1]} {hkl[2]})[{uvw[0]} {uvw[1]} {uvw[2]}]"
        except Exception:
            pass

        self.crystal3d.set_orientation(
            euler_deg=euler,
            crystal_system=csys,
            lattice_abc=abc,
            phase_name=f"晶粒 #{grain_id} ({pname})",
            miller_text=miller_txt,
            accent_rgb=pcolor,
        )
        self.lbl_inspector.setText(
            f"晶粒 #{grain_id} ({pname}) | 面积={float(gr.grain_area_um2[idx]):.1f} µm² | "
            f"ECD={float(gr.grain_ecd_um[idx]):.2f} µm\n"
            f"平均欧拉角: ({euler[0]:.1f}°, {euler[1]:.1f}°, {euler[2]:.1f}°) | {miller_txt}\n"
            f"长宽比={float(gr.grain_aspect_ratio[idx]):.2f} | GOS={float(gr.grain_gos[idx]):.2f}°"
        )

    def draw_line_profile(self, x0: float, y0: float, x1: float, y1: float) -> dict[str, Any] | None:
        """Compute and display a misorientation + BC line profile between (x0, y0) and (x1, y1)."""
        if self._dataset is None:
            return None
        from opencrystal.core.texture import compute_line_profile

        data = compute_line_profile(self._dataset, (x0, y0), (x1, y1))
        self.map_canvas.set_line_overlay(x0, y0, x1, y1)
        self.plots_panel.set_line_profile(data)
        self.plots_panel.tabs.setCurrentIndex(2)  # Switch to Line Profile tab
        self.lbl_status_msg.setText(
            f"线扫完成: ({x0:.0f},{y0:.0f}) → ({x1:.0f},{y1:.0f}), 长度 {float(data['distance_um'][-1]):.2f} µm"
        )
        return data

    def _on_roi_selected(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if self._dataset is None:
            return
        ans = QMessageBox.question(
            self,
            "确认裁剪 ROI",
            f"是否将数据集裁剪为区域 X=[{x0}, {x1}), Y=[{y0}, {y1})（尺寸 {x1 - x0}×{y1 - y0} 像素）？\n"
            "此操作支持“撤销 (Ctrl+Z)”。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            self.map_canvas.render()
            return
        from opencrystal.core.cleanup import crop_roi

        cropped = crop_roi(self._dataset, x0, y0, x1, y1)
        self.map_canvas.set_tool_mode("inspect")
        self.load_dataset(cropped, push_undo=True, sync=False, reset_view=True)

    # ------------------------------------------------------------------
    # Texture Calculations (Async + Sync helper)
    # ------------------------------------------------------------------
    def _compute_texture_bundle(
        self,
        ds: EBSDDataset,
        phase_id: int | None,
        projection: str,
        half_width_deg: float,
    ) -> dict[str, Any]:
        from opencrystal.core.texture import (
            compute_inverse_pole_figure,
            compute_odf_sections,
            compute_pole_figure,
        )

        pid = phase_id if phase_id is not None else ds.dominant_phase_id()
        pinfo = ds.phases.get(pid)
        csys = pinfo.crystal_system if pinfo is not None else "cubic"

        if csys in ("hexagonal", "trigonal"):
            hkls = [(0, 0, 1), (1, 0, 0), (1, 1, 0)]
            phi2_secs = (0.0, 30.0)
        else:
            hkls = [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
            phi2_secs = (0.0, 45.0, 65.0)

        pf_list = [
            compute_pole_figure(
                ds,
                hkl=hkl,
                phase_id=pid,
                projection=projection,
                grid_res=76,
                half_width_deg=half_width_deg,
            )
            for hkl in hkls
        ]
        ipf_list = [
            compute_inverse_pole_figure(
                ds,
                ref_dir=rdir,
                phase_id=pid,
                grid_res=68,
                half_width_deg=half_width_deg,
            )
            for rdir in ("X", "Y", "Z")
        ]
        odf = compute_odf_sections(
            ds,
            phi2_sections=phi2_secs,
            phase_id=pid,
            step_deg=5.0,
            half_width_deg=half_width_deg,
        )
        return {"pf": pf_list, "ipf": ipf_list, "odf": odf}

    def compute_texture_sync(
        self,
        phase_id: int | None = None,
        projection: str = "equal_area",
        half_width_deg: float = 8.0,
        submode: str | None = None,
    ) -> dict[str, Any] | None:
        """Compute PF, IPF, and ODF synchronously and render immediately (ideal for tests/scripts)."""
        if self._dataset is None:
            return None
        bundle = self._compute_texture_bundle(self._dataset, phase_id, projection, half_width_deg)
        self.plots_panel.set_texture_results(
            pf_results=bundle["pf"],
            ipf_results=bundle["ipf"],
            odf_result=bundle["odf"],
        )
        if submode is not None:
            self.plots_panel.set_texture_submode(submode)
        self.plots_panel.tabs.setCurrentIndex(1)
        return bundle

    def _on_texture_requested(self, params: dict[str, Any]) -> None:
        if self._dataset is None:
            QMessageBox.information(self, "提示", "请先加载 EBSD 数据集。")
            return
        self._texture_gen += 1
        gen = self._texture_gen
        ds = self._dataset

        def _done(bundle: dict[str, Any]) -> None:
            if gen != self._texture_gen:
                return
            self.plots_panel.set_texture_results(
                pf_results=bundle["pf"],
                ipf_results=bundle["ipf"],
                odf_result=bundle["odf"],
            )
            self.lbl_status_msg.setText("织构计算完成 (PF / IPF / ODF)")

        self._launch_worker(
            self._compute_texture_bundle,
            _done,
            "正在计算极图 (PF)、反极图 (IPF) 与 ODF 截面...",
            ds,
            params.get("phase_id"),
            str(params.get("projection", "equal_area")),
            float(params.get("half_width_deg", 8.0)),
        )

    def _on_trigger_texture(self) -> None:
        self.plots_panel.tabs.setCurrentIndex(1)
        self._on_texture_requested(self.plots_panel.get_texture_params())

    # ------------------------------------------------------------------
    # Partial Recomputations
    # ------------------------------------------------------------------
    def _on_recompute_all(self) -> None:
        if self._dataset is None:
            return
        self.load_dataset(self._dataset, push_undo=False, sync=False, reset_view=False)

    def _on_recompute_strain(self) -> None:
        if self._dataset is None:
            return
        ds = self._dataset
        kam_k = int(self.combo_kam_kernel.currentData() or 3)
        kam_max = float(self.spin_kam_max.value())
        perim = bool(self.chk_kam_perim.isChecked())
        alpha = float(self.spin_gnd_alpha.value())

        def _job() -> tuple[np.ndarray, np.ndarray]:
            from opencrystal.core.strain import compute_gnd, compute_kam

            k = compute_kam(ds, kernel_size=kam_k, max_angle_deg=kam_max, perimeter_only=perim)
            g = compute_gnd(ds, kam_deg=k, kernel_size=kam_k, max_angle_deg=kam_max, alpha=alpha)
            return k, g

        def _done(res: tuple[np.ndarray, np.ndarray]) -> None:
            self._kam_map, self._gnd_map = res
            self.map_canvas.set_analysis_data(kam_map=self._kam_map, gnd_map=self._gnd_map)
            self.plots_panel.set_analysis_results(kam_map=self._kam_map, gnd_map=self._gnd_map)
            self.map_canvas.render()
            self.lbl_status_msg.setText(f"KAM ({kam_k}×{kam_k}) 与 GND 更新完成")

        self._launch_worker(_job, _done, "正在重新计算 KAM 与 GND 位错密度...")

    def _on_recompute_schmid(self) -> None:
        if self._dataset is None:
            return
        ds = self._dataset
        slip = str(self.combo_slip.currentData() or "FCC {111}<110>")
        ld = self.combo_load_dir.currentData() or (1.0, 0.0, 0.0)

        def _job() -> Any:
            from opencrystal.core.mechanics import compute_schmid_factor

            return compute_schmid_factor(ds, loading_dir=ld, slip_family=slip)

        def _done(res: Any) -> None:
            self._schmid_result = res
            self.map_canvas.set_analysis_data(schmid_result=res)
            self.plots_panel.set_analysis_results(schmid_result=res)
            self.set_map_mode("Schmid")
            self.lbl_status_msg.setText(f"施密特因子计算完成 — 平均 m = {res.mean_schmid:.3f}")

        self._launch_worker(_job, _done, f"正在计算 {slip} 施密特因子...")

    # ------------------------------------------------------------------
    # Undo / Redo & Dialog Actions
    # ------------------------------------------------------------------
    def _update_undo_redo_actions(self) -> None:
        self.act_undo.setEnabled(len(self._undo_stack) > 0)
        self.act_redo.setEnabled(len(self._redo_stack) > 0)

    def undo(self) -> None:
        if not self._undo_stack or self._dataset is None:
            return
        self._redo_stack.append(self._dataset.copy())
        prev_ds = self._undo_stack.pop()
        self._update_undo_redo_actions()
        self.load_dataset(prev_ds, push_undo=False, sync=False, reset_view=True)
        self.lbl_status_msg.setText("已撤销上一步数据修改")

    def redo(self) -> None:
        if not self._redo_stack or self._dataset is None:
            return
        self._undo_stack.append(self._dataset.copy())
        next_ds = self._redo_stack.pop()
        self._update_undo_redo_actions()
        self.load_dataset(next_ds, push_undo=False, sync=False, reset_view=True)
        self.lbl_status_msg.setText("已重做数据修改")

    def _on_open_ctf(self) -> None:
        start_dir = str(Path(self._dataset.file_path).parent) if (self._dataset and self._dataset.file_path) else str(Path.cwd())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开 AZtec .ctf 文件",
            start_dir,
            "AZtec EBSD 文件 (*.ctf *.CTF);;所有文件 (*)",
        )
        if path:
            self.load_ctf(path, sync=False)

    def _on_generate_demo(self) -> None:
        dlg = SampleGeneratorDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        params = dlg.get_params()

        def _gen() -> EBSDDataset:
            from opencrystal.core.synthetic import generate_synthetic_ctf

            return generate_synthetic_ctf(**params)

        def _done(ds: EBSDDataset) -> None:
            self.load_dataset(ds, push_undo=True, sync=False, reset_view=True)

        self._launch_worker(_gen, _done, f"正在生成仿真数据集 ({params['kind']})...")

    def _on_cleanup_dialog(self) -> None:
        if self._dataset is None:
            QMessageBox.information(self, "提示", "请先加载 EBSD 数据集。")
            return
        dlg = CleanUpDialog(self._dataset, self)
        if dlg.exec() == dlg.DialogCode.Accepted and dlg.cleaned_dataset is not None:
            self.load_dataset(dlg.cleaned_dataset, push_undo=True, sync=False, reset_view=False)
            self.lbl_status_msg.setText(f"数据清理已应用: {dlg.summary_text}")

    def _on_rotate_dialog(self) -> None:
        if self._dataset is None:
            QMessageBox.information(self, "提示", "请先加载 EBSD 数据集。")
            return
        dlg = OrientationRotateDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        axis, angle = dlg.get_params()
        from opencrystal.core.cleanup import rotate_orientations

        rotated = rotate_orientations(self._dataset, axis=axis, angle_deg=angle)
        self.load_dataset(rotated, push_undo=True, sync=False, reset_view=False)
        self.lbl_status_msg.setText(f"已绕样品 {axis} 轴旋转取向 {angle:+.1f}°")

    def _on_export_ctf(self) -> None:
        if self._dataset is None:
            QMessageBox.information(self, "提示", "尚无可导出的数据集。")
            return
        default_name = f"{self._dataset.project or 'opencrystal'}_cleaned.ctf"
        path, _ = QFileDialog.getSaveFileName(self, "导出 .ctf 文件", default_name, "AZtec CTF (*.ctf)")
        if not path:
            return
        try:
            write_ctf(self._dataset, path)
            self.lbl_status_msg.setText(f"已导出 .ctf 至 {path}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", f"保存 .ctf 文件失败：\n{exc}")

    def _on_export_figure(self) -> None:
        if self._dataset is None:
            QMessageBox.information(self, "提示", "尚无可导出的地图。")
            return
        mode = str(self.combo_map_mode.currentData() or "IPF-Z")
        default_name = f"{self._dataset.project or 'ebsd'}_{mode}.png"
        dlg = ExportFigureDialog(
            default_dir=str(Path.cwd()),
            default_name=default_name,
            default_title=f"{self._dataset.project} — {mode}",
            parent=self,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        opts = dlg.get_options()
        if not opts["path"]:
            return
        try:
            self.map_canvas.export_figure(
                opts["path"],
                dpi=opts["dpi"],
                include_title=opts["include_title"],
                include_scalebar=opts["include_scalebar"],
                include_triad=opts["include_triad"],
                include_key=opts["include_key"],
                include_overlays=opts["include_overlays"],
                title_text=opts["title_text"],
            )
            self.lbl_status_msg.setText(f"高清图像已导出至 {opts['path']} ({opts['dpi']} DPI)")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", f"导出图像失败：\n{exc}")

    def _on_export_report_csv(self) -> None:
        if self._dataset is None:
            QMessageBox.information(self, "提示", "尚无可导出的统计报告。")
            return
        default_name = f"{self._dataset.project or 'ebsd'}_report.csv"
        path, _ = QFileDialog.getSaveFileName(self, "导出 EBSD 综合统计报告 (CSV)", default_name, "CSV 文件 (*.csv)")
        if not path:
            return
        ds = self._dataset
        try:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["Category", "Metric", "Value", "Unit"])
                w.writerow(["Dataset", "Project", ds.project, ""])
                w.writerow(["Dataset", "Grid_Nx", ds.nx, "px"])
                w.writerow(["Dataset", "Grid_Ny", ds.ny, "px"])
                w.writerow(["Dataset", "Step_X", f"{ds.x_step:.4f}", "um"])
                w.writerow(["Dataset", "Step_Y", f"{ds.y_step:.4f}", "um"])
                w.writerow(["Dataset", "Indexing_Rate", f"{ds.indexing_rate * 100:.2f}", "%"])

                for pid, frac in ds.phase_fractions(of_indexed=False).items():
                    label = "Zero_Solution" if pid == 0 else ds.phases[pid].name
                    w.writerow(["Phase", label, f"{frac * 100:.3f}", "%"])

                if self._grain_result is not None:
                    gs = self._grain_result.summary_stats()
                    w.writerow(["Grains", "Count", gs["n_grains"], ""])
                    w.writerow(["Grains", "Mean_ECD", f"{gs['mean_ecd_um']:.4f}", "um"])
                    w.writerow(["Grains", "Area_Weighted_ECD", f"{gs['area_weighted_ecd_um']:.4f}", "um"])
                    w.writerow(["Grains", "Median_ECD", f"{gs['median_ecd_um']:.4f}", "um"])
                    w.writerow(["Grains", "ASTM_G", f"{gs['astm_g']:.3f}", ""])
                    w.writerow(["Grains", "Mean_Aspect_Ratio", f"{gs['mean_aspect_ratio']:.3f}", ""])
                    w.writerow(["Grains", "Mean_GOS", f"{gs['mean_gos_deg']:.3f}", "deg"])

                if self._boundary_result is not None:
                    bs = self._boundary_result.summary_stats()
                    w.writerow(["Boundaries", "LAGB_Length", f"{bs.get('lagb_length_um', 0.0):.2f}", "um"])
                    w.writerow(["Boundaries", "LAGB_Percent", f"{bs.get('lagb_pct', 0.0):.2f}", "%"])
                    w.writerow(["Boundaries", "HAGB_Length", f"{bs.get('hagb_length_um', 0.0):.2f}", "um"])
                    w.writerow(["Boundaries", "HAGB_Percent", f"{bs.get('hagb_pct', 0.0):.2f}", "%"])
                    w.writerow(["Boundaries", "Phase_Boundary_Length", f"{bs.get('phase_boundary_length_um', 0.0):.2f}", "um"])
                    for sig, cdict in bs.get("csl", {}).items():
                        w.writerow(["CSL", f"Sigma{sig}_Length", f"{cdict.get('length_um', 0.0):.2f}", "um"])
                        w.writerow(["CSL", f"Sigma{sig}_Pct_of_HAGB", f"{cdict.get('pct_of_hagb', 0.0):.2f}", "%"])

                if self._rex_result is not None:
                    for k, v in self._rex_result.fractions.items():
                        w.writerow(["Recrystallization", k, f"{v * 100:.2f}", "%"])

                if self._kam_map is not None:
                    fin = self._kam_map[np.isfinite(self._kam_map)]
                    if fin.size:
                        w.writerow(["Strain", "Mean_KAM", f"{float(np.mean(fin)):.4f}", "deg"])

                if self._gnd_map is not None:
                    fin = self._gnd_map[np.isfinite(self._gnd_map) & (self._gnd_map > 0)]
                    if fin.size:
                        w.writerow(["Strain", "Mean_GND", f"{float(np.mean(fin)):.4e}", "m^-2"])

                if self._schmid_result is not None:
                    w.writerow(["Mechanics", "Slip_System", self._schmid_result.system_name, ""])
                    w.writerow(["Mechanics", "Mean_Schmid_Factor", f"{self._schmid_result.mean_schmid:.4f}", ""])

            self.lbl_status_msg.setText(f"统计报告已导出至 {path}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", f"保存统计报告失败：\n{exc}")

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            f"关于 {__app_name__}",
            f"<h3>{__app_name__} v{__version__}</h3>"
            "<p>面向材料科学与冶金工程的开源桌面 EBSD (.ctf) 显微组织分析平台。</p>"
            "<ul>"
            "<li>原生支持 Oxford Instruments / AZtec .ctf 格式读写与多相分析</li>"
            "<li>向量化晶粒重构、GROD/GOS、精确立方 CSL (Σ3–Σ27) 晶界识别</li>"
            "<li>KAM / Kubin-Mortensen GND 位错密度 / 再结晶分析 / 施密特因子</li>"
            "<li>极图 (PF)、反极图 (IPF)、Bunge ODF 截面、Mackenzie 曲线与 3D 晶胞可视化</li>"
            "</ul>",
        )
