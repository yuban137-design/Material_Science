"""Interactive dialogs for Data Cleanup, Publication Export, Demo Generation, and Frame Rotation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from opencrystal.core.dataset import EBSDDataset


class CleanUpDialog(QDialog):
    """AZtecCrystal-style EBSD Data Cleaning Wizard with live preview."""

    def __init__(self, dataset: EBSDDataset, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("EBSD 数据清理向导 (Data Cleanup)")
        self.setMinimumWidth(480)
        self._source_dataset = dataset
        self._cleaned_dataset: EBSDDataset | None = None
        self._summary_lines: list[str] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "按 AZtecCrystal 标准流程执行非破坏性清理（支持撤销）。可先点击“预览效果”评估标定率提升。"
        )
        intro.setWordWrap(True)
        intro.setObjectName("MutedLabel")
        layout.addWidget(intro)

        # 1. MAD Filter
        mad_group = QGroupBox("1. MAD 质量阈值过滤")
        mad_lay = QHBoxLayout(mad_group)
        self.chk_mad = QCheckBox("移除 MAD 高于阈值的低质量点")
        self.chk_mad.setChecked(False)
        self.spin_mad = QDoubleSpinBox()
        self.spin_mad.setRange(0.2, 5.0)
        self.spin_mad.setSingleStep(0.1)
        self.spin_mad.setValue(1.5)
        self.spin_mad.setSuffix(" °")
        mad_lay.addWidget(self.chk_mad, 1)
        mad_lay.addWidget(QLabel("最大 MAD:"))
        mad_lay.addWidget(self.spin_mad)
        layout.addWidget(mad_group)

        # 2. Wild Spike Removal
        ws_group = QGroupBox("2. 孤立噪点剔除 (Wild Spike Removal)")
        ws_lay = QGridLayout(ws_group)
        self.chk_wild_spike = QCheckBox("启用孤立噪点剔除")
        self.chk_wild_spike.setChecked(True)
        self.spin_ws_angle = QDoubleSpinBox()
        self.spin_ws_angle.setRange(2.0, 30.0)
        self.spin_ws_angle.setValue(10.0)
        self.spin_ws_angle.setSuffix(" °")
        self.spin_ws_neighbors = QSpinBox()
        self.spin_ws_neighbors.setRange(1, 4)
        self.spin_ws_neighbors.setValue(1)
        self.chk_ws_replace = QCheckBox("用邻域高 BC 像素直接替换（否则置为零解）")
        self.chk_ws_replace.setChecked(True)

        ws_lay.addWidget(self.chk_wild_spike, 0, 0, 1, 2)
        ws_lay.addWidget(QLabel("匹配取向差容差:"), 1, 0)
        ws_lay.addWidget(self.spin_ws_angle, 1, 1)
        ws_lay.addWidget(QLabel("最少匹配邻域数:"), 2, 0)
        ws_lay.addWidget(self.spin_ws_neighbors, 2, 1)
        ws_lay.addWidget(self.chk_ws_replace, 3, 0, 1, 2)
        layout.addWidget(ws_group)

        # 3. Zero-Solution Extrapolation
        zs_group = QGroupBox("3. 迭代零解外推 (Zero-Solution Extrapolation)")
        zs_lay = QVBoxLayout(zs_group)
        self.chk_extrap = QCheckBox("启用分级迭代零解外推")
        self.chk_extrap.setChecked(True)
        zs_lay.addWidget(self.chk_extrap)

        lvl_row = QHBoxLayout()
        lvl_row.addWidget(QLabel("邻域等级:"))
        self.chk_lvl8 = QCheckBox("8邻域")
        self.chk_lvl7 = QCheckBox("7邻域")
        self.chk_lvl6 = QCheckBox("6邻域")
        self.chk_lvl5 = QCheckBox("5邻域")
        for chk in (self.chk_lvl8, self.chk_lvl7, self.chk_lvl6, self.chk_lvl5):
            chk.setChecked(True)
            lvl_row.addWidget(chk)
        lvl_row.addStretch()
        zs_lay.addLayout(lvl_row)

        iter_row = QHBoxLayout()
        iter_row.addWidget(QLabel("每级最大迭代次数:"))
        self.spin_max_iter = QSpinBox()
        self.spin_max_iter.setRange(1, 30)
        self.spin_max_iter.setValue(10)
        iter_row.addWidget(self.spin_max_iter)
        iter_row.addStretch()
        zs_lay.addLayout(iter_row)
        layout.addWidget(zs_group)

        # Preview Panel
        prev_frame = QFrame()
        prev_frame.setObjectName("CardFrame")
        prev_lay = QVBoxLayout(prev_frame)
        prev_lay.setContentsMargins(10, 8, 10, 8)
        orig_rate = dataset.indexing_rate * 100.0
        orig_zeros = int((dataset.phase == 0).sum())
        self.lbl_preview = QLabel(
            f"当前标定率: {orig_rate:.2f}% （零解像素: {orig_zeros:,} / {dataset.n_pixels:,}）\n"
            "点击“预览清理效果”查看预计清理结果。"
        )
        self.lbl_preview.setWordWrap(True)
        prev_lay.addWidget(self.lbl_preview)
        layout.addWidget(prev_frame)

        # Action Buttons
        btn_row = QHBoxLayout()
        self.btn_preview = QPushButton("预览清理效果")
        self.btn_preview.clicked.connect(self._run_preview)
        btn_row.addWidget(self.btn_preview)
        btn_row.addStretch()

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_apply = QPushButton("应用清理")
        self.btn_apply.setObjectName("PrimaryButton")
        self.btn_apply.clicked.connect(self._accept_cleanup)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_apply)
        layout.addLayout(btn_row)

    def _selected_levels(self) -> tuple[int, ...]:
        levels: list[int] = []
        if self.chk_lvl8.isChecked():
            levels.append(8)
        if self.chk_lvl7.isChecked():
            levels.append(7)
        if self.chk_lvl6.isChecked():
            levels.append(6)
        if self.chk_lvl5.isChecked():
            levels.append(5)
        return tuple(levels)

    def _execute_pipeline(self) -> tuple[EBSDDataset, list[str]]:
        from opencrystal.core.cleanup import (
            extrapolate_zero_solutions,
            filter_by_mad,
            remove_wild_spikes,
        )

        ds = self._source_dataset.copy()
        notes: list[str] = []

        if self.chk_mad.isChecked():
            ds, n_mad = filter_by_mad(ds, max_mad=float(self.spin_mad.value()))
            notes.append(f"MAD>{self.spin_mad.value():.2f}° 过滤: {n_mad:,} 像素")

        if self.chk_wild_spike.isChecked():
            ds, n_ws = remove_wild_spikes(
                ds,
                angle_tol_deg=float(self.spin_ws_angle.value()),
                min_matching_neighbors=int(self.spin_ws_neighbors.value()),
                replace_with_neighbor=bool(self.chk_ws_replace.isChecked()),
            )
            notes.append(f"噪点剔除 (Wild Spike): {n_ws:,} 像素")

        if self.chk_extrap.isChecked():
            lvls = self._selected_levels()
            if lvls:
                ds, n_fill = extrapolate_zero_solutions(
                    ds,
                    levels=lvls,
                    max_iter_per_level=int(self.spin_max_iter.value()),
                )
                notes.append(f"零解外推 ({'→'.join(map(str, lvls))}): 填充 {n_fill:,} 像素")

        return ds, notes

    def _run_preview(self) -> None:
        try:
            ds, notes = self._execute_pipeline()
        except Exception as exc:
            QMessageBox.warning(self, "清理预览失败", f"执行数据清理时出错：\n{exc}")
            return
        self._cleaned_dataset = ds
        self._summary_lines = notes
        before = self._source_dataset.indexing_rate * 100.0
        after = ds.indexing_rate * 100.0
        delta = after - before
        detail = "；".join(notes) if notes else "未启用任何清理项"
        self.lbl_preview.setText(
            f"标定率变化: {before:.2f}% → {after:.2f}% ({delta:+.2f}%)\n"
            f"剩余零解: {int((ds.phase == 0).sum()):,} 像素\n"
            f"执行详情: {detail}"
        )

    def _accept_cleanup(self) -> None:
        try:
            ds, notes = self._execute_pipeline()
        except Exception as exc:
            QMessageBox.warning(self, "数据清理失败", f"执行数据清理时出错：\n{exc}")
            return
        self._cleaned_dataset = ds
        self._summary_lines = notes
        self.accept()

    @property
    def cleaned_dataset(self) -> EBSDDataset | None:
        return self._cleaned_dataset

    @property
    def summary_text(self) -> str:
        return "；".join(self._summary_lines)


class ExportFigureDialog(QDialog):
    """Publication-quality image export settings dialog."""

    def __init__(
        self,
        default_dir: str = "",
        default_name: str = "opencrystal_map.png",
        default_title: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("导出出版级高清图像 (Export Figure)")
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # Path row
        path_group = QGroupBox("输出文件")
        path_lay = QHBoxLayout(path_group)
        base = Path(default_dir) if default_dir else Path.cwd()
        self.edit_path = QLineEdit(str(base / default_name))
        btn_browse = QPushButton("浏览...")
        btn_browse.clicked.connect(self._browse)
        path_lay.addWidget(self.edit_path, 1)
        path_lay.addWidget(btn_browse)
        layout.addWidget(path_group)

        # Format & DPI
        opt_group = QGroupBox("图像参数与出版注释")
        form = QFormLayout(opt_group)

        self.combo_format = QComboBox()
        self.combo_format.addItems(["PNG (*.png)", "TIFF (*.tiff)", "SVG 矢量图 (*.svg)"])
        self.combo_format.currentIndexChanged.connect(self._sync_ext)

        self.combo_dpi = QComboBox()
        self.combo_dpi.addItems(["150 DPI (屏幕演示)", "300 DPI (期刊标准)", "600 DPI (超高精度)"])
        self.combo_dpi.setCurrentIndex(1)

        self.edit_title = QLineEdit(default_title)
        self.chk_title = QCheckBox("包含图像标题")
        self.chk_title.setChecked(bool(default_title))
        self.chk_scalebar = QCheckBox("包含比例尺 (Scale Bar)")
        self.chk_scalebar.setChecked(True)
        self.chk_triad = QCheckBox("包含样品坐标系 (RD/TD/ND)")
        self.chk_triad.setChecked(True)
        self.chk_key = QCheckBox("包含 IPF 色标 / 色条 / 图例")
        self.chk_key.setChecked(True)
        self.chk_overlays = QCheckBox("包含晶界与 CSL 叠加层")
        self.chk_overlays.setChecked(True)

        form.addRow("文件格式:", self.combo_format)
        form.addRow("分辨率:", self.combo_dpi)
        form.addRow("自定义标题:", self.edit_title)
        form.addRow("", self.chk_title)
        form.addRow("", self.chk_scalebar)
        form.addRow("", self.chk_triad)
        form.addRow("", self.chk_key)
        form.addRow("", self.chk_overlays)
        layout.addWidget(opt_group)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("导出图像")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("PrimaryButton")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _sync_ext(self) -> None:
        ext_map = {0: ".png", 1: ".tiff", 2: ".svg"}
        ext = ext_map.get(self.combo_format.currentIndex(), ".png")
        p = Path(self.edit_path.text().strip() or "opencrystal_map.png")
        self.edit_path.setText(str(p.with_suffix(ext)))

    def _browse(self) -> None:
        chosen, selected_filter = QFileDialog.getSaveFileName(
            self,
            "导出图像",
            self.edit_path.text(),
            "PNG 图像 (*.png);;TIFF 图像 (*.tiff *.tif);;SVG 矢量图 (*.svg)",
        )
        if chosen:
            self.edit_path.setText(chosen)
            if "TIFF" in selected_filter:
                self.combo_format.setCurrentIndex(1)
            elif "SVG" in selected_filter:
                self.combo_format.setCurrentIndex(2)
            else:
                self.combo_format.setCurrentIndex(0)

    def get_options(self) -> dict[str, Any]:
        dpi_map = {0: 150, 1: 300, 2: 600}
        return {
            "path": self.edit_path.text().strip(),
            "dpi": dpi_map.get(self.combo_dpi.currentIndex(), 300),
            "include_title": self.chk_title.isChecked(),
            "title_text": self.edit_title.text().strip(),
            "include_scalebar": self.chk_scalebar.isChecked(),
            "include_triad": self.chk_triad.isChecked(),
            "include_key": self.chk_key.isChecked(),
            "include_overlays": self.chk_overlays.isChecked(),
        }


class SampleGeneratorDialog(QDialog):
    """Dialog to synthesize realistic EBSD demo datasets."""

    PRESETS: list[tuple[str, str, str]] = [
        (
            "fcc_hea_twins",
            "FCC 高熵合金 + Σ3 退火孪晶 (CoCrFeMnNi)",
            "含约 38 个晶粒、清晰 Σ3 (60° <111>) 孪晶带、再结晶/亚结构/变形梯度、晶界 BC 衰减及约 3% 零解与少量噪点。",
        ),
        (
            "dual_phase_steel",
            "双相钢 — 奥氏体 (FCC) + 铁素体/马氏体 (BCC)",
            "约 55% BCC + 45% FCC 双相组织，FCC 相含退火孪晶，BCC 相具有显著局部取向差 (KAM/GND) 与相界。",
        ),
        (
            "textured_bcc_rolled",
            "轧制态 BCC 织构钢 (γ-纤维 + α-纤维)",
            "典型冷轧 BCC 强织构 ({111}//ND γ-纤维与 <110>//RD α-纤维)，适合极图 PF、反极图 IPF 与 φ₂=45° ODF 截面分析。",
        ),
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("生成仿真 EBSD 示例数据集")
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        preset_group = QGroupBox("选择显微组织预设")
        preset_lay = QVBoxLayout(preset_group)
        self.combo_preset = QComboBox()
        for _key, label, _desc in self.PRESETS:
            self.combo_preset.addItem(label)
        self.combo_preset.currentIndexChanged.connect(self._update_desc)
        self.lbl_desc = QLabel()
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setObjectName("MutedLabel")
        preset_lay.addWidget(self.combo_preset)
        preset_lay.addWidget(self.lbl_desc)
        layout.addWidget(preset_group)

        grid_group = QGroupBox("扫描网格参数")
        form = QFormLayout(grid_group)
        self.spin_nx = QSpinBox()
        self.spin_nx.setRange(60, 480)
        self.spin_nx.setSingleStep(20)
        self.spin_nx.setValue(220)

        self.spin_ny = QSpinBox()
        self.spin_ny.setRange(60, 400)
        self.spin_ny.setSingleStep(20)
        self.spin_ny.setValue(160)

        self.spin_step = QDoubleSpinBox()
        self.spin_step.setRange(0.05, 10.0)
        self.spin_step.setSingleStep(0.1)
        self.spin_step.setValue(0.5)
        self.spin_step.setSuffix(" µm")

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 99999)
        self.spin_seed.setValue(42)

        form.addRow("X 方向像素数 (nx):", self.spin_nx)
        form.addRow("Y 方向像素数 (ny):", self.spin_ny)
        form.addRow("扫描步长 (Step):", self.spin_step)
        form.addRow("随机种子 (Seed):", self.spin_seed)
        layout.addWidget(grid_group)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("生成数据集")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("PrimaryButton")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._update_desc(0)

    def _update_desc(self, idx: int) -> None:
        if 0 <= idx < len(self.PRESETS):
            self.lbl_desc.setText(self.PRESETS[idx][2])

    def get_params(self) -> dict[str, Any]:
        idx = max(0, self.combo_preset.currentIndex())
        return {
            "kind": self.PRESETS[idx][0],
            "nx": int(self.spin_nx.value()),
            "ny": int(self.spin_ny.value()),
            "step_um": float(self.spin_step.value()),
            "seed": int(self.spin_seed.value()),
        }


class OrientationRotateDialog(QDialog):
    """Rotate specimen Euler reference frame around X (RD), Y (TD), or Z (ND)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("样品坐标系取向旋转 (Rotate Euler Frame)")
        self.setMinimumWidth(360)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        hint = QLabel("对所有已标定像素的欧拉角施加样品坐标系刚体旋转（支持撤销）。")
        hint.setWordWrap(True)
        hint.setObjectName("MutedLabel")
        layout.addWidget(hint)

        form = QFormLayout()
        self.combo_axis = QComboBox()
        self.combo_axis.addItem("Z 轴 (ND)", "Z")
        self.combo_axis.addItem("X 轴 (RD)", "X")
        self.combo_axis.addItem("Y 轴 (TD)", "Y")

        self.spin_angle = QDoubleSpinBox()
        self.spin_angle.setRange(-180.0, 180.0)
        self.spin_angle.setSingleStep(15.0)
        self.spin_angle.setValue(90.0)
        self.spin_angle.setSuffix(" °")

        form.addRow("旋转轴:", self.combo_axis)
        form.addRow("旋转角度:", self.spin_angle)
        layout.addLayout(form)

        quick_row = QHBoxLayout()
        for ang in (-90.0, 90.0, 180.0):
            btn = QPushButton(f"{ang:+.0f}°")
            btn.clicked.connect(lambda _checked=False, a=ang: self.spin_angle.setValue(a))
            quick_row.addWidget(btn)
        layout.addLayout(quick_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("应用旋转")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("PrimaryButton")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_params(self) -> tuple[str, float]:
        return str(self.combo_axis.currentData()), float(self.spin_angle.value())
