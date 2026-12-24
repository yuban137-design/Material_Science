# OpenCrystal Python API 与批处理指南

> 本指南面向希望在 **Jupyter Notebook**、**Python 自动化脚本** 或 **无头（Headless）批处理流水线** 中调用 `opencrystal.core` 的材料科学与 EBSD 科研人员。
>
> **配套文档**：[软件使用说明书（USER_MANUAL.md）](USER_MANUAL.md) · [算法与晶体学原理手册（SCIENTIFIC_REFERENCE.md）](SCIENTIFIC_REFERENCE.md) · [项目主页（README.md）](../README.md)

---

## 目录

1. [快速入门与环境配置](#1-快速入门与环境配置)
2. [核心数据结构参考](#2-核心数据结构参考)
   - [2.1 `PhaseInfo` 与相常量](#21-phaseinfo-与相常量)
   - [2.2 `EBSDDataset` 数据容器](#22-ebsddataset-数据容器)
3. [分模块 API 速查表](#3-分模块-api-速查表)
   - [3.1 `ctf_io` 与 `synthetic`：读写与合成数据](#31-ctf_io-与-synthetic读写与合成数据)
   - [3.2 `crystallography`：晶体学变换、取向差与 IPF 着色](#32-crystallography晶体学变换取向差与-ipf-着色)
   - [3.3 `grains`：晶粒重构、GROD/GOS 与 CSL 晶界](#33-grains晶粒重构grodgos-与-csl-晶界)
   - [3.4 `strain`：KAM、GND 位错密度与再结晶分类](#34-strainkamgnd-位错密度与再结晶分类)
   - [3.5 `mechanics`：滑移系与 Schmid 因子](#35-mechanics滑移系与-schmid-因子)
   - [3.6 `texture`：Mackenzie、极图、反极图、ODF、线扫与 3D 晶胞](#36-texturemackenzie极图反极图odf线扫与-3d-晶胞)
   - [3.7 `cleanup`：数据清理、裁剪与坐标系旋转](#37-cleanup数据清理裁剪与坐标系旋转)
4. [完整可运行实战脚本示例](#4-完整可运行实战脚本示例)
   - [示例 1：单文件完整表征流水线](#示例-1单文件完整表征流水线)
   - [示例 2：批量处理多个 `.ctf` 文件并输出 CSV 统计总表](#示例-2批量处理多个-ctf-文件并输出-csv-统计总表)
   - [示例 3：无头脚本批量渲染 IPF-Z + Σ3、KAM、极图与 ODF](#示例-3无头脚本批量渲染-ipf-z--σ3kam极图与-odf)
   - [示例 4：多载荷方向 / 多滑移系 Schmid 批量对比与线扫剖面导出](#示例-4多载荷方向--多滑移系-schmid-批量对比与线扫剖面导出)
5. [与 GUI 模块及命令行的协同工作流](#5-与-gui-模块及命令行的协同工作流)

---

## 1. 快速入门与环境配置

`opencrystal.core` 仅依赖 `numpy` 与 `scipy`，完全独立于 PySide6 GUI，可在本地终端、Jupyter Notebook 或无图形界面的 Linux/macOS 计算节点上直接导入运行。

### 1.1 在项目环境中导入

在 `OpenCrystal` 项目根目录执行以下命令即可使用内置虚拟环境，或以可编辑模式安装到自己的 conda/venv 环境中：

```bash
# 方式 A：直接使用项目内置 .venv 运行脚本
./.venv/bin/python your_script.py

# 方式 B：将 OpenCrystal 安装为当前 Python 环境的可编辑包（便于在任意目录或 Jupyter 导入）
pip install -e .

# 方式 C：临时通过 PYTHONPATH 从任意目录运行
PYTHONPATH=. ./.venv/bin/python your_script.py
```

### 1.2 10 行快速上手

以下最小示例读取内置的 FCC 高熵合金示例数据 `sample_data/demo_fcc_hea_twins.ctf`，执行数据清理并输出关键显微组织指标：

```python
from opencrystal.core.ctf_io import read_ctf
from opencrystal.core.cleanup import remove_wild_spikes, extrapolate_zero_solutions
from opencrystal.core.grains import reconstruct_grains, analyze_boundaries

ds = read_ctf("sample_data/demo_fcc_hea_twins.ctf")
ds_clean, n_spikes = remove_wild_spikes(ds)
ds_clean, n_filled = extrapolate_zero_solutions(ds_clean)

grains = reconstruct_grains(ds_clean, threshold_deg=10.0, min_pixels=5)
bounds = analyze_boundaries(ds_clean, csl_sigmas=(3, 5, 7, 9, 11, 27))

g_stats = grains.summary_stats()
b_stats = bounds.summary_stats()
print(f"标定率: {ds.indexing_rate:.2%} -> {ds_clean.indexing_rate:.2%} (噪点 {n_spikes}, 外推 {n_filled})")
print(f"晶粒数: {g_stats['n_grains']}, 平均 ECD: {g_stats['mean_ecd_um']:.2f} µm, ASTM G: {g_stats['astm_g']:.2f}")
print(f"HAGB 占比: {b_stats['hagb_pct']:.1f}%, Σ3 占 HAGB: {b_stats['csl'][3]['pct_of_hagb']:.1f}%")
```

> **设计约定提示**：
> - **非破坏性原则**：`cleanup` 模块的所有函数均先调用 `dataset.copy()`，返回全新的 `EBSDDataset` 对象并追加 `history` 记录，**绝不会修改原始 `.ctf` 文件**。
> - **空间索引顺序**：所有 2D 图层数组形状均为 `(ny, nx)`，第 0 轴为行 `Y`（自上而下），第 1 轴为列 `X`（自左向右）。
> - **欧拉角约定**：统一采用 **Bunge ZXZ 被动变换** $g = R_z(\varphi_2) R_x(\Phi) R_z(\varphi_1)$（角度制 `deg`），满足 $\mathbf{v}_{\text{crystal}} = g \mathbf{v}_{\text{sample}}$。

---

## 2. 核心数据结构参考

模块：`opencrystal.core.dataset`

### 2.1 `PhaseInfo` 与相常量

模块级常量：
- `LAUE_GROUP_NAMES: dict[int, str]` — Laue 群编号 `1..11` 到标准名称的映射（如 `11: "Cubic High (m-3m)"`，`9: "Hexagonal High (6/mmm)"`）。
- `DEFAULT_PHASE_COLORS: list[tuple[int, int, int]]` — 8 种默认相图 RGB 配色。

`PhaseInfo` 数据类字段与属性：

| 成员名 | 类型 | 默认值 / 说明 |
| :--- | :--- | :--- |
| `phase_id` | `int` | 相编号（从 `1` 开始；`0` 保留给零解点 Zero Solution） |
| `name` | `str` | 相名称（如 `"CoCrFeMnNi-FCC"`、`"Fe-BCC"`） |
| `a`, `b`, `c` | `float` | 晶格常数（Å），默认 `3.60` |
| `alpha`, `beta`, `gamma` | `float` | 晶胞夹角（°），默认 `90.0` |
| `laue_group` | `int` | Laue 群编号 `1..11`，默认 `11`（Cubic `m-3m`） |
| `space_group` | `int` | 空间群编号，默认 `225`（`Fm-3m` FCC；`229` 为 `Im-3m` BCC） |
| `comment` | `str` | `.ctf` 表头相注释，默认 `""` |
| `color` | `tuple[int, int, int]` | 相图显示用 RGB 颜色，默认 `(66, 133, 244)` |
| `crystal_system` *(property)* | `str` | 由 `laue_group` 映射的晶系名：`"cubic"` / `"hexagonal"` / `"trigonal"` / `"tetragonal"` / `"orthorhombic"` / `"monoclinic"` / `"triclinic"` |
| `lattice_type_hint` *(property)* | `str` | 优先依据 `space_group`、再依据相名称推断 `"FCC"` / `"BCC"` / `"HCP"` 或大写晶系名 |
| `default_burgers_m` *(property)* | `float` | 自动估算 Burgers 矢量模长 $b$（单位：m）：FCC 为 $a/\sqrt{2}$，BCC 为 $a\sqrt{3}/2$，HCP 为 $a$ |
| `laue_name` *(property)* | `str` | 人类可读的 Laue 群描述（查 `LAUE_GROUP_NAMES`） |

### 2.2 `EBSDDataset` 数据容器

`EBSDDataset` 封装完整 2D 网格化 EBSD 扫描数据与元数据：

| 成员名 | 类型 / 形状 | 说明 |
| :--- | :--- | :--- |
| `nx`, `ny` | `int` | 网格列数（X 方向像素数）与行数（Y 方向像素数） |
| `x_step`, `y_step` | `float` | X、Y 方向扫描步长（µm） |
| `phases` | `dict[int, PhaseInfo]` | 相编号（`>= 1`）到 `PhaseInfo` 的字典 |
| `phase` | `ndarray (ny, nx)` `int16` | 相索引图（`0` 为零解点，`>= 1` 为对应相） |
| `euler1`, `euler2`, `euler3` | `ndarray (ny, nx)` `float32` | Bunge 欧拉角 $(\varphi_1, \Phi, \varphi_2)$（°） |
| `bc`, `bs`, `mad` | `ndarray (ny, nx)` `float32` | Band Contrast（0–255）、Band Slope、Mean Angular Deviation（°） |
| `bands`, `error` | `ndarray (ny, nx)` `int16` | 标定菊池带数与错误码 |
| `file_path`, `project`, `author`, `job_mode` | `str` | 来源路径、工程名、作者与扫描模式（默认 `"Grid"`） |
| `acq_euler` | `tuple[float, float, float]` | 采集欧拉角偏移，默认 `(0.0, 0.0, 0.0)` |
| `extra_header`, `raw_header_lines`, `history` | `dict` / `list[str]` | 表头附加键值、原始表头行与处理操作历史日志 |
| `shape` *(property)* | `tuple[int, int]` | 返回 `(ny, nx)` |
| `n_pixels` *(property)* | `int` | 总像素数 `nx * ny` |
| `width_um`, `height_um` *(property)* | `float` | 物理视场宽 `nx * x_step` 与高 `ny * y_step`（µm） |
| `indexed_mask` *(property)* | `ndarray (ny, nx)` `bool` | 已标定像素掩码 `phase > 0` |
| `indexing_rate`, `zero_solution_fraction` *(property)* | `float` | 标定率与零解点比例（`0.0..1.0`） |
| `euler_array` *(property)* | `ndarray (ny, nx, 3)` `float32` | 堆叠后的三维欧拉角数组 |
| `phase_fractions(of_indexed: bool = False)` | `dict[int, float]` | 各相面积分数；`of_indexed=False` 时含键 `0`（零解点） |
| `dominant_phase_id()` | `int` | 像素数最多的已标定相 ID（`>= 1`） |
| `copy()` | `EBSDDataset` | 深拷贝数据集（用于撤销栈与非破坏性处理） |

---

## 3. 分模块 API 速查表

### 3.1 `ctf_io` 与 `synthetic`：读写与合成数据

| 函数签名 | 参数与默认值说明 | 返回值 |
| :--- | :--- | :--- |
| `opencrystal.core.ctf_io.read_ctf(file_path: str \| Path)` | 解析 AZtec / HKL Channel 5 `.ctf` 文件；自动兼容 Tab/空格分隔、欧式逗号小数（如 `3,590;3,590;3,590`）、多相表头与非标准列顺序 | `EBSDDataset` |
| `opencrystal.core.ctf_io.write_ctf(dataset: EBSDDataset, file_path: str \| Path)` | 将数据集（含全部相表头与 11 列标准数据）导出为标准 `.ctf` 文件，自动创建父目录 | `Path`（写入后的文件路径） |
| `opencrystal.core.synthetic.generate_synthetic_ctf(kind: str = "fcc_hea_twins", nx: int = 220, ny: int = 160, step_um: float = 0.5, seed: int = 42)` | 生成逼真合成 EBSD 数据集（`nx, ny >= 8`，`step_um > 0`），支持 3 种预设：<br>• `"fcc_hea_twins"`：CoCrFeMnNi FCC 高熵合金（含 Σ3/Σ9 退火孪晶、Rex/Sub/Def 混合晶粒、3% 零解点、0.4% 孤立噪点）<br>• `"dual_phase_steel"`：双相钢（~55% Fe-BCC + ~45% Fe-FCC 含孪晶）<br>• `"textured_bcc_rolled"`：冷轧 BCC 钢（拉长晶粒、γ-fiber `{111}//ND` + α-fiber `<110>//RD`） | `EBSDDataset` |

---

### 3.2 `crystallography`：晶体学变换、取向差与 IPF 着色

模块：`opencrystal.core.crystallography`（所有变换函数均支持任意前置广播维度 `(...)`）

| 函数签名 | 说明 | 返回值 |
| :--- | :--- | :--- |
| `euler_to_rotmat(euler_deg: np.ndarray)` | Bunge ZXZ 欧拉角 `(..., 3)`（°）→ 被动旋转矩阵 | `ndarray (..., 3, 3)` `float64` |
| `rotmat_to_euler(R: np.ndarray)` | 被动旋转矩阵 `(..., 3, 3)` → 欧拉角（$\varphi_1 \in [0,360)$, $\Phi \in [0,180]$, $\varphi_2 \in [0,360)$），平滑处理万向锁 | `ndarray (..., 3)` `float64` |
| `euler_to_quat(euler_deg: np.ndarray)` | 欧拉角 `(..., 3)`（°）→ 标量优先单位四元数 `(w, x, y, z)` | `ndarray (..., 4)` `float64` |
| `quat_to_rotmat(q: np.ndarray)` | 单位四元数 `(..., 4)` → 旋转矩阵（与 `euler_to_rotmat` 精确一致） | `ndarray (..., 3, 3)` `float64` |
| `rotmat_to_quat(R: np.ndarray)` | Shepperd 向量化稳定算法：旋转矩阵 → 规范单位四元数 | `ndarray (..., 4)` `float64` |
| `quat_to_euler(q: np.ndarray)` | 单位四元数 `(..., 4)` → Bunge 欧拉角（°） | `ndarray (..., 3)` `float64` |
| `quat_mul(q1: np.ndarray, q2: np.ndarray)` | 哈密顿四元数乘法，满足 $R(q_1 q_2) = R(q_1) R(q_2)$ | `ndarray (..., 4)` `float64` |
| `quat_conj(q: np.ndarray)` | 四元数共轭 `(w, -x, -y, -z)`（单位四元数之逆） | `ndarray (..., 4)` `float64` |
| `get_symmetry_quats(laue_group: int)` | 返回 Laue 群 `1..11` 的真点群对称四元数（操作数：`1, 2, 4, 4, 8, 3, 6, 6, 12, 12, 24`） | `ndarray (N_sym, 4)` `float64` |
| `disorientation_angle(q1, q2, laue_group: int = 11)` | 最小取向差角（°）；`laue_group=11` 采用 Grimmer (1974) 快速解析公式，其余群向量化遍历 | `ndarray (...)` `float64` |
| `disorientation_axis_angle(q1, q2, laue_group: int = 11)` | 取向差角（°）及约简至晶体基本区（立方 $x \ge y \ge z \ge 0$）的单位转轴 | `(angle_deg, axis_fz)` |
| `mean_quaternion(quats: np.ndarray, laue_group: int = 11)` | 对称对齐的 Markley 特征向量平均单位四元数 | `ndarray (4,)` `float64` |
| `ipf_color_map(euler_deg, phase, phases, ref_dir: str \| np.ndarray = "Z")` | 生成 AZtecCrystal/TSL 风格 IPF RGB 彩色图；`ref_dir` 支持 `"X"/"Y"/"Z"/"RD"/"TD"/"ND"` 或三维向量；`phase==0` 输出黑色 `(0,0,0)` | `ndarray (..., 3)` `uint8` |
| `render_ipf_key(crystal_system: str = "cubic", size: int = 256)` | 渲染透明背景的反极图三角色键 RGBA 图像及顶点像素坐标元数据 | `(rgba (H,W,4) uint8, metadata dict)`<br>`metadata` 键：`'crystal_system'`, `'width'`, `'height'`, `'vertices'` (`[(x, y, label), ...]`) |
| `crystal_direction_to_miller(vec: np.ndarray, max_index: int = 6)` | 将晶体方向向量近似为最简低指数密勒三元组 `(h, k, l)` | `tuple[int, int, int]` |
| `euler_to_hkl_uvw(euler_deg: tuple[float, float, float])` | 由单个 Bunge 欧拉角计算近似 `((h,k,l) // ND, (u,v,w) // RD)` | `tuple[tuple[int,int,int], tuple[int,int,int]]` |

---

### 3.3 `grains`：晶粒重构、GROD/GOS 与 CSL 晶界

模块：`opencrystal.core.grains`

- **常量 `CSL_DEFINITIONS: dict[int, list[dict[str, Any]]]`**：覆盖立方 CSL `Σ3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 27, 29`（含 `a/b` 变体），每条记录包含 `{"label", "angle_deg", "axis"}`。

#### 函数 `reconstruct_grains` 与 `GrainResult`

```python
reconstruct_grains(
    dataset: EBSDDataset,
    threshold_deg: float = 10.0,
    min_pixels: int = 5,
    connectivity: int = 4,   # 4 或 8 邻域
) -> GrainResult
```

`GrainResult` 字段与方法（晶粒 ID `1..n_grains` 按面积降序排列，`0` 表示未标定或低于 `min_pixels`）：

| 成员 | 类型 / 形状 | 说明 |
| :--- | :--- | :--- |
| `grain_id_map` | `ndarray (ny, nx)` `int32` | 像素级晶粒编号图（`0` 为背景，`1..N` 为晶粒 ID） |
| `grain_ids`, `grain_phase`, `grain_area_px` | `(N,)` `int32/int16/int32` | 晶粒 ID、所属相 ID、像素面积 |
| `grain_area_um2`, `grain_ecd_um`, `grain_aspect_ratio` | `(N,)` `float64` | 物理面积（µm²）、等效圆直径 $2\sqrt{A/\pi}$（µm）、PCA 长宽比（$\ge 1.0$） |
| `grain_centroid_yx` | `(N, 2)` `float64` | 各晶粒质心像素坐标 `(row, col)` |
| `grain_mean_quat`, `grain_mean_euler` | `(N, 4)` `float64` / `(N, 3)` `float32` | Markley 对称平均四元数与平均 Bunge 欧拉角（°） |
| `grain_gos` | `(N,)` `float32` | 晶粒平均取向差散布 GOS（°） |
| `grod_map`, `gos_map` | `(ny, nx)` `float32` | 像素级 GROD 与 GOS 图（`grain_id == 0` 处为 `NaN`） |
| `n_grains`, `threshold_deg`, `min_pixels` | `int` / `float` / `int` | 有效晶粒总数与重构参数 |
| `unique_grain_rgb(seed: int = 42)` | `(ny, nx, 3)` `uint8` | 高对比度随机晶粒染色图（`0` 为黑色） |
| `summary_stats()` | `dict[str, float \| int]` | 键：`'n_grains'`, `'mean_ecd_um'`, `'area_weighted_ecd_um'`, `'median_ecd_um'`, `'astm_g'`, `'mean_aspect_ratio'`, `'mean_gos_deg'` |

#### 函数 `analyze_boundaries` 与 `BoundaryResult`

```python
analyze_boundaries(
    dataset: EBSDDataset,
    csl_sigmas: tuple[int, ...] = (3, 5, 7, 9, 11, 27),
    brandon_factor: float = 1.0,
    min_angle_deg: float = 2.0,
) -> BoundaryResult
```

`BoundaryResult` 字段与方法（`h_*` 形状 `(ny-1, nx)` 对应上下像素间水平边；`v_*` 形状 `(ny, nx-1)` 对应左右像素间垂直边）：

| 成员 | 类型 / 说明 |
| :--- | :--- |
| `h_angle`, `v_angle` | `float32` 同相相邻像素取向差角（°），零解点或异相处为 `NaN` |
| `h_phase_boundary`, `v_phase_boundary` | `bool` 相界掩码（两侧均已标定且相 ID 不同） |
| `h_csl`, `v_csl` | `int16` 匹配到的立方 CSL $\Sigma$ 值（无匹配为 `0`），采用精确双陪集 + Brandon 判据 $15^\circ/\sqrt{\Sigma}\cdot\text{brandon\_factor}$ |
| `x_step`, `y_step`, `csl_sigmas` | 像素物理步长（µm）与检测的 $\Sigma$ 元组 |
| `get_segments(min_angle=None, max_angle=None, csl_sigma=None, phase_boundary=False)` | 返回 `float32 (M, 2, 2)` 线段数组 `((x0, y0), (x1, y1))`，坐标严格对齐 Matplotlib `imshow` 像素边界（`-0.5 .. n-0.5`），可直接传给 `LineCollection` |
| `summary_stats(lagb_min: float = 2.0, hagb_min: float = 15.0)` | 返回字典，键：`'lagb_min_deg'`, `'hagb_min_deg'`, `'total_length_um'`, `'total_gb_length_um'`, `'lagb_length_um'`, `'lagb_pct'`, `'hagb_length_um'`, `'hagb_pct'`, `'phase_boundary_length_um'`, `'phase_boundary_pct'`, `'csl'`（嵌套字典 `{sigma: {'length_um', 'pct_of_hagb', 'pct_of_total_gb'}}`） |

---

### 3.4 `strain`：KAM、GND 位错密度与再结晶分类

模块：`opencrystal.core.strain`

| 函数签名 | 参数与说明 | 返回值 |
| :--- | :--- | :--- |
| `compute_kam(dataset: EBSDDataset, kernel_size: int = 3, max_angle_deg: float = 5.0, perimeter_only: bool = False)` | 核平均取向差（°）；`kernel_size` 为奇数 `3 / 5 / 7`（1–3 阶邻域）；`perimeter_only=True` 时仅计最外圈像素 | `ndarray (ny, nx)` `float32`（未标定或无有效邻居为 `NaN`） |
| `compute_gnd(dataset: EBSDDataset, kam_deg: np.ndarray \| None = None, kernel_size: int = 3, max_angle_deg: float = 5.0, alpha: float = 2.0, burgers_m: float \| None = None)` | Kubin–Mortensen 几何必需位错密度 $\rho_{\text{GND}} = \alpha\theta/(u b)$（单位 $\text{m}^{-2}$）；可复用已算 `kam_deg`；`burgers_m=None` 时按各相 `default_burgers_m` 自动取值 | `ndarray (ny, nx)` `float64`（单位 $\text{m}^{-2}$，无效处为 `NaN`） |
| `compute_recrystallization(dataset: EBSDDataset, grain_result: GrainResult, rex_threshold: float = 1.5, def_threshold: float = 5.0)` | 基于晶粒 `gos_map` 进行三分法分类：`< rex_threshold` 为再结晶，`[rex_threshold, def_threshold)` 为亚结构，`>= def_threshold` 为变形 | `RexResult` |

`RexResult` 数据类字段：
- `class_map`: `ndarray (ny, nx)` `int8`（`0`=未标定/无效，`1`=Recrystallized，`2`=Substructured，`3`=Deformed）
- `rgb_map`: `ndarray (ny, nx, 3)` `uint8`（蓝 `(46,125,246)`=再结晶，黄 `(250,204,21)`=亚结构，红 `(239,68,68)`=变形，黑=未标定）
- `fractions`: `dict[str, float]` — 键 `'Recrystallized'`, `'Substructured'`, `'Deformed'`（有效晶粒像素占比之和为 `1.0`）
- `rex_threshold`, `def_threshold`: `float`

---

### 3.5 `mechanics`：滑移系与 Schmid 因子

模块：`opencrystal.core.mechanics`

- **常量 `SLIP_SYSTEMS: dict[str, list[tuple[tuple[float, float, float], tuple[float, float, float]]]]`**，内置 7 组归一化滑移系族（每项为 `(plane_normal, burgers_dir)`）：
  1. `"FCC {111}<110>"`（12 系）
  2. `"BCC {110}<111>"`（12 系）
  3. `"BCC {112}<111>"`（12 系）
  4. `"BCC {110}+{112}<111>"`（24 系）
  5. `"HCP Basal {0001}<11-20>"`（3 系）
  6. `"HCP Prismatic {10-10}<11-20>"`（3 系）
  7. `"HCP Pyramidal <a> {10-11}<11-20>"`（6 系）

```python
compute_schmid_factor(
    dataset: EBSDDataset,
    loading_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),  # 样品系 (RD, TD, ND)，内部自动归一化
    slip_family: str = "FCC {111}<110>",
    phase_id: int | None = None,                                # None 时计算所有已标定相
) -> SchmidResult
```

`SchmidResult` 数据类字段：
- `schmid_map`: `ndarray (ny, nx)` `float32`，取值 `[0.0, 0.5]`，未标定或非目标相处为 `NaN`
- `active_system_map`: `ndarray (ny, nx)` `int16`，激活滑移系索引 `0..K-1`（无效处 `-1`）
- `slip_trace_angle_map`: `ndarray (ny, nx)` `float32`，激活滑移面与样品 XY 表面交线迹线角 `[0, 180)`（°）
- `system_name`: `str`；`loading_dir`: `tuple[float, float, float]`；`mean_schmid`: `float`

---

### 3.6 `texture`：Mackenzie、极图、反极图、ODF、线扫与 3D 晶胞

模块：`opencrystal.core.texture`

| 函数签名 | 核心说明 | 返回类型与精确键名 |
| :--- | :--- | :--- |
| `mackenzie_cubic_pdf(angles_deg: np.ndarray)` | Mackenzie (1958) 立方随机取向差解析概率密度（积分 $= 1.0$，峰值 `45.0°` 处 `~0.03905/deg`，均值 `40.7358°`，`> 62.7994°` 为 `0`） | `ndarray` `float64`（与输入同形） |
| `compute_misorientation_distribution(dataset, phase_id: int \| None = None, bins: int = 32, n_uncorrelated: int = 20000, seed: int = 42, min_correlated_angle: float = 2.0)` | 相邻取向差（Correlated）、随机配对（Uncorrelated）与理论 Mackenzie 曲线对比（单位均为 `1/deg`） | `dict` 键：`'bin_edges'`, `'bin_centers'`, `'correlated_density'`, `'uncorrelated_density'`, `'mackenzie_pdf'`, `'correlated_mean'`, `'uncorrelated_mean'`, `'n_pairs'`, `'max_angle'`, `'laue_group'` |
| `compute_pole_figure(dataset, hkl: tuple[int,int,int] = (1, 0, 0), phase_id: int \| None = None, projection: str = "equal_area", grid_res: int = 84, half_width_deg: float = 8.0, max_points: int = 6000, seed: int = 42)` | `{hkl}` 上半球极图；`projection` 支持 `"equal_area"`（Lambert）与 `"stereographic"`（Wulff）；采用对跖对称球面 vMF KDE 消除赤道边缘偏差，随机织构 MUD $\approx 1.0$ | `dict` 键：`'scatter_x'`, `'scatter_y'`, `'grid_x'`, `'grid_y'`, `'mud_grid'`（`r > 1` 为 `NaN`）, `'max_mud'`, `'min_mud'`, `'hkl'`, `'hkl_label'`, `'projection'`, `'phase_name'` |
| `compute_inverse_pole_figure(dataset, ref_dir: str = "Z", phase_id: int \| None = None, grid_res: int = 72, half_width_deg: float = 8.0, max_points: int = 6000, seed: int = 42)` | 样品轴（`"X"/"Y"/"Z"` 或 `"RD"/"TD"/"ND"`）投影到晶体基本三角区（支持全部 7 大晶系），全 Laue 轨道对称 KDE 消除顶点偏差，随机织构 MUD $\approx 1.0$ | `dict` 键：`'scatter_x'`, `'scatter_y'`, `'grid_x'`, `'grid_y'`, `'mud_grid'`（三角外为 `NaN`）, `'boundary_x'`, `'boundary_y'`, `'vertices'` (`[(x, y, label), ...]`), `'max_mud'`, `'min_mud'`, `'ref_dir'`, `'crystal_system'`, `'phase_name'` |
| `compute_odf_sections(dataset, phi2_sections: tuple[float, ...] = (0.0, 45.0, 65.0), phase_id: int \| None = None, step_deg: float = 5.0, half_width_deg: float = 8.0, max_points: int = 4000, seed: int = 42, sample_symmetry: str = "orthorhombic")` | $[0^\circ, 90^\circ] \times [0^\circ, 90^\circ]$ Bunge ODF 截面，采用 $SO(3)$ 精确解析归一化 vMF 核，随机织构 MUD $\approx 1.0$；`sample_symmetry` 可选 `"orthorhombic"` 或 `"triclinic"` | `dict` 键：`'phi1_deg'`, `'Phi_deg'`, `'sections'` (`dict[float, ndarray (n_Phi, n_phi1)]`), `'max_mud'`, `'phase_name'` |
| `compute_line_profile(dataset, start_xy: tuple[float, float], end_xy: tuple[float, float], n_samples: int \| None = None)` | 沿像素线段 `(x0, y0) -> (x1, y1)` 采样点对点（P2P）与点对起点（P2O）取向差及 BC/相/欧拉角 | `dict` 键：`'distance_um'`, `'p2p_deg'`, `'p2o_deg'`, `'bc'`, `'phase'`, `'euler'` (`(M, 3)`), `'coords_xy'` (`(M, 2)`) |
| `get_unit_cell_geometry(euler_deg: tuple[float, float, float], crystal_system: str = "cubic", lattice_abc: tuple[float, float, float] = (3.6, 3.6, 3.6))` | 生成旋转至样品坐标系（$\mathbf{v}_s = g^T \mathbf{v}_c$）的 3D 晶胞几何（立方/四方/正交六面体或六方/三方六棱柱） | `dict` 键：`'vertices'` (`(N, 3)`), `'edges'` (`list[(i, j)]`), `'faces'` (`list[tuple[int, ...]]`), `'axes_vectors'` (`(3, 3)`), `'crystal_system'` |

---

### 3.7 `cleanup`：数据清理、裁剪与坐标系旋转

模块：`opencrystal.core.cleanup`（全部返回新 `EBSDDataset` 副本并记录 `history`）

| 函数签名 | 说明 | 返回值 |
| :--- | :--- | :--- |
| `remove_wild_spikes(dataset: EBSDDataset, angle_tol_deg: float = 10.0, min_matching_neighbors: int = 1, replace_with_neighbor: bool = True)` | AZtecCrystal 孤立噪点（Wild Spike）去除：在 8 邻域中同相且取向差 $\le$ `angle_tol_deg` 的邻居少于 `min_matching_neighbors` 时判定为噪点；若 `replace_with_neighbor=True` 且已标定邻居 $\ge 4$，则用众数相内最高 BC 邻居替换，否则置为零解点 | `(new_dataset, n_modified)` |
| `extrapolate_zero_solutions(dataset: EBSDDataset, levels: tuple[int, ...] = (8, 7, 6, 5), max_iter_per_level: int = 10)` | 迭代零解点外推：依次按 8→7→6→5 已标定邻居数门槛同步填充零解点（众数相优先、最高 BC 打破平局），每级迭代至收敛或达 `max_iter_per_level` | `(new_dataset, n_filled)` |
| `filter_by_mad(dataset: EBSDDataset, max_mad: float = 1.5)` | 将 `phase > 0` 且 `mad > max_mad` 的低质量像素置为零解点（`phase=0`） | `(new_dataset, n_removed)` |
| `crop_roi(dataset: EBSDDataset, x0: int, y0: int, x1: int, y1: int)` | 裁剪像素矩形区 `[y0:y1, x0:x1]`（自动排序起止点并钳位至合法边界），更新 `nx/ny` | `EBSDDataset` |
| `rotate_orientations(dataset: EBSDDataset, axis: str = "Z", angle_deg: float = 90.0)` | 绕样品轴 `axis`（`"X"/"Y"/"Z"` 或 `"RD"/"TD"/"ND"`）施加主动旋转 $R_{\text{rot}}$，更新被动矩阵 $g_{\text{new}} = g R_{\text{rot}}^T$ 并回写欧拉角（保持任意两像素间取向差严格不变） | `EBSDDataset` |

---

## 4. 完整可运行实战脚本示例

以下命令均假设在 `OpenCrystal` 项目根目录使用 `./.venv/bin/python` 运行，所有临时输出统一写入系统临时目录的子文件夹，不会污染项目工作区。

### 示例 1：单文件完整表征流水线

展示完整的科研分析链路：读入 `.ctf` → Wild Spike 清洗 + 迭代零解点外推 → 晶粒重构 → 晶界与 CSL Σ3–Σ27 统计 → KAM / GND → 再结晶比例 → Schmid 因子 → Mackenzie 取向差均值。

```python
import numpy as np

from opencrystal.core.ctf_io import read_ctf
from opencrystal.core.cleanup import remove_wild_spikes, extrapolate_zero_solutions
from opencrystal.core.grains import reconstruct_grains, analyze_boundaries
from opencrystal.core.strain import compute_kam, compute_gnd, compute_recrystallization
from opencrystal.core.mechanics import compute_schmid_factor
from opencrystal.core.texture import compute_misorientation_distribution

# 1. 读取数据
ds_raw = read_ctf("sample_data/demo_fcc_hea_twins.ctf")
print(f"原始数据: {ds_raw.nx}x{ds_raw.ny} px ({ds_raw.width_um:.1f}x{ds_raw.height_um:.1f} µm), 标定率 {ds_raw.indexing_rate:.2%}")

# 2. 非破坏性数据清理（Wild Spike + 8->7->6->5 零解点外推）
ds_step1, n_spikes = remove_wild_spikes(ds_raw, angle_tol_deg=10.0, min_matching_neighbors=1)
ds, n_filled = extrapolate_zero_solutions(ds_step1, levels=(8, 7, 6, 5), max_iter_per_level=10)
print(f"清理完成: 修正噪点 {n_spikes} px, 填充零解点 {n_filled} px, 最终标定率 {ds.indexing_rate:.2%}")

# 3. 晶粒重构与晶界/CSL 分析
grains = reconstruct_grains(ds, threshold_deg=10.0, min_pixels=5, connectivity=4)
bounds = analyze_boundaries(ds, csl_sigmas=(3, 5, 7, 9, 11, 27), brandon_factor=1.0)
g_stats = grains.summary_stats()
b_stats = bounds.summary_stats(lagb_min=2.0, hagb_min=15.0)

# 4. 局部应变 (KAM)、位错密度 (GND) 与再结晶分类
kam = compute_kam(ds, kernel_size=3, max_angle_deg=5.0)
gnd = compute_gnd(ds, kam_deg=kam, kernel_size=3, alpha=2.0)
rex = compute_recrystallization(ds, grains, rex_threshold=1.5, def_threshold=5.0)

# 5. Schmid 因子（RD 单轴加载，自动依据主相选择滑移系）
dom_phase = ds.phases[ds.dominant_phase_id()]
slip_family = "FCC {111}<110>" if dom_phase.lattice_type_hint == "FCC" else "BCC {110}<111>"
schmid = compute_schmid_factor(ds, loading_dir=(1.0, 0.0, 0.0), slip_family=slip_family)

# 6. 取向差分布
misori = compute_misorientation_distribution(ds, bins=32, n_uncorrelated=20000, seed=42)

# 7. 打印完整表征摘要
print("\n=== 显微组织与力学表征摘要 ===")
print(f"主相: {dom_phase.name} ({dom_phase.laue_name}, {dom_phase.lattice_type_hint}, b={dom_phase.default_burgers_m*1e10:.3f} Å)")
print(f"晶粒数: {g_stats['n_grains']} | 平均 ECD: {g_stats['mean_ecd_um']:.2f} µm | 面积加权 ECD: {g_stats['area_weighted_ecd_um']:.2f} µm | ASTM G: {g_stats['astm_g']:.2f}")
print(f"平均长宽比: {g_stats['mean_aspect_ratio']:.2f} | 平均 GOS: {g_stats['mean_gos_deg']:.2f}°")
print(f"晶界长度: LAGB {b_stats['lagb_length_um']:.1f} µm ({b_stats['lagb_pct']:.1f}%), HAGB {b_stats['hagb_length_um']:.1f} µm ({b_stats['hagb_pct']:.1f}%)")
print(f"CSL 特殊晶界: Σ3={b_stats['csl'][3]['pct_of_hagb']:.1f}% HAGB, Σ9={b_stats['csl'][9]['pct_of_hagb']:.2f}% HAGB")
print(f"平均 KAM: {np.nanmean(kam):.3f}° | 平均 GND: {np.nanmean(gnd):.2e} m^-2")
print(f"再结晶比例: Rex={rex.fractions['Recrystallized']:.1%}, Sub={rex.fractions['Substructured']:.1%}, Def={rex.fractions['Deformed']:.1%}")
print(f"平均 Schmid 因子 ({schmid.system_name}, RD): {schmid.mean_schmid:.4f}")
print(f"取向差均值: Correlated={misori['correlated_mean']:.2f}°, Uncorrelated={misori['uncorrelated_mean']:.2f}°")
```

---

### 示例 2：批量处理多个 `.ctf` 文件并输出 CSV 统计总表

在实际课题研究中，经常需要对不同退火温度或变形量的一批 `.ctf` 样品做统一参数清洗并汇总对比表。以下脚本先在临时目录准备 3 个不同显微组织类型的 `.ctf`（实际使用时将 `INPUT_DIR` 改为你的数据目录即可），批量分析后导出 CSV 总表并保存清洗后的 `_cleaned.ctf`：

```python
import csv
import tempfile
from pathlib import Path
import numpy as np

from opencrystal.core.ctf_io import read_ctf, write_ctf
from opencrystal.core.synthetic import generate_synthetic_ctf
from opencrystal.core.cleanup import remove_wild_spikes, extrapolate_zero_solutions
from opencrystal.core.grains import reconstruct_grains, analyze_boundaries
from opencrystal.core.strain import compute_kam, compute_gnd, compute_recrystallization

# 准备演示用批处理目录（实际科研中直接指向存放多个 .ctf 的目录）
work_dir = Path(tempfile.gettempdir()) / "opencrystal_batch_demo"
input_dir = work_dir / "raw_ctf"
clean_dir = work_dir / "cleaned_ctf"
input_dir.mkdir(parents=True, exist_ok=True)
clean_dir.mkdir(parents=True, exist_ok=True)

for preset in ("fcc_hea_twins", "dual_phase_steel", "textured_bcc_rolled"):
    write_ctf(generate_synthetic_ctf(preset, nx=110, ny=80, step_um=0.5, seed=42), input_dir / f"{preset}.ctf")

# 批量遍历目录下全部 .ctf 文件
rows = []
for ctf_path in sorted(input_dir.glob("*.ctf")):
    ds_raw = read_ctf(ctf_path)
    raw_rate = ds_raw.indexing_rate

    ds_clean, n_ws = remove_wild_spikes(ds_raw, angle_tol_deg=10.0)
    ds_clean, n_ex = extrapolate_zero_solutions(ds_clean, levels=(8, 7, 6, 5))
    write_ctf(ds_clean, clean_dir / f"{ctf_path.stem}_cleaned.ctf")

    grains = reconstruct_grains(ds_clean, threshold_deg=10.0, min_pixels=5)
    bounds = analyze_boundaries(ds_clean, csl_sigmas=(3, 5, 7, 9, 11, 27))
    kam = compute_kam(ds_clean, kernel_size=3, max_angle_deg=5.0)
    gnd = compute_gnd(ds_clean, kam_deg=kam, kernel_size=3)
    rex = compute_recrystallization(ds_clean, grains, rex_threshold=1.5, def_threshold=5.0)

    gs = grains.summary_stats()
    bs = bounds.summary_stats()
    rows.append({
        "sample": ctf_path.stem,
        "raw_idx_pct": round(raw_rate * 100.0, 2),
        "clean_idx_pct": round(ds_clean.indexing_rate * 100.0, 2),
        "wild_spikes": n_ws,
        "filled_zero_px": n_ex,
        "n_grains": gs["n_grains"],
        "mean_ecd_um": round(gs["mean_ecd_um"], 3),
        "astm_g": round(gs["astm_g"], 2),
        "hagb_pct": round(bs["hagb_pct"], 2),
        "sigma3_of_hagb_pct": round(bs["csl"][3]["pct_of_hagb"], 2),
        "phase_bdy_um": round(bs["phase_boundary_length_um"], 1),
        "mean_kam_deg": round(float(np.nanmean(kam)), 3),
        "mean_gnd_m2": f"{float(np.nanmean(gnd)):.3e}",
        "rex_pct": round(rex.fractions["Recrystallized"] * 100.0, 1),
        "def_pct": round(rex.fractions["Deformed"] * 100.0, 1),
    })

csv_out = work_dir / "batch_summary.csv"
with csv_out.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"批处理完成，共处理 {len(rows)} 个样品，总表已保存至: {csv_out}")
for r in rows:
    print(f"  {r['sample']:20s} | 晶粒={r['n_grains']:3d} | ECD={r['mean_ecd_um']:5.2f} µm | Σ3={r['sigma3_of_hagb_pct']:5.1f}% | KAM={r['mean_kam_deg']:.3f}° | GND={r['mean_gnd_m2']}")
```

---

### 示例 3：无头脚本批量渲染 IPF-Z + Σ3、KAM、极图与 ODF

使用纯 `matplotlib`（`Agg` 无头后端）批量导出论文级 300 DPI 图片，完全无需启动桌面窗口，适合集群或自动化报告脚本：

```python
import tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from opencrystal.core.ctf_io import read_ctf
from opencrystal.core.cleanup import remove_wild_spikes, extrapolate_zero_solutions
from opencrystal.core.crystallography import ipf_color_map
from opencrystal.core.grains import analyze_boundaries
from opencrystal.core.strain import compute_kam
from opencrystal.core.texture import compute_pole_figure, compute_odf_sections

out_dir = Path(tempfile.gettempdir()) / "opencrystal_figures_demo"
out_dir.mkdir(parents=True, exist_ok=True)

ds = read_ctf("sample_data/demo_fcc_hea_twins.ctf")
ds, _ = remove_wild_spikes(ds)
ds, _ = extrapolate_zero_solutions(ds)

# 1. IPF-Z + BC 衬度融合 + HAGB(黑) + CSL Σ3(红) 叠加图
ipf_rgb = ipf_color_map(ds.euler_array, ds.phase, ds.phases, ref_dir="Z").astype(np.float32) / 255.0
bc_norm = np.clip((ds.bc - np.percentile(ds.bc, 2)) / max(np.percentile(ds.bc, 98) - np.percentile(ds.bc, 2), 1.0), 0.0, 1.0)
blend = np.clip(ipf_rgb * (0.65 + 0.35 * bc_norm[..., None]), 0.0, 1.0)

bounds = analyze_boundaries(ds, csl_sigmas=(3, 9))
seg_hagb = bounds.get_segments(min_angle=15.0)
seg_s3 = bounds.get_segments(csl_sigma=3)

fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=300)
ax.imshow(blend, origin="upper")
if len(seg_hagb):
    ax.add_collection(LineCollection(seg_hagb, colors="#111111", linewidths=0.7))
if len(seg_s3):
    ax.add_collection(LineCollection(seg_s3, colors="#FF2A55", linewidths=1.2))
ax.set_title("IPF-Z + BC Blend (HAGB: black, CSL Sigma3: red)")
ax.set_axis_off()
fig.savefig(out_dir / "ipfz_csl_sigma3.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 2. KAM 图
kam = compute_kam(ds, kernel_size=3, max_angle_deg=5.0)
fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=300)
im = ax.imshow(kam, origin="upper", cmap="turbo", vmin=0.0, vmax=3.0)
cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cbar.set_label("KAM (deg)")
ax.set_title("Kernel Average Misorientation (3x3, cutoff 5 deg)")
ax.set_axis_off()
fig.savefig(out_dir / "kam_map.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 3. 三联极图 {100}, {110}, {111}
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=300)
theta = np.linspace(0.0, 2.0 * np.pi, 180)
for ax, hkl in zip(axes, [(1, 0, 0), (1, 1, 0), (1, 1, 1)]):
    pf = compute_pole_figure(ds, hkl=hkl, projection="equal_area", grid_res=72, half_width_deg=8.0, max_points=4000)
    cf = ax.contourf(pf["grid_x"], pf["grid_y"], pf["mud_grid"], levels=14, cmap="jet")
    ax.plot(np.cos(theta), np.sin(theta), color="black", lw=1.0)
    ax.set_aspect("equal")
    ax.set_title(f"{pf['hkl_label']} (max={pf['max_mud']:.2f} MUD)")
    ax.set_axis_off()
fig.colorbar(cf, ax=axes, shrink=0.78, label="MUD")
fig.savefig(out_dir / "pole_figures.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 4. Bunge ODF 截面 (phi2 = 0, 45, 65 deg)
odf = compute_odf_sections(ds, phi2_sections=(0.0, 45.0, 65.0), step_deg=5.0, half_width_deg=8.0, max_points=3000)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=300)
vmax = max(1.5, odf["max_mud"])
for ax, p2 in zip(axes, (0.0, 45.0, 65.0)):
    cf = ax.contourf(odf["phi1_deg"], odf["Phi_deg"], odf["sections"][p2], levels=np.linspace(0.0, vmax, 15), cmap="jet")
    ax.set_title(f"phi2 = {p2:.0f} deg")
    ax.set_xlabel("phi1 (deg)")
    ax.set_ylabel("Phi (deg)")
    ax.invert_yaxis()
    ax.set_aspect("equal")
fig.colorbar(cf, ax=axes, shrink=0.80, label="MUD")
fig.savefig(out_dir / "odf_sections.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"4 张高分辨率科研图已输出至: {out_dir}")
```

---

### 示例 4：多载荷方向 / 多滑移系 Schmid 批量对比与线扫剖面导出

批量比较不同拉伸方向（RD / TD / ND / 45°）的 Schmid 因子分布与各向异性，并沿水平穿晶线导出点对点（P2P）/ 点对起点（P2O）取向差 CSV 剖面，同时查询起点像素的 3D 晶胞几何与密勒指数：

```python
import csv
import tempfile
from pathlib import Path
import numpy as np

from opencrystal.core.ctf_io import read_ctf
from opencrystal.core.crystallography import euler_to_hkl_uvw
from opencrystal.core.mechanics import SLIP_SYSTEMS, compute_schmid_factor
from opencrystal.core.texture import compute_line_profile, get_unit_cell_geometry

out_dir = Path(tempfile.gettempdir()) / "opencrystal_mechanics_demo"
out_dir.mkdir(parents=True, exist_ok=True)

ds = read_ctf("sample_data/demo_fcc_hea_twins.ctf")

# 1. 多载荷方向与滑移系批量对比
loading_cases = {
    "RD [100]": (1.0, 0.0, 0.0),
    "TD [010]": (0.0, 1.0, 0.0),
    "ND [001]": (0.0, 0.0, 1.0),
    "45° [110]": (1.0, 1.0, 0.0),
}
print("可用滑移系族:", list(SLIP_SYSTEMS.keys()))
print("\n载荷方向         | 滑移系            | 平均 m  | P10    | P90    | 软取向(m>0.45)")
print("-" * 78)
for label, axis in loading_cases.items():
    res = compute_schmid_factor(ds, loading_dir=axis, slip_family="FCC {111}<110>")
    valid = res.schmid_map[np.isfinite(res.schmid_map)]
    p10, p90 = np.percentile(valid, [10, 90])
    soft_frac = float(np.mean(valid > 0.45))
    print(f"{label:16s} | {res.system_name:17s} | {res.mean_schmid:.4f} | {p10:.4f} | {p90:.4f} | {soft_frac:6.1%}")

# 2. 线扫取向差剖面并导出 CSV
profile = compute_line_profile(ds, start_xy=(15.0, 80.0), end_xy=(205.0, 80.0))
csv_path = out_dir / "line_profile.csv"
with csv_path.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["distance_um", "x_px", "y_px", "phase", "bc", "p2p_deg", "p2o_deg", "phi1", "Phi", "phi2"])
    for i in range(len(profile["distance_um"])):
        writer.writerow([
            f"{profile['distance_um'][i]:.4f}",
            f"{profile['coords_xy'][i, 0]:.2f}",
            f"{profile['coords_xy'][i, 1]:.2f}",
            int(profile["phase"][i]),
            f"{profile['bc'][i]:.1f}",
            "" if np.isnan(profile["p2p_deg"][i]) else f"{profile['p2p_deg'][i]:.3f}",
            "" if np.isnan(profile["p2o_deg"][i]) else f"{profile['p2o_deg'][i]:.3f}",
            f"{profile['euler'][i, 0]:.3f}",
            f"{profile['euler'][i, 1]:.3f}",
            f"{profile['euler'][i, 2]:.3f}",
        ])

max_p2p = float(np.nanmax(profile["p2p_deg"]))
n_hagb_cross = int(np.sum(np.nan_to_num(profile["p2p_deg"], nan=0.0) >= 15.0))
print(f"\n线扫长度: {profile['distance_um'][-1]:.1f} µm ({len(profile['distance_um'])} 点), 穿越 HAGB 次数: {n_hagb_cross}, 最大 P2P: {max_p2p:.2f}°")
print(f"线扫 CSV 已保存至: {csv_path}")

# 3. 查询首个已标定点的近似密勒指数与 3D 晶胞几何
first_idx = int(np.flatnonzero(profile["phase"] > 0)[0])
e0 = tuple(float(v) for v in profile["euler"][first_idx])
hkl, uvw = euler_to_hkl_uvw(e0)
pinfo = ds.phases[int(profile["phase"][first_idx])]
cell = get_unit_cell_geometry(e0, crystal_system=pinfo.crystal_system, lattice_abc=(pinfo.a, pinfo.b, pinfo.c))
print(f"首点取向 Euler={tuple(round(v, 1) for v in e0)} -> ({hkl[0]} {hkl[1]} {hkl[2]})[{uvw[0]} {uvw[1]} {uvw[2]}], 晶胞顶点数={len(cell['vertices'])}, 面数={len(cell['faces'])}")
```

---

## 5. 与 GUI 模块及命令行的协同工作流

### 5.1 命令行启动参数

OpenCrystal 桌面端支持直接通过命令行传入 `.ctf` 文件与主题选项，方便在 Python 批处理结束后一键打开查看结果：

```bash
# 直接打开指定 .ctf 文件（默认深色主题）
./.venv/bin/python main.py sample_data/demo_fcc_hea_twins.ctf

# 以浅色主题启动并指定文件
./.venv/bin/python main.py path/to/sample_cleaned.ctf --theme light

# 空白工作区启动（不自动加载示例文件）
./.venv/bin/python main.py --no-demo

# 查看版本号
./.venv/bin/python main.py --version

# 或使用封装好的启动脚本（透传所有参数）
./launch.sh sample_data/demo_fcc_hea_twins.ctf --theme dark
```

### 5.2 推荐的“脚本批处理 + GUI 精查”协作模式

1. **大批量初筛与数据清洗**：使用 `opencrystal.core` 编写脚本（参考[示例 2](#示例-2批量处理多个-ctf-文件并输出-csv-统计总表)）对整批 `.ctf` 统一执行 Wild Spike 去噪、零解点外推并输出 CSV 统计总表与 `*_cleaned.ctf`。
2. **定位异常/典型样品**：根据 CSV 中的 `mean_ecd_um`、`sigma3_of_hagb_pct`、`mean_gnd_m2` 等指标筛选关键样品。
3. **交互式深度检视与出图**：执行 `./.venv/bin/python main.py <target>_cleaned.ctf` 在桌面界面中交互查看 3D 晶胞取向、拉取穿孪晶线扫剖面、微调晶界配色，并通过“导出高清图片”输出 300/600 DPI 论文插图。

### 5.3 无头自动化驱动 GUI 窗口（进阶）

如需在 CI 或自动化报告脚本中无头截取完整 OpenCrystal 桌面视图，请务必在创建 `QApplication` 之前先 `import opencrystal.gui`（其初始化过程会自动配置跨平台中文字体缓存与 macOS Qt 插件路径）：

```bash
QT_QPA_PLATFORM=offscreen ./.venv/bin/python -c '
import tempfile
from pathlib import Path
import opencrystal.gui
from PySide6.QtWidgets import QApplication
from opencrystal.gui.theme import configure_fonts
from opencrystal.gui.main_window import MainWindow

app = QApplication([])
configure_fonts(app)
win = MainWindow(theme_mode="dark")
win.resize(1520, 920)
win.show()
win.load_ctf_sync("sample_data/demo_fcc_hea_twins.ctf")
win.set_map_mode("IPF-Z")
app.processEvents()
out = Path(tempfile.gettempdir()) / "opencrystal_headless_preview.png"
win.grab().save(str(out))
print("Saved headless window preview:", out)
'
```
