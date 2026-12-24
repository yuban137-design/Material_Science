# OpenCrystal — EBSD 数据分析平台

**OpenCrystal** 是一款基于 Python / PySide6 构建的开源桌面级 EBSD（电子背散射衍射）数据分析平台，灵感源自 Oxford Instruments AZtecCrystal，原生支持 `.ctf` 文件读写、晶体取向分析、晶粒与特殊晶界（CSL）表征、局部应变与位错密度评估、施密特因子计算以及织构（PF / IPF / ODF）可视化。

![OpenCrystal 界面预览（IPF-Z + BC 叠加 + CSL Σ3 + 3D 晶胞 + 显微组织统计）](docs/images/01_overview_ipfz_stats.png)

---

## 文档导航 / Documentation

| 文档 | 内容简介 | 适用读者 |
| :--- | :--- | :--- |
| **[软件使用说明书 (`docs/USER_MANUAL.md`)](docs/USER_MANUAL.md)** | 图文并茂的桌面操作手册：安装启动、界面导览、14 种成图详解、非破坏性数据清理、典型材料分析 SOP、论文出图与 FAQ | 所有使用桌面端 GUI 的材料与冶金科研人员 |
| **[算法与晶体学原理手册 (`docs/SCIENTIFIC_REFERENCE.md`)](docs/SCIENTIFIC_REFERENCE.md)** | Bunge ZXZ 约定、四元数同态、Grimmer 取向差、立方 CSL 双陪集与 Brandon 判据、Kubin–Mortensen GND、Mackenzie PDF 与 PF/IPF/ODF MUD 归一化推导 | 需核对论文方法学公式与晶体学约定的研究者 |
| **[Python API 与批处理指南 (`docs/PYTHON_API.md`)](docs/PYTHON_API.md)** | `opencrystal.core` 全部函数签名、返回值字典速查表及 4 套可直接运行的无头批处理与自动化出图脚本 | 需在 Jupyter / 脚本中批量处理 `.ctf` 数据的开发者 |

---

## 核心功能

- **AZtec `.ctf` 读写**：向量化高速解析标准/欧洲小数点逗号/多相 `.ctf` 数据，支持清洗后重新导出标准 `.ctf`。
- **多图层交互式 EBSD 地图**：
  - 支持 **IPF-X / IPF-Y / IPF-Z、BC、BS、MAD、Phase Map、Unique Grain、KAM、GROD、GOS、GND (log₁₀ m⁻²)、再结晶 (Rex/Sub/Def)、施密特因子 (Schmid)** 全部 14 种图层。
  - **BC 衬度实时融合滑块（0%–80%）**，一键生成 AZtecCrystal 风格 `BC + IPF` 复合图。
  - **矢量晶界与 CSL 叠加**：LAGB (2–15°)、HAGB (>15°)、相界、CSL Σ3 / Σ5 / Σ7 / Σ9 / Σ11 / Σ27（精确立方双陪集匹配 + Brandon 判据），支持单独开关与自定义配色。
  - **交互工具**：滚轮居中缩放、平移、**点查询（高亮晶粒 + 实时 3D 晶胞）**、**线扫剖面（P2P/P2O/BC）**、**矩形 ROI 裁剪**，完整支持 15 步撤销/重做。
  - **出版级导出**：内置自适应比例尺（µm）、RD/TD/ND 坐标系、浮动 IPF 三角色标与标量色条，一键导出 150/300/600 DPI 的 PNG / TIFF / SVG。
- **实时 3D 晶胞取向视图**：轻量级抗锯齿 3D 晶胞渲染，支持鼠标拖拽旋转、滚轮缩放，点击像素或晶粒表瞬间更新立方/六方晶胞取向与 `(hkl)[uvw]`。
- **科学统计与织构分析面板**：
  - **统计**：晶粒等效圆直径（ECD）分布与 ASTM E112 G 晶粒度、相邻/非相邻取向差与 **Mackenzie 理论随机曲线**、LAGB/HAGB/CSL 占比柱状图、标量概率密度分布。
  - **织构**：球面核密度估计（MUD 归一化）生成 **{100}/{110}/{111} 极图 (PF)**、**X0/Y0/Z0 反极图 (IPF)** 及 **Bunge φ₂=0°/45°/65° ODF 截面**，支持等面积/赤平投影与散点/等值线模式。
  - **线扫与晶粒表**：双轴取向差/BC 线扫剖面（导出 CSV）与可排序交互晶粒明细表（导出 CSV）。
- **AZtec 风格数据清理向导**：MAD 阈值过滤、孤立噪点剔除（Wild Spike Removal）、8→7→6→5 级迭代零解外推（Zero-Solution Extrapolation），支持应用前实时预览标定率提升。
- **内置仿真数据生成器**：一键生成高熵合金 + Σ3 退火孪晶、双相钢（FCC+BCC）、轧制态 BCC 强织构钢数据集。

---

## 安装与环境配置

环境要求：**Python >= 3.11**（支持 macOS / Linux / Windows）。

```bash
git clone <your-repo-url> OpenCrystal
cd OpenCrystal

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

如需运行单元测试或构建 macOS 双击 `.app` 应用包，可额外安装：

```bash
pip install pytest pillow
```

---

## 快速启动

### macOS 桌面双击启动（推荐）

在克隆或更新项目后，运行以下脚本即可在仓库根目录生成原生 macOS 应用包 `OpenCrystal.app`（已配置 `.gitignore`，不会提交到 Git）：

```bash
.venv/bin/python scripts/build_macos_app.py
```

生成后无需打开终端，直接在访达（Finder）中**双击 `OpenCrystal.app`** 即可启动图形界面（自动加载内置示例 `sample_data/demo_fcc_hea_twins.ctf`）：

- **固定到程序坞 / 应用程序**：可将 `OpenCrystal.app` 直接拖到程序坞（Dock）或复制到 `/Applications` 文件夹，应用会自动定位本项目环境并正常运行。
- **拖拽或“打开方式”加载 `.ctf`**：将任意 `.ctf` 文件拖放到 `OpenCrystal.app` 图标上，或右键 `.ctf` 文件选择“打开方式 → OpenCrystal”，即可直接载入分析。
- **异常日志**：若从 Finder 启动遇到环境异常，错误详情会记录到项目根目录 `.opencrystal_launch.log` 并弹出系统提示。

### 命令行启动

```bash
# 方式 1：直接通过启动脚本（自动加载内置示例 demo_fcc_hea_twins.ctf）
./launch.sh

# 方式 2：指定打开自己的 .ctf 文件
./launch.sh /path/to/your_scan.ctf

# 方式 3：直接调用虚拟环境 Python（支持 --no-demo 与 --theme light）
.venv/bin/python main.py
.venv/bin/python main.py --theme light --no-demo
```

---

## 晶体学约定

- **欧拉角**：Bunge `ZXZ` 被动旋转约定 $g = R_z(\varphi_2) R_x(\Phi) R_z(\varphi_1)$，满足 $\mathbf{v}_{\text{crystal}} = g\,\mathbf{v}_{\text{sample}}$。
- **样品坐标系**：`X = RD`（向右）、`Y = TD`（向下，对应图像行索引增长方向）、`Z = ND`（垂直纸面向外）。
- **GND 估算**：采用 Kubin–Mortensen 模型 $\rho_{\text{GND}} = \frac{\alpha\,\theta_{\text{rad}}}{u\,b}$。
- **CSL 识别**：基于立方点群 24 对称操作的精确双陪集四元数匹配，默认 Brandon 容差 $\Delta\theta = 15^\circ / \sqrt{\Sigma}$。

详见 [算法与晶体学原理手册 (`docs/SCIENTIFIC_REFERENCE.md`)](docs/SCIENTIFIC_REFERENCE.md)。

---

## 项目结构

```text
OpenCrystal/
├── main.py                      # 桌面应用入口（含 macOS FileOpen 支持）
├── launch.sh                    # 命令行一键启动脚本
├── pyproject.toml               # 项目元数据与依赖定义
├── requirements.txt             # pip 依赖清单
├── LICENSE                      # MIT 开源许可证
├── docs/                        # 完整中文文档与高清界面图集
│   ├── USER_MANUAL.md           # 桌面端图文使用说明书
│   ├── SCIENTIFIC_REFERENCE.md  # 算法与晶体学原理手册
│   ├── PYTHON_API.md            # Python API 与批处理指南
│   └── images/                  # 文档高清截图（01–06）
├── scripts/
│   └── build_macos_app.py       # 生成原生 macOS OpenCrystal.app 与高分图标
├── opencrystal/
│   ├── core/                    # 向量化晶体学与显微组织计算引擎
│   │   ├── dataset.py           # EBSDDataset / PhaseInfo 数据容器
│   │   ├── ctf_io.py            # AZtec .ctf 解析与导出
│   │   ├── crystallography.py   # 欧拉角/四元数/对称群/Grimmer取向差/IPF着色
│   │   ├── grains.py            # 晶粒重构/GROD/GOS/CSL晶界识别
│   │   ├── strain.py            # KAM / GND / 再结晶分类
│   │   ├── mechanics.py         # FCC/BCC/HCP 滑移系与施密特因子
│   │   ├── texture.py           # Mackenzie / PF / IPF / ODF / 线扫 / 3D晶胞几何
│   │   ├── cleanup.py           # 噪点剔除 / 零解外推 / MAD过滤 / ROI裁剪 / 坐标系旋转
│   │   └── synthetic.py         # 仿真多晶/孪晶/双相/织构 .ctf 数据生成器
│   └── gui/                     # PySide6 桌面图形界面
│       ├── theme.py             # 深色/浅色科学主题与中文字体自动配置
│       ├── map_canvas.py        # 交互式高 DPI EBSD 地图画布与出版级导出
│       ├── crystal3d.py         # QPainter 实时 3D 晶胞取向控件
│       ├── plots_panel.py       # 统计 / 织构 / 线扫 / 晶粒表分析面板
│       ├── dialogs.py           # 数据清理 / 图像导出 / 仿真数据 / 旋转向导
│       ├── main_window.py       # 三栏式主窗口与后台线程调度
│       └── app_icon.png         # 应用窗口图标
├── sample_data/                 # 内置示例 .ctf 数据
└── tests/                       # 科学计算与 GUI 自动化测试套件
```

## 运行测试

```bash
.venv/bin/pytest -v
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
