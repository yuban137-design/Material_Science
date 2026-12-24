# OpenCrystal 算法与晶体学原理手册

> 本文档系统阐述 **OpenCrystal** 核心科学计算模块（`opencrystal/core/*.py`）所采用的晶体学约定、数学公式、算法推导与数值验证基准。文档中的每一处符号约定、常数、默认参数及边界条件均与源码实现严格一致，适用于科研论文方法学撰写、与 AZtecCrystal / MTEX / TSL-OIM 结果交叉校验以及二次开发参考。
>
> 相关文档：[软件使用说明书](USER_MANUAL.md) · [Python API 与批处理指南](PYTHON_API.md) · [项目主页](../README.md)

---

## 目录

1. [符号约定与模块索引](#1-符号约定与模块索引)
2. [AZtec `.ctf` 数据结构与 Laue 对称群映射](#2-aztec-ctf-数据结构与-laue-对称群映射)
3. [晶体取向的数学表示与变换](#3-晶体取向的数学表示与变换)
4. [晶体对称群、取向差与四元数平均](#4-晶体对称群取向差与四元数平均)
5. [反极图 (IPF) 标准着色与密勒指数约简](#5-反极图-ipf-标准着色与密勒指数约简)
6. [晶粒重构、形貌统计与 GROD/GOS](#6-晶粒重构形貌统计与-grodgos)
7. [晶界网络与立方 CSL 特殊晶界](#7-晶界网络与立方-csl-特殊晶界)
8. [局部应变 (KAM)、GND 位错密度与再结晶分级](#8-局部应变-kamgnd-位错密度与再结晶分级)
9. [滑移系、Schmid 因子与表面滑移迹线](#9-滑移系schmid-因子与表面滑移迹线)
10. [织构分析：Mackenzie 分布、PF、IPF 与 Bunge ODF](#10-织构分析mackenzie-分布pfipf-与-bunge-odf)
11. [数据清理数学准则与合成微结构模型](#11-数据清理数学准则与合成微结构模型)
12. [数值验证基准与经典参考文献](#12-数值验证基准与经典参考文献)

---

## 1. 符号约定与模块索引

### 1.1 全局数学与晶体学符号表

| 符号 | 物理/数学含义 | 约定与单位 |
| :--- | :--- | :--- |
| $(\varphi_1, \Phi, \varphi_2)$ | Bunge ZXZ 欧拉角 | 角度制（°），$\varphi_1, \varphi_2 \in [0^\circ, 360^\circ)$，$\Phi \in [0^\circ, 180^\circ]$ |
| $g \in SO(3)$ | 被动取向矩阵（样品系 $\to$ 晶体笛卡尔系） | $\mathbf{v}_c = g\,\mathbf{v}_s$，$\mathbf{v}_s = g^T \mathbf{v}_c$ |
| $q = (w, x, y, z)$ | 标量优先单位四元数 | $\lVert q \rVert_2 = 1$，规范化至上半球 $w \ge 0$ |
| $q^* = (w, -x, -y, -z)$ | 四元数共轭（单位四元数之逆） | $\Phi(q^*) = \Phi(q)^T$ |
| $q_a \otimes q_b$ | Hamilton 四元数乘法 | 同态映射 $\Phi(q_a \otimes q_b) = \Phi(q_a)\Phi(q_b)$ |
| $S = \{s_1, \dots, s_{N_{\mathrm{sym}}}\}$ | Laue 群对应的真旋转点群（Proper Point Group） | $N_{\mathrm{sym}} \in \{1,2,3,4,6,8,12,24\}$ |
| $\Delta g,\, \Delta q$ | 晶体坐标系下的相邻像素相对取向 | $\Delta g = g_2 g_1^T \leftrightarrow \Delta q = q_2 \otimes q_1^*$ |
| $\omega,\,\hat{\mathbf{n}}$ | 最小取向差角（Disorientation）与基本区旋转轴 | $\omega$ 为角度制（°），$\lVert\hat{\mathbf{n}}\rVert_2 = 1$ |
| $\mathrm{RD}, \mathrm{TD}, \mathrm{ND}$ | 样品坐标系右手基矢 $(X_s, Y_s, Z_s)$ | $\mathrm{RD}=[1,0,0]$，$\mathrm{TD}=[0,1,0]$，$\mathrm{ND}=[0,0,1]$ |
| $\Delta x, \Delta y$ | EBSD 网格扫描步长（`x_step`, `y_step`） | 微米（$\mu\text{m}$） |
| $\mathrm{MUD}$ | 随机均匀分布倍数（Multiples of Uniform Density） | 无量纲，各向同性随机织构恒为 $1.0$ |

### 1.2 核心模块映射

| 源码文件 | 核心算法职责 |
| :--- | :--- |
| `opencrystal/core/dataset.py` | `EBSDDataset`、`PhaseInfo`、Laue 群名称、晶格类型与 Burgers 矢量自动推导 |
| `opencrystal/core/ctf_io.py` | Oxford Instruments / AZtec `.ctf` 高速读写解析、欧陆逗号小数与不规则网格兼容 |
| `opencrystal/core/crystallography.py` | 欧拉角 / 旋转矩阵 / 四元数互转、11 个 Laue 对称群、Grimmer 取向差、Markley 平均、IPF 着色与色键、密勒指数约简 |
| `opencrystal/core/grains.py` | 稀疏图连通分量晶粒重构、ECD / ASTM E112 / PCA 长宽比、GROD/GOS、精确立方双陪集 CSL 检测 |
| `opencrystal/core/strain.py` | 向量化 KAM（3×3 / 5×5 / 7×7）、Kubin–Mortensen GND 位错密度、GOS 再结晶三分法 |
| `opencrystal/core/mechanics.py` | FCC / BCC / HCP 7 组滑移系族、Schmid 因子计算与样品表面滑移迹线角 |
| `opencrystal/core/texture.py` | Mackenzie 分段解析 PDF、极图 (PF)、反极图 (IPF)、$SO(3)$ Bunge ODF、线扫剖面、3D 晶胞几何 |
| `opencrystal/core/cleanup.py` | Wild Spike 孤立噪点消除、8→7→6→5 迭代零解点外推、MAD 过滤、ROI 裁剪、样品系取向旋转 |
| `opencrystal/core/synthetic.py` | 高熵合金孪晶、双相钢与轧制织构 BCC 合成 `.ctf` 生成器 |

---

## 2. AZtec `.ctf` 数据结构与 Laue 对称群映射

### 2.1 `.ctf` 网格布局与文件解析

Oxford Instruments / HKL Channel 5 / AZtec `.ctf`（Channel Text File）采用头部元数据 + 表格数据体结构：

- **标准数据列（11 列）**：`Phase`, `X`, `Y`, `Bands`, `Error`, `Euler1`, `Euler2`, `Euler3`, `MAD`, `BC`, `BS`。其中 `Phase = 0` 保留表示未标定零解点（Zero Solution），`Phase >= 1` 对应头部 `Phases` 段中 1-索引定义的物相。
- **网格内存布局**：`EBSDDataset` 将全部二维物理量存储为形状 $(n_y, n_x)$ 的规则数组：
  - 轴 0 为行索引 $r \in [0, n_y-1]$，沿样品 $Y$ 方向（自上而下，步长 `y_step`）；
  - 轴 1 为列索引 $c \in [0, n_x-1]$，沿样品 $X$ 方向（自左向右，步长 `x_step`）。
  - 像素 $(r, c)$ 的中心物理坐标为 $(c\cdot\Delta x,\; r\cdot\Delta y)$，对应的图像显示边界范围覆盖 $[-0.5,\, n_x-0.5] \times [-0.5,\, n_y-0.5]$。
- **解析鲁棒性**（`opencrystal/core/ctf_io.py`）：
  1. 编码依次尝试 `utf-8-sig` 与 `latin-1`（兼容 Windows AZtec 导出）；
  2. 头部物相行的晶格常数与晶轴夹角字段通过 `_split_triple_field()` 解析：若含分号 `;` 则仅按 `;` 切分，避免将欧陆逗号小数（如 `3,5900;3,5900;3,5900`）误切为 6 段；数值体自动检测 `\d,\d` 模式将逗号替换为小数点；
  3. 自动判别行主序（前 $n_x$ 点 $Y$ 恒定）与列主序/非规则坐标扫描，后者按 $i_x = \mathrm{rint}((x - x_{\min})/\Delta x)$ 散射重构至 $(n_y, n_x)$ 网格。

### 2.2 Laue Group 1–11 与真旋转点群映射表

在 `.ctf` 文件头中，晶体对称性以 Laue 群编号 $1\text{–}11$ 给出。由于 EBSD 菊池花样满足 Friedel 定律（中心反演对称 $-I$），三维取向空间 $SO(3)$ 中的晶体对称操作由对应 Laue 群的**真旋转子群（Proper Point Group，$ \det(S)=+1$）**给出，其阶数 $N_{\mathrm{sym}}$ 与理论最大取向差角 $\omega_{\max}$ 如下表所示（见 `dataset.py`、`crystallography.py` 与 `texture.py`）：

| Laue 编号 | Laue 群名称（Hermann–Mauguin） | 晶系（`crystal_system`） | 真旋转子群（Schoenflies / H–M） | 对称操作数 $N_{\mathrm{sym}}$ | 最大取向差 $\omega_{\max}$ (°) |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **1** | Triclinic ($\bar{1}$) | `triclinic` | $C_1$ / $1$ | 1 | $180.00^\circ$ |
| **2** | Monoclinic ($2/m$) | `monoclinic` | $C_2$ / $2$（唯一轴 $b \parallel Y_c$） | 2 | $180.00^\circ$ |
| **3** | Orthorhombic ($mmm$) | `orthorhombic` | $D_2$ / $222$ | 4 | $120.00^\circ$ |
| **4** | Tetragonal Low ($4/m$) | `tetragonal` | $C_4$ / $4$ | 4 | $180.00^\circ$ |
| **5** | Tetragonal High ($4/mmm$) | `tetragonal` | $D_4$ / $422$ | 8 | $98.42^\circ$（表中 `98.43`） |
| **6** | Trigonal Low ($\bar{3}$) | `trigonal` | $C_3$ / $3$ | 3 | $180.00^\circ$ |
| **7** | Trigonal High ($\bar{3}m$) | `trigonal` | $D_3$ / $32$（321 设定，$2 \parallel a_1 \parallel X_c$） | 6 | $104.48^\circ$ |
| **8** | Hexagonal Low ($6/m$) | `hexagonal` | $C_6$ / $6$ | 6 | $180.00^\circ$ |
| **9** | Hexagonal High ($6/mmm$) | `hexagonal` | $D_6$ / $622$ | 12 | $93.84^\circ$（表中 `93.85`） |
| **10** | Cubic Low ($m\bar{3}$) | `cubic` | $T$ / $23$ | 12 | $90.00^\circ$ |
| **11** | Cubic High ($m\bar{3}m$) | `cubic` | $O$ / $432$ | 24 | $62.7994^\circ$（表中 `62.8`） |

> **六方/三方笛卡尔晶系约定**：遵循 AZtec / HKL / TSL / MTEX 标准，$X_c \parallel \mathbf{a}_1 = [2\bar{1}\bar{1}0]$，$Z_c \parallel \mathbf{c} = [0001]$，$Y_c = Z_c \times X_c \parallel [01\bar{1}0]$（与 $\mathbf{a}_1$ 成 $90^\circ$，$\mathbf{a}_2$ 位于 $120^\circ$ 方位）。

---

## 3. 晶体取向的数学表示与变换

全部取向转换均在 `opencrystal/core/crystallography.py` 中以 `float64` 向量化实现，并遵循 **Bunge (1982)** 与 **Rowenhorst et al. (2015)** 的标准**被动（Passive）坐标变换**约定。

### 3.1 Bunge ZXZ 被动取向矩阵

样品坐标系依次绕 $Z$ 轴旋转 $\varphi_1$、绕新 $X'$ 轴旋转 $\Phi$、再绕新 $Z''$ 轴旋转 $\varphi_2$ 重合于晶体坐标系。被动基本旋转矩阵为：

$$
R_z(\theta) = \begin{pmatrix} \cos\theta & \sin\theta & 0 \\ -\sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{pmatrix}, \qquad
R_x(\theta) = \begin{pmatrix} 1 & 0 & 0 \\ 0 & \cos\theta & \sin\theta \\ 0 & -\sin\theta & \cos\theta \end{pmatrix}
$$

组合取向矩阵 $g = R_z(\varphi_2)\,R_x(\Phi)\,R_z(\varphi_1)$（`euler_to_rotmat`）显式展开为：

$$
g = \begin{pmatrix}
c_1 c_2 - s_1 s_2 c & s_1 c_2 + c_1 s_2 c & s_2 s \\
-c_1 s_2 - s_1 c_2 c & -s_1 s_2 + c_1 c_2 c & c_2 s \\
s_1 s & -c_1 s & c
\end{pmatrix}
$$

其中 $c_1=\cos\varphi_1,\,s_1=\sin\varphi_1,\,c=\cos\Phi,\,s=\sin\Phi,\,c_2=\cos\varphi_2,\,s_2=\sin\varphi_2$。对于空间中同一物理矢量，其在样品系与晶体笛卡尔系中的坐标分量满足：

$$
\mathbf{v}_c = g\,\mathbf{v}_s, \qquad \mathbf{v}_s = g^T\,\mathbf{v}_c
$$

因此，$g$ 的第 1、2、3 列分别是样品 $\mathrm{RD}$、$\mathrm{TD}$、$\mathrm{ND}$ 方向在晶体坐标系中的单位矢量；$g$ 的第 1、2、3 行分别是晶体 $[100]_c$、$[010]_c$、$[001]_c$ 方向在样品坐标系中的单位矢量。

### 3.2 旋转矩阵反解欧拉角与万向锁处理

函数 `rotmat_to_euler(R)` 由 $g$ 精确反解 $(\varphi_1, \Phi, \varphi_2)$：

1. **高精度极角 $\Phi$**：为避免 $\Phi \to 0^\circ$ 或 $180^\circ$ 时 $\arccos(g_{22})$ 因 $1-\cos\Phi \approx \Phi^2/2$ 丢失约半数浮点有效位，采用对称正弦模长与双参数反正切：

$$
\sin\Phi = \frac{1}{2}\!\left(\sqrt{g_{02}^2 + g_{12}^2} + \sqrt{g_{20}^2 + g_{21}^2}\right), \qquad
\Phi = \operatorname{atan2}(\sin\Phi,\; g_{22}) \in [0, \pi]
$$

2. **常规分支（$\sin\Phi > 10^{-10}$）**：

$$
\varphi_1 = \operatorname{atan2}(g_{20},\; -g_{21}), \qquad \varphi_2 = \operatorname{atan2}(g_{02},\; g_{12})
$$

3. **万向锁退化分支（$\sin\Phi \le 10^{-10}$）**：固定 $\varphi_2 = 0^\circ$，并利用对角与反对称组合最小化数值噪声：

$$
\varphi_1 = \begin{cases}
\operatorname{atan2}\!\left(\tfrac{1}{2}(g_{01}-g_{10}),\; \tfrac{1}{2}(g_{00}+g_{11})\right), & g_{22} \ge 0 \quad (\Phi \approx 0^\circ) \\[6pt]
\operatorname{atan2}\!\left(\tfrac{1}{2}(g_{01}+g_{10}),\; \tfrac{1}{2}(g_{00}-g_{11})\right), & g_{22} < 0 \quad (\Phi \approx 180^\circ)
\end{cases}
$$

最终将 $\varphi_1, \varphi_2$ 规范化至 $[0^\circ, 360^\circ)$，$\Phi \in [0^\circ, 180^\circ]$。实测跨 $5000$ 个随机取向与 $\Phi \in \{0^\circ, 10^{-6\circ}, 180^\circ - 10^{-6\circ}, 180^\circ\}$ 极端万向锁点，矩阵重构最大误差 $< 2 \times 10^{-15}$。

### 3.3 单位四元数同态与 Shepperd 算法

OpenCrystal 采用标量优先单位四元数 $q = (w, x, y, z) \in S^3$，配标准 Hamilton 乘法（`quat_mul`）：

$$
q_a \otimes q_b = \begin{pmatrix}
w_a w_b - x_a x_b - y_a y_b - z_a z_b \\
w_a x_b + x_a w_b + y_a z_b - z_a y_b \\
w_a y_b - x_a z_b + y_a w_b + z_a x_b \\
w_a z_b + x_a y_b - y_a x_b + z_a w_b
\end{pmatrix}
$$

四元数到旋转矩阵的映射 $\Phi: SU(2) \to SO(3)$（`quat_to_rotmat`）定义为标准群同态：

$$
\Phi(q) = \begin{pmatrix}
1 - 2(y^2+z^2) & 2(xy - wz) & 2(xz + wy) \\
2(xy + wz) & 1 - 2(x^2+z^2) & 2(yz - wx) \\
2(xz - wy) & 2(yz + wx) & 1 - 2(x^2+y^2)
\end{pmatrix}
$$

该映射严格保持乘法顺序与转置：

$$
\Phi(q_a \otimes q_b) = \Phi(q_a)\,\Phi(q_b), \qquad \Phi(q^*) = \Phi(q)^T, \qquad \Phi(-q) = \Phi(q)
$$

为使 `quat_to_rotmat(euler_to_quat(e)) == euler_to_rotmat(e)` 恒等成立，将三个被动旋转四元数 $q_z^p(\varphi_2) \otimes q_x^p(\Phi) \otimes q_z^p(\varphi_1)$ 展开，得到 Bunge 欧拉角到被动四元数的精确转换公式（`euler_to_quat`）：

$$
q = \begin{pmatrix}
\cos\frac{\Phi}{2}\cos\frac{\varphi_1 + \varphi_2}{2} \\[4pt]
-\sin\frac{\Phi}{2}\cos\frac{\varphi_1 - \varphi_2}{2} \\[4pt]
-\sin\frac{\Phi}{2}\sin\frac{\varphi_1 - \varphi_2}{2} \\[4pt]
-\cos\frac{\Phi}{2}\sin\frac{\varphi_1 + \varphi_2}{2}
\end{pmatrix}
$$

所有输出四元数均经 `_canonicalize_quat` 单位化并消除 $q \sim -q$ 双重覆盖歧义：保证 $w > 0$；当 $|w| \le 10^{-12}$ 时，保证首个非零分量 $> 0$。

矩阵到四元数的逆变换 `rotmat_to_quat(R)` 采用 **Shepperd (1978)** 向量化四分支算法：按 $\max(\mathrm{tr}(R),\, R_{00},\, R_{11},\, R_{22})$ 择取最大分母分支计算，避免接近 $180^\circ$ 旋转时的除零与精度退化：

- 分支 0（$\mathrm{tr}(R)$ 最大）：$s = 2\sqrt{1+R_{00}+R_{11}+R_{22}}$，$q = \big(\tfrac{s}{4},\; \tfrac{R_{21}-R_{12}}{s},\; \tfrac{R_{02}-R_{20}}{s},\; \tfrac{R_{10}-R_{01}}{s}\big)$；
- 分支 1（$R_{00}$ 最大）：$s = 2\sqrt{1+R_{00}-R_{11}-R_{22}}$，$q = \big(\tfrac{R_{21}-R_{12}}{s},\; \tfrac{s}{4},\; \tfrac{R_{01}+R_{10}}{s},\; \tfrac{R_{02}+R_{20}}{s}\big)$；
- 分支 2（$R_{11}$ 最大）：$s = 2\sqrt{1+R_{11}-R_{00}-R_{22}}$，$q = \big(\tfrac{R_{02}-R_{20}}{s},\; \tfrac{R_{01}+R_{10}}{s},\; \tfrac{s}{4},\; \tfrac{R_{12}+R_{21}}{s}\big)$；
- 分支 3（$R_{22}$ 最大）：$s = 2\sqrt{1+R_{22}-R_{00}-R_{11}}$，$q = \big(\tfrac{R_{10}-R_{01}}{s},\; \tfrac{R_{02}+R_{20}}{s},\; \tfrac{R_{12}+R_{21}}{s},\; \tfrac{s}{4}\big)$。

`quat_to_euler(q)` 通过 `rotmat_to_euler(quat_to_rotmat(q))` 实现，保证三种表示在机器精度级别完全自洽。

---

## 4. 晶体对称群、取向差与四元数平均

### 4.1 11 个 Laue 群对称四元数生成

函数 `get_symmetry_quats(laue_group)` 预构建并缓存全部 11 个真旋转点群的单位四元数集合 $S$（所有群均通过乘法封闭性与单位模长自动化验证）：

- **Laue 1（$C_1$，1）**：$(1,0,0,0)$；
- **Laue 2（$C_2$，2）**：$C_1 \cup \{(0,0,1,0)\}$（绕 $b$ 轴 $180^\circ$）；
- **Laue 3（$D_2$，4）**：$\{(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)\}$；
- **Laue 4/5（$C_4/D_4$，4/8）**：绕 $Z_c$ 的 $k\cdot 90^\circ$ 旋转（$k=0..3$），$D_4$ 另加 $[100],[010],[110],[1\bar{1}0]$ 四个 $180^\circ$ 二次轴；
- **Laue 6/7（$C_3/D_3$，3/6）**：绕 $Z_c$ 的 $0^\circ, \pm 120^\circ$ 旋转，$D_3$ 另加 $X_cY_c$ 面内 $0^\circ, 60^\circ, 120^\circ$ 三个二次轴；
- **Laue 8/9（$C_6/D_6$，6/12）**：绕 $Z_c$ 的 $k\cdot 60^\circ$ 旋转（$k=0..5$），$D_6$ 另加面内 $k\cdot 30^\circ$ 六个二次轴；
- **Laue 10（$T$，12）**：$D_2$（4 个）与 8 个绕 $\langle 111\rangle$ 的三次轴 $\big(\tfrac{1}{2}, \pm\tfrac{1}{2}, \pm\tfrac{1}{2}, \pm\tfrac{1}{2}\big)$；
- **Laue 11（$O$，24）**：$T$（12 个）另加 6 个绕 $\langle 100\rangle$ 的 $\pm 90^\circ$ 四次轴 $\big(\tfrac{1}{\sqrt{2}}, \pm\tfrac{1}{\sqrt{2}}, 0, 0\big)_{\text{perm}}$ 与 6 个绕 $\langle 110\rangle$ 的 $180^\circ$ 二次轴 $\big(0, \tfrac{1}{\sqrt{2}}, \pm\tfrac{1}{\sqrt{2}}, 0\big)_{\text{perm}}$。

### 4.2 取向差定义与 Grimmer (1974) 立方解析公式

被动约定下，晶体对称操作左乘于取向矩阵：$g \sim S_i g$（$q \sim s_i \otimes q$）。两个同相晶粒取向 $g_1, g_2$ 之间在晶体坐标系中的相对取向定义为：

$$
\Delta g = g_2 g_1^T \;\longleftrightarrow\; \Delta q = q_2 \otimes q_1^*
$$

其所有晶体学等效取向差构成双陪集 $\{s_j \otimes \Delta q \otimes s_i^* \mid s_i, s_j \in S\}$（加上交换两晶粒引起的共轭 $\Delta q^*$）。由于四元数标量部满足循环不变性 $w(s_j \otimes \Delta q \otimes s_i^*) = w((s_i^* \otimes s_j) \otimes \Delta q)$，且群 $S$ 对共轭封闭（$s \in S \Leftrightarrow s^* \in S$），最小取向差角 $\omega$ 仅需单次群遍历：

$$
w_{\max} = \max_{s \in S} \lvert w(s \otimes \Delta q)\rvert = \max_{s \in S} \lvert s \cdot \Delta q\rvert, \qquad
\omega = 2\arccos\!\big(\operatorname{clip}(w_{\max}, 0, 1)\big)
$$

- **立方高对称（`laue_group == 11`）——Grimmer (1974) 解析加速**：
  对 $\Delta q = (q_0, q_1, q_2, q_3)$ 的各分量绝对值升序排列得 $0 \le a_0 \le a_1 \le a_2 \le a_3$。按 $O$ 群 24 个四元数的三类结构（4 个单位轴、12 个 $\frac{1}{\sqrt{2}}(\pm 1, \pm 1, 0, 0)$、8 个 $\frac{1}{2}(\pm 1, \pm 1, \pm 1, \pm 1)$）直接求极大值：

$$
w_{\max} = \max\!\left(a_3,\; \frac{a_3 + a_2}{\sqrt{2}},\; \frac{a_0 + a_1 + a_2 + a_3}{2}\right)
$$

  该闭式解与 24-操作暴力遍历在数学上严格等价（实测 2000 对随机取向最大偏差 $< 10^{-12\circ}$），无需构造 $(N, 24)$ 中间张量。当 $a_0 = (3-2\sqrt{2})a_3,\, a_1 = a_2 = (\sqrt{2}-1)a_3$ 时取得极小 $w_{\max} = \frac{1+\sqrt{2}}{2\sqrt{2}} \approx 0.853553$，给出立方系 Mackenzie 理论最大取向差角 $\omega_{\max} = 2\arccos(w_{\max}) = 62.79942^\circ$。
- **非立方对称（`laue_group in 1..10`）**：通过单次 BLAS 矩阵乘 `np.max(np.abs(dq @ S.T), axis=-1)` 精确计算。

### 4.3 基本区取向差轴角（`disorientation_axis_angle`）

首先求取最大化 $\lvert s_k^* \cdot \Delta q\rvert$ 的对称算子 $s_k$ 并计算 $q_{\min} = \pm s_k \otimes \Delta q$（使 $w_{\min} \ge 0$），从中提取角度 $\omega = 2\arccos(w_{\min})$ 与单位轴 $\hat{\mathbf{n}} = \mathbf{v}_{\min} / \lVert \mathbf{v}_{\min}\rVert_2$（当 $\lVert\mathbf{v}_{\min}\rVert_2 \le 10^{-12}$ 时退化取 $[1,0,0]$）。随后利用 Laue 群共轭与晶粒互换反演（$\hat{\mathbf{n}} \to -\hat{\mathbf{n}}$），由 `_fold_axis_to_fz` 将旋转轴约简至标准基本区（FZ）：

| Laue 群 | 基本区轴约束条件 |
| :--- | :--- |
| **11**（立方高 $m\bar{3}m$） | $n_x \ge n_y \ge n_z \ge 0$（三顶点 $[100], [110], [111]$） |
| **10**（立方低 $m\bar{3}$） | $n_x \ge \max(n_y, n_z) \ge 0$（循环置换 + 符号翻转） |
| **9**（六方高 $6/mmm$） | $n_z \ge 0,\; \phi \in [0^\circ, 30^\circ]$ |
| **8**（六方低 $6/m$） | $n_z \ge 0,\; \phi \in [0^\circ, 60^\circ)$ |
| **7**（三方高 $\bar{3}m$） | $n_z \ge 0,\; \phi \in [0^\circ, 60^\circ]$ |
| **6**（三方低 $\bar{3}$） | $n_z \ge 0,\; \phi \in [0^\circ, 120^\circ)$ |
| **5**（四方高 $4/mmm$） | $n_z \ge 0,\; n_x \ge n_y \ge 0$（$\phi \in [0^\circ, 45^\circ]$） |
| **4**（四方低 $4/m$） | $n_z \ge 0,\; n_x \ge 0,\; n_y \ge 0$（$\phi \in [0^\circ, 90^\circ)$） |
| **3**（正交 $mmm$） | $n_x \ge 0,\; n_y \ge 0,\; n_z \ge 0$ |
| **2**（单斜 $2/m$） | $n_y \ge 0,\; n_z \ge 0$（利用反演与 $C_{2y}$） |
| **1**（三斜 $\bar{1}$） | $n_z \ge 0$（若 $n_z=0$ 则首个非零分量为正） |

### 4.4 对称对齐 Markley (2007) 四元数平均

对于晶粒内 $N$ 个取向四元数 $\{q_i\}_{i=1}^N$（可能跨越对称基本区边界或带 $\pm q$ 符号翻转），`mean_quaternion` 与 `grains.py` 的 `_batched_markley_mean` 采用迭代对称对齐 + **Markley (2007)** 特征值平均算法：

1. 初始化参考取向 $q_{\mathrm{ref}}$（`mean_quaternion` 取 $q_1$，批处理晶粒平均取排序中位像素 $q_{\lfloor N/2\rfloor}$）。
2. **对称对齐**：利用恒等式 $(s \otimes q_i) \cdot q_{\mathrm{ref}} = s \cdot (q_{\mathrm{ref}} \otimes q_i^*)$，对每个像素选择使 $\lvert s_k \cdot (q_{\mathrm{ref}} \otimes q_i^*)\rvert$ 最大的对称算子 $s_{k(i)} \in S$，得对齐四元数 $\tilde{q}_i = s_{k(i)} \otimes q_i$。
3. **散度矩阵最大特征向量**：构造 $4\times 4$ 对称半正定散度矩阵（对 $\tilde{q}_i \to -\tilde{q}_i$ 天然不变）：

$$
M = \frac{1}{N} \sum_{i=1}^N \tilde{q}_i \tilde{q}_i^T
$$

   求 $M$ 最大特征值对应的单位特征向量 $\bar{q} = \arg\max_{\lVert q\rVert=1} q^T M q$，该解严格最小化平均弦距离 $\sum_i \lVert \Phi(q) - \Phi(\tilde{q}_i)\rVert_F^2$。
4. 以 $\bar{q}$ 更新 $q_{\mathrm{ref}}$ 并重复迭代（`mean_quaternion` 最多 5 轮，收敛阈值 $1 - \lvert \bar{q}_{\mathrm{new}}\cdot q_{\mathrm{ref}}\rvert < 10^{-12}$；批处理 `_batched_markley_mean` 执行 2 轮即可在大变形晶粒中充分收敛）。

---

## 5. 反极图 (IPF) 标准着色与密勒指数约简

### 5.1 球面单位顶点重心坐标与 AZtecCrystal / TSL 鲜明配色

给定样品参考方向单位矢量 $\mathbf{d}_s$（`X`/`RD`=$[1,0,0]$，`Y`/`TD`=$[0,1,0]$，`Z`/`ND`=$[0,0,1]$ 或任意三维矢量），每个已标定像素的对应晶体方向为：

$$
\mathbf{v}_c = g\,\mathbf{d}_s, \qquad \hat{\mathbf{v}}_c = \frac{\mathbf{v}_c}{\lVert\mathbf{v}_c\rVert_2}
$$

将 $\hat{\mathbf{v}}_c$ 折叠至该晶系的标准反极图基本扇区（SST）中，再在三个**单位顶点基矢** $(\hat{\mathbf{e}}_R, \hat{\mathbf{e}}_G, \hat{\mathbf{e}}_B)$ 下分解 $\hat{\mathbf{v}}' = w_R\hat{\mathbf{e}}_R + w_G\hat{\mathbf{e}}_G + w_B\hat{\mathbf{e}}_B$（保证白点 $w_R=w_G=w_B$ 精确居中于赤平三角形几何中心附近）：

| 晶系 | 基本扇区折叠坐标 $(x', y', z')$ | 三原色顶点（R / G / B） | 非负重心权重 $(w_R, w_G, w_B)$ |
| :--- | :--- | :--- | :--- |
| **Cubic** | $\lvert\hat{\mathbf{v}}_c\rvert$ 升序排列得 $0 \le y' \le x' \le z'$ | $[001]$ / $[011]$ / $[111]$ | $(z'-x',\; \sqrt{2}(x'-y'),\; \sqrt{3}\,y')$ |
| **Hexagonal (HCP)** | $z'=\lvert v_z\rvert$, $\phi' = \min(\phi \bmod 60^\circ,\, 60^\circ - (\phi \bmod 60^\circ)) \in [0^\circ, 30^\circ]$ | $[0001]$ / $[2\bar{1}\bar{1}0]$ / $[10\bar{1}0]$ | $(z',\; x' - \sqrt{3}\,y',\; 2y')$ |
| **Trigonal** | $z'=\lvert v_z\rvert$, $\phi' = \min(\phi \bmod 120^\circ,\, 120^\circ - (\phi \bmod 120^\circ)) \in [0^\circ, 60^\circ]$ | $[0001]$ / $[2\bar{1}\bar{1}0]$ / $[11\bar{2}0]$ | $(z',\; x' - \frac{1}{\sqrt{3}}y',\; \frac{2}{\sqrt{3}}y')$ |
| **Tetragonal** | $z'=\lvert v_z\rvert$, $x'=\max(\lvert v_x\rvert,\lvert v_y\rvert)$, $y'=\min(\lvert v_x\rvert,\lvert v_y\rvert)$ | $[001]$ / $[100]$ / $[110]$ | $(z',\; x'-y',\; \sqrt{2}\,y')$ |
| **Orthorhombic / Mono / Tric** | $(x',y',z') = (\lvert v_x\rvert, \lvert v_y\rvert, \lvert v_z\rvert)$ | $[001]$ / $[100]$ / $[010]$ | $(z',\; x',\; y')$ |

随后执行最大值归一化与 Gamma 提亮（$\gamma = 0.72$），使三个顶点严格保持纯三原色 $(255,0,0)$、$(0,255,0)$、$(0,0,255)$，棱边呈纯黄/青/品红过渡，中心呈高亮纯白，未标定像素（`phase == 0`）置纯黑 $(0,0,0)$：

$$
(R, G, B) = \operatorname{rint}\!\left[255 \cdot \left(\frac{\max(w_R,0),\, \max(w_G,0),\, \max(w_B,0)}{\max(w_R, w_G, w_B)}\right)^{0.72}\right]
$$

### 5.2 反极图色键渲染（`render_ipf_key`）

色键采用南极 $(0,0,-1)$ 基准的赤平投影（Stereographic Projection），将图像像素 $(X, Y)$ 逆映射回上半球单位矢量：

$$
v_x = \frac{2X}{1 + X^2 + Y^2}, \qquad v_y = \frac{2Y}{1 + X^2 + Y^2}, \qquad v_z = \frac{1 - X^2 - Y^2}{1 + X^2 + Y^2}
$$

对于立方晶系，$[001]$ 位于 $(0,0)$，$[011]$ 位于 $(\sqrt{2}-1, 0)$，$[111]$ 位于 $(\frac{\sqrt{3}-1}{2}, \frac{\sqrt{3}-1}{2})$，棱边 $x=z$ 自然映射为精确圆弧 $(X+1)^2+Y^2=2$。扇区边界加入 $2/\mathrm{scale}$ 的亚像素容差以确保锐角顶点像素精确保持纯 RGB，同时在扇区外围 1 像素膨胀绘制暗灰描边 `(36, 36, 36, 230)`。

### 5.3 密勒指数约简与经典织构组分校验

函数 `crystal_direction_to_miller(vec, max_index=6)` 在 $[0, m]^3$ 内预缓存全部互质（$\gcd(h,k,l)=1$）正整数三元组并按 $h^2+k^2+l^2$ 升序排列，最大化 $\lvert\hat{\mathbf{v}}\rvert \cdot \hat{\mathbf{u}}_{hkl}$（余弦容差 $10^{-9}$ 内优先选低指数），再恢复原始符号。函数 `euler_to_hkl_uvw(euler_deg)` 对 $g$ 的第 3 列（$\parallel \mathrm{ND}$）与第 1 列（$\parallel \mathrm{RD}$）分别约简，输出 $((h,k,l),\,(u,v,w))$。典型立方织构精确验证值如下：

| 织构组分 | Bunge 欧拉角 $(\varphi_1, \Phi, \varphi_2)$ | 理想晶面/晶向 $\{hkl\}\langle uvw\rangle$ | `euler_to_hkl_uvw` 输出 | IPF-Z 颜色 |
| :--- | :---: | :---: | :---: | :--- |
| **Cube** | $(0^\circ,\; 0^\circ,\; 0^\circ)$ | $\{001\}\langle 100\rangle$ | `(0,0,1)`, `(1,0,0)` | 纯红 `(255, 0, 0)` |
| **Goss** | $(0^\circ,\; 45^\circ,\; 0^\circ)$ 或 $(90^\circ,\; 90^\circ,\; 45^\circ)$ | $\{011\}\langle 100\rangle$ / $\{110\}\langle 001\rangle$ | `(0,1,1),(1,0,0)` / `(1,1,0),(0,0,1)` | 纯绿 `(0, 255, 0)` |
| **Copper** | $(90^\circ,\; 35.264^\circ,\; 45^\circ)$ | $\{112\}\langle 111\rangle$ | `(1,1,2)`, `(-1,-1,1)` | 紫红过渡 |
| **Brass** | $(35.264^\circ,\; 45^\circ,\; 0^\circ)$ | $\{011\}\langle 211\rangle$ | `(0,1,1)`, `(2,-1,1)` | 纯绿 `(0, 255, 0)` |
| **$\gamma$-fiber** | $(\varphi_1,\; 54.736^\circ,\; 45^\circ)$ | $\{111\} \parallel \mathrm{ND}$ | `(1,1,1)`, 任意 $\perp [111]$ | 纯蓝 `(0, 0, 255)` |
| **$\alpha$-fiber** | $(0^\circ,\; \Phi,\; 45^\circ)$ | $\langle 110\rangle \parallel \mathrm{RD}$ | 随 $\Phi$ 变化, `(1,-1,0)` | 红 $\to$ 蓝 |

---

## 6. 晶粒重构、形貌统计与 GROD/GOS

实现在 `opencrystal/core/grains.py`（`reconstruct_grains` 与 `GrainResult`）。

### 6.1 稀疏图连通分量分割

1. **像素连边准则**：对于所有已标定相邻像素对 $(p_a, p_b)$（默认 4-邻域，亦支持 `connectivity=8` 含对角邻域），当且仅当两者属于**同一物相**（$\text{phase}_a = \text{phase}_b > 0$）且按该相 Laue 群计算的最小取向差满足：

$$
\omega(q_a, q_b;\, L_{\text{phase}}) < \theta_{\text{thresh}} \qquad (\text{默认 }\theta_{\text{thresh}} = 10.0^\circ)
$$

   在稀疏无向图 $G=(V, E)$ 中加入边 $(p_a, p_b)$。
2. **连通分量与最小面积过滤**：调用 `scipy.sparse.csgraph.connected_components` 提取全部连通分量；剔除未标定分量及像素数 $N_i < N_{\min}$（默认 `min_pixels = 5`）的细碎噪点簇（置 `grain_id = 0`）。
3. **确定性编号**：有效晶粒按面积降序稳定排序（`mergesort`），依次编号为 $1, 2, \dots, N_{\text{grains}}$。

### 6.2 形貌参数与 ASTM E112 晶粒度

对第 $i$ 个晶粒（含 $N_i$ 个像素，单像素面积 $a_{\text{px}} = \Delta x \cdot \Delta y$）：

- **晶粒面积与等效圆直径（ECD）**：

$$
A_i = N_i \cdot \Delta x\,\Delta y \quad (\mu\text{m}^2), \qquad
d_{\mathrm{ECD}, i} = 2\sqrt{\frac{A_i}{\pi}} \quad (\mu\text{m})
$$

- **面积加权平均晶粒尺寸**（`summary_stats`）：

$$
\bar{d}_{\text{area}} = \frac{\sum_{i=1}^{N} A_i \, d_{\mathrm{ECD}, i}}{\sum_{i=1}^{N} A_i}
$$

- **ASTM E112 晶粒度级别 $G$**：按照标准定义，100× 放大率下每平方英寸（对应实际面积 $0.064516\text{ mm}^2 = 64516\,\mu\text{m}^2$）内含 $n = 2^{G-1}$ 个晶粒，由平均晶粒面积 $\bar{A} = \frac{1}{N}\sum_{i=1}^N A_i$（$\mu\text{m}^2$）计算：

$$
G = 1 + \log_2\!\left(\frac{64516.0}{\bar{A}}\right)
$$

- **连续区域 PCA 协方差矩阵与长宽比（Aspect Ratio）**：
  对晶粒内各像素相对质心 $(\bar{x}_i, \bar{y}_i)$ 的物理偏移 $(\delta x_k, \delta y_k)$，计入单个矩形像素自身的平行轴惯性矩修正项 $\Delta x^2/12$ 与 $\Delta y^2/12$，保证矩形与单行/单列像素带得到严格连续几何长宽比：

$$
C_{xx} = \frac{1}{N_i}\sum_{k \in i}\delta x_k^2 + \frac{\Delta x^2}{12}, \qquad
C_{yy} = \frac{1}{N_i}\sum_{k \in i}\delta y_k^2 + \frac{\Delta y^2}{12}, \qquad
C_{xy} = \frac{1}{N_i}\sum_{k \in i}\delta x_k \delta y_k
$$

  $2\times 2$ 对称矩阵 $C$ 的两特征值为 $\lambda_{\max,\min} = \frac{1}{2}\!\left((C_{xx}+C_{yy}) \pm \sqrt{(C_{xx}-C_{yy})^2 + 4C_{xy}^2}\right)$，晶粒长宽比为：

$$
\mathrm{AR}_i = \max\!\left(1.0,\; \sqrt{\frac{\lambda_{\max}}{\max(\lambda_{\min},\, 10^{-18})}}\right)
$$

### 6.3 GROD 与 GOS 定义

每个有效晶粒 $i$ 通过批处理对称对齐 Markley 平均求得晶粒平均四元数 $\bar{q}_i$（及对应欧拉角 `grain_mean_euler`）。

- **晶粒参考取向偏差（GROD, Grain Reference Orientation Deviation）**：晶粒 $i$ 中每个像素 $p$ 与其所属晶粒平均取向的最小取向差角：

$$
\mathrm{GROD}(p) = \omega(q_p,\, \bar{q}_i;\, L_i) \quad (^\circ)
$$

- **晶粒取向展宽（GOS, Grain Orientation Spread）**：晶粒 $i$ 内所有像素 GROD 的算术均值：

$$
\mathrm{GOS}_i = \frac{1}{N_i} \sum_{p \in i} \mathrm{GROD}(p) \quad (^\circ)
$$

未归属有效晶粒的像素（`grain_id == 0`）在 `grod_map` 与 `gos_map` 中标记为 `NaN`。

---

## 7. 晶界网络与立方 CSL 特殊晶界

实现在 `opencrystal/core/grains.py`（`analyze_boundaries` 与 `BoundaryResult`）。

### 7.1 像素边网与晶界分类统计

像素间边界定义在规则网格的内部邻接边上，确保线段精确落于像素缝隙而非像素中心：

- **水平边**（`h_*`，形状 $(n_y-1, n_x)$）：分隔像素 $(r, c)$ 与 $(r+1, c)$，物理长度 $\Delta x$，图像渲染线段为 $(c-0.5,\, r+0.5) \to (c+0.5,\, r+0.5)$；
- **垂直边**（`v_*`，形状 $(n_y, n_x-1)$）：分隔像素 $(r, c)$ 与 $(r, c+1)$，物理长度 $\Delta y$，图像渲染线段为 $(c+0.5,\, r-0.5) \to (c+0.5,\, r+0.5)$。

各类边界长度（$\mu\text{m}$）按对应边长累加，默认分类阈值：

- **小角度晶界（LAGB）**：同相且 $2.0^\circ \le \omega < 15.0^\circ$；
- **大角度晶界（HAGB）**：同相且 $\omega \ge 15.0^\circ$；
- **相界（Phase Boundary）**：两邻接像素均已标定且 $\text{phase}_a \ne \text{phase}_b$（其取向差角在 `h_angle`/`v_angle` 中置 `NaN`）；
- **比例口径**：`lagb_pct`、`hagb_pct`、`phase_boundary_pct` 均以总边界长度 $L_{\text{total}} = L_{\text{LAGB}} + L_{\text{HAGB}} + L_{\text{phase}}$ 为分母；各 $\Sigma$ 特殊晶界同时报告占大角度晶界比例 `pct_of_hagb`（$= 100 L_\Sigma / L_{\text{HAGB}}$）与占总同相晶界比例 `pct_of_total_gb`（$= 100 L_\Sigma / (L_{\text{LAGB}}+L_{\text{HAGB}})$）。

### 7.2 精确立方双陪集匹配与 Brandon 判据

仅判断取向差角是否接近理想角会造成大量误判（例如 $60^\circ\langle 100\rangle$ 与 $60^\circ\langle 111\rangle$ 具有相同角度但旋转轴完全不同）。OpenCrystal 对所有立方高对称相（`laue_group == 11`）采用**严格三维 $SO(3)$ 双陪集匹配**：

1. **双陪集预构建与缓存**（`_get_cubic_csl_coset`）：对目标 $\Sigma$ 的全部理想变体 $q_{\mathrm{CSL}}^{(v)}$，构建并去重所有晶体学等效四元数集合：

$$
\mathcal{C}_\Sigma = \bigcup_{v} \left(S \otimes q_{\mathrm{CSL}}^{(v)} \otimes S \;\cup\; S \otimes (q_{\mathrm{CSL}}^{(v)})^* \otimes S\right) \big/ \{\pm 1\}
$$

2. **角窗口三角不等式预筛**：利用 $SO(3)$ 测地距离三角不等式 $\lvert \omega(\Delta q) - \omega_{\mathrm{CSL}}\rvert \le \Delta\theta(\Delta q, q_{\mathrm{CSL}})$，仅对满足 $\omega \ge \theta_{\min}$（默认 `min_angle_deg=2.0°`）且处于目标 $\Sigma$ 角度窗口内的候选边计算四元数差 $\Delta q = q_b \otimes q_a^*$。
3. **精确偏离角与 Brandon (1966) 判据**：计算候选边到双陪集的最小三维旋转偏离角：

$$
\Delta\theta_\Sigma(\Delta q) = 2\arccos\!\left(\max_{c \in \mathcal{C}_\Sigma} \lvert \Delta q \cdot c\rvert\right)
$$

   当满足 Brandon 容差判据（默认 `brandon_factor = 1.0`）：

$$
\Delta\theta_\Sigma(\Delta q) \le \Delta\theta_{\max}(\Sigma) = \frac{15.0^\circ}{\sqrt{\Sigma}} \cdot f_{\text{Brandon}}
$$

   即判定为 $\Sigma$ 特殊晶界。当多个请求的 $\Sigma$ 存在容差重叠时，按 $\Sigma$ **从小到大**（优先低 $\Sigma$ 值，如 $\Sigma 3$ 优先于更高次重合晶界）依次归属；默认检测集合 `csl_sigmas = (3, 5, 7, 9, 11, 27)`。

### 7.3 立方 Σ3–Σ29 完整理想轴角与容差表

`CSL_DEFINITIONS` 共内置 13 组 $\Sigma$、20 个精确变体（全部角度由精确反正切公式生成）：

| $\Sigma$ | 变体 | 理想轴 $\langle uvw\rangle$ | 理想角解析式 | 理想角 (°) | Brandon 容差 $15^\circ/\sqrt{\Sigma}$ (°) | 去重双陪集规模 $\lvert\mathcal{C}_\Sigma\rvert$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **3** | $\Sigma 3$ | $\langle 111\rangle$ | $60^\circ$ | $60.000^\circ$ | $8.660^\circ$ | 96 |
| **5** | $\Sigma 5$ | $\langle 100\rangle$ | $2\arctan(1/3)$ | $36.870^\circ$ | $6.708^\circ$ | 144 |
| **7** | $\Sigma 7$ | $\langle 111\rangle$ | $2\arctan(\sqrt{3}/5)$ | $38.213^\circ$ | $5.669^\circ$ | 192 |
| **9** | $\Sigma 9$ | $\langle 110\rangle$ | $2\arctan(\sqrt{2}/4)$ | $38.942^\circ$ | $5.000^\circ$ | 288 |
| **11** | $\Sigma 11$ | $\langle 110\rangle$ | $2\arctan(\sqrt{2}/3)$ | $50.479^\circ$ | $4.523^\circ$ | 288 |
| **13** | $\Sigma 13\text{a}$ | $\langle 100\rangle$ | $2\arctan(1/5)$ | $22.620^\circ$ | $4.160^\circ$ | 336 |
| **13** | $\Sigma 13\text{b}$ | $\langle 111\rangle$ | $2\arctan(\sqrt{3}/7)$ | $27.796^\circ$ | $4.160^\circ$ | 336 |
| **15** | $\Sigma 15$ | $\langle 210\rangle$ | $2\arctan(\sqrt{5}/5)$ | $48.190^\circ$ | $3.873^\circ$ | 576 |
| **17** | $\Sigma 17\text{a}$ | $\langle 100\rangle$ | $2\arctan(1/4)$ | $28.072^\circ$ | $3.638^\circ$ | 432 |
| **17** | $\Sigma 17\text{b}$ | $\langle 221\rangle$ | $2\arctan(3/5)$ | $61.928^\circ$ | $3.638^\circ$ | 432 |
| **19** | $\Sigma 19\text{a}$ | $\langle 110\rangle$ | $2\arctan(\sqrt{2}/6)$ | $26.525^\circ$ | $3.441^\circ$ | 480 |
| **19** | $\Sigma 19\text{b}$ | $\langle 111\rangle$ | $2\arctan(\sqrt{3}/4)$ | $46.826^\circ$ | $3.441^\circ$ | 480 |
| **21** | $\Sigma 21\text{a}$ | $\langle 111\rangle$ | $2\arctan(\sqrt{3}/9)$ | $21.787^\circ$ | $3.273^\circ$ | 768 |
| **21** | $\Sigma 21\text{b}$ | $\langle 211\rangle$ | $2\arctan(\sqrt{6}/6)$ | $44.415^\circ$ | $3.273^\circ$ | 768 |
| **25** | $\Sigma 25\text{a}$ | $\langle 100\rangle$ | $2\arctan(1/7)$ | $16.260^\circ$ | $3.000^\circ$ | 720 |
| **25** | $\Sigma 25\text{b}$ | $\langle 331\rangle$ | $2\arctan(\sqrt{19}/9)$ | $51.684^\circ$ | $3.000^\circ$ | 720 |
| **27** | $\Sigma 27\text{a}$ | $\langle 110\rangle$ | $2\arctan(\sqrt{2}/5)$ | $31.586^\circ$ | $2.887^\circ$ | 864 |
| **27** | $\Sigma 27\text{b}$ | $\langle 210\rangle$ | $2\arctan(\sqrt{5}/7)$ | $35.431^\circ$ | $2.887^\circ$ | 864 |
| **29** | $\Sigma 29\text{a}$ | $\langle 100\rangle$ | $2\arctan(2/5)$ | $43.603^\circ$ | $2.785^\circ$ | 720 |
| **29** | $\Sigma 29\text{b}$ | $\langle 221\rangle$ | $2\arctan(3/7)$ | $46.397^\circ$ | $2.785^\circ$ | 720 |

> **孪晶相交法则**：在 FCC 晶体中，两条不同 $\{111\}$ 晶面的 $\Sigma 3$ 退火孪晶相交时，由群乘积关系 $\Sigma 3 \times \Sigma 3 \to \Sigma 9$，其交界处自然形成精确 $38.942^\circ\langle 110\rangle$ 的 $\Sigma 9$ 晶界；$\Sigma 3 \times \Sigma 9 \to \Sigma 27\text{a}/\text{b}$。

---

## 8. 局部应变 (KAM)、GND 位错密度与再结晶分级

实现在 `opencrystal/core/strain.py`。

### 8.1 核平均取向差（KAM, Kernel Average Misorientation）

对奇数核尺寸 $k \in \{3, 5, 7\}$（核半径 $r = (k-1)/2 \in \{1, 2, 3\}$），像素 $p=(r_0, c_0)$ 的邻域集合 $\mathcal{N}_k(p)$ 定义为：

- **全核模式**（`perimeter_only=False`，默认）：切比雪夫距离 $1 \le \max(\lvert\Delta r\rvert, \lvert\Delta c\rvert) \le r$ 的所有邻点（3×3 为 8 点，5×5 为 24 点，7×7 为 48 点）；
- **外周界模式**（`perimeter_only=True`）：仅包含外层壳 $\max(\lvert\Delta r\rvert, \lvert\Delta c\rvert) = r$ 的邻点（3×3 为 8 点，5×5 为 16 点，7×7 为 24 点）。

剔除不同物相、未标定邻点及超过晶界截断阈值 $\theta_{\text{cut}}$（默认 `max_angle_deg = 5.0°`）的邻点对，构成有效集合 $\mathcal{N}_k^*(p) = \{q \in \mathcal{N}_k(p) \mid \text{phase}(q) = \text{phase}(p) > 0,\; \omega(p, q) \le \theta_{\text{cut}}\}$：

$$
\mathrm{KAM}(p) = \frac{1}{\lvert\mathcal{N}_k^*(p)\rvert} \sum_{q \in \mathcal{N}_k^*(p)} \omega(p, q) \quad (^\circ)
$$

若像素未标定或 $\mathcal{N}_k^*(p) = \varnothing$，输出 `NaN`。实现中利用对称性 $\omega(p, q)=\omega(q, p)$ 仅枚举半空间偏移 $(\Delta r > 0) \lor (\Delta r = 0 \land \Delta c > 0)$，将计算量减半。

### 8.2 Kubin–Mortensen 几何必需位错密度（GND）

函数 `compute_gnd` 采用 **Kubin & Mortensen (2003)** / **Gao et al. (1999)** 的标量位错密度估算模型：

$$
\rho_{\mathrm{GND}}(p) = \frac{\alpha \, \theta_{\mathrm{rad}}(p)}{u \, b} \quad (\text{m}^{-2})
$$

各物理量定义与默认取值：

- $\theta_{\mathrm{rad}}(p) = \mathrm{KAM}(p) \cdot \frac{\pi}{180}$：局部平均取向差角（弧度）；
- $\alpha$：晶界几何常数，默认 `alpha = 2.0`（对应纯倾转晶界；混合晶界常取 $2\text{–}4$）；
- $u = r \cdot \frac{\Delta x + \Delta y}{2} \times 10^{-6}\text{ m}$：测量核步距，其中 $r = (k-1)/2$ 为核半径；
- $b$：Burgers 矢量模长（m）。若未显式传入 `burgers_m`，则按每相的 `PhaseInfo.default_burgers_m` 自动推导：

| 晶格类型（`lattice_type_hint`） | 滑移 Burgers 矢量 | 模长公式 $b$（$a$ 为 `.ctf` 晶格常数，单位 Å） | 典型示例 |
| :--- | :---: | :---: | :--- |
| **FCC** | $\frac{a}{2}\langle 110\rangle$ | $b = \dfrac{a \times 10^{-10}}{\sqrt{2}}$ | CoCrFeMnNi ($a=3.59\text{ Å}$): $b = 2.539 \times 10^{-10}\text{ m}$ |
| **BCC** | $\frac{a}{2}\langle 111\rangle$ | $b = \dfrac{\sqrt{3}}{2}\, a \times 10^{-10}$ | Fe-BCC ($a=2.87\text{ Å}$): $b = 2.485 \times 10^{-10}\text{ m}$ |
| **HCP** | $\frac{a}{3}\langle 11\bar{2}0\rangle$ | $b = a \times 10^{-10}$ | Mg ($a=3.21\text{ Å}$): $b = 3.210 \times 10^{-10}\text{ m}$ |
| 其他立方/低对称回退 | — | $b = a \times 10^{-10}/\sqrt{2}$ | 默认回退 $a=3.60\text{ Å}$ |

> **`lattice_type_hint` 判定优先级**（`dataset.py`）：对立方相优先依据空间群（`225/227` $\to$ `FCC`，`229/221/217/204` $\to$ `BCC`）；次之匹配显式物相关键字（`FE-FCC`/`FCC`/`AUSTENITE`/`GAMMA`/`HEA`/`CONICR` vs `FE-BCC`/`BCC`/`FERRITE`/`ALPHA-FE`/`MARTENSITE`）；最后才进行带词边界正则 `(?<![A-Z])...(?![A-Z])` 的元素符号匹配（避免将 `CoCrFeMnNi-FCC` 中的 `Cr` 误判为 BCC）。

### 8.3 基于 GOS 的再结晶三分法（`compute_recrystallization`）

对属于有效晶粒（`grain_id > 0` 且已标定）的像素，按所属晶粒的 $\mathrm{GOS}$ 划分为三类（默认 `rex_threshold = 1.5°`, `def_threshold = 5.0°`），各面积分数之和严格等于 $1.0$：

| 类别编码 | 名称 | GOS 判据 | 标准 RGB 配色 |
| :---: | :--- | :--- | :--- |
| `0` | 未标定 / 过滤像素 | `grain_id == 0` | 黑色 `(0, 0, 0)` |
| `1` | **Recrystallized**（再结晶） | $\mathrm{GOS} < 1.5^\circ$ | 蓝色 `(46, 125, 246)` |
| `2` | **Substructured**（亚结构） | $1.5^\circ \le \mathrm{GOS} < 5.0^\circ$ | 黄色 `(250, 204, 21)` |
| `3` | **Deformed**（变形） | $\mathrm{GOS} \ge 5.0^\circ$ | 红色 `(239, 68, 68)` |

---

## 9. 滑移系、Schmid 因子与表面滑移迹线

实现在 `opencrystal/core/mechanics.py`（`SLIP_SYSTEMS` 与 `compute_schmid_factor`）。

### 9.1 内置滑移系族

OpenCrystal 预置 7 组完整正交归一化（$\hat{\mathbf{n}}_k \cdot \hat{\mathbf{b}}_k = 0$）滑移系：

| 键名（`slip_family`） | 滑移面 / 滑移方向 | 滑移系数量 $K$ | 构造说明 |
| :--- | :--- | :---: | :--- |
| `"FCC {111}<110>"` | $\{111\}\langle 110\rangle$ | 12 | 4 个 $\{111\}$ 面 $\times$ 每面 3 个正交 $\langle 110\rangle$ 方向 |
| `"BCC {110}<111>"` | $\{110\}\langle 111\rangle$ | 12 | 6 个 $\{110\}$ 面 $\times$ 每面 2 个正交 $\langle 111\rangle$ 方向 |
| `"BCC {112}<111>"` | $\{112\}\langle 111\rangle$ | 12 | 12 个 $\{112\}$ 面 $\times$ 每面 1 个正交 $\langle 111\rangle$ 方向 |
| `"BCC {110}+{112}<111>"` | $\{110\}+\{112\}\langle 111\rangle$ | 24 | 上述两组 BCC 铅笔滑移系并集 |
| `"HCP Basal {0001}<11-20>"` | $\{0001\}\langle 11\bar{2}0\rangle$ | 3 | 基面法向 $(0,0,1)$ 与 3 个 $\mathbf{a}_i$ 密排方向 |
| `"HCP Prismatic {10-10}<11-20>"` | $\{10\bar{1}0\}\langle 11\bar{2}0\rangle$ | 3 | 3 个柱面法向与各自面内密排 $\mathbf{a}_i$ |
| `"HCP Pyramidal <a> {10-11}<11-20>"` | $\{10\bar{1}1\}\langle 11\bar{2}0\rangle$ | 6 | 采用理想密排轴比 $c/a = \sqrt{8/3} \approx 1.6330$，含 $\pm n_z$ 两锥面 |

对于六方晶系（$X_c \parallel \mathbf{a}_1, Z_c \parallel \mathbf{c}$），四指数晶面 $(hkil)$ 的笛卡尔法向满足 $\mathbf{n}_c \propto \big(h,\; \frac{h+2k}{\sqrt{3}},\; \frac{l}{c/a}\big)$；三个密排 $\langle 11\bar{2}0\rangle$ 单位方向为 $(1,0,0)$、$(-\frac{1}{2}, \frac{\sqrt{3}}{2}, 0)$ 与 $(-\frac{1}{2}, -\frac{\sqrt{3}}{2}, 0)$。

### 9.2 Schmid 因子与解析检验值

设样品坐标系下的单轴加载单位方向为 $\hat{\mathbf{L}}_s$（默认 `(1, 0, 0)` 即沿 RD 拉伸）。经被动取向矩阵变换至晶体坐标系：

$$
\hat{\mathbf{L}}_c = g\,\hat{\mathbf{L}}_s
$$

第 $k$ 个滑移系 $(\hat{\mathbf{n}}_k, \hat{\mathbf{b}}_k)$ 的 Schmid 因子及最大激活滑移系为：

$$
m_k = \lvert \cos\phi_k \cdot \cos\lambda_k \rvert = \lvert \hat{\mathbf{L}}_c \cdot \hat{\mathbf{n}}_k \rvert \cdot \lvert \hat{\mathbf{L}}_c \cdot \hat{\mathbf{b}}_k \rvert \in [0,\, 0.5]
$$

$$
m_{\max} = \max_{0 \le k < K} m_k, \qquad k^* = \arg\max_{0 \le k < K} m_k
$$

**经典 FCC `{111}<110>` 解析校验基准**：
- 载荷 $\hat{\mathbf{L}}_c = [100]$：$m_{\max} = \frac{1}{\sqrt{3}}\cdot\frac{1}{\sqrt{2}} = \frac{1}{\sqrt{6}} \approx 0.408248$（8 重对称激活）；
- 载荷 $\hat{\mathbf{L}}_c = [111]/\sqrt{3}$：$m_{\max} = \frac{1}{3}\cdot\frac{\sqrt{2}}{\sqrt{3}} = \frac{\sqrt{6}}{9} \approx 0.272166$（6 重对称激活）。

### 9.3 样品观察面滑移迹线角

将最易激活滑移面法向 $\hat{\mathbf{n}}_{k^*}$ 变换回样品坐标系 $\mathbf{n}_s = g^T \hat{\mathbf{n}}_{k^*} = (n_{sx}, n_{sy}, n_{sz})$。该滑移面与样品观察表面（$Z_s = 0$ 即 $XY$ 平面，法向 $\hat{\mathbf{z}}=(0,0,1)$）的交线（滑移迹线方向矢量）为：

$$
\mathbf{t} = \mathbf{n}_s \times \hat{\mathbf{z}} = (n_{sy},\; -n_{sx},\; 0)
$$

当面内法向投影 $\sqrt{n_{sx}^2 + n_{sy}^2} > 10^{-8}$（滑移面不平行于样品表面）时，滑移迹线相对样品 $X$ 轴（RD）的无向夹角定义为：

$$
\alpha_{\text{trace}} = \operatorname{atan2}(-n_{sx},\; n_{sy}) \bmod 180^\circ \;\in\; [0^\circ,\, 180^\circ)
$$

若滑移面平行于样品表面，则 `slip_trace_angle_map` 返回 `NaN`。

---

## 10. 织构分析：Mackenzie 分布、PF、IPF 与 Bunge ODF

实现在 `opencrystal/core/texture.py`。

### 10.1 Mackenzie (1958) 立方随机取向差解析 PDF

对于完全无织构（Haar 均匀分布于 $SO(3)$）的立方多晶体，函数 `mackenzie_cubic_pdf` 借助 Rodrigues 参数空间（$r = \tan(\omega/2)$）中立方基本区——由 6 个立方体面（距原点 $d_1 = \sqrt{2}-1$）与 8 个八面体面（距原点 $d_2 = 1/\sqrt{3}$）截出的截角立方体——与半径 $r$ 球面的相交立体角分数 $f(r)$，严格分段解析求解概率密度函数（对角度 $\omega$ 积分精确等于 $1.0$）：

$$
p(\omega) = \frac{24}{\pi}(1 - \cos\omega) \cdot \frac{\pi}{180} \cdot f\!\left(\tan\frac{\omega}{2}\right) = \frac{2}{15}(1 - \cos\omega)\,f(r) \quad (\text{deg}^{-1})
$$

令 $d_1 = \sqrt{2}-1$（$\omega_1 = 45^\circ$），$d_2 = 1/\sqrt{3}$（$\omega_2 = 60^\circ$），$r_3 = 2-\sqrt{2}$（$\omega_3 = 60.7224^\circ$，球冠开始两两相交），$r_{\max} = \sqrt{23 - 16\sqrt{2}}$（$\omega_{\max} = 62.79942^\circ$，基本区顶点），并记 $c_1 = d_1/r,\, c_2 = d_2/r,\, s_1 = \sqrt{1-c_1^2},\, s_2 = \sqrt{1-c_2^2}$：

1. **区间 I（$0^\circ < \omega \le 45^\circ$）**：球面完全内含于基本区，$f(r) = 1$；
2. **区间 II（$45^\circ < \omega \le 60^\circ$）**：扣除 6 个互不相交的立方体面球冠：

   $$
   f(r) = 1 - 3(1 - c_1)
   $$

3. **区间 III（$60^\circ < \omega \le 60.7224^\circ$）**：扣除 6 个立方体面球冠与 8 个八面体面球冠：

   $$
   f(r) = 1 - 3(1 - c_1) - 4(1 - c_2)
   $$

4. **区间 IV（$60.7224^\circ < \omega < 62.79942^\circ$）**：按容斥原理补回 12 对立方-立方球面透镜（夹角 $\gamma_{cc}=90^\circ$）与 24 对立方-八面体球面透镜（$\cos\gamma_{co}=1/\sqrt{3},\,\sin\gamma_{co}=\sqrt{2/3}$）：

   $$
   f(r) = 1 - 3(1 - c_1) - 4(1 - c_2) + \frac{12\,\Omega_{cc} + 24\,\Omega_{co}}{4\pi}
   $$

   其中两个半顶角余弦为 $c_a, c_b$、中心角为 $\gamma$ 的球冠交集立体角为：

   $$
   \Omega(c_a, c_b, \gamma) = 2\!\left[\pi - \arccos\!\left(\frac{\cos\gamma - c_a c_b}{s_a s_b}\right) - c_a\arccos\!\left(\frac{c_b - c_a\cos\gamma}{s_a\sin\gamma}\right) - c_b\arccos\!\left(\frac{c_a - c_b\cos\gamma}{s_b\sin\gamma}\right)\right]
   $$

5. **区间 V（$\omega \le 0^\circ$ 或 $\omega \ge 62.79942^\circ$）**：$p(\omega) = 0$。

关键解析特征值：积分 $\int_0^{\omega_{\max}} p(\omega)\,d\omega = 1.00000000$，峰值在 $\omega = 45.0^\circ$ 处取 $p(45^\circ) = \frac{2}{15}(1 - \frac{\sqrt{2}}{2}) \approx 0.039052\text{ deg}^{-1}$，理论均值 $\bar{\omega} = 40.7358^\circ$。

`compute_misorientation_distribution` 同时统计**相关取向差**（所有同相 4-邻接像素对中 $\omega \ge \text{min\_correlated\_angle}$，默认 $2.0^\circ$）与**非相关取向差**（相内随机抽取默认 $20000$ 对不同像素），对比织构与晶界相关性。

### 10.2 极图 (PF)：倒易晶面、球面投影与无边缘偏差 MUD 核密度

1. **任意晶系晶面法向与等效极点**：由 `PhaseInfo` 晶格参数 $(a,b,c,\alpha,\beta,\gamma)$ 构造直接晶格矩阵 $A$（列向量为 $\mathbf{a}, \mathbf{b}, \mathbf{c}$）与倒易矩阵 $B = (A^{-1})^T$，得晶面单位法向 $\hat{\mathbf{n}}_c = B[h,k,l]^T / \lVert B[h,k,l]^T\rVert_2$；施加该相全部真旋转对称矩阵 $S_k\hat{\mathbf{n}}_c$ 并按 $\lvert \mathbf{u}\cdot\mathbf{v}\rvert > 1-10^{-6}$ 模 $\pm 1$ 去重，得到 $\{hkl\}$ 的 $P$ 个独立等效极点。
2. **样品系极点映射与上半球投影**：由 $\mathbf{p}_s = g^T\hat{\mathbf{n}}_c$ 映射至样品坐标系，并经反演对称翻折至上半球（$p_z \ge 0$）。`compute_pole_figure` 支持两种标准单位圆盘（$r \le 1$）投影：

| 投影方式 | 正向映射 $(p_x, p_y, p_z) \to (X, Y)$ | 逆向映射 $(X, Y) \to (q_x, q_y, q_z)$（$R^2 = X^2+Y^2 \le 1$） |
| :--- | :--- | :--- |
| **等面积（Lambert / Schmidt）** | $\displaystyle X = \frac{p_x}{\sqrt{1+p_z}},\; Y = \frac{p_y}{\sqrt{1+p_z}}$ | $\displaystyle (X\sqrt{2-R^2},\; Y\sqrt{2-R^2},\; 1-R^2)$ |
| **赤平（Wulff / Stereographic）** | $\displaystyle X = \frac{p_x}{1+p_z},\; Y = \frac{p_y}{1+p_z}$ | $\displaystyle \left(\frac{2X}{1+R^2},\; \frac{2Y}{1+R^2},\; \frac{1-R^2}{1+R^2}\right)$ |

3. **反极对称球面 von Mises–Fisher (vMF) 核密度估计**：
   将半高半宽（HWHM）$\omega_{1/2}$（默认 `half_width_deg = 8.0°`）转换为集中度参数：

$$
\kappa = \frac{\ln 2}{1 - \cos\omega_{1/2}}
$$

   在网格球面点 $\mathbf{q} \in S^2$ 处，定义反极对称（Antipodal）vMF 核函数（`_antipodal_vmf_kde`）：

$$
K_\kappa(\mathbf{u}, \mathbf{q}) = \frac{\kappa}{1 - e^{-2\kappa}}\!\left[\exp\!\big(\kappa(\mathbf{u}\cdot\mathbf{q} - 1)\big) + \exp\!\big(\kappa(-\mathbf{u}\cdot\mathbf{q} - 1)\big)\right]
$$

   因其在整球面 $S^2$ 上满足恒等归一化 $\frac{1}{4\pi}\int_{S^2} K_\kappa(\mathbf{u}, \mathbf{q})\,d\Omega_{\mathbf{u}} \equiv 1$，极图上任意点（含赤道边缘 $p_z = 0$）的 MUD 密度严格无边缘衰减：

$$
\mathrm{MUD}_{\mathrm{PF}}(\mathbf{q}) = \frac{1}{N_{\mathrm{poles}}}\sum_{m=1}^{N_{\mathrm{poles}}} K_\kappa(\mathbf{u}_m, \mathbf{q})
$$

   对于各向同性随机织构，全域均值严格趋近 $\mathrm{MUD} = 1.0$。当 $\kappa \ge 20$ 时启用稀疏阈值 $\lvert\mathbf{u}\cdot\mathbf{q}\rvert > 1 - 16/\kappa$（截断误差 $< e^{-16} \approx 10^{-7}$）以大幅加速。

### 10.3 反极图 (IPF) 密度图：全 Laue 轨道对称核估计

在反极图基本扇区边界或顶点处，若直接对折叠后的点做普通二维核估计会产生严重的边界漏失与角点偏差。`compute_inverse_pole_figure` 采用**全对称轨道球面平均**：对基本扇区内部逆赤平投影网格点 $\mathbf{q}$，沿对应全对称 Laue 群（Cubic 11, Hexagonal 9, Trigonal 7, Tetragonal 5, Orthorhombic 3, Monoclinic 2, Triclinic 1）的全部真旋转操作 $S_k$ 作用后求反极 vMF 核均值：

$$
\mathrm{MUD}_{\mathrm{IPF}}(\mathbf{q}) = \frac{1}{N_{\mathrm{sym}}} \sum_{k=1}^{N_{\mathrm{sym}}} \left[\frac{1}{N}\sum_{i=1}^N K_\kappa\!\big(\mathbf{v}_{c,i},\; S_k^T \mathbf{q}\big)\right]
$$

由此保证扇区边缘与三顶点处完全无边界畸变，均匀随机取向全域严格满足 $\mathrm{MUD} \approx 1.0$。

> **三方晶系（Trigonal $\bar{3}m$, Laue 7）扇区说明**：在 `texture.py` 的 IPF 密度图中，按 321 设定将基本扇区严格取为 $z \ge 0,\; \phi \in [30^\circ, 90^\circ]$（顶点 $[0001]$–$[10\bar{1}0]$–$[01\bar{1}0]$），与 Laue 7 真旋转群 + 反演对称轨道完全闭合；而在 `crystallography.py` 的 IPF 着色键中采用等效 $60^\circ$ 三原色扇区 $[0001]$–$[2\bar{1}\bar{1}0]$–$[11\bar{2}0]$ 保持视觉一致性。

### 10.4 SO(3) 三维取向分布函数（Bunge ODF 截面）

函数 `compute_odf_sections` 在标准立方欧拉空间 $[0^\circ, 90^\circ] \times [0^\circ, 90^\circ]$（默认步长 `step_deg = 5.0°`，截面 `phi2_sections = (0.0, 45.0, 65.0)`）上采用 **$SO(3)$ 上的精确 von Mises–Fisher（类 de la Vallée Poussin）旋转核**评估 $\mathrm{MUD}$ 密度：

$$
\psi_\kappa(\omega) = \frac{\exp\!\big(\kappa(\cos\omega - 1)\big)}{I_0^e(\kappa) - I_1^e(\kappa)}, \qquad \text{其中 } I_\nu^e(\kappa) = e^{-\kappa} I_\nu(\kappa)
$$

其中 $I_0^e, I_1^e$ 为指数缩放的第一类修正 Bessel 函数（`scipy.special.i0e`, `i1e`），满足 $SO(3)$ Haar 测度下的严格归一化 $\int_{SO(3)} \psi_\kappa(\omega(g))\,dg \equiv 1$。利用单位四元数内积恒等式 $\cos\omega = 2(q_a\cdot q_b)^2 - 1$，核函数直接化简为无反三角运算的纯内积形式：

$$
\exp\!\big(\kappa(\cos\omega - 1)\big) = \exp\!\Big(2\kappa\big[(q_a \cdot q_b)^2 - 1\big]\Big)
$$

对晶体对称群 $S_{\mathrm{crys}}$（阶数 $N_{\mathrm{crys}}$）与样品对称群 $S_{\mathrm{samp}}$（默认轧制正交对称 `sample_symmetry="orthorhombic"`，$D_2$ 含 4 个操作；若设为 `"triclinic"` 则仅含单位元）进行双边平均：

$$
f(g) = \frac{1}{N_{\mathrm{crys}}\, N_{\mathrm{samp}}\, N} \sum_{s \in S_{\mathrm{crys}}} \sum_{r \in S_{\mathrm{samp}}} \sum_{i=1}^{N} \psi_\kappa\!\big(\omega(s \otimes q_g \otimes r,\; q_i)\big)
$$

该公式确保各向同性随机多晶在任意 $(\varphi_1, \Phi, \varphi_2)$ 截面上的 ODF 密度恒为 $\mathrm{MUD} \approx 1.0$。在典型 BCC 轧制钢的 $\varphi_2 = 45^\circ$ 截面上，$\gamma$-纤维（$\{111\}\parallel\mathrm{ND}$）表现为沿 $\Phi \approx 54.7^\circ$ 的水平高密度带，$\alpha$-纤维（$\langle 110\rangle\parallel\mathrm{RD}$）表现为沿 $\varphi_1 = 0^\circ$、$\Phi \in [0^\circ, 55^\circ]$ 的垂直高密度带。

### 10.5 线扫剖面与 3D 晶胞几何

- **线扫剖面（`compute_line_profile`）**：沿像素线段 $(x_0, y_0) \to (x_1, y_1)$ 均匀采样 $n = \max(2, \lceil\sqrt{(x_1-x_0)^2+(y_1-y_0)^2}\rceil + 1)$ 点，计算真实物理距离 $s_k = \sqrt{[(x_k-x_0)\Delta x]^2 + [(y_k-y_0)\Delta y]^2}$，并输出：
  - **点到点取向差（P2P）**：相邻同相采样点间 $\omega(q_{k-1}, q_k)$（跨相界或零解点置 `NaN`）；
  - **点到起点取向差（P2O）**：各与首个已标定采样点同相的点相对起点的累积取向差 $\omega(q_{\text{orig}}, q_k)$。
- **3D 晶胞几何（`get_unit_cell_geometry`）**：构造以原点为中心、尺度归一化的三维晶胞（立方/四方/正交为 8 顶点 12 棱 6 面长方体，按 $a:b:c$ 缩放；六方/三方为 12 顶点 18 棱 8 面正六棱柱，半径 $a/\max(2a,c)$、高度 $c/\max(2a,c)$），经被动转置映射 $\mathbf{v}_s = g^T \mathbf{v}_c$（行向量形式 `verts_c @ g`）旋转至样品坐标系中显示。

---

## 11. 数据清理数学准则与合成微结构模型

### 11.1 非破坏性清理与前处理算法（`opencrystal/core/cleanup.py`）

所有数据清理与几何变换函数均基于 `dataset.copy()` 返回新对象，**绝不修改原始 `.ctf` 文件**，并自动将操作参数与修改像素数记录至 `dataset.history`。

1. **孤立噪点消除（`remove_wild_spikes`）**：
   对每个已标定像素 $p$，在其 8-邻域中统计同相且满足取向差 $\omega(p, q) \le \theta_{\text{tol}}$（默认 `angle_tol_deg = 10.0°`）的匹配邻点数 $M(p)$，以及全部已标定邻点数 $K(p)$。
   - 满足 $M(p) < m_{\min}$（默认 `min_matching_neighbors = 1`）即判定为 Wild Spike；
   - 若开启邻点替换（`replace_with_neighbor=True`）且 $K(p) \ge 4$，则优先从非噪点的已标定邻点中，按 **AZtecCrystal 决胜规则**选取供体像素复制其物相、欧拉角、MAD、Bands 与 Error：
     1. 8-邻域内出现次数最多的**众数相**；
     2. 若多相票数相同，取该相邻点中**最高花样衬度（BC）**较大者；
     3. 在获胜物相内，取**BC 最高**的单个邻点作为供体；
   - 否则（$K(p) < 4$ 或不替换）将像素置为零解点（`phase=0, euler=0, mad=0, bands=0, error=3`）。
2. **迭代零解点外推（`extrapolate_zero_solutions`）**：
   按严格递减的邻点门限序列（默认 `levels = (8, 7, 6, 5)`）逐级外推；每级最多迭代 `max_iter_per_level = 10` 轮直至无新像素满足条件。每轮对全部满足"已标定 8-邻点数 $\ge \text{level}$"的零解点**基于当前快照同步更新**（避免按行/列顺序原地覆写引入方向性人为偏移），供体选择遵循上述相同的"众数相 + 最高 BC"规则。
3. **MAD 质量过滤（`filter_by_mad`）**：将所有满足 $\text{phase} > 0 \land \mathrm{MAD} > \mathrm{MAD}_{\max}$（默认 `1.5°`）的低置信像素置为零解点（`error=3`）。
4. **ROI 裁剪（`crop_roi`）**：自动排序并钳位坐标至 $[0, n_x] \times [0, n_y]$，同步切片全部二维数组与更新维度。
5. **样品坐标系取向旋转（`rotate_orientations`）**：
   若对样品坐标系施加绕 $X/Y/Z$ 轴角度 $\theta$ 的主动旋转矩阵 $R_{\text{rot}}$（新样品矢量 $\mathbf{v}_s' = R_{\text{rot}}\mathbf{v}_s$），由物理矢量不变性 $\mathbf{v}_c = g\,\mathbf{v}_s = g R_{\text{rot}}^T \mathbf{v}_s'$，所有已标定像素的被动取向矩阵更新为：

$$
g_{\text{new}} = g \, R_{\text{rot}}^T
$$

   并经 `rotmat_to_euler` 写回 Bunge 欧拉角。注意两像素间相对取向 $\Delta g_{\text{new}} = (g_2 R_{\text{rot}}^T)(g_1 R_{\text{rot}}^T)^T = g_2 g_1^T = \Delta g$，因此晶界取向差、晶粒分割、CSL 与 KAM 在样品系旋转下严格保持不变。

### 11.2 合成 EBSD 数据集的物理生成模型（`opencrystal/core/synthetic.py`）

`generate_synthetic_ctf` 为教学演示与算法回归基准提供三种高度仿真的合成数据集（默认 $220\times 160$，步长 $0.5\,\mu\text{m}$）：

- **晶粒几何与均匀取向**：采用分层抖动初始化 + 2 步不完全 Lloyd 松弛（权重 $0.65$）+ 低频高斯场平滑网格形变生成自然弯曲的 Voronoi 晶粒；初始晶粒取向通过四维标准正态归一化采样 $SO(3)$ 严格 Haar 均匀分布。
- **三态晶内微结构**（以 `"fcc_hea_twins"` CoCrFeMnNi HEA 为例）：
  - 约 40% 再结晶晶粒：仅加 $0.14^\circ$ 各向同性测角噪声（$\mathrm{GOS} < 0.5^\circ$）；
  - 约 45% 亚结构晶粒：叠加 $2.2^\circ\text{–}3.6^\circ$ 平滑晶内梯度与 2–4 个 Voronoi 亚晶粒（$3^\circ\text{–}7.5^\circ$ LAGB 墙，$\mathrm{GOS} \approx 1.8^\circ\text{–}4.0^\circ$）；
  - 约 15% 重度变形晶粒：两正交平滑曲率场叠加 $3^\circ\text{–}5.5^\circ$ 位错胞墙（$\mathrm{GOS} > 5.0^\circ$，且单步跃变 $< 9^\circ$ 以保持 10° 晶粒完整）。
- **精确退火孪晶与 $\Sigma 9$ 交点**：对选定 FCC 晶粒施加左乘 $q_{\Sigma 3}(60^\circ, \langle 111\rangle)$ 生成平行孪晶板条，并在部分晶粒注入交叉的第二 $\{111\}$ 变体，在相交处自然形成精确 $38.942^\circ\langle 110\rangle$ 的 $\Sigma 9$ 晶界。
- **衍射质量与实验伪影**：对真实 HAGB / 相界 / 孪晶界 / LAGB 指示掩膜施加高斯模糊构造平滑 BC 低谷与 MAD 升高；按晶界与三叉晶界加权注入约 $3.0\%$ 零解点，并在无邻接的晶粒内部注入约 $0.4\%$ 孤立 Wild Spike（取向差 $\ge 25^\circ$）。
- 另外提供 `"dual_phase_steel"`（约 55% 高应变 Fe-BCC + 45% 含孪晶 Fe-FCC）与 `"textured_bcc_rolled"`（RD 方向拉长晶粒 `x_scale=0.48`，50% $\gamma$-纤维 + 40% $\alpha$-纤维 + 10% 随机背景）。

---

## 12. 数值验证基准与经典参考文献

### 12.1 自动化科学精度基准（`tests/` 全套 33 项验证）

| 验证模块 | 核心检验项 | 实测精度 / 结果 |
| :--- | :--- | :--- |
| 旋转与同态 | 5000+ 随机与万向锁欧拉角 $\leftrightarrow$ 矩阵 $\leftrightarrow$ 四元数闭环 | 最大矩阵误差 $1.83 \times 10^{-15}$ |
| 对称群 | Laue 1–11 全部群阶数、单位模长与乘法封闭性 | 11/11 精确封闭（误差 $< 10^{-12}$） |
| 取向差 | Grimmer 立方解析公式 vs 24-操作暴力遍历（2000 对） | 最大偏差 $7.35 \times 10^{-13\circ}$ |
| 四元数平均 | 24-对称打乱 + 符号随机翻转 200 样本 `mean_quaternion` | 恢复误差 $0.00^\circ$（$< 10^{-10\circ}$） |
| CSL 判据 | $\Sigma 3$ / $\Sigma 9$ / $\Sigma 5$ 双陪集匹配与 Brandon 边界临界检验 | 精确命中且容差边界严格区分 |
| Schmid 因子 | FCC $[100]$ 与 $[111]$ 解析值检验 | 与 $1/\sqrt{6}$、$\sqrt{6}/9$ 精确吻合（$< 10^{-6}$） |
| Mackenzie PDF | $[0, 62.79942^\circ]$ 积分、$45^\circ$ 峰值与随机立方直方图拟合 | 积分 $1.0000000$，峰值 $0.039052/\text{deg}$，MAE $0.00059$ |
| PF / IPF / ODF | Haar 均匀随机取向全域 MUD 均值（含赤道与三角角点） | PF $0.999\text{–}1.001$，IPF $0.991\text{–}1.000$，ODF $0.996\text{–}1.017$ |
| 数据清理 | `demo_fcc_hea_twins.ctf` Wild Spike 与 8→7→6→5 外推 | 全部 141 个孤立噪点检出，标定率 $97.00\% \to 100.00\%$ |
| 计算性能 | $500\times 500$（25 万像素）典型扫描基准 | 晶粒 234 ms，晶界+CSL 107 ms，KAM 153 ms，Schmid 43 ms |

### 12.2 经典参考文献

1. **Bunge, H.-J.** (1982). *Texture Analysis in Materials Science: Mathematical Methods*. Butterworths, London.
2. **Rowenhorst, D., Rollett, A. D., Rohrer, G. S., Groeber, M., Jackson, M., Konijnenberg, P. J., & De Graef, M.** (2015). Consistent representations of and conversions between 3D rotations. *Modelling and Simulation in Materials Science and Engineering*, 23(8), 083501.
3. **Shepperd, S. W.** (1978). Quaternion from rotation matrix. *Journal of Guidance and Control*, 1(3), 223–224.
4. **Grimmer, H.** (1974). Disorientations and coincidence rotations for cubic lattices. *Acta Crystallographica Section A*, 30(6), 685–688.
5. **Mackenzie, J. K.** (1958). Second paper on statistics associated with the random disorientation of cubes. *Biometrika*, 45(1–2), 229–240.
6. **Brandon, D. G.** (1966). The structure of high-angle grain boundaries. *Acta Metallurgica*, 14(11), 1479–1484.
7. **Markley, F. L., Cheng, Y., Crassidis, J. L., & Oshman, Y.** (2007). Averaging quaternions. *Journal of Guidance, Control, and Dynamics*, 30(4), 1193–1197.
8. **Kubin, L. P., & Mortensen, A.** (2003). Geometrically necessary dislocations and strain-gradient plasticity: a few critical issues. *Scripta Materialia*, 48(2), 119–125.
9. **Gao, H., Huang, Y., Nix, W. D., & Hutchinson, J. W.** (1999). Mechanism-based strain gradient plasticity—I. Theory. *Journal of the Mechanics and Physics of Solids*, 47(6), 1239–1263.
10. **Wright, S. I., Nowell, M. M., & Field, D. P.** (2011). A review of strain analysis using electron backscatter diffraction. *Microscopy and Microanalysis*, 17(3), 316–329.
11. **Nolze, G., & Hielscher, R.** (2016). Orientations—perfectly colored. *Journal of Applied Crystallography*, 49(5), 1786–1802.
12. **Schaeben, H.** (1997). A simple standard orientation density function: The hyperspherical de la Vallée Poussin kernel. *Physica Status Solidi (B)*, 200(2), 367–376.
13. **ASTM E112-13** (2021). *Standard Test Methods for Determining Average Grain Size*. ASTM International, West Conshohocken, PA.
