# 1550 nm 高速光模块单模光纤（SMF-28）耦合仿真与多维对准容差分析平台

面向光通信 TOSA / ROSA 器件（1550 nm）封装耦合场景，基于 **ABCD 传输矩阵 + 复数光束参数 $q(z)$ + 模场重叠积分**，实现椭圆高斯激光器（LD）经非球面透镜耦合至单模光纤（SMF-28）的数值仿真、5-DOF 1 dB 对准容差分析与 2000 次蒙特卡洛封装良率预测。

## 1. 快速运行

```bash
# 使用 uv 一键运行（自动拉取 numpy / scipy / matplotlib）
uv run --with numpy --with scipy --with matplotlib simulate_fiber_coupling.py

# 或使用常规 Python 环境
pip install numpy scipy matplotlib
python simulate_fiber_coupling.py
```

运行后在 `outputs/` 目录生成 3 张工程分析图与 `simulation_summary.json` 汇总数据。

## 2. 核心物理模型与精度验证

- **光源与光纤参数**：$\lambda = 1550\ \text{nm}$，椭圆 LD 束腰 $w_{0x} = 1.2\ \mu\text{m}$（快轴）、$w_{0y} = 2.0\ \mu\text{m}$（慢轴）；Corning SMF-28 单模光纤模场半径 $w_f = 5.2\ \mu\text{m}$（MFD $= 10.4\ \mu\text{m}$）；非球面耦合透镜焦距 $f = 2.0\ \text{mm}$。
- **最优放大倍率匹配**：取几何平均匹配倍率 $M_{\text{opt}} = w_f / \sqrt{w_{0x} w_{0y}} = 3.357\times$，使光纤端面聚焦光斑达到 $(4.03\ \mu\text{m}, 6.71\ \mu\text{m})$，理论最大耦合效率 **93.75%**（最小插入损耗 **0.28 dB**）。
- **双方法交叉验证**：同步实现了 **精确复高斯解析闭式解** 与 **二维网格数值场重叠积分**，在最佳对准及 5-DOF 复合误差工况下最大绝对误差为 **$1.55 \times 10^{-15}$**（达到双精度浮点机器精度）。

## 3. 实测仿真结果（可直接用于简历与作品集）

| 分析项目 | 实测数值 | 工程物理含义（面试必懂） |
| :--- | :--- | :--- |
| 理论最大耦合效率 | **93.75%**（0.28 dB） | 椭圆光斑纵横比 $r=1.67$ 决定单非球面透镜耦合上限 $\frac{4r}{(1+r)^2}$ |
| 快轴横向 1 dB 容差 ($\Delta X$) | **±2.23 μm** | 光斑越小（$w_x=4.03\ \mu\text{m}$），横向位移越敏感 |
| 慢轴横向 1 dB 容差 ($\Delta Y$) | **±2.88 μm** | 较快轴略宽松 |
| 轴向离焦 1 dB 容差 ($\Delta Z$) | **±54.66 μm** | 轴向容差约为横向的 **20 倍**，装调重点应优先锁紧 X/Y |
| 角度倾斜 1 dB 容差 ($\Delta \theta_x / \Delta \theta_y$) | **±3.01° / ±2.33°** | 光斑越大（慢轴 $w_y$），对角度倾斜越敏感（空域-角域对偶关系） |
| 2000 次蒙特卡洛良率（阈值 ≥ 70%） | **63.8% → 99.9%** | 均值由 72.5% 提升至 87.3%，定量验证有源对准精度预算 |

## 4. 输出图表一览

- `outputs/fig1_5dof_tolerance_curves.png`：横向（ΔX/ΔY）、轴向（ΔZ）、倾角（Δθx/Δθy）1 dB 容差曲线
- `outputs/fig2_2d_coupling_heatmaps.png`：ΔX–ΔY 与 ΔZ–ΔX 二维耦合效率热力图及 `-1 dB (74.5%)` 容差包络
- `outputs/fig3_monte_carlo_yield.png`：2000 次 5-DOF 蒙特卡洛封装良率分布对比图
