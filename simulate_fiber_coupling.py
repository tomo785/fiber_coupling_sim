"""
1550 nm / 1310 nm 高速光模块单模光纤（SMF-28）耦合仿真与多维对准容差分析平台
================================================================================
物理与数值方法：
1. 基于 ABCD 传输矩阵与复数光束参数 q(z) 对椭圆高斯激光器（LD）经非球面透镜耦合至单模光纤进行建模；
2. 同时实现「精确复高斯解析重叠积分」与「二维数值场重叠积分」并做交叉精度验证；
3. 自动扫描横向偏移 (ΔX, ΔY)、轴向离焦 (ΔZ)、角度倾斜 (Δθx, Δθy)，求解 1 dB 对准容差；
4. 生成 ΔX-ΔZ / ΔX-ΔY 二维耦合效率热力图、5-DOF 容差曲线及 2000 次蒙特卡洛封装良率仿真报告。
"""

import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# 中文字体设置（Windows 优先使用微软雅黑/黑体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class FiberCouplingSimulator:
    """单透镜（非球面）LD -> SMF-28 椭圆高斯光束耦合仿真器"""

    def __init__(
        self,
        wavelength_um=1.55,       # 波长 (um), 1550 nm
        w0x_um=1.2,               # LD 快轴束腰半径 (1/e^2, um)
        w0y_um=2.0,               # LD 慢轴束腰半径 (1/e^2, um)
        wf_um=5.2,                # SMF-28 模场半径 (MFD=10.4 um @ 1550 nm)
        focal_length_um=2000.0,   # 非球面耦合透镜焦距 f = 2.0 mm
    ):
        self.lam = wavelength_um
        self.k = 2.0 * np.pi / self.lam
        self.w0x = w0x_um
        self.w0y = w0y_um
        self.wf = wf_um
        self.f = focal_length_um

        # 瑞利长度 z_R = pi * w0^2 / lambda
        self.zRx = np.pi * self.w0x**2 / self.lam
        self.zRy = np.pi * self.w0y**2 / self.lam

        # 最优几何平均放大倍率 M_opt = wf / sqrt(w0x * w0y)
        self.M_opt = self.wf / np.sqrt(self.w0x * self.w0y)

        # 基于高斯光束薄透镜成像公式确定名义物距 d1 与像距 d2
        # 对于几何放大倍率 M，d1 = f * (1 + 1/M), d2 = f * (1 + M)
        # 考虑有限瑞利长度微调最佳像面位置（数值搜索最大耦合 z 偏移）
        self.d1 = self.f * (1.0 + 1.0 / self.M_opt)
        self.d2_geo = self.f * (1.0 + self.M_opt)
        self.d2 = self._find_optimal_d2()

    def _propagate_q(self, w0, d1, f, d2):
        """ABCD 矩阵传输复数光束参数 q: 自由空间 d1 -> 薄透镜 f -> 自由空间 d2"""
        zR = np.pi * w0**2 / self.lam
        q0 = 1j * zR  # 束腰处 R = inf, 1/q0 = -i*lambda/(pi*w0^2)
        # 传输矩阵 M = [[1, d2],[0, 1]] @ [[1, 0],[-1/f, 1]] @ [[1, d1],[0, 1]]
        A = 1.0 - d2 / f
        B = d1 + d2 - (d1 * d2) / f
        C = -1.0 / f
        D = 1.0 - d1 / f
        q_out = (A * q0 + B) / (C * q0 + D)
        inv_q = 1.0 / q_out
        # 1/q = 1/R - i * lambda / (pi * w^2)
        inv_R = np.real(inv_q)
        w = np.sqrt(-self.lam / (np.pi * np.imag(inv_q)))
        return w, inv_R

    def _find_optimal_d2(self):
        """在几何像距附近精细搜索最大耦合效率对应的最佳光纤端面位置 d2"""
        zs = np.linspace(self.d2_geo - 80.0, self.d2_geo + 80.0, 1601)
        etas = [self.coupling_efficiency_analytical(0.0, 0.0, z - self.d2_geo, 0.0, 0.0, d2_override=z) for z in zs]
        return float(zs[int(np.argmax(etas))])

    def _overlap_1d_analytical(self, w, inv_R, delta, theta_rad):
        """
        精确 1D 复高斯模式重叠效率（解析闭式解，支持任意偏移、离焦曲率与倾角耦合）
        E_in(x) = (2/(pi*w^2))^(1/4) * exp(-(x-delta)^2/w^2 - i*k*(x-delta)^2*inv_R/2 + i*k*theta*x)
        E_f(x)  = (2/(pi*wf^2))^(1/4) * exp(-x^2/wf^2)
        """
        alpha = 1.0 / (w**2) + 1j * (self.k * inv_R / 2.0)
        beta = 1.0 / (self.wf**2)
        a = alpha + beta
        b = 2.0 * alpha * delta + 1j * self.k * np.sin(theta_rad)
        c = -alpha * (delta**2)

        prefactor = (4.0 / (np.pi**2 * w**2 * self.wf**2)) ** 0.25
        integral = prefactor * np.sqrt(np.pi / a) * np.exp((b**2) / (4.0 * a) + c)
        return float(np.abs(integral) ** 2)

    def coupling_efficiency_analytical(
        self, dx_um=0.0, dy_um=0.0, dz_um=0.0, tx_deg=0.0, ty_deg=0.0, d2_override=None
    ):
        """5-DOF 解析耦合效率 eta (0~1)"""
        d2_cur = (self.d2 + dz_um) if d2_override is None else d2_override
        wx, inv_Rx = self._propagate_q(self.w0x, self.d1, self.f, d2_cur)
        wy, inv_Ry = self._propagate_q(self.w0y, self.d1, self.f, d2_cur)
        eta_x = self._overlap_1d_analytical(wx, inv_Rx, dx_um, np.deg2rad(tx_deg))
        eta_y = self._overlap_1d_analytical(wy, inv_Ry, dy_um, np.deg2rad(ty_deg))
        return eta_x * eta_y

    def coupling_efficiency_numerical_2d(
        self, dx_um=0.0, dy_um=0.0, dz_um=0.0, tx_deg=0.0, ty_deg=0.0, grid_n=201, half_window_um=28.0
    ):
        """二维数值场重叠积分（用于交叉验证解析解精度）"""
        d2_cur = self.d2 + dz_um
        wx, inv_Rx = self._propagate_q(self.w0x, self.d1, self.f, d2_cur)
        wy, inv_Ry = self._propagate_q(self.w0y, self.d1, self.f, d2_cur)

        x = np.linspace(-half_window_um, half_window_um, grid_n)
        y = np.linspace(-half_window_um, half_window_um, grid_n)
        dx_step = x[1] - x[0]
        X, Y = np.meshgrid(x, y, indexing="ij")

        tx_rad = np.deg2rad(tx_deg)
        ty_rad = np.deg2rad(ty_deg)

        E_in = np.exp(
            -((X - dx_um) ** 2) / (wx**2)
            - ((Y - dy_um) ** 2) / (wy**2)
            - 1j * self.k * 0.5 * (inv_Rx * (X - dx_um) ** 2 + inv_Ry * (Y - dy_um) ** 2)
            + 1j * self.k * (X * np.sin(tx_rad) + Y * np.sin(ty_rad))
        )
        E_f = np.exp(-(X**2 + Y**2) / (self.wf**2))

        overlap = np.sum(E_in * np.conj(E_f)) * (dx_step**2)
        norm_in = np.sum(np.abs(E_in) ** 2) * (dx_step**2)
        norm_f = np.sum(np.abs(E_f) ** 2) * (dx_step**2)
        return float(np.abs(overlap) ** 2 / (norm_in * norm_f))

    def find_1db_tolerance(self, axis, search_max):
        """计算相对峰值下降 1 dB (即 eta / eta_max = 10^(-0.1) ≈ 0.7943) 的单边容差"""
        eta_max = self.coupling_efficiency_analytical()
        target = eta_max * (10.0 ** (-0.1))

        def fn(val):
            kwargs = {axis: val}
            return self.coupling_efficiency_analytical(**kwargs) - target

        return float(brentq(fn, 0.0, search_max))

    def run_monte_carlo(self, n_trials=2000, sigmas=None, seed=42):
        """
        多维封装对准蒙特卡洛仿真（3-sigma 对应加工/有源对准精度预算）
        sigmas: dict of 1-sigma std for dx_um, dy_um, dz_um, tx_deg, ty_deg
        """
        if sigmas is None:
            sigmas = {
                "dx_um": 0.6,
                "dy_um": 0.8,
                "dz_um": 12.0,
                "tx_deg": 0.5,
                "ty_deg": 0.5,
            }
        rng = np.random.default_rng(seed)
        dx = rng.normal(0.0, sigmas["dx_um"], n_trials)
        dy = rng.normal(0.0, sigmas["dy_um"], n_trials)
        dz = rng.normal(0.0, sigmas["dz_um"], n_trials)
        tx = rng.normal(0.0, sigmas["tx_deg"], n_trials)
        ty = rng.normal(0.0, sigmas["ty_deg"], n_trials)

        etas = np.array([
            self.coupling_efficiency_analytical(dx[i], dy[i], dz[i], tx[i], ty[i])
            for i in range(n_trials)
        ])
        return etas, sigmas


def main():
    t0 = time.perf_counter()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)

    # 1. 初始化 1550 nm TOSA -> SMF-28 耦合仿真器
    sim = FiberCouplingSimulator(
        wavelength_um=1.55,
        w0x_um=1.2,
        w0y_um=2.0,
        wf_um=5.2,
        focal_length_um=2000.0,
    )

    eta_max = sim.coupling_efficiency_analytical()
    loss_min_db = -10.0 * np.log10(eta_max)
    wx_img, _ = sim._propagate_q(sim.w0x, sim.d1, sim.f, sim.d2)
    wy_img, _ = sim._propagate_q(sim.w0y, sim.d1, sim.f, sim.d2)

    # 2. 解析解 vs 二维数值场重叠积分交叉验证（5 组典型工况）
    test_cases = [
        ("最佳对准", (0.0, 0.0, 0.0, 0.0, 0.0)),
        ("横向偏移 ΔX=2μm", (2.0, 0.0, 0.0, 0.0, 0.0)),
        ("轴向离焦 ΔZ=30μm", (0.0, 0.0, 30.0, 0.0, 0.0)),
        ("角度倾斜 Δθx=2°", (0.0, 0.0, 0.0, 2.0, 0.0)),
        ("复合误差 (1.5μm, -1μm, 20μm, 1.2°, -0.8°)", (1.5, -1.0, 20.0, 1.2, -0.8)),
    ]
    validation_errors = []
    print("=== 1. 解析解 vs 二维数值场重叠积分交叉验证 ===")
    for name, params in test_cases:
        e_ana = sim.coupling_efficiency_analytical(*params)
        e_num = sim.coupling_efficiency_numerical_2d(*params)
        abs_err = abs(e_ana - e_num)
        validation_errors.append(abs_err)
        print(f"  {name:42s} | 解析: {e_ana*100:6.3f}% | 2D数值: {e_num*100:6.3f}% | 差值: {abs_err:.2e}")

    max_val_err = max(validation_errors)

    # 3. 求解 5-DOF 的 1 dB 对准容差
    tol_1db = {
        "dx_um": sim.find_1db_tolerance("dx_um", 15.0),
        "dy_um": sim.find_1db_tolerance("dy_um", 15.0),
        "dz_um": sim.find_1db_tolerance("dz_um", 200.0),
        "tx_deg": sim.find_1db_tolerance("tx_deg", 15.0),
        "ty_deg": sim.find_1db_tolerance("ty_deg", 15.0),
    }

    print("\n=== 2. 1550 nm SMF-28 耦合核心指标与 1 dB 容差 ===")
    print(f"  最优放大倍率 M_opt      : {sim.M_opt:.3f}x (d1={sim.d1/1000:.3f} mm, d2={sim.d2/1000:.3f} mm)")
    print(f"  光纤端面聚焦光斑 (wx,wy): ({wx_img:.2f} um, {wy_img:.2f} um) vs SMF-28 wf={sim.wf:.2f} um")
    print(f"  理论最大耦合效率        : {eta_max*100:.2f}% (最小插入损耗 {loss_min_db:.2f} dB)")
    print(f"  1 dB 容差 ΔX (快轴方向) : ±{tol_1db['dx_um']:.2f} um")
    print(f"  1 dB 容差 ΔY (慢轴方向) : ±{tol_1db['dy_um']:.2f} um")
    print(f"  1 dB 容差 ΔZ (轴向离焦) : ±{tol_1db['dz_um']:.2f} um")
    print(f"  1 dB 容差 Δθx (X倾角)   : ±{tol_1db['tx_deg']:.2f}°")
    print(f"  1 dB 容差 Δθy (Y倾角)   : ±{tol_1db['ty_deg']:.2f}°")

    # 4. 对比“传统保守装调公差” vs “优化有源对准公差”的 2000 次蒙特卡洛良率（阈值 eta >= 70%, 即损耗 <= 1.55 dB）
    mc_before, sig_before = sim.run_monte_carlo(
        n_trials=2000,
        sigmas={"dx_um": 1.2, "dy_um": 1.4, "dz_um": 25.0, "tx_deg": 1.2, "ty_deg": 1.2},
        seed=42,
    )
    mc_after, sig_after = sim.run_monte_carlo(
        n_trials=2000,
        sigmas={"dx_um": 0.6, "dy_um": 0.8, "dz_um": 12.0, "tx_deg": 0.6, "ty_deg": 0.6},
        seed=42,
    )
    yield_threshold = 0.70
    yield_before = float(np.mean(mc_before >= yield_threshold) * 100.0)
    yield_after = float(np.mean(mc_after >= yield_threshold) * 100.0)
    print("\n=== 3. 2000 次蒙特卡洛多维对准良率仿真 (合格线: 耦合效率 >= 70%) ===")
    print(f"  初始公差方案良率: {yield_before:.1f}% (平均效率 {np.mean(mc_before)*100:.2f}%)")
    print(f"  收紧公差方案良率: {yield_after:.1f}% (平均效率 {np.mean(mc_after)*100:.2f}%)")

    # ================= 绘图 1：5-DOF 对准容差曲线 =================
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=180)
    fig.suptitle("1550 nm 高速光模块单模光纤（SMF-28）多维对准容差分析", fontsize=12.5, fontweight="bold", color="#1B365D")

    # (a) 横向偏移 ΔX / ΔY
    dxy = np.linspace(-6.0, 6.0, 241)
    ex = [sim.coupling_efficiency_analytical(dx_um=v) * 100 for v in dxy]
    ey = [sim.coupling_efficiency_analytical(dy_um=v) * 100 for v in dxy]
    axes[0].plot(dxy, ex, label=f"快轴 ΔX (1 dB: ±{tol_1db['dx_um']:.2f} μm)", color="#1B365D", lw=2.0)
    axes[0].plot(dxy, ey, label=f"慢轴 ΔY (1 dB: ±{tol_1db['dy_um']:.2f} μm)", color="#E07A5F", lw=2.0, ls="--")
    axes[0].axhline(eta_max * 10 ** (-0.1) * 100, color="#718096", ls=":", lw=1.2, label="-1 dB 容差线")
    axes[0].set_title("横向偏移敏感度 (ΔX / ΔY)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("横向偏移量 (μm)")
    axes[0].set_ylabel("耦合效率 (%)")
    axes[0].set_ylim(0, 102)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.2, loc="lower center")

    # (b) 轴向离焦 ΔZ
    dz_arr = np.linspace(-100.0, 100.0, 241)
    ez = [sim.coupling_efficiency_analytical(dz_um=v) * 100 for v in dz_arr]
    axes[1].plot(dz_arr, ez, label=f"轴向离焦 ΔZ (1 dB: ±{tol_1db['dz_um']:.1f} μm)", color="#2B6CB0", lw=2.2)
    axes[1].axhline(eta_max * 10 ** (-0.1) * 100, color="#718096", ls=":", lw=1.2, label="-1 dB 容差线")
    axes[1].set_title("轴向离焦敏感度 (ΔZ)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("轴向离焦量 ΔZ (μm)")
    axes[1].set_ylabel("耦合效率 (%)")
    axes[1].set_ylim(0, 102)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.2, loc="lower center")

    # (c) 角度倾斜 Δθx / Δθy
    th = np.linspace(-8.0, 8.0, 241)
    etx = [sim.coupling_efficiency_analytical(tx_deg=v) * 100 for v in th]
    ety = [sim.coupling_efficiency_analytical(ty_deg=v) * 100 for v in th]
    axes[2].plot(th, etx, label=f"Δθx 倾角 (1 dB: ±{tol_1db['tx_deg']:.2f}°)", color="#2F855A", lw=2.0)
    axes[2].plot(th, ety, label=f"Δθy 倾角 (1 dB: ±{tol_1db['ty_deg']:.2f}°)", color="#D69E2E", lw=2.0, ls="--")
    axes[2].axhline(eta_max * 10 ** (-0.1) * 100, color="#718096", ls=":", lw=1.2, label="-1 dB 容差线")
    axes[2].set_title("角度倾斜敏感度 (Δθx / Δθy)", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("倾斜角度 (°)")
    axes[2].set_ylabel("耦合效率 (%)")
    axes[2].set_ylim(0, 102)
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8.2, loc="lower center")

    plt.tight_layout()
    p1 = os.path.join(out_dir, "fig1_5dof_tolerance_curves.png")
    plt.savefig(p1, dpi=180)
    plt.close()

    # ================= 绘图 2：2D 耦合效率热力图与 1 dB 容差包络 =================
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    fig.suptitle("单模光纤耦合效率二维热力图与 -1 dB 封装对准窗口", fontsize=12.5, fontweight="bold", color="#1B365D")

    # (a) ΔX vs ΔY
    gx = np.linspace(-5.0, 5.0, 81)
    gy = np.linspace(-5.0, 5.0, 81)
    Z_xy = np.zeros((len(gy), len(gx)))
    for i, vy in enumerate(gy):
        for j, vx in enumerate(gx):
            Z_xy[i, j] = sim.coupling_efficiency_analytical(dx_um=vx, dy_um=vy) * 100
    im0 = axes[0].contourf(gx, gy, Z_xy, levels=24, cmap="viridis")
    cs0 = axes[0].contour(gx, gy, Z_xy, levels=[eta_max * 10 ** (-0.1) * 100], colors=["white"], linewidths=1.8, linestyles="--")
    axes[0].clabel(cs0, fmt="-1 dB (%.1f%%)", fontsize=8.5, colors="white")
    axes[0].set_title("横向对准窗口 (ΔX vs ΔY)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("快轴横向偏移 ΔX (μm)")
    axes[0].set_ylabel("慢轴横向偏移 ΔY (μm)")
    fig.colorbar(im0, ax=axes[0], label="耦合效率 (%)")

    # (b) ΔX vs ΔZ
    gz = np.linspace(-70.0, 70.0, 81)
    Z_xz = np.zeros((len(gx), len(gz)))
    for i, vx in enumerate(gx):
        for j, vz in enumerate(gz):
            Z_xz[i, j] = sim.coupling_efficiency_analytical(dx_um=vx, dz_um=vz) * 100
    im1 = axes[1].contourf(gz, gx, Z_xz, levels=24, cmap="plasma")
    cs1 = axes[1].contour(gz, gx, Z_xz, levels=[eta_max * 10 ** (-0.1) * 100], colors=["white"], linewidths=1.8, linestyles="--")
    axes[1].clabel(cs1, fmt="-1 dB (%.1f%%)", fontsize=8.5, colors="white")
    axes[1].set_title("横向-轴向耦合窗口 (ΔZ vs ΔX)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("轴向离焦 ΔZ (μm)")
    axes[1].set_ylabel("快轴横向偏移 ΔX (μm)")
    fig.colorbar(im1, ax=axes[1], label="耦合效率 (%)")

    plt.tight_layout()
    p2 = os.path.join(out_dir, "fig2_2d_coupling_heatmaps.png")
    plt.savefig(p2, dpi=180)
    plt.close()

    # ================= 绘图 3：2000 次蒙特卡洛封装良率对比 =================
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=180)
    bins = np.linspace(25, 100, 38)
    ax.hist(mc_before * 100, bins=bins, alpha=0.55, color="#E07A5F", edgecolor="white",
            label=f"初始松公差 (良率≥70%: {yield_before:.1f}%, 均值 {np.mean(mc_before)*100:.1f}%)")
    ax.hist(mc_after * 100, bins=bins, alpha=0.72, color="#1B365D", edgecolor="white",
            label=f"优化精公差 (良率≥70%: {yield_after:.1f}%, 均值 {np.mean(mc_after)*100:.1f}%)")
    ax.axvline(yield_threshold * 100, color="#C53030", ls="--", lw=1.8, label="量产合格线 (70% / -1.55 dB)")
    ax.set_title("5-DOF 蒙特卡洛耦合封装良率对比 (N = 2000)", fontsize=12, fontweight="bold", color="#1B365D")
    ax.set_xlabel("耦合效率 (%)")
    ax.set_ylabel("样本频次")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.8)
    plt.tight_layout()
    p3 = os.path.join(out_dir, "fig3_monte_carlo_yield.png")
    plt.savefig(p3, dpi=180)
    plt.close()

    elapsed = time.perf_counter() - t0
    summary = {
        "wavelength_nm": 1550,
        "ld_waist_um": {"fast_x": sim.w0x, "slow_y": sim.w0y},
        "smf28_mfd_um": sim.wf * 2.0,
        "focal_length_mm": sim.f / 1000.0,
        "optimal_magnification": round(sim.M_opt, 3),
        "d1_mm": round(sim.d1 / 1000.0, 4),
        "d2_mm": round(sim.d2 / 1000.0, 4),
        "focused_spot_um": {"wx": round(wx_img, 3), "wy": round(wy_img, 3)},
        "max_coupling_efficiency_pct": round(eta_max * 100.0, 2),
        "min_insertion_loss_db": round(loss_min_db, 3),
        "analytical_vs_2d_numerical_max_abs_err": float(f"{max_val_err:.3e}"),
        "tolerance_1db": {k: round(v, 2) for k, v in tol_1db.items()},
        "monte_carlo_n": 2000,
        "yield_threshold_pct": 70.0,
        "yield_before_pct": round(yield_before, 1),
        "yield_after_pct": round(yield_after, 1),
        "elapsed_seconds": round(elapsed, 2),
    }

    json_path = os.path.join(out_dir, "simulation_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n仿真全部完成！耗时 {elapsed:.2f} s")
    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    main()
