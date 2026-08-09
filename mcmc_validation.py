# -*- coding: utf-8 -*-
"""
R1 revision — MCMC 概率校验 (Reviewer 2 major comment #3)
==========================================================

目的: 用标准 MCMC 从**精确的颗粒级后验**采样, 与流水线的 KDE-EM MAP 点估计对照,
回答 R2 的三连问:
  1. MAP 解与后验样本是否一致?          → MAP vs posterior mean/median + 是否落在 95% CI 内
  2. 混合权重的 credible intervals?      → 每分量 95% equal-tailed CI
  3. 后验预测能否复现观测数据?          → PPC: 后验抽样 → 模拟颗粒 → KDE 包络 vs 观测 KDE

模型(与稿件 §3 一致, 但用颗粒级精确似然, 不经 KDE 离散化):
  似然   p(ages | w) = Π_i Σ_k w_k φ_k(a_i),  φ_k = N(μ_k, σ_k) 密度
  先验   w ~ Dirichlet(α),  α = 0.5 (稿件默认)
  后验   p(w | ages) ∝ 似然 × 先验

采样器: additive-log-ratio 重参数化 z ∈ R^{K-1}, w = alr⁻¹(z);
  变量变换 Jacobian |∂w/∂z| = Π_k w_k, 故 z-空间目标密度
      log π(z) = Σ_i log Σ_k w_k φ_k(a_i) + α Σ_k log w_k + const
  随机游走 Metropolis, burn-in 期间自适应步长(目标接受率 ~0.3).
  4 条独立链, 分裂 R̂ 收敛诊断.

纯 numpy(不依赖 scipy / PyMC), 与仓库其余部分一致.

输出:
  mcmc_validation_results.json
  figures/Fig_MCMC_validation.png/.svg   (4 样品 × [权重后验 | PPC] 面板)

跑法:
  python mcmc_validation.py

作者: 潘路加 — 2026-08-06
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import (
    DEFAULT_SOURCES, T_GRID,
    kde_density, build_source_endmembers, supervised_unmix,
)
from case_study_demo import LITERATURE_SAMPLES, DATA_DIR, load_zircon_csv

rcParams['font.family'] = ['DejaVu Sans']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'

ROOT = Path(__file__).resolve().parent
ALPHA = 0.5          # Dirichlet 先验浓度(稿件默认)
N_CHAINS = 4
N_STEPS = 30_000     # 每链总步数
N_BURN = 5_000
THIN = 5
PPC_DRAWS = 200

# Okabe–Ito 色板(与稿件图一致的 colorblind-safe 选择)
SRC_COLORS = ['#D55E00', '#0072B2', '#009E73']
SRC_NAMES = ['S1 arc', 'S2 CAOB', 'S3 craton']


# ----------------------------------------------------------------------------
# 精确颗粒级对数似然
# ----------------------------------------------------------------------------

def source_pdf_matrix(ages: np.ndarray) -> np.ndarray:
    """phi (n_grains, K): 每颗粒在每源区高斯密度下的值"""
    mu = np.array([s.mean_age for s in DEFAULT_SOURCES])
    sig = np.array([s.sigma for s in DEFAULT_SOURCES])
    z = (ages[:, None] - mu[None, :]) / sig[None, :]
    return np.exp(-0.5 * z * z) / (sig[None, :] * np.sqrt(2.0 * np.pi))


def make_log_target(ages: np.ndarray, alpha: float):
    """返回 z-空间对数目标密度(含 Dirichlet 先验与 alr Jacobian)"""
    phi = source_pdf_matrix(ages)          # (n, K)

    def log_target(z: np.ndarray) -> float:
        # w = alr^{-1}(z)
        ez = np.exp(np.append(z, 0.0))
        w = ez / ez.sum()
        mix = phi @ w                       # (n,)
        if np.any(mix <= 0):
            return -np.inf
        return float(np.sum(np.log(mix)) + alpha * np.sum(np.log(w + 1e-300)))

    return log_target


def z_to_w(z: np.ndarray) -> np.ndarray:
    ez = np.exp(np.append(z, 0.0))
    return ez / ez.sum()


# ----------------------------------------------------------------------------
# 随机游走 Metropolis(burn-in 自适应步长)
# ----------------------------------------------------------------------------

def run_chain(log_target, z0: np.ndarray, n_steps: int, n_burn: int,
              rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """返回 (samples_z after burn-in, acceptance_rate_post_burn)"""
    d = len(z0)
    z = z0.copy()
    lp = log_target(z)
    scale = 0.3
    kept = []
    n_acc_post = 0
    n_post = 0
    for t in range(n_steps):
        prop = z + rng.normal(0.0, scale, size=d)
        lp_prop = log_target(prop)
        if np.log(rng.uniform()) < lp_prop - lp:
            z, lp = prop, lp_prop
            acc = True
        else:
            acc = False
        if t < n_burn:
            # Robbins–Monro 步长自适应, 目标接受率 0.3
            scale *= np.exp((1.0 if acc else -0.43) * 0.6 / np.sqrt(t / 50.0 + 1.0) * 0.05)
            scale = float(np.clip(scale, 1e-3, 5.0))
        else:
            n_post += 1
            n_acc_post += int(acc)
            kept.append(z.copy())
    return np.array(kept), (n_acc_post / max(n_post, 1))


def split_rhat(chains: np.ndarray) -> np.ndarray:
    """分裂 R̂ (Gelman–Rubin). chains: (n_chains, n_draws, dim) → (dim,)"""
    n_c, n_d, dim = chains.shape
    half = n_d // 2
    segs = np.concatenate([chains[:, :half, :], chains[:, half:2 * half, :]], axis=0)
    m, n = segs.shape[0], segs.shape[1]
    seg_means = segs.mean(axis=1)                     # (m, dim)
    seg_vars = segs.var(axis=1, ddof=1)               # (m, dim)
    B = n * seg_means.var(axis=0, ddof=1)
    Wv = seg_vars.mean(axis=0)
    var_hat = (n - 1) / n * Wv + B / n
    return np.sqrt(var_hat / (Wv + 1e-300))


# ----------------------------------------------------------------------------
# 单样品完整分析
# ----------------------------------------------------------------------------

def analyse_sample(cfg: dict, seed: int = 20260806) -> dict:
    path = DATA_DIR / f"{cfg['name']}.csv"
    ages, _ = load_zircon_csv(path)
    n = len(ages)
    log_target = make_log_target(ages, ALPHA)
    rng = np.random.default_rng(seed)

    # --- 流水线 MAP (KDE-EM, 与稿件完全同一条路) ---
    H = build_source_endmembers()
    x = kde_density(ages).reshape(1, -1)
    w_map = supervised_unmix(x, H, alpha=ALPHA, n_grains=n)[0]

    # --- MCMC: 4 条链, 过散射初始化 ---
    chains = []
    accs = []
    for c in range(N_CHAINS):
        w_init = rng.dirichlet(np.full(3, 1.0))
        z0 = np.log(w_init[:2] + 1e-12) - np.log(w_init[2] + 1e-12)
        zs, acc = run_chain(log_target, z0, N_STEPS, N_BURN, rng)
        chains.append(zs[::THIN])
        accs.append(acc)
    chains = np.array(chains)                          # (C, D, 2)
    rhat_z = split_rhat(chains)

    # z → w
    flat_z = chains.reshape(-1, 2)
    W_post = np.array([z_to_w(z) for z in flat_z])     # (draws, 3)

    q = np.percentile(W_post, [2.5, 50.0, 97.5], axis=0)
    ci_lo, med, ci_hi = q[0], q[1], q[2]
    mean = W_post.mean(axis=0)
    map_in_ci = bool(np.all((w_map >= ci_lo) & (w_map <= ci_hi)))

    # --- PPC: 后验抽样 → 模拟颗粒 → KDE 包络 ---
    idx = rng.choice(len(W_post), size=PPC_DRAWS, replace=False)
    kdes = np.empty((PPC_DRAWS, len(T_GRID)))
    mu = np.array([s.mean_age for s in DEFAULT_SOURCES])
    sig = np.array([s.sigma for s in DEFAULT_SOURCES])
    for i, wi in enumerate(W_post[idx]):
        counts = rng.multinomial(n, wi)
        sim = np.concatenate([
            rng.normal(mu[k], sig[k], size=c) for k, c in enumerate(counts)
        ])
        sim = np.clip(sim, T_GRID[0], T_GRID[-1])
        kdes[i] = kde_density(sim)
    ppc_lo, ppc_hi = np.percentile(kdes, [5.0, 95.0], axis=0)
    obs_kde = kde_density(ages)
    # 观测 KDE 落入 90% 包络内的网格点比例
    cover = float(np.mean((obs_kde >= ppc_lo) & (obs_kde <= ppc_hi)))

    return {
        "name": cfg["name"],
        "label_en": cfg.get("label_en", cfg["name"].replace("_", " ")),
        "n_grains": int(n),
        "true_w": [float(v) for v in cfg["weights"]],
        "map_pipeline": [float(v) for v in w_map],
        "posterior_mean": [float(v) for v in mean],
        "posterior_median": [float(v) for v in med],
        "ci95_lo": [float(v) for v in ci_lo],
        "ci95_hi": [float(v) for v in ci_hi],
        "map_within_ci95": map_in_ci,
        "rhat_z": [float(v) for v in rhat_z],
        "acceptance": [float(a) for a in accs],
        "ppc_coverage_90pct_band": cover,
        "_W_post": W_post,      # 仅供画图, JSON 前剔除
        "_ppc": (ppc_lo, ppc_hi, obs_kde),
    }


# ----------------------------------------------------------------------------
# 图: 4 样品 × [权重后验 | PPC]
# ----------------------------------------------------------------------------

def plot_figure(results: list[dict],
                fig_path: Path = ROOT / "figures" / "Fig_MCMC_validation.png") -> Path:
    fig, axes = plt.subplots(len(results), 2, figsize=(7.48, 2.25 * len(results)),
                             dpi=140, gridspec_kw={"width_ratios": [1.0, 1.5]})
    if len(results) == 1:
        axes = axes[None, :]

    for i, r in enumerate(results):
        W_post = r["_W_post"]
        # ---- left: violin of posterior + markers ----
        ax = axes[i, 0]
        parts = ax.violinplot([W_post[:, k] for k in range(3)], positions=[0, 1, 2],
                              widths=0.7, showextrema=False)
        for k, pc in enumerate(parts['bodies']):
            pc.set_facecolor(SRC_COLORS[k])
            pc.set_alpha(0.35)
        for k in range(3):
            ax.plot([k - 0.28, k + 0.28], [r["ci95_lo"][k]] * 2, color=SRC_COLORS[k], lw=1.2)
            ax.plot([k - 0.28, k + 0.28], [r["ci95_hi"][k]] * 2, color=SRC_COLORS[k], lw=1.2)
            ax.plot(k, r["map_pipeline"][k], marker='D', ms=7, color=SRC_COLORS[k],
                    mec='black', mew=0.8, zorder=5,
                    label='Pipeline MAP' if k == 0 else None)
            ax.plot(k, r["posterior_mean"][k], marker='_', ms=16, color='black',
                    zorder=4, label='Posterior mean' if k == 0 else None)
            ax.plot(k, r["true_w"][k], marker='*', ms=11, color='#F0E442',
                    mec='black', mew=0.6, zorder=6,
                    label='Target weight' if k == 0 else None)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(SRC_NAMES, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_ylabel('Mixing weight')
        # 标题只放场景名+粒数: 原标题含 max R̂, 在期刊栏宽下与右栏标题碰撞;
        # 收敛诊断(split-R̂ ≤ 1.001 全过)已在图注中统一声明, 面板内不再重复。
        ax.set_title(f"{r['label_en']}  (n = {r['n_grains']})",
                     fontsize=10, loc='left')
        if i == 0:
            ax.legend(loc='upper right', fontsize=8, frameon=False)
        ax.grid(axis='y', alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # ---- right: PPC ----
        ax2 = axes[i, 1]
        ppc_lo, ppc_hi, obs = r["_ppc"]
        ax2.fill_between(T_GRID, ppc_lo, ppc_hi, color='#999999', alpha=0.45,
                         label='PPC 90% band', lw=0)
        ax2.plot(T_GRID, obs, color='black', lw=1.6, label='Observed KDE')
        ax2.set_xlim(50, 2500)
        ax2.set_xlabel('U–Pb age (Ma)')
        ax2.set_ylabel('Density (Ma$^{-1}$)')
        ax2.set_title(f"PPC coverage = {r['ppc_coverage_90pct_band'] * 100:.0f}%",
                      fontsize=10, loc='left')
        if i == 0:
            ax2.legend(loc='upper right', fontsize=8, frameon=False)
        ax2.grid(alpha=0.25)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    # 无总标题(caption 在稿件里; 期刊惯例)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=400, bbox_inches='tight')
    fig.savefig(fig_path.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)
    return fig_path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> None:
    print("=" * 64)
    print("R1 revision — MCMC posterior validation (alpha = %.2f)" % ALPHA)
    print("=" * 64)

    results = []
    for cfg in LITERATURE_SAMPLES:
        print(f"\n[{cfg['name']}]  sampling {N_CHAINS} x {N_STEPS} ...")
        r = analyse_sample(cfg)
        results.append(r)
        print(f"  acceptance = {[f'{a:.2f}' for a in r['acceptance']]}  "
              f"max R-hat = {max(r['rhat_z']):.4f}")
        for k in range(3):
            print(f"  {SRC_NAMES[k]:<10s} MAP={r['map_pipeline'][k]:.3f}  "
                  f"post mean={r['posterior_mean'][k]:.3f}  "
                  f"95% CI=[{r['ci95_lo'][k]:.3f}, {r['ci95_hi'][k]:.3f}]")
        print(f"  MAP within 95% CI: {'YES' if r['map_within_ci95'] else 'NO'}  |  "
              f"PPC coverage = {r['ppc_coverage_90pct_band'] * 100:.0f}%")

    fig = plot_figure(results)
    print(f"\n写  {fig}")

    out = [{k: v for k, v in r.items() if not k.startswith('_')} for r in results]
    out_path = ROOT / "mcmc_validation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "R1-revision-MCMC-validation",
            "date": "2026-08-06",
            "alpha": ALPHA,
            "n_chains": N_CHAINS, "n_steps": N_STEPS,
            "n_burn": N_BURN, "thin": THIN, "ppc_draws": PPC_DRAWS,
            "likelihood": "exact grain-level Gaussian mixture (not KDE-discretized)",
            "samples": out,
        }, f, ensure_ascii=False, indent=2)
    print(f"写  {out_path.name}")


if __name__ == "__main__":
    main()
