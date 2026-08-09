# -*- coding: utf-8 -*-
"""
R1 revision — 实测样本应用演示 (稿件新 §6.5; R2 major #6 / D1乙)
================================================================

对两个已发表的实测碎屑锆石复合样本跑同一条监督式 MAP 管线并给 MCMC 可信区间:
  - Songliao_Li2012_composite  (Li et al. 2012 GR, 登娄库+泉头组, via OneDZ CC-BY)
  - Erlian_Yu2025_composite    (Yu et al. 2025 JES, 西二连白音花, Springer ESM CC-BY)

定位 = illustration, 不是 validation: 实测样本没有独立定量 ground truth,
对照对象是原文献的定性物源解释。

跑法: python measured_samples_demo.py
输出: measured_samples_results.json + figures/Fig_measured.png/.svg

作者: 潘路加 — 2026-08-07 (2026-08-08: 分析网格按数据扩边)
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import (
    DEFAULT_SOURCES, T_GRID, kde_density, analysis_grid,
    build_source_endmembers, supervised_unmix,
)
from case_study_demo import load_zircon_csv
from mcmc_validation import (
    make_log_target, run_chain, z_to_w, split_rhat,
    ALPHA, N_CHAINS, N_STEPS, N_BURN, THIN,
)

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'

ROOT = Path(__file__).resolve().parent
MEAS_DIR = ROOT / "case_study_data" / "measured"
SRC_COLORS = ['#D55E00', '#0072B2', '#009E73']
SRC_NAMES = ['S1 arc', 'S2 CAOB', 'S3 craton']

SAMPLES = [
    {"file": "Songliao_Li2012_composite.csv",
     "label_en": "Songliao K1 (Li et al., 2012)"},
    {"file": "Erlian_Yu2025_composite.csv",
     "label_en": "Erlian K1 (Yu et al., 2025)"},
]


def analyse(path: Path, seed: int = 20260807) -> dict:
    ages, meta = load_zircon_csv(path)
    n = len(ages)
    # 分析网格按数据扩边: 实测样品可含老于默认网格上限的颗粒(Songliao 有 38 颗
    # >2500 Ma), 若沿用默认网格, 这些颗粒对 KDE 贡献 ~0 且密度被重新归一化,
    # 点估计会偏离精确颗粒级后验 —— 纯离散化伪影, 非端元错设信号。
    grid = analysis_grid(ages)
    n_beyond = int(np.sum(ages > T_GRID[-1]))
    if n_beyond:
        print(f"    [grid] {n_beyond} grain(s) beyond the default grid; "
              f"analysis grid extended to {grid[-1]:.0f} Ma")
    H = build_source_endmembers(t_grid=grid)
    x = kde_density(ages, t_grid=grid).reshape(1, -1)
    w_map = supervised_unmix(x, H, alpha=ALPHA, n_grains=n)[0]

    log_target = make_log_target(ages, ALPHA)
    rng = np.random.default_rng(seed)
    chains, accs = [], []
    for _ in range(N_CHAINS):
        w0 = rng.dirichlet(np.full(3, 1.0))
        z0 = np.log(w0[:2] + 1e-12) - np.log(w0[2] + 1e-12)
        zs, acc = run_chain(log_target, z0, N_STEPS, N_BURN, rng)
        chains.append(zs[::THIN]); accs.append(acc)
    chains = np.array(chains)
    rhat = split_rhat(chains)
    W_post = np.array([z_to_w(z) for z in chains.reshape(-1, 2)])
    lo, med, hi = np.percentile(W_post, [2.5, 50.0, 97.5], axis=0)

    return {
        "file": path.name, "n_grains": int(n),
        "source_doi": meta.get("source_doi", "?"),
        "map": [float(v) for v in w_map],
        "ci95_lo": [float(v) for v in lo], "ci95_hi": [float(v) for v in hi],
        "posterior_median": [float(v) for v in med],
        "rhat_max": float(np.max(rhat)),
        "acceptance": [float(a) for a in accs],
        "_ages": ages, "_W_post": W_post,
    }


def plot_figure(results: list) -> Path:
    fig, axes = plt.subplots(len(results), 2, figsize=(7.48, 2.35 * len(results)),
                             dpi=300, gridspec_kw={"width_ratios": [1.6, 1.0]})
    if len(results) == 1:
        axes = axes[None, :]
    for i, (r, cfg) in enumerate(zip(results, SAMPLES)):
        ages = r["_ages"]
        grid = analysis_grid(ages)
        H = build_source_endmembers(t_grid=grid)
        d = kde_density(ages, t_grid=grid)
        ax = axes[i, 0]
        for h, c, lbl in zip(H, SRC_COLORS, SRC_NAMES):
            ax.fill_between(grid, 0, h * d.max() / h.max() * 0.4,
                            color=c, alpha=0.15, zorder=1,
                            label=lbl if i == 0 else None)
        ax.plot(grid, d, color='black', lw=1.8, zorder=3,
                label='Measured KDE' if i == 0 else None)
        if i == len(results) - 1:
            ax.set_xlabel('U–Pb age (Ma)')
        ax.set_ylabel('Density (Ma$^{-1}$)')
        ax.set_xlim(50, grid[-1])
        ax.set_title(f"{cfg['label_en']}  (n = {r['n_grains']})",
                     fontsize=10, loc='left')
        if i == 0:
            ax.legend(loc='upper right', fontsize=8, frameon=False, ncol=2)
        ax.grid(alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ax2 = axes[i, 1]
        xs = np.arange(3)
        w = r["map"]; lo = r["ci95_lo"]; hi = r["ci95_hi"]
        med = r["posterior_median"]
        ax2.bar(xs, w, 0.55, color=SRC_COLORS, edgecolor='black', lw=0.6)
        # CI 独立画于柱右侧, 便于与 MAP 柱高直接比对
        for k in range(3):
            ax2.vlines(xs[k] + 0.36, lo[k], hi[k], color='#1A1A1A', lw=1.6)
            ax2.hlines(med[k], xs[k] + 0.30, xs[k] + 0.42, color='#1A1A1A', lw=1.2)
            ax2.text(xs[k], max(hi[k], w[k]) + 0.03, f'{w[k]:.2f}', ha='center',
                     fontsize=8, fontweight='bold')
        ax2.set_xticks(xs); ax2.set_xticklabels(['S1', 'S2', 'S3'])
        ax2.set_ylim(0, 1.0)
        ax2.set_ylabel('Mixing weight')
        ax2.set_title("MAP with 95% credible intervals", fontsize=10, loc='left')
        ax2.grid(axis='y', alpha=0.3)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    fig.tight_layout()
    out = ROOT / "figures" / "Fig_measured.png"
    fig.savefig(out, dpi=400, bbox_inches='tight')
    fig.savefig(out.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)
    return out


def main():
    print("=" * 64)
    print("R1 revision — measured-sample illustration (MAP alpha = %.2f)" % ALPHA)
    print("=" * 64)
    results = []
    for cfg in SAMPLES:
        print(f"\n[{cfg['file']}]")
        r = analyse(MEAS_DIR / cfg["file"])
        results.append(r)
        print(f"  n={r['n_grains']}  max R-hat={r['rhat_max']:.4f}")
        for k in range(3):
            print(f"  {SRC_NAMES[k]:<10s} MAP={r['map'][k]:.3f}  "
                  f"95% CI=[{r['ci95_lo'][k]:.3f}, {r['ci95_hi'][k]:.3f}]")

    fig = plot_figure(results)
    print(f"\n写  {fig}")

    out = [{k: v for k, v in r.items() if not k.startswith('_')} for r in results]
    with open("measured_samples_results.json", "w", encoding="utf-8") as f:
        json.dump({"experiment": "R1-revision-measured-samples",
                   "date": "2026-08-08", "alpha": ALPHA,
                   "note": "illustration on published measured composites; no independent quantitative ground truth",
                   "samples": out}, f, ensure_ascii=False, indent=2)
    print("写  measured_samples_results.json")


if __name__ == "__main__":
    main()
