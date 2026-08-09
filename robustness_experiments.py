# -*- coding: utf-8 -*-
"""
R1 revision — 逆风条件鲁棒性实验矩阵 (Reviewer 1 major comment #4)
==================================================================

R1 点名的 adverse conditions 逐项量化(稿件新 §5.5):
  E1  源重叠      — S2 峰位向 S1 靠拢, Δμ ∈ {150..15} Ma
  E2  端元错设    — 反演用的 H 带 μ 偏移 δ / σ 错估; 另测端元缺失(3 源数据 2 源反演)
  E3  源数 K>3   — K=4(加 220 Ma 三叠纪), K=5(再加 500 Ma 早古生代)
  E4  颗粒数      — n ∈ {30, 60, 100, 200, 400}
  E5  分析误差    — 年龄乘性噪声 5% / 10% / 20%
  E6  无主导源+先验错设 — 数据 α ∈ {2, 8}(趋均匀), 估计器仍 α=0.5
  E7  再旋回      — 比例 ρ 的 S3 二次旋回颗粒混入, 量化 ŵ₃ 偏置
  E8  多峰端元    — S3 换 1800+2500 Ma 等权双峰克拉通源(NCC 双峰谱);
                   反演 H 分 matched(双峰行) / 单峰 1900 Ma 错设两变体

协议: 每条件 300 合成样品 × 3 seeds; 除被扫参数外全部取基线
(Δμ=150, δ=0, K=3, n~U(100,300), noise=5%, 数据 α=0.5, 估计器 MAP α=0.5)。
主指标 = weight MAE(连续, R2-M5 口径), 辅助 = Top-1 dominant。

输出:
  robustness_results.json
  figures/Fig_robustness.png/.svg   (6 面板, 稿件 Fig. 6)

跑法: python robustness_experiments.py

作者: 潘路加 — 2026-08-07
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import (
    Source, T_GRID, generate_sample, kde_density,
    build_source_endmembers, supervised_unmix,
)

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'

ROOT = Path(__file__).resolve().parent
SEEDS = (7, 21, 42)
N_SAMPLES = 300
ALPHA_EST = 0.5

BASE_SOURCES = [
    Source("S1", 130.0, 15.0, "arc"),
    Source("S2", 280.0, 30.0, "CAOB"),
    Source("S3", 1900.0, 100.0, "craton"),
]


# ----------------------------------------------------------------------------
# 通用条件运行器
# ----------------------------------------------------------------------------

def run_condition(sources_true, sources_inv=None, alpha_data=0.5,
                  n_grains_range=(100, 300), noise_pct=0.05,
                  recycle_rho=0.0, recycle_src=2, seeds=SEEDS):
    """跑一个条件, 返回跨 seed 的指标均值±std.

    recycle_rho: 二次旋回颗粒比例 — 生成时把有效权重设为
                 (1-ρ)·w + ρ·e_recycle, 但指标对 first-cycle 真值 w 评估."""
    if sources_inv is None:
        sources_inv = sources_true
    K_true = len(sources_true)
    K_inv = len(sources_inv)
    H = build_source_endmembers(sources_inv)

    mae_l, top1d_l, top1a_l, w3bias_l = [], [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        true_w = rng.dirichlet(np.full(K_true, alpha_data), size=N_SAMPLES)
        if recycle_rho > 0:
            e = np.zeros(K_true); e[recycle_src] = 1.0
            gen_w = (1 - recycle_rho) * true_w + recycle_rho * e
        else:
            gen_w = true_w
        ages_list = [generate_sample(w, n_grains_range=n_grains_range,
                                     noise_pct=noise_pct, sources=sources_true,
                                     rng=rng) for w in gen_w]
        X = np.array([kde_density(a) for a in ages_list])
        n_grains = np.array([len(a) for a in ages_list])
        pred = supervised_unmix(X, H, alpha=ALPHA_EST, n_grains=n_grains)
        if K_inv < K_true:            # 端元缺失: 缺的分量记 0
            pad = np.zeros((N_SAMPLES, K_true - K_inv))
            pred = np.hstack([pred, pad])

        mae_l.append(float(np.mean(np.abs(true_w - pred))))
        dom = np.max(true_w, axis=1) >= 0.5
        hit = np.argmax(true_w, axis=1) == np.argmax(pred, axis=1)
        top1d_l.append(float(np.mean(hit[dom])) if dom.any() else np.nan)
        top1a_l.append(float(np.mean(hit)))
        if recycle_rho >= 0 and K_true == 3:
            w3bias_l.append(float(np.mean(pred[:, 2] - true_w[:, 2])))

    def ms(v):
        return float(np.nanmean(v)), float(np.nanstd(v))
    out = {}
    out["mae"], out["mae_std"] = ms(mae_l)
    out["top1_dom"], out["top1_dom_std"] = ms(top1d_l)
    out["top1_all"], out["top1_all_std"] = ms(top1a_l)
    if w3bias_l:
        out["w3_bias"], out["w3_bias_std"] = ms(w3bias_l)
    return out


def run_multimodal(matched=True, seeds=SEEDS):
    """E8 — 多峰端元: S3 = 1800 + 2500 Ma 等权双峰克拉通源.

    生成端用 4 分量源(S3 真值权重对半劈给两峰), 指标对 3 维真值评估.
    matched=True: 反演 H 的 S3 行 = 双峰混合密度(两单峰行等权和, 仍单位面积);
    matched=False: 反演仍用基线单峰 1900 Ma 行 —— 端元形状错设 stress."""
    s4 = [Source("S1", 130.0, 15.0, "arc"), Source("S2", 280.0, 30.0, "CAOB"),
          Source("S3a", 1800.0, 100.0, "craton"), Source("S3b", 2500.0, 100.0, "craton")]
    H4 = build_source_endmembers(s4)
    if matched:
        H = np.vstack([H4[0], H4[1], 0.5 * (H4[2] + H4[3])])
    else:
        H = build_source_endmembers(BASE_SOURCES)

    mae_l, top1d_l, top1a_l = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        true_w = rng.dirichlet(np.full(3, 0.5), size=N_SAMPLES)
        gen_w = np.column_stack([true_w[:, 0], true_w[:, 1],
                                 0.5 * true_w[:, 2], 0.5 * true_w[:, 2]])
        ages_list = [generate_sample(w, sources=s4, rng=rng) for w in gen_w]
        X = np.array([kde_density(a) for a in ages_list])
        n_grains = np.array([len(a) for a in ages_list])
        pred = supervised_unmix(X, H, alpha=ALPHA_EST, n_grains=n_grains)
        mae_l.append(float(np.mean(np.abs(true_w - pred))))
        dom = np.max(true_w, axis=1) >= 0.5
        hit = np.argmax(true_w, axis=1) == np.argmax(pred, axis=1)
        top1d_l.append(float(np.mean(hit[dom])) if dom.any() else np.nan)
        top1a_l.append(float(np.mean(hit)))

    def ms(v):
        return float(np.nanmean(v)), float(np.nanstd(v))
    out = {}
    out["mae"], out["mae_std"] = ms(mae_l)
    out["top1_dom"], out["top1_dom_std"] = ms(top1d_l)
    out["top1_all"], out["top1_all_std"] = ms(top1a_l)
    return out


def src(mu1=130.0, mu2=280.0, sig_scale=1.0):
    return [
        Source("S1", mu1, 15.0 * sig_scale, "arc"),
        Source("S2", mu2, 30.0 * sig_scale, "CAOB"),
        Source("S3", 1900.0, 100.0 * sig_scale, "craton"),
    ]


# ----------------------------------------------------------------------------
# 实验矩阵
# ----------------------------------------------------------------------------

def main():
    R = {}
    print("[baseline]")
    R["baseline"] = run_condition(BASE_SOURCES)
    print("  ", R["baseline"])

    # E1 — 源重叠: S2 峰位靠向 S1
    print("[E1 overlap]")
    R["E1_overlap"] = []
    for dmu in [150, 120, 90, 60, 45, 30, 15]:
        r = run_condition(src(mu2=130.0 + dmu))
        r["delta_mu"] = dmu
        r["sep_norm"] = dmu / 45.0        # Δμ/(σ1+σ2)
        R["E1_overlap"].append(r)
        print(f"  Δμ={dmu:4d}  MAE={r['mae']:.4f}  Top1dom={r['top1_dom']:.3f}")

    # E2a — 端元 μ 错设: 反演 H 的 S1 峰位偏移 δ
    print("[E2a mu misspecification]")
    R["E2_mu_misspec"] = []
    for delta in [-40, -20, -10, 0, 10, 20, 40]:
        r = run_condition(BASE_SOURCES, sources_inv=src(mu1=130.0 + delta))
        r["delta"] = delta
        R["E2_mu_misspec"].append(r)
        print(f"  δ={delta:+3d}  MAE={r['mae']:.4f}")

    # E2b — 端元 σ 错估(反演 H 全源 σ ×factor)
    print("[E2b sigma misspecification]")
    R["E2_sigma_misspec"] = []
    for f in [0.5, 1.0, 2.0]:
        r = run_condition(BASE_SOURCES, sources_inv=src(sig_scale=f))
        r["sig_factor"] = f
        R["E2_sigma_misspec"].append(r)
        print(f"  σ×{f}  MAE={r['mae']:.4f}")

    # E2c — 端元缺失: 3 源数据, 2 源反演(丢 S3)
    print("[E2c missing endmember]")
    R["E2_missing"] = run_condition(BASE_SOURCES, sources_inv=BASE_SOURCES[:2])
    print("  ", R["E2_missing"])

    # E3 — K>3
    print("[E3 K>3]")
    K4 = [Source("S1", 130.0, 15.0, ""), Source("S2a", 220.0, 25.0, ""),
          Source("S2", 280.0, 30.0, ""), Source("S3", 1900.0, 100.0, "")]
    K5 = K4 + [Source("S4", 500.0, 50.0, "")]
    R["E3_K"] = []
    for K, s in [(3, BASE_SOURCES), (4, K4), (5, K5)]:
        r = run_condition(s)
        r["K"] = K
        R["E3_K"].append(r)
        print(f"  K={K}  MAE={r['mae']:.4f}  Top1dom={r['top1_dom']:.3f}")

    # E4 — 颗粒数
    print("[E4 grain count]")
    R["E4_grains"] = []
    for n in [30, 60, 100, 200, 400]:
        r = run_condition(BASE_SOURCES, n_grains_range=(n, n + 1))
        r["n_grains"] = n
        R["E4_grains"].append(r)
        print(f"  n={n:3d}  MAE={r['mae']:.4f}")

    # E5 — 分析误差
    print("[E5 noise]")
    R["E5_noise"] = []
    for p in [0.05, 0.10, 0.20]:
        r = run_condition(BASE_SOURCES, noise_pct=p)
        r["noise_pct"] = p
        R["E5_noise"].append(r)
        print(f"  noise={p:.2f}  MAE={r['mae']:.4f}")

    # E6 — 无主导源 + 先验错设(数据 α 趋均匀, 估计器仍 0.5)
    print("[E6 near-uniform mixtures / prior misspec]")
    R["E6_uniform"] = []
    for a in [0.5, 2.0, 8.0]:
        r = run_condition(BASE_SOURCES, alpha_data=a)
        r["alpha_data"] = a
        R["E6_uniform"].append(r)
        print(f"  α_data={a}  MAE={r['mae']:.4f}  Top1all={r['top1_all']:.3f}")

    # E7 — 再旋回
    print("[E7 recycling]")
    R["E7_recycle"] = []
    for rho in [0.0, 0.1, 0.2, 0.4]:
        r = run_condition(BASE_SOURCES, recycle_rho=rho)
        r["rho"] = rho
        R["E7_recycle"].append(r)
        print(f"  ρ={rho:.1f}  MAE={r['mae']:.4f}  w3_bias={r['w3_bias']:+.4f}")

    # E8 — 多峰端元(matched 双峰 H / 单峰 1900 Ma 错设 H)
    print("[E8 multimodal endmember]")
    R["E8_multimodal"] = {
        "matched": run_multimodal(matched=True),
        "unimodal_H": run_multimodal(matched=False),
    }
    print("  matched    MAE={mae:.4f}  Top1dom={top1_dom:.3f}".format(**R["E8_multimodal"]["matched"]))
    print("  unimodal_H MAE={mae:.4f}  Top1dom={top1_dom:.3f}".format(**R["E8_multimodal"]["unimodal_H"]))

    with open("robustness_results.json", "w", encoding="utf-8") as f:
        json.dump({"experiment": "R1-revision-robustness-matrix",
                   "date": "2026-08-08", "n_samples": N_SAMPLES,
                   "seeds": list(SEEDS), "alpha_est": ALPHA_EST,
                   "results": R}, f, ensure_ascii=False, indent=2)
    print("写  robustness_results.json")

    plot_figure(R)


# ----------------------------------------------------------------------------
# 6 面板图 (稿件候选 Fig. 10)
# ----------------------------------------------------------------------------

def plot_figure(R):
    fig, axes = plt.subplots(3, 2, figsize=(7.48, 8.0), dpi=400)
    C = "#0072B2"; C2 = "#D55E00"

    # (a) E1 overlap
    ax = axes[0, 0]
    xs = [r["sep_norm"] for r in R["E1_overlap"]]
    ys = [r["mae"] for r in R["E1_overlap"]]
    es = [r["mae_std"] for r in R["E1_overlap"]]
    ax.errorbar(xs, ys, yerr=es, marker="o", color=C, lw=1.5, capsize=3)
    ax.axvline(1.0, color="#999999", ls=":", lw=1)
    ax.text(1.1, 0.062, "$\\Delta\\mu = \\sigma_1{+}\\sigma_2$",
            fontsize=7.5, color="#666666", ha="left", va="center")
    ax.set_xlabel(r"Source separation $\Delta\mu / (\sigma_1 + \sigma_2)$")
    ax.set_ylabel("Weight MAE")
    ax.set_title("(a) Source overlap", loc="left", fontsize=10)

    # (b) E2a mu misspec
    ax = axes[0, 1]
    xs = [r["delta"] for r in R["E2_mu_misspec"]]
    ys = [r["mae"] for r in R["E2_mu_misspec"]]
    es = [r["mae_std"] for r in R["E2_mu_misspec"]]
    ax.errorbar(xs, ys, yerr=es, marker="o", color=C, lw=1.5, capsize=3)
    ax.set_xlabel(r"S1 peak-age misspecification $\delta$ (Ma)")
    ax.set_ylabel("Weight MAE")
    ax.set_title("(b) Endmember misspecification", loc="left", fontsize=10)

    # (c) E3 K
    ax = axes[1, 0]
    xs = [r["K"] for r in R["E3_K"]]
    ys = [r["mae"] for r in R["E3_K"]]
    es = [r["mae_std"] for r in R["E3_K"]]
    ax.bar([str(k) for k in xs], ys, yerr=es, color=["#56B4E9", C, "#004C74"],
           edgecolor="black", lw=0.7, capsize=4)
    ax.set_xlabel("Number of sources K")
    ax.set_ylabel("Weight MAE")
    ax.set_title("(c) Source number", loc="left", fontsize=10)

    # (d) E4 grains, log-x + n^-1/2 guide
    ax = axes[1, 1]
    xs = np.array([r["n_grains"] for r in R["E4_grains"]], float)
    ys = np.array([r["mae"] for r in R["E4_grains"]])
    es = [r["mae_std"] for r in R["E4_grains"]]
    ax.errorbar(xs, ys, yerr=es, marker="o", color=C, lw=1.5, capsize=3)
    guide = ys[2] * np.sqrt(100.0 / xs)
    ax.plot(xs, guide, ls="--", color=C2, lw=1.2, label=r"$\propto g^{-1/2}$")
    ax.set_xscale("log")
    ax.set_xticks(xs); ax.set_xticklabels([int(x) for x in xs])
    ax.minorticks_off()
    ax.set_xlabel("Grains per sample g")
    ax.set_ylabel("Weight MAE")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("(d) Grain count", loc="left", fontsize=10)

    # (e) E5 noise + E6 uniform 合并面板: 两组柱
    ax = axes[2, 0]
    labels = [f"{int(r['noise_pct']*100)}%" for r in R["E5_noise"]]
    ys = [r["mae"] for r in R["E5_noise"]]
    es = [r["mae_std"] for r in R["E5_noise"]]
    ax.bar(labels, ys, yerr=es, color=["#56B4E9", C, "#004C74"],
           edgecolor="black", lw=0.7, capsize=4)
    ax.set_xlabel("Analytical age noise (relative)")
    ax.set_ylabel("Weight MAE")
    ax.set_title("(e) Analytical uncertainty", loc="left", fontsize=10)

    # (f) E7 recycling: bias + MAE 双线
    ax = axes[2, 1]
    xs = [r["rho"] for r in R["E7_recycle"]]
    b = [r["w3_bias"] for r in R["E7_recycle"]]
    be = [r["w3_bias_std"] for r in R["E7_recycle"]]
    m = [r["mae"] for r in R["E7_recycle"]]
    ax.errorbar(xs, b, yerr=be, marker="s", color=C2, lw=1.5, capsize=3,
                label=r"bias in $\hat{w}_3$")
    ax.errorbar(xs, m, yerr=[r["mae_std"] for r in R["E7_recycle"]],
                marker="o", color=C, lw=1.5, capsize=3, label="weight MAE")
    guide = [rho * (1 - 1/3) for rho in xs]     # E[ρ(1−w₃)] with E[w₃]=1/3
    ax.plot(xs, guide, ls="--", color="#999999", lw=1.2,
            label=r"$\rho\,(1-\bar{w}_3)$")
    ax.set_xlabel(r"Recycled fraction $\rho$ (second-cycle S3)")
    ax.set_ylabel("Weight MAE  /  bias")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("(f) Zircon recycling", loc="left", fontsize=10)

    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out = ROOT / "figures" / "Fig_robustness.png"
    fig.savefig(out, dpi=400, bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"写  {out}")


if __name__ == "__main__":
    main()
