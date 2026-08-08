# -*- coding: utf-8 -*-
"""
R1 revision — 样本级 bootstrap 置信区间 (Reviewer 2 major comment #5)
====================================================================

对 5-fold CV 的 1000 个 out-of-fold 预测(supervised MAP vs unsupervised
baseline)做样本级 bootstrap(B=10,000), 输出:
  - 每方法每指标(Top-1 dom / MAE / R²)的 95% percentile CI
  - 方法间差异 Δ = sup − unsup 的 95% CI 与双侧经验 p 值

跑法: python bootstrap_ci.py
输出: bootstrap_ci_results.json

作者: 潘路加 — 2026-08-07
"""

import json

import numpy as np
from sklearn.model_selection import KFold

from dz_unmixing_experiment import (
    generate_dataset, kde_density,
    fit_nmf, align_endmembers, predict_weights,
    build_source_endmembers, supervised_unmix,
)

SEED = 42
B = 10_000
ALPHA_MAP = 0.5


def collect_oof_predictions():
    """5-fold CV, 汇集全部 1000 个样本的 out-of-fold 预测(两方法)."""
    ages_list, true_w = generate_dataset(n_samples=1000, seed=SEED)
    X = np.array([kde_density(a) for a in ages_list])
    n_grains = np.array([len(a) for a in ages_list])
    H = build_source_endmembers()

    pred_sup = np.zeros_like(true_w)
    pred_unsup = np.zeros_like(true_w)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold_i, (tr_idx, te_idx) in enumerate(kf.split(X), start=1):
        nmf = fit_nmf(X[tr_idx], n_components=3, seed=SEED + fold_i)
        perm = align_endmembers(nmf)
        pred_unsup[te_idx] = predict_weights(X[te_idx], nmf)[:, perm]
        pred_sup[te_idx] = supervised_unmix(
            X[te_idx], H, alpha=ALPHA_MAP, n_grains=n_grains[te_idx])
        print(f"  fold {fold_i} done")
    return true_w, pred_sup, pred_unsup


def per_sample_stats(true_w, pred_w):
    """每样本的指标构件: dominant 命中(bool, 仅 dominant 子集有效)/绝对误差"""
    dom_mask = np.max(true_w, axis=1) >= 0.5
    hit = (np.argmax(true_w, axis=1) == np.argmax(pred_w, axis=1))
    abs_err = np.mean(np.abs(true_w - pred_w), axis=1)   # per-sample MAE
    return dom_mask, hit, abs_err


def r2_vw(true_w, pred_w):
    """variance-weighted multi-output R² (与主实验同口径, 纯 numpy)"""
    ss_res = np.sum((true_w - pred_w) ** 2, axis=0)
    ss_tot = np.sum((true_w - true_w.mean(axis=0)) ** 2, axis=0)
    w = ss_tot / ss_tot.sum()
    return float(np.sum(w * (1.0 - ss_res / ss_tot)))


def bootstrap(true_w, pred_sup, pred_unsup):
    n = len(true_w)
    rng = np.random.default_rng(20260807)
    dom_mask, hit_s, err_s = per_sample_stats(true_w, pred_sup)
    _,        hit_u, err_u = per_sample_stats(true_w, pred_unsup)

    stats = {k: [] for k in
             ["top1_dom_s", "top1_dom_u", "mae_s", "mae_u", "r2_s", "r2_u",
              "d_top1", "d_mae", "d_r2"]}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        m = dom_mask[idx]
        t_s = float(np.mean(hit_s[idx][m])) if m.any() else np.nan
        t_u = float(np.mean(hit_u[idx][m])) if m.any() else np.nan
        e_s = float(np.mean(err_s[idx]))
        e_u = float(np.mean(err_u[idx]))
        q_s = r2_vw(true_w[idx], pred_sup[idx])
        q_u = r2_vw(true_w[idx], pred_unsup[idx])
        stats["top1_dom_s"].append(t_s); stats["top1_dom_u"].append(t_u)
        stats["mae_s"].append(e_s);      stats["mae_u"].append(e_u)
        stats["r2_s"].append(q_s);       stats["r2_u"].append(q_u)
        stats["d_top1"].append(t_s - t_u)
        stats["d_mae"].append(e_u - e_s)     # 正 = supervised 更好
        stats["d_r2"].append(q_s - q_u)

    def ci(v):
        v = np.asarray(v)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def pval(v):
        """双侧经验 p: 2·min(P(Δ≤0), P(Δ≥0)), 加一防零"""
        v = np.asarray(v)
        lo = (np.sum(v <= 0) + 1) / (len(v) + 1)
        hi = (np.sum(v >= 0) + 1) / (len(v) + 1)
        return float(min(1.0, 2 * min(lo, hi)))

    # 点估计(全样本)
    point = {
        "top1_dom_s": float(np.mean(hit_s[dom_mask])),
        "top1_dom_u": float(np.mean(hit_u[dom_mask])),
        "mae_s": float(np.mean(err_s)), "mae_u": float(np.mean(err_u)),
        "r2_s": r2_vw(true_w, pred_sup), "r2_u": r2_vw(true_w, pred_unsup),
    }
    out = {"B": B, "n": n, "point": point,
           "ci95": {k: ci(v) for k, v in stats.items()},
           "p_two_sided": {k: pval(stats[k]) for k in ["d_top1", "d_mae", "d_r2"]}}
    return out


def main():
    print("collecting out-of-fold predictions (5-fold CV, both methods)...")
    true_w, pred_sup, pred_unsup = collect_oof_predictions()
    print(f"bootstrap B={B} ...")
    out = bootstrap(true_w, pred_sup, pred_unsup)

    p = out["point"]; c = out["ci95"]
    print(f"\nSupervised MAP : Top1_dom {p['top1_dom_s']:.4f} CI {c['top1_dom_s']}")
    print(f"Unsupervised   : Top1_dom {p['top1_dom_u']:.4f} CI {c['top1_dom_u']}")
    print(f"MAE  sup {p['mae_s']:.4f} {c['mae_s']}  unsup {p['mae_u']:.4f} {c['mae_u']}")
    print(f"R²   sup {p['r2_s']:.4f} {c['r2_s']}  unsup {p['r2_u']:.4f} {c['r2_u']}")
    print(f"Δ Top1_dom CI {c['d_top1']}  p = {out['p_two_sided']['d_top1']:.2e}")
    print(f"Δ MAE (u−s)  CI {c['d_mae']}   p = {out['p_two_sided']['d_mae']:.2e}")
    print(f"Δ R²         CI {c['d_r2']}   p = {out['p_two_sided']['d_r2']:.2e}")

    with open("bootstrap_ci_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n写  bootstrap_ci_results.json")


if __name__ == "__main__":
    main()
