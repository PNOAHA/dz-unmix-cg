# -*- coding: utf-8 -*-
"""
Sample-level bootstrap confidence intervals for the R2 estimator comparison.

Pool predictions from five evaluation partitions (the unsupervised baseline
alone fits training folds), then bootstrap samples B=10,000 times. Report
95% percentile intervals and two-sided empirical p values. Every difference
is metric(supervised KL-EM) minus metric(unsupervised): a negative MAE
difference favors supervised estimation; positive Top-1 and R² differences
do so. Synthetic alpha_data=0.5 and estimator alpha_est=1.0 are independent.

Run: python bootstrap_ci.py
Output: bootstrap_ci_results.json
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
ALPHA_DATA = 0.5
ALPHA_EST = 1.0


def collect_oof_predictions():
    """Pool five evaluation partitions; only the baseline fits training folds."""
    ages_list, true_w = generate_dataset(n_samples=1000, dirichlet_alpha=ALPHA_DATA, seed=SEED)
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
            X[te_idx], H, alpha=ALPHA_EST, n_grains=n_grains[te_idx])
        print(f"  evaluation partition {fold_i} done")
    return true_w, pred_sup, pred_unsup


def per_sample_stats(true_w, pred_w):
    """Per-sample metric components: dominant hit (bool, dominant subset only) / absolute error."""
    dom_mask = np.max(true_w, axis=1) >= 0.5
    hit = (np.argmax(true_w, axis=1) == np.argmax(pred_w, axis=1))
    abs_err = np.mean(np.abs(true_w - pred_w), axis=1)   # per-sample MAE
    return dom_mask, hit, abs_err


def r2_vw(true_w, pred_w):
    """Variance-weighted multi-output R² (same definition as the main experiment; NumPy only)."""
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
              "delta_top1_dom_sup_minus_unsup", "delta_mae_sup_minus_unsup", "delta_r2_sup_minus_unsup"]}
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
        stats["delta_top1_dom_sup_minus_unsup"].append(t_s - t_u)
        stats["delta_mae_sup_minus_unsup"].append(e_s - e_u)     # Negative means supervised has lower error.
        stats["delta_r2_sup_minus_unsup"].append(q_s - q_u)

    def ci(v):
        v = np.asarray(v)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def pval(v):
        """Two-sided empirical p: 2·min(P(Δ≤0), P(Δ≥0)), with add-one correction."""
        v = np.asarray(v)
        lo = (np.sum(v <= 0) + 1) / (len(v) + 1)
        hi = (np.sum(v >= 0) + 1) / (len(v) + 1)
        return float(min(1.0, 2 * min(lo, hi)))

    # Point estimates (all samples)
    point = {
        "top1_dom_s": float(np.mean(hit_s[dom_mask])),
        "top1_dom_u": float(np.mean(hit_u[dom_mask])),
        "mae_s": float(np.mean(err_s)), "mae_u": float(np.mean(err_u)),
        "r2_s": r2_vw(true_w, pred_sup), "r2_u": r2_vw(true_w, pred_unsup),
    }
    out = {"B": B, "n": n, "alpha_data": ALPHA_DATA, "alpha_est": ALPHA_EST,
           "evaluation_partitions": 5,
           "delta_definition": "metric(supervised) - metric(unsupervised)",
           "delta_note": "Negative delta MAE favors supervised; positive delta Top1/R2 favors supervised.",
           "point": point,
           "ci95": {k: ci(v) for k, v in stats.items()},
           "p_two_sided": {k: pval(stats[k]) for k in ["delta_top1_dom_sup_minus_unsup", "delta_mae_sup_minus_unsup", "delta_r2_sup_minus_unsup"]}}
    return out


def main():
    print("collecting five evaluation partitions (baseline fits training folds)...")
    true_w, pred_sup, pred_unsup = collect_oof_predictions()
    print(f"bootstrap B={B} ...")
    out = bootstrap(true_w, pred_sup, pred_unsup)

    p = out["point"]; c = out["ci95"]
    print(f"\nSupervised KL-EM: Top1_dom {p['top1_dom_s']:.4f} CI {c['top1_dom_s']}")
    print(f"Unsupervised   : Top1_dom {p['top1_dom_u']:.4f} CI {c['top1_dom_u']}")
    print(f"MAE  sup {p['mae_s']:.4f} {c['mae_s']}  unsup {p['mae_u']:.4f} {c['mae_u']}")
    print(f"R²   sup {p['r2_s']:.4f} {c['r2_s']}  unsup {p['r2_u']:.4f} {c['r2_u']}")
    print(f"Δ Top1_dom CI {c['delta_top1_dom_sup_minus_unsup']}  p = {out['p_two_sided']['delta_top1_dom_sup_minus_unsup']:.2e}")
    print(f"Δ MAE (s−u)  CI {c['delta_mae_sup_minus_unsup']}   p = {out['p_two_sided']['delta_mae_sup_minus_unsup']:.2e}")
    print(f"Δ R²         CI {c['delta_r2_sup_minus_unsup']}   p = {out['p_two_sided']['delta_r2_sup_minus_unsup']:.2e}")

    with open("bootstrap_ci_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nWrote bootstrap_ci_results.json")


if __name__ == "__main__":
    main()
