# -*- coding: utf-8 -*-
"""
Sensitivity scan over synthetic-data seeds, alpha_data and KDE bandwidth.

The estimator uses alpha_est=1.0 independently of the Dirichlet parameter
used to generate mixture weights. Five evaluation partitions summarize each
seed; the fixed supervised components do not use training folds. Aggregate
results report mean ± standard deviation across seeds, without performance
thresholds or automatic hyperparameter selection.

Outputs: sensitivity_results.csv, sensitivity_results.json,
sensitivity_scan_summary.md. Run: python sensitivity_scan.py
"""

import csv
import json
import time
from itertools import product

import numpy as np
from sklearn.model_selection import KFold

from dz_unmixing_experiment import (
    DEFAULT_SOURCES, T_GRID,
    generate_dataset, kde_density,
    build_source_endmembers, supervised_unmix,
    report,
)

# ----------------------------------------------------------------------------
# Scan grid
# ----------------------------------------------------------------------------

SEEDS      = [7, 13, 21, 42, 99]
ALPHA_DATA = 0.5
ALPHA_EST  = 1.0
ALPHAS     = [0.3, 0.5, 1.0]  # Generation-alpha grid; estimator alpha is independent.
BANDWIDTHS = [8.0, 10.0, 12.0, 15.0, 20.0]
N_SAMPLES  = 1000
N_FOLDS    = 5


def run_one(seed: int, alpha_data: float, bandwidth: float,
            alpha_est: float = 1.0) -> dict:
    """Evaluate one configuration using fixed components and evaluation partitions.

    alpha_data controls only the generated mixture weights; alpha_est controls
    only the estimator. No training data are used by the supervised branch.
    """
    ages_list, true_w = generate_dataset(
        n_samples=N_SAMPLES, dirichlet_alpha=alpha_data, seed=seed
    )
    X = np.array([kde_density(a, bandwidth=bandwidth) for a in ages_list])
    n_grains = np.array([len(a) for a in ages_list])
    H = build_source_endmembers()

    partitions = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    top1_all, top1_dom, mae, r2 = [], [], [], []
    for _, evaluation_idx in partitions.split(X):
        pred = supervised_unmix(X[evaluation_idx], H, alpha=alpha_est,
                                n_grains=n_grains[evaluation_idx])
        r = report(true_w[evaluation_idx], pred)
        top1_all.append(r["top1_accuracy"])
        top1_dom.append(r["top1_accuracy_dominant"])
        mae.append(r["weights_MAE"])
        r2.append(r["weights_R2"])
    return {
        "seed": seed, "alpha_data": alpha_data, "alpha_est": alpha_est,
        "bandwidth": bandwidth, "evaluation_partitions": N_FOLDS,
        "top1_all_mean": float(np.mean(top1_all)),
        "top1_all_std": float(np.std(top1_all)),
        "top1_dom_mean": float(np.mean(top1_dom)),
        "top1_dom_std": float(np.std(top1_dom)),
        "mae_mean": float(np.mean(mae)),
        "r2_mean": float(np.mean(r2)),
    }


# ----------------------------------------------------------------------------
# Run scan
# ----------------------------------------------------------------------------

def main() -> None:
    configs = list(product(SEEDS, ALPHAS, BANDWIDTHS))
    print(f"Running {len(configs)} configurations × {N_FOLDS} evaluation partitions")
    print(f"  seeds = {SEEDS}")
    print(f"  alpha_data grid = {ALPHAS}; alpha_est = {ALPHA_EST}")
    print(f"  bandwidths = {BANDWIDTHS} (Ma)")
    print("  model = Supervised KL-EM")
    print()

    t0 = time.time()
    results = []
    for i, (seed, alpha_data, bw) in enumerate(configs, start=1):
        t_i = time.time()
        r = run_one(seed, alpha_data, bw, alpha_est=ALPHA_EST)
        results.append(r)
        elapsed = time.time() - t_i
        print(f"  [{i:3d}/{len(configs)}] seed={seed:2d}  alpha_data={alpha_data:.1f}  "
              f"alpha_est={ALPHA_EST:.1f}  bw={bw:5.1f}Ma  "
              f"Top1_dom={r['top1_dom_mean']:.4f} ± {r['top1_dom_std']:.4f} "
              f"(SD across evaluation partitions; {elapsed:.1f}s)")

    total = time.time() - t0
    print(f"\nTotal time {total:.1f}s ({total/60:.1f} min)")

    # CSV retains one row per seed and configuration.
    with open("sensitivity_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("Wrote sensitivity_results.csv")

    # Aggregate the per-seed means; std denotes variability across seeds.
    groups = {}
    for result in results:
        key = (result["alpha_data"], result["bandwidth"])
        groups.setdefault(key, []).append(result)
    summaries = []
    summary_2d = {}
    for (alpha_data, bw), rows in groups.items():
        summary = {"alpha_data": alpha_data, "alpha_est": ALPHA_EST,
                   "bandwidth": bw, "n_seeds": len(rows)}
        for metric in ("top1_all", "top1_dom", "mae", "r2"):
            values = [row[f"{metric}_mean"] for row in rows]
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values))
        summaries.append(summary)
        summary_2d[(alpha_data, bw)] = summary

    with open("sensitivity_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "Synthetic-data sensitivity scan",
            "model": "Supervised KL-EM",
            "primary_metric": "Top1_dominant",
            "grid_size": len(configs),
            "seeds": SEEDS,
            "alpha_data": ALPHAS,
            "alpha_est": ALPHA_EST,
            "bandwidths": BANDWIDTHS,
            "evaluation_partitions": N_FOLDS,
            "results": results,
            "seed_summary": summaries,
            "seed_summary_note": "Mean and population SD of per-seed partition means.",
        }, f, ensure_ascii=False, indent=2)
    print("Wrote sensitivity_results.json")

    print()
    print("=" * 72)
    print("Top1_dominant: mean ± SD across seeds (alpha_est=1.0)")
    print("=" * 72)
    header = "  alpha_data / bw " + "".join(f" {bw:>4.1f}Ma       " for bw in BANDWIDTHS)
    print(header)
    for alpha_data in ALPHAS:
        row = f"  {alpha_data:.1f}             "
        for bw in BANDWIDTHS:
            summary = summary_2d[(alpha_data, bw)]
            row += f" {summary['top1_dom_mean']:.4f} ± {summary['top1_dom_std']:.4f}"
        print(row)

    md = ["# Synthetic-data sensitivity scan\n\n",
          f"Estimator: supervised KL-EM, alpha_est={ALPHA_EST:.1f}.\n\n",
          f"Grid: {len(SEEDS)} seeds × {len(ALPHAS)} alpha_data values × "
          f"{len(BANDWIDTHS)} bandwidths = {len(configs)} configurations.\n\n",
          "Each cell is mean ± SD across seeds of the per-seed evaluation-partition mean.\n\n"]
    for metric, label in (("top1_dom", "Top1_dominant"), ("top1_all", "Top1_all"),
                          ("mae", "MAE"), ("r2", "R²")):
        md.append(f"## {label}: mean ± SD across seeds\n\n")
        md.append("| alpha_data / bandwidth (Ma) | " +
                  " | ".join(f"{bw:.1f}" for bw in BANDWIDTHS) + " |\n")
        md.append("|---|" + "|".join(["---"] * len(BANDWIDTHS)) + "|\n")
        for alpha_data in ALPHAS:
            cells = [f"{alpha_data:.1f}"]
            for bw in BANDWIDTHS:
                summary = summary_2d[(alpha_data, bw)]
                cells.append(f"{summary[f'{metric}_mean']:.4f} ± "
                             f"{summary[f'{metric}_std']:.4f}")
            md.append("| " + " | ".join(cells) + " |\n")
        md.append("\n")

    with open("sensitivity_scan_summary.md", "w", encoding="utf-8") as f:
        f.writelines(md)
    print("Wrote sensitivity_scan_summary.md")


if __name__ == "__main__":
    main()
