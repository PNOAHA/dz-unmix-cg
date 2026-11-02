# -*- coding: utf-8 -*-
"""
Measured detrital-zircon sample illustrations.

Apply supervised KL-EM and grain-level MCMC intervals to published composites:
  - Songliao_Li2012_OneDZ_disc10 (Li et al. 2012, via OneDZ CC-BY)
  - Erlian_Yu2025_composite (Yu et al. 2025 subscription ESM; local extract; coords NR in source)

These are illustrations: independent quantitative source proportions are
unavailable, and published provenance interpretations provide qualitative context.

Run: python measured_samples_demo.py
Outputs: measured_samples_results.json + figures/Fig_measured.png/.svg
Author: Lujia Pan — 2026-08-07 (2026-08-08: extend analysis grid to cover data)
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import (
    ALPHA_EST, T_GRID, kde_density, analysis_grid,
    build_source_endmembers, supervised_unmix,
)
from case_study_demo import load_zircon_csv
from mcmc_validation import (
    make_log_target, run_chain, z_to_w, split_rhat, effective_sample_size,
    ALPHA_POST, N_CHAINS, N_STEPS, N_BURN, THIN,
)

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'

ROOT = Path(__file__).resolve().parent
MEAS_DIR = ROOT / "case_study_data" / "measured"
SRC_COLORS = ['#D55E00', '#0072B2', '#009E73']
SRC_NAMES = ['S1 magmatic belt', 'S2 CAOB', 'S3 craton']

SAMPLES = [
    {"file": "Songliao_Li2012_OneDZ_disc10.csv",
     "composite": "Songliao_Li2012_OneDZ_disc10",
     "label_en": "Songliao Denglouku–Quantou Fms (Li et al., 2012; OneDZ)",
     "provisional": False},
    {"file": "Erlian_Yu2025_composite.csv",
     "composite": "Erlian_Yu2025_composite",
     "label_en": "western Erlian Saihantala–Erlian Fms (K1s–K2e; Yu et al., 2025)",
     "provisional": True},  # True => require local/ extract (subscription ESM); not a metadata-pending flag
]


def sample_path(cfg: dict) -> Path:
    if not cfg["provisional"]:
        return MEAS_DIR / cfg["file"]
    local = MEAS_DIR / "local" / cfg["file"]
    if not local.exists():
        raise FileNotFoundError(
            f"{local} not found. This subscription-derived extract is not distributed; "
            "rebuild it from your own copy of the publisher ESM with "
            "tools/extract_erlian_yu2025.py --esm <ESM.docx>.")
    return local


def per_sample_counts(cfg: dict, n: int) -> dict:
    path = MEAS_DIR / "measured_metadata.csv"
    if not path.exists():
        raise FileNotFoundError("Rebuild measured_metadata.csv with tools/extract_songliao_onedz.py first.")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["composite"] == cfg["composite"]]
    counts = {row["sample_id"]: {"n_analysed": int(row["n_analysed"]),
                                  "n_retained": int(row["n_retained"])} for row in rows}
    if not counts or sum(row["n_retained"] for row in counts.values()) != n:
        raise ValueError(f"Measured metadata counts do not match {cfg['file']} (n={n}).")
    return counts


def analyse(path: Path, seed: int = 20260807, *, quick: bool = False) -> dict:
    ages, meta = load_zircon_csv(path)
    n = len(ages)
    # Extend the analysis grid to include grains older than the default limit.
    # Otherwise, these grains contribute almost nothing to the renormalized KDE,
    # creating a discretization artifact relative to the exact grain-level posterior.
    grid = analysis_grid(ages)
    n_beyond = int(np.sum(ages > T_GRID[-1]))
    if n_beyond:
        print(f"    [grid] {n_beyond} grain(s) beyond the default grid; "
              f"analysis grid extended to {grid[-1]:.0f} Ma")
    H = build_source_endmembers(t_grid=grid)
    x = kde_density(ages, t_grid=grid).reshape(1, -1)
    w_map = supervised_unmix(x, H, alpha=ALPHA_EST, n_grains=n)[0]

    log_target = make_log_target(ages, ALPHA_POST)
    rng = np.random.default_rng(seed)
    n_steps, n_burn, thin = (1200, 400, 2) if quick else (N_STEPS, N_BURN, THIN)
    chains, accs = [], []
    for _ in range(N_CHAINS):
        w0 = rng.dirichlet(np.full(3, 1.0))
        z0 = np.log(w0[:2] + 1e-12) - np.log(w0[2] + 1e-12)
        zs, acc = run_chain(log_target, z0, n_steps, n_burn, rng)
        chains.append(zs[::thin]); accs.append(acc)
    chains = np.array(chains)
    rhat = split_rhat(chains)
    W_post = np.array([z_to_w(z) for z in chains.reshape(-1, 2)])
    weight_chains = W_post.reshape(chains.shape[0], chains.shape[1], 3)
    lo, med, hi = np.percentile(W_post, [2.5, 50.0, 97.5], axis=0)

    return {
        "file": str(path.relative_to(MEAS_DIR)), "n": int(n), "n_grains": int(n),
        "source_doi": meta.get("source_doi", "?"),
        "license": meta.get("license", "unknown"),
        "point_estimate": [float(v) for v in w_map],
        "point_estimator": "KDE-KL EM (alpha_est=1); not the grain-level posterior MAP",
        "ci95_lo": [float(v) for v in lo], "ci95_hi": [float(v) for v in hi],
        "posterior_median": [float(v) for v in med],
        # rhat_max covers both log-ratio coordinates and weights (as in Table 6);
        # rhat_z_max and rhat_weights_max give the two parts separately.
        "rhat_max": float(max(np.max(rhat), np.max(split_rhat(weight_chains)))),
        "rhat_z_max": float(np.max(rhat)),
        "rhat_weights_max": float(np.max(split_rhat(weight_chains))),
        "rhat_z": rhat.tolist(),
        "rhat_weights": split_rhat(weight_chains).tolist(),
        "ess_weights": effective_sample_size(weight_chains).tolist(),
        "grid_extension": {"extended": bool(grid[0] != T_GRID[0] or grid[-1] != T_GRID[-1]),
                           "default_min_ma": float(T_GRID[0]), "default_max_ma": float(T_GRID[-1]),
                           "analysis_min_ma": float(grid[0]), "analysis_max_ma": float(grid[-1]),
                           "n_grid_points": len(grid),
                           "n_grains_above_default": n_beyond,
                           "n_grains_below_default": int(np.sum(ages < T_GRID[0]))},
        "acceptance": [float(a) for a in accs],
        "_ages": ages, "_W_post": W_post,
    }


def plot_figure(results: list, out: Path = ROOT / "figures" / "Fig_measured.png") -> Path:
    fig, axes = plt.subplots(len(results), 2, figsize=(10.5, 2.65 * len(results)),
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
        title = cfg['label_en'].replace(" (Li et al.", "\n(Li et al.").replace(" (Yu et al.", "\n(Yu et al.")
        ax.set_title(f"{title}  (n = {r['n_grains']})", fontsize=9, loc='left')
        if i == 0:
            ax.legend(loc='upper right', fontsize=8, frameon=False, ncol=2)
        ax.grid(alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ax2 = axes[i, 1]
        xs = np.arange(3)
        w = r["point_estimate"]; lo = r["ci95_lo"]; hi = r["ci95_hi"]
        med = r["posterior_median"]
        ax2.bar(xs, w, 0.55, color=SRC_COLORS, edgecolor='black', lw=0.6,
                label='KDE-KL point estimate')
        # Plot intervals beside the bars for comparison with KL-EM estimates.
        for k in range(3):
            ax2.vlines(xs[k] + 0.36, lo[k], hi[k], color='#1A1A1A', lw=1.6)
            ax2.hlines(med[k], xs[k] + 0.30, xs[k] + 0.42, color='#1A1A1A', lw=1.2)
            ax2.text(xs[k], max(hi[k], w[k]) + 0.03, f'{w[k]:.2f}', ha='center',
                     fontsize=8, fontweight='bold')
        ax2.set_xticks(xs); ax2.set_xticklabels(['S1', 'S2', 'S3'])
        ax2.set_ylim(0, 1.0)
        ax2.set_ylabel('Mixing weight')
        ax2.plot([], [], color='#1A1A1A', marker='_', label='Grain posterior: median / 95% CI')
        ax2.set_title("Point estimate and grain-level posterior", fontsize=9, loc='left')
        if i == 0:
            ax2.legend(fontsize=6.5, frameon=False, loc='upper right')
        ax2.grid(axis='y', alpha=0.3)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400, bbox_inches='tight')
    fig.savefig(out.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description="Measured-composite KDE-KL estimates and grain-level posteriors.")
    parser.add_argument("--quick", action="store_true", help="Smoke test only: 1200 steps/chain and 400 burn-in.")
    parser.add_argument("--output-dir", type=Path,
                        help="Directory for JSON and figures (default: repository root, or quick_outputs/measured with --quick).")
    args = parser.parse_args()
    args.output_dir = args.output_dir or (ROOT / "quick_outputs" / "measured" if args.quick else ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 64)
    print(f"R2 revision — measured-sample illustration (alpha_est = {ALPHA_EST:.2f}, "
          f"alpha_post = {ALPHA_POST:.2f})")
    print("=" * 64)
    results = []
    for cfg in SAMPLES:
        print(f"\n[{cfg['file']}]")
        r = analyse(sample_path(cfg), quick=args.quick)
        r.update(label_en=cfg["label_en"], provisional=cfg["provisional"],
                 per_sample_counts=per_sample_counts(cfg, r["n_grains"]))
        results.append(r)
        print(f"  n={r['n_grains']}  max R-hat={r['rhat_max']:.4f}")
        for k in range(3):
            print(f"  {SRC_NAMES[k]:<10s} KDE-KL point={r['point_estimate'][k]:.3f}  "
                  f"grain posterior median={r['posterior_median'][k]:.3f}  "
                  f"95% CI=[{r['ci95_lo'][k]:.3f}, {r['ci95_hi'][k]:.3f}]")

    fig = plot_figure(results, args.output_dir / "figures" / "Fig_measured.png")
    print(f"\nWrote {fig}")

    out = [{k: v for k, v in r.items() if not k.startswith('_')} for r in results]
    out_path = args.output_dir / "measured_samples_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"experiment": "R2-revision-measured-samples",
                   "date": "2026-11-02", "alpha_est": ALPHA_EST,
                   "alpha_post": ALPHA_POST,
                   "quick": args.quick,
                   "n_chains": N_CHAINS, "n_steps": 1200 if args.quick else N_STEPS,
                   "n_burn": 400 if args.quick else N_BURN, "thin": 2 if args.quick else THIN,
                   "point_estimator": "KDE KL-EM with fixed components",
                   "posterior": "Exact grain-level Gaussian-mixture likelihood with Dirichlet(alpha_post=1) prior",
                   "ess_method": "split-chain autocorrelation ESS, initial positive monotone paired sums (not rank-normalized)",
                   "note": "Illustration on published measured composites; no independent quantitative ground truth. KDE-KL point estimates and grain-level posterior summaries use different objectives. Smoke-test diagnostics are not production convergence evidence.",
                   "samples": out}, f, ensure_ascii=False, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
