# -*- coding: utf-8 -*-
"""
Robustness experiments under adverse conditions.

  E1 Source overlap: move S2 toward S1, Δμ ∈ {150..15} Ma.
  E2 Endmember misspecification: shift μ, rescale σ, or omit an endmember.
  E3 Source count: K=4 adds a 220 Ma source; K=5 also adds a 500 Ma source.
  E4 Grain count: n ∈ {30, 60, 100, 200, 400}.
  E5 Analytical uncertainty: multiplicative age noise 5% / 10% / 20%.
  E6 Near-uniform mixtures: alpha_data ∈ {2, 8}, alpha_est=1.0.
  E7 Recycling: add fraction ρ of second-cycle S3 grains and quantify ŵ₃ bias.
  E8 Multimodal endmember: S3 = 0.7 N(1850, 100) + 0.3 N(320, 30) Ma, i.e. a
     minor craton mode overlapping S2, fitted with either the matched two-mode
     H row or a misspecified unimodal 1900 Ma row. The R1 design (equal 1800 and
     2500 Ma modes, no overlap) is kept as a reference; it is uninformative
     because KL-EM weights do not depend on the S3 row shape when S3 does not
     overlap S1/S2.

Protocol: 300 synthetic samples × three seeds per condition; other parameters
stay at baseline (Δμ=150, δ=0, K=3, n~U(100,300), noise=5%, alpha_data=0.5,
estimator KL-EM alpha_est=1.0). Report weight MAE and descriptive Top-1 accuracy.

Outputs: robustness_results.json and figures/Fig_robustness.png/.svg.
Run: python robustness_experiments.py
Author: Lujia Pan — 2026-08-07
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import (
    ALPHA_EST, Source, T_GRID, generate_sample, kde_density,
    build_source_endmembers, supervised_unmix,
)

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'

ROOT = Path(__file__).resolve().parent
SEEDS = (7, 21, 42)
N_SAMPLES = 300
ALPHA_DATA = 0.5

BASE_SOURCES = [
    Source("S1", 130.0, 15.0, "arc"),
    Source("S2", 280.0, 30.0, "CAOB"),
    Source("S3", 1900.0, 100.0, "craton"),
]


# ----------------------------------------------------------------------------
# Shared condition runner
# ----------------------------------------------------------------------------

def run_condition(sources_true, sources_inv=None, alpha_data=ALPHA_DATA,
                  n_grains_range=(100, 300), noise_pct=0.05,
                  recycle_rho=0.0, recycle_src=2, seeds=SEEDS, n_samples=N_SAMPLES):
    """Run one condition and return metric means ± SD across seeds.

    recycle_rho: second-cycle grain fraction; generate with effective weights
                 (1-ρ)·w + ρ·e_recycle, but evaluate against first-cycle target weights w."""
    if sources_inv is None:
        sources_inv = sources_true
    K_true = len(sources_true)
    K_inv = len(sources_inv)
    H = build_source_endmembers(sources_inv)

    mae_l, top1d_l, top1a_l, w3bias_l, construction_bias_l = [], [], [], [], []
    n_dom_total, n_total = 0, 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        true_w = rng.dirichlet(np.full(K_true, alpha_data), size=n_samples)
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
        if K_inv < K_true:            # Missing endmember: assign zero to omitted components
            pad = np.zeros((n_samples, K_true - K_inv))
            pred = np.hstack([pred, pad])

        mae_l.append(float(np.mean(np.abs(true_w - pred))))
        dom = np.max(true_w, axis=1) >= 0.5
        n_dom_total += int(dom.sum()); n_total += int(len(dom))
        hit = np.argmax(true_w, axis=1) == np.argmax(pred, axis=1)
        top1d_l.append(float(np.mean(hit[dom])) if dom.any() else np.nan)
        top1a_l.append(float(np.mean(hit)))
        if recycle_rho >= 0 and K_true == 3:
            w3bias_l.append(float(np.mean(pred[:, 2] - true_w[:, 2])))
            if recycle_src == 2:
                construction_bias_l.append(float(np.mean(recycle_rho * (1 - true_w[:, 2]))))

    def ms(v):
        finite = np.asarray(v, dtype=float)
        finite = finite[np.isfinite(finite)]
        return (float(finite.mean()), float(finite.std())) if finite.size else (None, None)
    out = {"alpha_data": alpha_data, "alpha_est": ALPHA_EST,
           "n_dom_total": n_dom_total, "n_total": n_total}
    out["mae"], out["mae_std"] = ms(mae_l)
    out["top1_dom"], out["top1_dom_std"] = ms(top1d_l)
    out["top1_all"], out["top1_all_std"] = ms(top1a_l)
    if w3bias_l:
        out["w3_bias"], out["w3_bias_std"] = ms(w3bias_l)
    if construction_bias_l:
        out["construction_identity_mean_bias"], out["construction_identity_std"] = ms(construction_bias_l)
        out["recycling_note"] = "Construction identity: gen_w3 - w3 = rho*(1 - w3); the fitted w3_bias also includes estimation error."
    return out


E8_DESIGNS = {
    # Informative design: a minor S3 mode overlaps S2 (280 +/- 30 Ma).
    "overlap_S2": {"modes": ((1850.0, 100.0), (320.0, 30.0)), "fractions": (0.7, 0.3)},
    # Reference design (R1): both S3 modes far from S1/S2. KL-EM weights are then
    # invariant to the S3 row shape, so matched and unimodal H agree to rounding.
    "disjoint_reference": {"modes": ((1800.0, 100.0), (2500.0, 100.0)), "fractions": (0.5, 0.5)},
}


def run_multimodal(matched=True, design="overlap_S2", seeds=SEEDS, n_samples=N_SAMPLES):
    """E8: multimodal S3 endmember.

    Data are generated from a four-component library in which the S3 weight is
    split between two S3 modes with fixed fractions; metrics use the 3-source truth.
    matched=True: the fitted S3 row is the same two-mode mixture density.
    matched=False: the fitted S3 row is the baseline unimodal 1900 +/- 100 Ma row.
    """
    cfg = E8_DESIGNS[design]
    (m_a, s_a), (m_b, s_b) = cfg["modes"]
    f_a, f_b = cfg["fractions"]
    s4 = [Source("S1", 130.0, 15.0, "arc"), Source("S2", 280.0, 30.0, "CAOB"),
          Source("S3a", m_a, s_a, "craton"), Source("S3b", m_b, s_b, "craton")]
    H4 = build_source_endmembers(s4)
    if matched:
        H = np.vstack([H4[0], H4[1], f_a * H4[2] + f_b * H4[3]])
    else:
        H = build_source_endmembers(BASE_SOURCES)

    mae_l, top1d_l, top1a_l, w3bias_l = [], [], [], []
    n_dom_total, n_total = 0, 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        true_w = rng.dirichlet(np.full(3, ALPHA_DATA), size=n_samples)
        gen_w = np.column_stack([true_w[:, 0], true_w[:, 1],
                                 f_a * true_w[:, 2], f_b * true_w[:, 2]])
        ages_list = [generate_sample(w, sources=s4, rng=rng) for w in gen_w]
        X = np.array([kde_density(a) for a in ages_list])
        n_grains = np.array([len(a) for a in ages_list])
        pred = supervised_unmix(X, H, alpha=ALPHA_EST, n_grains=n_grains)
        mae_l.append(float(np.mean(np.abs(true_w - pred))))
        dom = np.max(true_w, axis=1) >= 0.5
        n_dom_total += int(dom.sum()); n_total += int(len(dom))
        hit = np.argmax(true_w, axis=1) == np.argmax(pred, axis=1)
        top1d_l.append(float(np.mean(hit[dom])) if dom.any() else np.nan)
        top1a_l.append(float(np.mean(hit)))
        w3bias_l.append(float(np.mean(pred[:, 2] - true_w[:, 2])))

    def ms(v):
        finite = np.asarray(v, dtype=float)
        finite = finite[np.isfinite(finite)]
        return (float(finite.mean()), float(finite.std())) if finite.size else (None, None)
    out = {"alpha_data": ALPHA_DATA, "alpha_est": ALPHA_EST, "design": design,
           "S3_modes_Ma": [list(m) for m in cfg["modes"]], "S3_mode_fractions": list(cfg["fractions"]),
           "n_dom_total": n_dom_total, "n_total": n_total}
    out["mae"], out["mae_std"] = ms(mae_l)
    out["top1_dom"], out["top1_dom_std"] = ms(top1d_l)
    out["top1_all"], out["top1_all_std"] = ms(top1a_l)
    out["w3_bias"], out["w3_bias_std"] = ms(w3bias_l)
    return out


def src(mu1=130.0, mu2=280.0, sig_scale=1.0):
    return [
        Source("S1", mu1, 15.0 * sig_scale, "arc"),
        Source("S2", mu2, 30.0 * sig_scale, "CAOB"),
        Source("S3", 1900.0, 100.0 * sig_scale, "craton"),
    ]


# ----------------------------------------------------------------------------
# Experiment matrix
# ----------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="R2 robustness matrix with fixed alpha_est=1.")
    parser.add_argument("--quick", action="store_true", help="All conditions with 3 samples and one seed; smoke testing only.")
    parser.add_argument("--output-dir", type=Path, help="Directory for JSON and a figures/ subdirectory (default: repository root).")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or (ROOT / "quick_outputs" / "robustness" if args.quick else ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_samples = 3 if args.quick else N_SAMPLES
    seeds = (SEEDS[0],) if args.quick else SEEDS
    condition = partial(run_condition, n_samples=n_samples, seeds=seeds)
    multimodal = partial(run_multimodal, n_samples=n_samples, seeds=seeds)
    R = {}
    print("[baseline]")
    R["baseline"] = condition(BASE_SOURCES)
    print("  ", R["baseline"])

    # E1: source overlap; move the S2 peak toward S1
    print("[E1 overlap]")
    R["E1_overlap"] = []
    for dmu in [150, 120, 90, 60, 45, 30, 15]:
        r = condition(src(mu2=130.0 + dmu))
        r["delta_mu"] = dmu
        r["sep_norm"] = dmu / 45.0        # Δμ/(σ1+σ2)
        R["E1_overlap"].append(r)
        print(f"  Δμ={dmu:4d}  MAE={r['mae']:.4f}  Top1dom={r['top1_dom']:.3f}")

    # E2a: shift the S1 peak in the fitted H by δ
    print("[E2a mu misspecification]")
    R["E2_mu_misspec"] = []
    for delta in [-40, -20, -10, 0, 10, 20, 40]:
        r = condition(BASE_SOURCES, sources_inv=src(mu1=130.0 + delta))
        r["delta"] = delta
        R["E2_mu_misspec"].append(r)
        print(f"  δ={delta:+3d}  MAE={r['mae']:.4f}")

    # E2b: multiply every source σ in the fitted H by factor
    print("[E2b sigma misspecification]")
    R["E2_sigma_misspec"] = []
    for f in [0.5, 1.0, 2.0]:
        r = condition(BASE_SOURCES, sources_inv=src(sig_scale=f))
        r["sig_factor"] = f
        R["E2_sigma_misspec"].append(r)
        print(f"  σ×{f}  MAE={r['mae']:.4f}")

    # E2c: fit three-source data with two sources, omitting S3
    print("[E2c missing endmember]")
    R["E2_missing"] = condition(BASE_SOURCES, sources_inv=BASE_SOURCES[:2])
    print("  ", R["E2_missing"])

    # E3 — K>3
    print("[E3 K>3]")
    K4 = [Source("S1", 130.0, 15.0, ""), Source("S2a", 220.0, 25.0, ""),
          Source("S2", 280.0, 30.0, ""), Source("S3", 1900.0, 100.0, "")]
    K5 = K4 + [Source("S4", 500.0, 50.0, "")]
    R["E3_K"] = []
    for K, s in [(3, BASE_SOURCES), (4, K4), (5, K5)]:
        r = condition(s)
        r["K"] = K
        R["E3_K"].append(r)
        print(f"  K={K}  MAE={r['mae']:.4f}  Top1dom={r['top1_dom']:.3f}")

    # E4: grain count
    print("[E4 grain count]")
    R["E4_grains"] = []
    for n in [30, 60, 100, 200, 400]:
        r = condition(BASE_SOURCES, n_grains_range=(n, n + 1))
        r["n_grains"] = n
        R["E4_grains"].append(r)
        print(f"  n={n:3d}  MAE={r['mae']:.4f}")

    # E5: analytical uncertainty
    print("[E5 noise]")
    R["E5_noise"] = []
    for p in [0.05, 0.10, 0.20]:
        r = condition(BASE_SOURCES, noise_pct=p)
        r["noise_pct"] = p
        R["E5_noise"].append(r)
        print(f"  noise={p:.2f}  MAE={r['mae']:.4f}")

    # E6 — Near-uniform generation weights with alpha_est fixed at 1.0.
    print("[E6 near-uniform mixtures / fixed alpha_est=1.0]")
    R["E6_uniform"] = []
    for a in [0.5, 2.0, 8.0]:
        r = condition(BASE_SOURCES, alpha_data=a)
        r["alpha_data"] = a
        R["E6_uniform"].append(r)
        print(f"  α_data={a}  MAE={r['mae']:.4f}  Top1all={r['top1_all']:.3f}")

    # E7: recycling
    print("[E7 recycling]")
    R["E7_recycle"] = []
    for rho in [0.0, 0.1, 0.2, 0.4]:
        r = condition(BASE_SOURCES, recycle_rho=rho)
        r["rho"] = rho
        R["E7_recycle"].append(r)
        print(f"  ρ={rho:.1f}  MAE={r['mae']:.4f}  w3_bias={r['w3_bias']:+.4f}")

    # E8: matched bimodal H versus misspecified unimodal 1900 Ma H
    print("[E8 multimodal endmember]")
    R["E8_multimodal"] = {
        "matched": multimodal(matched=True),
        "unimodal_H": multimodal(matched=False),
        "disjoint_reference": {
            "matched": multimodal(matched=True, design="disjoint_reference"),
            "unimodal_H": multimodal(matched=False, design="disjoint_reference"),
        },
    }
    for key in ("matched", "unimodal_H"):
        print("  overlap_S2 {:<10s} MAE={mae:.4f}  Top1dom={top1_dom:.3f}  w3_bias={w3_bias:+.4f}".format(
            key, **R["E8_multimodal"][key]))
        print("  disjoint   {:<10s} MAE={mae:.4f}  Top1dom={top1_dom:.3f}".format(
            key, **R["E8_multimodal"]["disjoint_reference"][key]))

    out_json = output_dir / "robustness_results.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"experiment": "R2-revision-robustness-matrix",
                   "date": "2026-11-02", "n_samples": n_samples,
                   "seeds": list(seeds), "alpha_data": ALPHA_DATA,
                   "alpha_est": ALPHA_EST, "quick": args.quick,
                   "notes": ["Recycling is constructed as gen_w=(1-rho)*w+rho*e3, so gen_w3-w3=rho*(1 - w3) is a construction identity, not an independently validated empirical law.",
                             "With symmetric Dirichlet weights E[w3]=1/3, so the population-mean construction shift is 2*rho/3; fitted bias also includes estimation error."],
                   "results": R}, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Wrote {out_json}")
    plot_figure(R, output_dir / "figures" / "Fig_robustness.png", dpi=100 if args.quick else 400)
    return R


# ----------------------------------------------------------------------------
# Six-panel figure
# ----------------------------------------------------------------------------

def plot_figure(R, fig_path=ROOT / "figures" / "Fig_robustness.png", dpi=400):
    fig, axes = plt.subplots(3, 2, figsize=(7.48, 8.0), dpi=dpi)
    C = "#0072B2"; C2 = "#D55E00"

    # (a) E1 overlap
    ax = axes[0, 0]
    xs = [r["sep_norm"] for r in R["E1_overlap"]]
    ys = [r["mae"] for r in R["E1_overlap"]]
    es = [r["mae_std"] for r in R["E1_overlap"]]
    ax.errorbar(xs, ys, yerr=es, marker="o", color=C, lw=1.5, capsize=3)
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

    # (e) Analytical noise panel
    ax = axes[2, 0]
    labels = [f"{int(r['noise_pct']*100)}%" for r in R["E5_noise"]]
    ys = [r["mae"] for r in R["E5_noise"]]
    es = [r["mae_std"] for r in R["E5_noise"]]
    ax.bar(labels, ys, yerr=es, color=["#56B4E9", C, "#004C74"],
           edgecolor="black", lw=0.7, capsize=4)
    ax.set_xlabel("Analytical age noise (relative)")
    ax.set_ylabel("Weight MAE")
    ax.set_title("(e) Analytical uncertainty", loc="left", fontsize=10)

    # (f) E7 recycling: bias and MAE curves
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
            label=r"Construction identity: $2\rho/3$")
    ax.set_xlabel(r"Recycled fraction $\rho$ (second-cycle S3)")
    ax.set_ylabel("Weight MAE  /  bias")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("(f) Zircon recycling", loc="left", fontsize=10)

    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out = Path(fig_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out} and SVG")


if __name__ == "__main__":
    main()
