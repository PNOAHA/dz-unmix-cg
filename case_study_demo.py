# -*- coding: utf-8 -*-
"""
Literature-motivated semi-synthetic detrital-zircon scenarios.

The four scenarios use author-assigned source weights for illustration.
They are synthetic samples, not measured data or inferred source proportions.
Published geological interpretations motivate the scenarios. Users may supply
measured CSVs through the same loader.

Workflow:
  1. generate_literature_csvs(): generate configured CSVs in case_study_data/.
  2. load_zircon_csv(path): read age data and metadata.
  3. case_study_run(): load data, estimate KDEs, fit fixed-endmember weights.
  4. plot_case_study_figure(): plot KDEs and target/estimated weights.

Outputs:
  case_study_data/*.csv: four samples, one grain age (Ma) per row.
  case_study_results.json: target and estimated weights and descriptive metrics.
  figures/Fig_CS_overview.png/.svg: four-scenario overview.

Run: python dzunmix_cli.py case-study
  or python case_study_demo.py
Author: Lujia Pan — 2026-05-12
"""

import argparse
import csv
import shutil
import json
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dz_unmixing_experiment import (
    ALPHA_EST, DEFAULT_SOURCES, T_GRID,
    generate_sample, kde_density,
    build_source_endmembers, supervised_unmix,
)

rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False
rcParams['svg.fonttype'] = 'none'

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "case_study_data"
DATA_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# Four literature-motivated scenarios with author-assigned source weights
# ----------------------------------------------------------------------------
# Weight order follows DEFAULT_SOURCES: S1 magmatic belt 130 Ma, S2 CAOB 280 Ma, S3 NCC 1900 Ma.
# Description fields provide geological context and literature sources.
# Grain counts are illustrative scenario settings.

# Literature context: Guo 2018 concerns Erlian; Feng & Graham 2023 concerns Songliao.
# The fourth scenario is a synthetic control. label_en supplies figure labels.
LITERATURE_SAMPLES = [
    {
        "name":        "Songliao_Yingcheng_K1",
        "label":       "Songliao Yingcheng Formation (K1)",
        "label_en":    "Songliao Yingcheng K1",
        "weights":     (0.70, 0.20, 0.10),
        "n_grains":    200,
        "noise_pct":   0.05,
        "seed":        1001,
        "lit_source":  "Wang et al. 2016 Earth-Sci. Rev.; Wang et al. 2022 Natl. Sci. Rev.; Feng & Graham 2023 Geosci. Front.",
        "interpretation": (
            "Illustrative author-assigned weights represent a dominant eastern Great Xing’an Range magmatic belt (~130 Ma; ~70%), "
            "with CAOB Paleozoic basement (~20%) and older cratonic sources (~10%)."
        ),
    },
    {
        "name":        "Hailar_Damoguaihe_K1",
        "label":       "Hailar Damoguaihe Formation (K1)",
        "label_en":    "Hailar Damoguaihe K1",
        "weights":     (0.60, 0.30, 0.10),
        "n_grains":    250,
        "noise_pct":   0.05,
        "seed":        2002,
        "lit_source":  "A et al. 2013 Cretac. Res.",
        "note":        "author-assigned scenario weights (illustrative)",
        "interpretation": (
            "A et al. (2013) describe a dominant 150–110 Ma Great Xing’an igneous source "
            "with sparse older outliers. The 60/30/10 weights are an illustrative "
            "author-assigned scenario, not measured source proportions."
        ),
    },
    {
        "name":        "Erlian_Bayanhua_K1",
        "label":       "Erlian Bayanhua Formation (K1)",
        "label_en":    "Erlian Bayanhua K1",
        "weights":     (0.40, 0.40, 0.20),
        "n_grains":    180,
        "noise_pct":   0.05,
        "seed":        3003,
        "lit_source":  "Meng et al. 2003 Basin Res.; Guo et al. 2018 J. Asian Earth Sci.; Yu et al. 2025 J. Earth Sci.",
        "interpretation": (
            "Illustrative author-assigned weights divide the contribution between the Mesozoic magmatic belt (~40%) and CAOB Paleozoic basement (~40%), "
            "with ~20% cratonic input. Yu et al. (2025) report a dominant CAOB peak at 250–270 Ma in western Erlian; "
            "source attribution in this interval is uncertain."
        ),
    },
    {
        "name":        "Craton_dominated_K1_synthetic",
        "label":       "Craton-dominated synthetic endmember (K1)",
        "label_en":    "Craton-dominated K1 (synthetic)",
        "weights":     (0.10, 0.30, 0.60),
        "n_grains":    220,
        "noise_pct":   0.05,
        "seed":        4004,
        "lit_source":  "synthetic end-member (no literature anchor)",
        "interpretation": (
            "A synthetic control with author-assigned S3-dominated weights illustrates proximity to cratonic basement and distance from the magmatic belt; "
            "it does not represent a measured basin."
        ),
    },
]


# ----------------------------------------------------------------------------
# CSV I/O shared by synthetic and measured samples
# ----------------------------------------------------------------------------

def write_zircon_csv(ages: np.ndarray, filename: Path, sample_name: str, metadata: dict) -> None:
    """
    Write a zircon-age array to a standard CSV file.
    Format:
        # sample_name: <name>
        # Optional metadata lines (starting with #)
        age_Ma
        <values>
    """
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# sample_name: {sample_name}\n")
        for k, v in metadata.items():
            f.write(f"# {k}: {v}\n")
        f.write("age_Ma\n")
        for a in ages:
            f.write(f"{a:.3f}\n")


def load_zircon_csv(filename: Path) -> tuple[np.ndarray, dict]:
    """
    Read metadata lines starting with # and the age_Ma column.
    Return (ages_array, metadata_dict).
    The same interface accepts user-supplied measured data.
    """
    metadata = {}
    ages = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                # parse "# key: value"
                kv = line.lstrip("#").strip()
                if ":" in kv:
                    k, v = kv.split(":", 1)
                    metadata[k.strip()] = v.strip()
            elif line.lower() == "age_ma":
                continue   # column header
            else:
                try:
                    ages.append(float(line))
                except ValueError:
                    pass
    return np.array(ages, dtype=float), metadata


# ----------------------------------------------------------------------------
# Generate four CSV files when absent
# ----------------------------------------------------------------------------

def generate_literature_csvs(force: bool = False) -> list[Path]:
    """Generate CSVs in case_study_data/ from LITERATURE_SAMPLES."""
    paths = []
    for cfg in LITERATURE_SAMPLES:
        path = DATA_DIR / f"{cfg['name']}.csv"
        paths.append(path)
        if path.exists() and not force:
            continue
        rng = np.random.default_rng(cfg["seed"])
        ages = generate_sample(
            weights=np.array(cfg["weights"], dtype=float),
            n_grains_range=(cfg["n_grains"], cfg["n_grains"] + 1),
            noise_pct=cfg["noise_pct"],
            rng=rng,
        )
        # Field names such as true_w_S1_arc and S1_arc are legacy identifiers kept for
        # compatibility with archived outputs; S1 denotes the Mesozoic magmatic belt.
        meta = {
            "label":            cfg["label"],
            "lit_source":       cfg["lit_source"],
            "true_w_S1_arc":    f"{cfg['weights'][0]:.2f}",
            "true_w_S2_CAOB":   f"{cfg['weights'][1]:.2f}",
            "true_w_S3_NCC":    f"{cfg['weights'][2]:.2f}",
            "n_grains":         len(ages),
            "noise_pct":        cfg["noise_pct"],
            "seed":             cfg["seed"],
            "note":             cfg.get("note", "semi-synthetic scenario; weights are assigned for illustration, not measured source proportions"),
        }
        write_zircon_csv(ages, path, sample_name=cfg["name"], metadata=meta)
    return paths


# ----------------------------------------------------------------------------
# Case-study workflow
# ----------------------------------------------------------------------------

def _existing_tie_probability(cfg, n_grains, path=ROOT / "mcmc_validation_results.json"):
    """Read a matching production posterior summary without running MCMC."""
    try:
        posterior = json.loads(Path(path).read_text(encoding="utf-8"))
        if posterior.get("quick", True) or posterior.get("alpha_est") != ALPHA_EST or posterior.get("alpha_post") != 1.0:
            return None
        for sample in posterior.get("samples", []):
            if sample.get("name") != cfg["name"] or sample.get("n_grains") != n_grains:
                continue
            weights = np.asarray(sample.get("true_w", []), dtype=float)
            if weights.shape != (3,) or not np.allclose(weights, cfg["weights"], rtol=0, atol=1e-12):
                continue
            probability = float(sample["posterior_probability_w1_gt_w2"])
            if np.isfinite(probability) and 0 <= probability <= 1:
                return probability
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def case_study_run(*, quick: bool = False) -> dict:
    """Load four CSVs, fit fixed-endmember weights, and compare with scenario targets."""
    paths = generate_literature_csvs(force=False)
    H = build_source_endmembers()

    results = []
    for cfg, path in zip(LITERATURE_SAMPLES, paths):
        ages, meta = load_zircon_csv(path)
        x = kde_density(ages).reshape(1, -1)
        # R2: alpha_est=1 gives KL-EM for the fixed source endmembers.
        pred_w = supervised_unmix(x, H, alpha=ALPHA_EST, n_grains=len(ages))[0]
        true_w = np.array(cfg["weights"], dtype=float)

        argmax_true = int(np.argmax(true_w))
        argmax_pred = int(np.argmax(pred_w))
        tied_sources = np.flatnonzero(np.isclose(true_w, true_w.max(), rtol=0, atol=1e-12))
        is_tie = len(tied_sources) > 1
        top1_match = None if is_tie else bool(argmax_true == argmax_pred)
        weight_diff_per_source = np.abs(true_w - pred_w)
        weight_mae = float(weight_diff_per_source.mean())

        results.append({
            "name":      cfg["name"],
            "label":     cfg["label"],
            "lit_source": cfg["lit_source"],
            "interpretation": cfg["interpretation"],
            "note": cfg.get("note", "author-assigned semi-synthetic scenario weights"),
            "dominant_domain": bool(true_w.max() >= 0.5),
            "true_top1_tie": bool(is_tie),
            "true_top1_sources": [["S1_arc", "S2_CAOB", "S3_NCC"][j] for j in tied_sources],
            "n_grains":  len(ages),
            "true_w":    {"S1_arc": float(true_w[0]), "S2_CAOB": float(true_w[1]), "S3_NCC": float(true_w[2])},
            "pred_w":    {"S1_arc": float(pred_w[0]), "S2_CAOB": float(pred_w[1]), "S3_NCC": float(pred_w[2])},
            "weight_MAE": weight_mae,
            "argmax_true_source": "N/A (tie)" if is_tie else ["S1_arc", "S2_CAOB", "S3_NCC"][argmax_true],
            "argmax_pred_source": ["S1_arc", "S2_CAOB", "S3_NCC"][argmax_pred],
            "top1_match": top1_match,
            "top1": "N/A (tie)" if is_tie else int(top1_match),
        })
        if is_tie and not quick:
            probability = _existing_tie_probability(cfg, len(ages))
            if probability is not None:
                results[-1]["posterior_probability_w1_gt_w2"] = probability
                results[-1]["posterior_probability_source"] = "Matching alpha_est=1, alpha_post=1 production mcmc_validation_results.json"


    # Aggregate
    n = len(results)
    eligible = [r for r in results if not r["true_top1_tie"]]
    top1_acc = sum(r["top1_match"] for r in eligible) / len(eligible) if eligible else None
    weight_mae_overall = float(np.mean([r["weight_MAE"] for r in results]))

    summary = {
        "experiment":          "R2-revision-case-study-NEAsia-K1",
        "date":                "2026-11-02 (R2 revision)",
        "estimator":           "supervised KDE KL-EM (fixed components)",
        "alpha_est":           ALPHA_EST,
        "n_samples":           n,
        "samples":             results,
        "overall_top1_match":  top1_acc,
        "n_top1_eligible":     len(eligible),
        "top1_note":           "Tied target maxima are excluded from descriptive Top-1 accuracy.",
        "dominant_domain_rule": "max(w_true) >= 0.5",
        "overall_weight_MAE":  weight_mae_overall,
        "data_type":           "semi-synthetic",
        "data_provenance":     "Author-assigned scenarios informed by Wang 2016 / Guo 2018 / A 2013; fourth scenario is a synthetic endmember.",
        "note":                "User may replace case_study_data/*.csv with real measured zircon data; pipeline unchanged.",
    }
    return summary


# ----------------------------------------------------------------------------
# Multi-panel figure
# ----------------------------------------------------------------------------

def plot_case_study_figure(summary: dict, fig_path: Path = ROOT / "figures" / "Fig_CS_overview.png", dpi: int = 400) -> Path:
    """Plot four rows: KDE and endmembers at left, target versus KL-EM at right.
    Use serif fonts and the Okabe–Ito palette; the manuscript provides the caption."""
    from matplotlib import rcParams as _rc
    _rc['font.family'] = 'serif'
    _rc['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
    fig, axes = plt.subplots(4, 2, figsize=(7.48, 7.8), dpi=dpi,
                             gridspec_kw={"width_ratios": [1.6, 1.0]})
    H = build_source_endmembers()
    src_colors = ['#D55E00', '#0072B2', '#009E73']   # Okabe-Ito

    for i, r in enumerate(summary["samples"]):
        cfg = LITERATURE_SAMPLES[i]
        path = DATA_DIR / f"{cfg['name']}.csv"
        ages, _ = load_zircon_csv(path)
        d = kde_density(ages)

        # ---- left: KDE + endmembers ----
        ax = axes[i, 0]
        for h, c, lbl in zip(H, src_colors, ['S1 magmatic belt', 'S2 CAOB', 'S3 craton']):
            ax.fill_between(T_GRID, 0, h * d.max() / h.max() * 0.4,
                            color=c, alpha=0.15, zorder=1,
                            label=lbl if i == 0 else None)
        ax.plot(T_GRID, d, color='black', lw=1.8, zorder=3,
                label='Sample KDE' if i == 0 else None)
        if i == 3:
            ax.set_xlabel('U–Pb age (Ma)')
        ax.set_ylabel('Density (Ma$^{-1}$)')
        ax.set_xlim(50, 2500)
        ax.set_title(f"{cfg['label_en']}  (n = {r['n_grains']})",
                     fontsize=10, loc='left')
        if i == 0:
            ax.legend(loc='upper right', fontsize=8, frameon=False, ncol=2)
        ax.grid(alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # ---- right: weights bar chart ----
        ax2 = axes[i, 1]
        x = np.arange(3)
        bar_w = 0.36
        true_w = np.array([r["true_w"]["S1_arc"], r["true_w"]["S2_CAOB"], r["true_w"]["S3_NCC"]])
        pred_w = np.array([r["pred_w"]["S1_arc"], r["pred_w"]["S2_CAOB"], r["pred_w"]["S3_NCC"]])
        b1 = ax2.bar(x - bar_w/2, true_w, bar_w, color=src_colors, alpha=0.40,
                     label='Target' if i == 0 else None, edgecolor='black', linewidth=0.5)
        b2 = ax2.bar(x + bar_w/2, pred_w, bar_w, color=src_colors, alpha=1.0,
                     label='KL-EM prediction' if i == 0 else None, edgecolor='black', linewidth=0.6)
        ax2.set_xticks(x)
        ax2.set_xticklabels(['S1', 'S2', 'S3'])
        ax2.set_ylim(0, 1.0)
        ax2.set_ylabel('Mixing weight')
        ax2.set_title(f"Top-1: {r['top1']};  MAE = {r['weight_MAE']:.3f}",
                      fontsize=10, loc='left')
        if i == 0:
            ax2.legend(loc='upper right', fontsize=8, frameon=False)
        ax2.grid(axis='y', alpha=0.3)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        for bb, v in zip(b1, true_w):
            ax2.text(bb.get_x() + bb.get_width()/2, v + 0.018,
                     f'{v:.2f}', ha='center', fontsize=7.5, color='#555555')
        for bb, v in zip(b2, pred_w):
            ax2.text(bb.get_x() + bb.get_width()/2, v + 0.018,
                     f'{v:.2f}', ha='center', fontsize=7.5, fontweight='bold')

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=dpi, bbox_inches='tight')
    svg_path = fig_path.with_suffix('.svg')
    fig.savefig(svg_path, bbox_inches='tight')
    plt.close(fig)
    return fig_path


# ----------------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Four semi-synthetic source-weight scenarios.")
    parser.add_argument("--quick", action="store_true", help="Smoke check with lower figure resolution; all four scenarios are retained.")
    parser.add_argument("--output-dir", type=Path, help="Directory for JSON and a figures/ subdirectory (default: repository root).")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or (ROOT / "quick_outputs" / "case_study" if args.quick else ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("NE Asia semi-synthetic case-study scenarios (KDE KL-EM, alpha_est=1)")
    summary = case_study_run(quick=args.quick)
    summary["quick"] = args.quick
    print(f"{'Scenario':<38s} {'Top-1':<12s} {'Dominant domain':<16s} {'Weight MAE'}")
    for result in summary["samples"]:
        print(f"{result['name']:<38s} {str(result['top1']):<12s} {str(result['dominant_domain']):<16s} {result['weight_MAE']:.4f}")
        if "posterior_probability_w1_gt_w2" in result:
            print(f"  P(w1 > w2) = {result['posterior_probability_w1_gt_w2']:.3f} (existing grain-level posterior)")
    print(f"Top-1 accuracy over {summary['n_top1_eligible']} untied scenarios: {summary['overall_top1_match']:.3f}; weight MAE: {summary['overall_weight_MAE']:.4f}")
    out_json = output_dir / "case_study_results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    figure = plot_case_study_figure(summary, output_dir / "figures" / "Fig_CS_overview.png", dpi=100 if args.quick else 400)
    # Preserve the filename consumed by the existing manuscript figure workflow.
    for suffix in (".png", ".svg"):
        shutil.copyfile(figure.with_suffix(suffix), figure.with_name("Fig_CS_overview_en").with_suffix(suffix))
    print(f"Wrote {out_json}")
    print(f"Wrote {figure} and SVG (plus Fig_CS_overview_en compatibility copies)")
    return summary


if __name__ == "__main__":
    main()
