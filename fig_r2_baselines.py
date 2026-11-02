#!/usr/bin/env python3
"""Plot R2 benchmark accuracy with sample-bootstrap 95% confidence intervals.

Reads r2_results/main.json and difficulty.json, plus matched.json when present.
Outputs figures/Fig_baselines.png (300 dpi) and an SVG with editable text.
The confidence intervals describe individual methods, not paired differences.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
METHOD_ORDER = ("KL_EM", "TRUNC05", "SIMPLEX_LS", "DMIX_R2KDE", "DMIX_DMAX", "UNSUP_NMF")
# Okabe–Ito colours; marker shape also distinguishes smoothing variants.
COLOURS = dict(zip(METHOD_ORDER, ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#000000")))
VARIANTS = ("analytic", "matched", "matched_noise")
VARIANT_LABELS = {"analytic": "Analytic", "matched": "Matched KDE", "matched_noise": "Matched KDE + age noise"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "svg.fonttype": "none", "axes.spines.top": False,
                     "axes.spines.right": False})


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required R2 figure input is missing: {path}. Run r2_rerun.py --part {path.stem} first.")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def method_intervals(result, B=10000, seed=2026):
    """Return each method's pooled point estimate and percentile bootstrap CI.

    The same sample draws are shared across methods. Top-1_dom uses the
    resampled number of samples whose true largest weight is at least 0.5.
    This matches the benchmark's ordinary paired sample resampling, including
    the pooled-across-seeds interpretation of the difficulty condition.
    """
    try:
        truth = np.asarray(result["true_weights"], dtype=float)
        predictions = {name: np.asarray(value, dtype=float)
                       for name, value in result["predicted_weights"].items()}
    except KeyError as exc:
        raise ValueError("Benchmark input needs true_weights and predicted_weights to compute method confidence intervals") from exc
    if truth.ndim != 2 or not len(truth):
        raise ValueError("true_weights must be a nonempty sample-by-source array")
    n = len(truth)
    methods = [name for name in METHOD_ORDER if name in predictions]
    methods += [name for name in predictions if name not in methods]
    if not methods:
        raise ValueError("No stored method predictions are available")
    if any(predictions[name].shape != truth.shape for name in methods):
        raise ValueError("Predicted and true weight arrays must have identical shapes")
    dominant = truth.max(axis=1) >= 0.5
    mae = np.stack([np.abs(truth - predictions[name]).mean(axis=1) for name in methods])
    hits = np.stack([predictions[name].argmax(axis=1) == truth.argmax(axis=1) for name in methods])
    draws = {"MAE": [], "Top1_dom": []}
    rng = np.random.default_rng(seed)
    for start in range(0, B, 128):
        indices = rng.integers(0, n, size=(min(128, B - start), n))
        draws["MAE"].append(mae[:, indices].mean(axis=2))
        dom = dominant[indices]
        with np.errstate(invalid="ignore", divide="ignore"):
            draws["Top1_dom"].append((hits[:, indices] * dom).sum(axis=2) / dom.sum(axis=1))
    values = {"MAE": mae.mean(axis=1),
              "Top1_dom": hits[:, dominant].mean(axis=1) if dominant.any() else np.full(len(methods), np.nan)}
    result_intervals = {}
    for metric in draws:
        samples = np.concatenate(draws[metric], axis=1)
        result_intervals[metric] = {}
        for index, method in enumerate(methods):
            finite = samples[index][np.isfinite(samples[index])]
            bounds = np.percentile(finite, [2.5, 97.5]) if finite.size else np.array([np.nan, np.nan])
            result_intervals[metric][method] = (values[metric][index], bounds)
    return methods, result_intervals


def matched_variants(result, analytic):
    """Accept the benchmark variants without depending on sweep/ranking fields."""
    candidates = [result]
    for key in ("main_benchmark", "benchmarks", "main", "variants", "smoothing_variants"):
        if isinstance(result.get(key), dict):
            candidates.append(result[key])
    variants = {"analytic": analytic}
    for candidate in candidates:
        for name in VARIANTS:
            block = candidate.get(name)
            if isinstance(block, dict):
                if isinstance(block.get("main"), dict):
                    block = block["main"]
                if "predicted_weights" in block:
                    variants[name] = block
    if "matched" not in variants:
        raise ValueError("matched.json exists but contains no matched benchmark with stored predicted_weights")
    # Shared truth may be stored once for all smoothing variants.
    for name, block in list(variants.items()):
        if "true_weights" not in block:
            truth = result.get("true_weights", analytic.get("true_weights"))
            variants[name] = {**block, "true_weights": truth}
    return variants


def draw_panel(axes, groups, title, B):
    summaries = {name: method_intervals(block, B=B) for name, block in groups.items()}
    methods = [name for name in METHOD_ORDER if any(name in summary[0] for summary in summaries.values())]
    methods += sorted({method for summary in summaries.values() for method in summary[0]} - set(methods))
    y = np.arange(len(methods))
    multiple = len(summaries) > 1
    markers = ("o", "s", "^")
    offsets = np.linspace(-0.22, 0.22, len(summaries)) if multiple else [0.0]
    for column, metric in enumerate(("MAE", "Top1_dom")):
        ax = axes[column]
        for group_index, (variant, (_, summary)) in enumerate(summaries.items()):
            for method_index, method in enumerate(methods):
                if method not in summary[metric]:
                    continue
                point, bounds = summary[metric][method]
                if not np.isfinite(point):
                    continue
                position = y[method_index] + offsets[group_index]
                colour = COLOURS.get(method, "#777777")
                ax.plot(bounds, [position, position], color=colour, linewidth=1.5)
                ax.plot(point, position, marker=markers[group_index % len(markers)],
                        color=colour, markeredgecolor="white", markeredgewidth=0.4,
                        markersize=5, linestyle="none")
        ax.set_yticks(y, methods if column == 0 else [""] * len(methods))
        ax.set_ylim(len(methods) - 0.5, -0.5)
        ax.set_xlabel("MAE (weight fraction)" if metric == "MAE" else "Top-1_dom (fraction)")
        ax.tick_params(axis="y", length=0)
        if metric == "MAE":
            ax.set_xlim(left=0)
        else:
            left, right = ax.get_xlim()
            ax.set_xlim(max(0, left), min(1.005, right))
        ax.xaxis.set_major_locator(plt.MaxNLocator(5, steps=[1, 2, 5, 10])
                                  if metric == "Top1_dom" else plt.MaxNLocator(5))
    axes[0].set_title(title, loc="left", fontweight="bold", pad=12)
    if multiple:
        handles = [plt.Line2D([], [], color="#333333", marker=markers[i % len(markers)],
                              linestyle="none", label=VARIANT_LABELS.get(name, name), markersize=5)
                   for i, name in enumerate(summaries)]
        axes[1].legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.06),
                       ncol=3, fontsize=7, frameon=False, columnspacing=0.9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "r2_results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--bootstrap", type=int, default=10000, help="number of sample-bootstrap replicates (default: 10000)")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    main_result = load_json(args.results_dir / "main.json")
    difficulty = load_json(args.results_dir / "difficulty.json")
    panels = [({"analytic": main_result}, "a  Main benchmark"),
              ({"analytic": difficulty}, "b  Difficulty condition")]
    matched_path = args.results_dir / "matched.json"
    note = f"Points: pooled accuracy; bars: sample-bootstrap 95% confidence intervals (B={args.bootstrap:,})."
    if matched_path.exists():
        matched = load_json(matched_path)
        variants = matched_variants(matched, main_result)
        quick_note = " (smoke data)" if matched.get("quick") else ""
        panels.append((variants, "c  Matched-smoothing comparison" + quick_note))
    else:
        message = "Panel c omitted: r2_results/matched.json is not available."
        print(message)
        note += "\n" + message
    if main_result.get("quick") or difficulty.get("quick"):
        note += "\nOne or more benchmark panels use quick smoke data."
    fig, axes = plt.subplots(len(panels), 2, figsize=(10.7, 3.0 * len(panels)),
                             squeeze=False, gridspec_kw={"wspace": 0.25, "hspace": 0.65})
    for row, (groups, title) in enumerate(panels):
        draw_panel(axes[row], groups, title, args.bootstrap)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.95, bottom=1.1 / (3 * len(panels)))
    fig.text(0.16, 0.025, note, fontsize=8, va="bottom")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        path = args.output_dir / f"Fig_baselines.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
