#!/usr/bin/env python3
"""Deterministic R2 baselines and sensitivity reruns; --quick is a smoke test.

Only this script's outputs in r2_results/ are written. Full runs retain R1's
five-fold held-out NMF protocol. Process workers limit BLAS to one thread.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
from time import perf_counter

# Avoid nested BLAS thread pools when seed jobs run in separate processes.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from baselines import DETRITALPY_VERSION, detritalmixer_unmix, simplex_ls
from bootstrap_ci import r2_vw
from dz_unmixing_experiment import (
    DEFAULT_SOURCES, Source, T_GRID, align_endmembers, analysis_grid,
    build_source_endmembers, fit_nmf, generate_dataset, generate_sample,
    kde_density, predict_weights, sample_ages_from_source, supervised_unmix,
)

ROOT = Path(__file__).resolve().parent
ESTIMATOR_SHA256 = hashlib.sha256((ROOT / "dz_unmixing_experiment.py").read_bytes()).hexdigest()
OUT = ROOT / "r2_results"
METRICS = ("MAE", "Top1", "Top1_dom", "R2")
SEEDS = (7, 13, 21, 42, 99)
GENERATOR_NOISE_PCT = inspect.signature(generate_sample).parameters["noise_pct"].default
SIGN = ("Delta = metric(KL_EM) - metric(other) for every accuracy metric; "
        "negative MAE and positive Top1/Top1_dom/R2 favor KL_EM. "
        "Runtime is measured wall time, not a sample statistic, and is not bootstrapped.")


def build_matched_endmembers(sources, bw, t_grid=T_GRID, noise_pct=0.0):
    """Convolve Gaussian sources with the Gaussian KDE kernel on the same grid.

    Rows integrate to one on the analysis support. With noise_pct>0, add the
    requested (noise_pct * mean_age)**2 variance approximation. The generator
    defaults to 5% multiplicative Gaussian noise followed by clipping; this
    optional Gaussian approximation is not its exact convolved distribution
    (it omits the noise_pct**2 * sigma**2 term and boundary clipping).
    """
    grid = np.asarray(t_grid, dtype=float)
    if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError("t_grid must be a finite, strictly increasing 1D grid")
    if not np.isfinite(bw) or bw < 0 or not np.isfinite(noise_pct) or noise_pct < 0:
        raise ValueError("bw and noise_pct must be finite and nonnegative")
    sources = list(sources)
    if not sources or any(not np.isfinite(s.sigma) or s.sigma <= 0
                          or not np.isfinite(s.mean_age) for s in sources):
        raise ValueError("sources must have finite means and positive sigmas")
    variance = np.array([s.sigma**2 + bw**2 + (noise_pct * s.mean_age)**2
                         for s in sources])
    means = np.array([s.mean_age for s in sources])
    log_h = -.5 * (grid[None, :] - means[:, None])**2 / variance[:, None]
    log_h -= log_h.max(axis=1, keepdims=True)
    H = np.exp(log_h)
    return H / np.trapezoid(H, grid, axis=1)[:, None]


def gaussian_endmembers(smoothing, bw=12.):
    return (build_source_endmembers() if smoothing == "analytic" else
            build_matched_endmembers(DEFAULT_SOURCES, bw, T_GRID))


def metrics(truth, prediction):
    """Use the R1 pooled variance-weighted multioutput R2 definition."""
    dominant = truth.max(axis=1) >= 0.5
    hit = truth.argmax(axis=1) == prediction.argmax(axis=1)
    return {"MAE": float(np.abs(truth - prediction).mean()),
            "Top1": float(hit.mean()),
            "Top1_dom": float(hit[dominant].mean()) if dominant.any() else None,
            "R2": r2_vw(truth, prediction),
            "n_dom": int(dominant.sum()), "N": len(truth),
            "dominant_fraction": float(dominant.mean())}


def mean_sd(values, ddof=1):
    """Report a mean and sample SD over independent seeds."""
    values = np.array([x for x in values if x is not None], dtype=float)
    values = values[np.isfinite(values)]
    return {"mean": float(values.mean()) if len(values) else None,
            "sd": float(values.std(ddof=ddof)) if len(values) > ddof else None,
            "n": len(values), "sd_ddof": ddof}


def summarise_rows(rows):
    return {method: {key: mean_sd([row["methods"][method][key] for row in rows])
                     for key in METRICS}
            for method in rows[0]["methods"]}


def timed(function, *args, **kwargs):
    start = perf_counter()
    value = function(*args, **kwargs)
    return value, perf_counter() - start


def spectra(ages, bw):
    """Use the repo KDE and verify its analysis support is the common grid."""
    if not np.array_equal(analysis_grid(np.concatenate(ages)), T_GRID):
        raise ValueError("Synthetic ages unexpectedly exceed the common grid")
    return np.array([kde_density(a, bandwidth=bw) for a in ages])


def paired_bootstrap(truth, predictions, B, seed=42):
    """Paired sample resampling, including resampled R2 centering and dom counts.

    All comparisons and metrics share the same draws. Batches bound memory;
    the R2 difference uses its algebraically identical total-SSE/SST formula.
    """
    reference = predictions["KL_EM"]
    n = len(truth)
    dominant = truth.max(1) >= .5
    correct = truth.argmax(1)
    ref_hit = (reference.argmax(1) == correct).astype(float)
    ref_mae = np.abs(truth - reference).mean(1)
    ref_sse = np.square(truth - reference).sum(1)
    differences = {}
    draws = {}
    ref_metrics = metrics(truth, reference)
    for name, pred in predictions.items():
        if name == "KL_EM":
            continue
        hit_difference = ref_hit - (pred.argmax(1) == correct)
        differences[name] = (ref_mae - np.abs(truth - pred).mean(1),
                             hit_difference,
                             np.square(truth - pred).sum(1) - ref_sse)
        draws[name] = {key: [] for key in METRICS}
    rng = np.random.default_rng(seed)
    for offset in range(0, B, 128):
        idx = rng.integers(0, n, (min(128, B - offset), n))
        sampled_truth = truth[idx]
        denominator = (np.square(sampled_truth).sum((1, 2))
                       - np.square(sampled_truth.sum(1)).sum(1) / n)
        dom = dominant[idx]
        n_dom = dom.sum(1)
        for name, (mae_diff, hit_diff, sse_diff) in differences.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                values = {"MAE": mae_diff[idx].mean(1),
                          "Top1": hit_diff[idx].mean(1),
                          "Top1_dom": (hit_diff[idx] * dom).sum(1) / n_dom,
                          "R2": sse_diff[idx].sum(1) / denominator}
            for key, value in values.items():
                draws[name][key].append(value)
    comparisons = {}
    for name in differences:
        other_metrics = metrics(truth, predictions[name])
        comparisons[name] = {}
        for key in METRICS:
            values = np.concatenate(draws[name][key])
            values = values[np.isfinite(values)]
            comparisons[name][key] = {
                "delta": ref_metrics[key] - other_metrics[key]
                if ref_metrics[key] is not None and other_metrics[key] is not None else None,
                "ci95_percentile": np.percentile(values, [2.5, 97.5]).tolist()
                if len(values) else None, "valid_draws": len(values)}
    return {"B": B, "seed": seed, "unit": "sample (paired)",
            "sign_convention": SIGN, "comparisons": comparisons}


def equivalence_check(children, parents, fast_predictions):
    """Verify five children against unmodified detritalMixer optimisations."""
    from detritalpy import detritalMixer as dm
    result = {}
    for method, metric in (("DMIX_R2KDE", "r2-kde"), ("DMIX_DMAX", "dmax")):
        distribution, comparison, small = dm.lookup_functions_for_metric(
            metric, x1=50, x2=2500, xdif=5, bw=12.)
        start = perf_counter()
        official = np.array([dm.find_best_fit_parent_mixture(
            parents, [np.zeros_like(p) for p in parents], child, np.zeros_like(child),
            distribution, comparison, small)[0] for child in children[:5]])
        difference = float(np.max(np.abs(official - fast_predictions[method][:5])))
        if difference >= 1e-3:
            raise AssertionError(f"detritalMixer {metric} equivalence error {difference}")
        result[metric] = {"n_children": len(official), "max_abs_difference": difference,
                          "threshold": 1e-3, "passed": True,
                          "official_runtime_seconds": perf_counter() - start}
    return result


def historical_r1_alpha05(X, H, n_grains):
    """Freeze the R1 alpha=.5 heuristic and its historical stopping rule.

    The revised estimator monitors a support-restricted objective. Historical
    R1 used log(W + tiny), including zero weights, so this headline-only copy
    is necessary for exact reproduction while TRUNC05 uses current repo code.
    This is a truncated heuristic, despite its historical MAP label.
    """
    eps = np.finfo(float).tiny
    Xp = X / (X.sum(axis=1, keepdims=True) + eps)
    Hp = H / (H.sum(axis=1, keepdims=True) + eps)
    N = np.asarray(n_grains, dtype=float)[:, None]
    W = np.random.default_rng(0).dirichlet(np.full(len(H), .5), size=len(X))
    W = np.maximum(W, 1e-12)
    W /= W.sum(axis=1, keepdims=True)
    previous = -np.inf
    for iteration in range(500):
        c = W * ((Xp / (W @ Hp + eps)) @ Hp.T)
        W = np.maximum(N * c - .5, 0.)
        row_sum = W.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.
        W /= row_sum
        if iteration % 25 == 0:
            objective = float(np.mean(
                N[:, 0] * np.sum(Xp * np.log(W @ Hp + eps), axis=1)
                - .5 * np.sum(np.log(W + eps), axis=1)))
            if abs(objective - previous) < 1e-7 * max(1., abs(previous)):
                break
            previous = objective
    return W


def run_main(quick, smoothing="analytic"):
    n, B = (30, 100) if quick else (1000, 10_000)
    ages, truth = generate_dataset(n_samples=n, dirichlet_alpha=.5, seed=42)
    X, preprocessing_seconds = timed(spectra, ages, 12.)
    counts = np.array([len(a) for a in ages])
    H = gaussian_endmembers(smoothing)
    historical_H = H if smoothing == "analytic" else build_source_endmembers()
    predictions = {name: np.zeros_like(truth) for name in ("KL_EM", "TRUNC05", "UNSUP_NMF")}
    runtime = {name: 0. for name in predictions}
    historical_prediction = np.zeros_like(truth)
    historical_runtime = 0.
    folds = []
    for i, (train, test) in enumerate(KFold(5, shuffle=True, random_state=42).split(X), 1):
        print(f"main: fold {i}/5", flush=True)
        for name, alpha in (("KL_EM", 1.), ("TRUNC05", .5)):
            predictions[name][test], seconds = timed(
                supervised_unmix, X[test], H, alpha=alpha, n_grains=counts[test], seed=0)
            runtime[name] += seconds
        historical_prediction[test], seconds = timed(historical_r1_alpha05, X[test], historical_H, counts[test])
        historical_runtime += seconds
        start = perf_counter()
        nmf = fit_nmf(X[train], n_components=3, seed=42 + i)
        predictions["UNSUP_NMF"][test] = predict_weights(X[test], nmf)[:, align_endmembers(nmf)]
        runtime["UNSUP_NMF"] += perf_counter() - start
        folds.append({"fold": i, "train_indices": train.tolist(), "test_indices": test.tolist(),
                      "nmf_seed": 42 + i,
                      "historical_R1_alpha05": metrics(truth[test], historical_prediction[test]),
                      "methods": {name: metrics(truth[test], pred[test])
                                  for name, pred in predictions.items()}})
    predictions["SIMPLEX_LS"], runtime["SIMPLEX_LS"] = timed(simplex_ls, X, H)
    rng = np.random.default_rng(2026)
    parents = [sample_ages_from_source(src, 5000, rng) for src in DEFAULT_SOURCES]
    dmix_diagnostics = {}
    for name, metric in (("DMIX_R2KDE", "r2-kde"), ("DMIX_DMAX", "dmax")):
        print(f"main: {name}, {n} children", flush=True)
        predictions[name], runtime[name] = timed(detritalmixer_unmix, ages, parents, metric=metric)
        dmix_diagnostics[name] = detritalmixer_unmix.last_diagnostics
    equivalence = equivalence_check(ages, parents, predictions)
    fold_summary = {name: {key: mean_sd([fold["methods"][name][key] for fold in folds], ddof=0)
                           for key in METRICS} for name in ("KL_EM", "TRUNC05", "UNSUP_NMF")}
    archived_path = ROOT / "archive" / "R1_v1.1.5_dz_unmixing_results.json"
    archived = json.loads(archived_path.read_text()) if archived_path.exists() else {}
    historical_summary = {key: mean_sd([fold["historical_R1_alpha05"][key] for fold in folds], ddof=0)
                          for key in METRICS}
    return {"config": {"n_samples": n, "alpha_data": .5, "bw": 12., "seed": 42,
                        "folds": 5, "kfold_shuffle": True, "kfold_seed": 42,
                        "estimator_initialisation_seed_per_fold": 0,
                        "parent_seed": 2026, "parent_grains_per_source": 5000,
                        "parent_design": "independent near-oracle source samples; no extra age noise",
                        "mixture_noise_pct": GENERATOR_NOISE_PCT, "smoothing": smoothing,
                        "H": ("repo analytic Gaussian endmembers" if smoothing == "analytic" else
                              "Gaussian sources convolved with KDE kernel")},
            "methods": {name: {**metrics(truth, pred), "runtime_seconds": runtime[name]}
                        for name, pred in predictions.items()},
            "preprocessing_seconds": preprocessing_seconds,
            "runtime_scope": "estimation including NMF training; shared dataset/KDE preparation excluded",
            "folds": folds, "five_fold_mean_population_sd": fold_summary,
            "R1_headline_side_by_side": {
                "MAP_alpha_0.5": {"reproduced": historical_summary,
                                  "pooled": metrics(truth, historical_prediction),
                                  "runtime_seconds": historical_runtime,
                                  "archived_R1": archived.get("cv_5fold_supervised_NMF_MAP")},
                "unsupervised_NMF": {"reproduced": fold_summary["UNSUP_NMF"],
                                     "archived_R1": archived.get("cv_5fold_unsupervised_NMF")},
                "note": "Quick reproduced values use tiny smoke data; archived values use n=1000. "
                        "Headline alpha=.5 uses a frozen R1 stopping rule; TRUNC05 uses the current "
                        "repo estimator. Historical MAP is a truncated heuristic."},
            "detritalmixer_equivalence": equivalence,
            "detritalmixer_optimizer_diagnostics": dmix_diagnostics,
            "bootstrap": paired_bootstrap(truth, predictions, B),
            "true_weights": truth.tolist(),
            "predicted_weights": {key: value.tolist() for key, value in predictions.items()}}


def table_job(job):
    seed, alpha, n, smoothing = job
    start = perf_counter()
    # Exactly one generated age dataset per (seed, alpha), reused for all bws.
    ages, truth = generate_dataset(n_samples=n, dirichlet_alpha=alpha, seed=seed)
    counts = np.array([len(a) for a in ages])
    rows = []
    for bw in (8, 10, 12, 15, 20):
        H = gaussian_endmembers(smoothing, bw)
        X = spectra(ages, bw)
        methods = {}
        for name, function, kwargs in (
                ("KL_EM", supervised_unmix, {"alpha": 1., "n_grains": counts, "seed": 0}),
                ("SIMPLEX_LS", simplex_ls, {})):
            pred, seconds = timed(function, X, H, **kwargs)
            methods[name] = {**metrics(truth, pred), "runtime_seconds": seconds}
        rows.append({"seed": seed, "alpha_data": alpha, "bw": bw, "methods": methods})
    return {"rows": rows, "wall_seconds": perf_counter() - start}


def jobs_in_order(function, jobs, workers, label):
    """Parallel independent seed jobs with deterministic result ordering."""
    if workers == 1:
        for i, job in enumerate(jobs, 1):
            value = function(job)
            print(f"{label}: {i}/{len(jobs)} jobs", flush=True)
            yield value
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, value in enumerate(pool.map(function, jobs), 1):
                print(f"{label}: {i}/{len(jobs)} jobs", flush=True)
                yield value


def run_table2(quick, workers, smoothing="analytic"):
    n, seeds = (12, SEEDS[:2]) if quick else (1000, SEEDS)
    jobs = [(seed, alpha, n, smoothing) for alpha in (.3, .5, 1.) for seed in seeds]
    results = list(jobs_in_order(table_job, jobs, workers, "table2"))
    raw = [row for result in results for row in result["rows"]]
    cells = []
    for alpha in (.3, .5, 1.):
        for bw in (8, 10, 12, 15, 20):
            rows = [row for row in raw if row["alpha_data"] == alpha and row["bw"] == bw]
            cells.append({"alpha_data": alpha, "bw": bw, "methods": summarise_rows(rows)})
    return {"config": {"n_samples": n, "seeds": seeds, "alpha_est": 1.,
                        "alpha_data": [.3, .5, 1.], "bandwidths": [8, 10, 12, 15, 20],
                        "data_reused_across_bandwidths": True,
                        "smoothing": smoothing,
                        "H": ("repo analytic Gaussian endmembers, unchanged across bandwidth"
                              if smoothing == "analytic" else "Gaussian sources convolved with KDE kernel"),
                        "seed_sd_ddof": 1}, "cells": cells, "raw_per_seed": raw,
            "sum_job_wall_seconds": sum(result["wall_seconds"] for result in results)}


def decoupled_job(job):
    seed, n, smoothing = job
    ages, truth = generate_dataset(n_samples=n, dirichlet_alpha=.5, seed=seed)
    X, H = spectra(ages, 12.), gaussian_endmembers(smoothing)
    counts = np.array([len(a) for a in ages])
    methods = {}
    for alpha in (.3, .5, 1.):
        pred, seconds = timed(supervised_unmix, X, H, alpha=alpha, n_grains=counts, seed=0)
        methods[str(alpha)] = {**metrics(truth, pred), "runtime_seconds": seconds,
                               "fraction_any_truncated_weight": float(np.any(pred == 0., axis=1).mean())}
    baseline = methods["1.0"]
    return {"seed": seed, "methods": methods,
            "paired_differences_vs_alpha1": {
                alpha: {key: values[key] - baseline[key]
                        if values[key] is not None and baseline[key] is not None else None
                        for key in METRICS} for alpha, values in methods.items()}}


def run_decoupled(quick, workers, smoothing="analytic"):
    n, seeds = (12, SEEDS[:2]) if quick else (1000, SEEDS)
    rows = list(jobs_in_order(decoupled_job, [(s, n, smoothing) for s in seeds], workers, "decoupled"))
    differences = {}
    for alpha in ("0.3", "0.5", "1.0"):
        differences[alpha] = {}
        for key in METRICS:
            summary = mean_sd([row["paired_differences_vs_alpha1"][alpha][key] for row in rows])
            sd = summary["sd"]
            summary["t_statistic"] = summary["mean"] / (sd / np.sqrt(summary["n"])) if sd else None
            summary["t_df"] = summary["n"] - 1
            if not sd:
                summary["t_note"] = "Undefined: paired differences have zero variance"
            differences[alpha][key] = summary
    return {"config": {"n_samples": n, "seeds": seeds, "alpha_data": .5, "bw": 12.,
                        "smoothing": smoothing,
                        "alpha_est": [.3, .5, 1.], "initialisation_seed": 0,
                        "initialisation_note": "Same seed argument across estimators; the repo may draw "
                        "Dirichlet(alpha_est) initial weights, so identical seed need not mean identical weights.",
                        "truncation_definition": "Any exactly zero final weight (positive initialization)",
                        "difference_sign": "metric(alpha_est) - metric(alpha_est=1)"},
            "methods_mean_sd": summarise_rows(rows),
            "fraction_any_truncated_weight_mean_sd": {
                alpha: mean_sd([row["methods"][alpha]["fraction_any_truncated_weight"] for row in rows])
                for alpha in ("0.3", "0.5", "1.0")},
            "paired_differences": differences, "raw_per_seed": rows}


def difficulty_job(job):
    seed, n = job
    sources = [Source(f"S{i+1}", mu, 15., "combined difficulty")
               for i, mu in enumerate((120., 165., 210., 255., 300.))]
    rng = np.random.default_rng(seed)
    truth = rng.dirichlet(np.full(5, .5), size=n)
    ages = [generate_sample(w, n_grains_range=(30, 30), noise_pct=.05,
                            sources=sources, rng=rng) for w in truth]
    # Independent stream and separate grains; only the fitted library is shared.
    parent_rng = np.random.default_rng(np.random.SeedSequence([2026, seed]))
    parents = [sample_ages_from_source(src, 100, parent_rng) for src in sources]
    H = np.array([kde_density(a, bandwidth=12.) for a in parents])
    X = spectra(ages, 12.)
    counts = np.full(n, 30)
    predictions, methods = {}, {}
    for name, function, args, kwargs in (
            ("KL_EM", supervised_unmix, (X, H), {"alpha": 1., "n_grains": counts, "seed": 0}),
            ("TRUNC05", supervised_unmix, (X, H), {"alpha": .5, "n_grains": counts, "seed": 0}),
            ("SIMPLEX_LS", simplex_ls, (X, H), {}),
            ("DMIX_R2KDE", detritalmixer_unmix, (ages, parents), {"metric": "r2-kde"}),
            ("DMIX_DMAX", detritalmixer_unmix, (ages, parents), {"metric": "dmax"})):
        pred, seconds = timed(function, *args, **kwargs)
        predictions[name] = pred
        methods[name] = {**metrics(truth, pred), "runtime_seconds": seconds}
        if name.startswith("DMIX_"):
            methods[name]["optimizer_diagnostics"] = detritalmixer_unmix.last_diagnostics
    # Unsupervised reference: 5-fold NMF (K=5) fitted on training mixtures only,
    # components aligned to the five sources by nearest density-weighted mean age
    # (same greedy rule as the main benchmark).
    start = perf_counter()
    pred = np.zeros_like(truth)
    for i, (train, test) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X), 1):
        nmf = fit_nmf(X[train], n_components=5, seed=seed + i)
        pred[test] = predict_weights(X[test], nmf)[:, align_endmembers(nmf, sources)]
    predictions["UNSUP_NMF"] = pred
    methods["UNSUP_NMF"] = {**metrics(truth, pred), "runtime_seconds": perf_counter() - start}
    return {"seed": seed, "methods": methods, "truth": truth,
            "predictions": predictions, "parent_ages": [a.tolist() for a in parents]}


def run_difficulty(quick, workers):
    n, seeds, B = (12, (7, 21, 42), 100) if quick else (300, (7, 21, 42), 10_000)
    rows = list(jobs_in_order(difficulty_job, [(s, n) for s in seeds], workers, "difficulty"))
    truth = np.concatenate([row["truth"] for row in rows])
    predictions = {name: np.concatenate([row["predictions"][name] for row in rows])
                   for name in rows[0]["predictions"]}
    return {"config": {"condition": "single pre-registered combined condition",
                        "K": 5, "mu_Ma": [120, 165, 210, 255, 300], "sigma_Ma": 15.,
                        "adjacent_delta_mu_Ma": 45., "alpha_data": .5, "bw": 12.,
                        "seeds": seeds, "n_per_seed": n, "grains_per_mixture": 30,
                        "mixture_noise_pct": .05,
                        "noise_note": "Repo generate_sample default 5% multiplicative Gaussian age noise and clipping",
                        "parent_grains_per_source": 100,
                        "parent_seed_rule": "SeedSequence([2026, seed]), independent from mixture RNG",
                        "parent_noise_pct": 0., "H": "repo KDE of independent 100-grain parents",
                        "fairness": "Identical parent ages for fitted H and detritalMixer; no grains shared with mixtures",
                        "UNSUP_NMF": "5-fold NMF (K=5, frobenius, nndsvda) fitted on training mixtures within each seed; greedy mean-age alignment to sources"},
            "methods": {name: {**metrics(truth, pred),
                                "runtime_seconds": sum(row["methods"][name]["runtime_seconds"] for row in rows)}
                        for name, pred in predictions.items()},
            "methods_mean_sd_over_seeds": summarise_rows(rows),
            "raw_per_seed": [{"seed": row["seed"], "methods": row["methods"],
                              "parent_ages": row["parent_ages"]} for row in rows],
            "runtime_scope": "sum of per-seed estimator wall times; jobs may execute concurrently",
            "bootstrap": paired_bootstrap(truth, predictions, B),
            "bootstrap_pooling": "ordinary paired sample bootstrap pooled across seeds (not seed-cluster bootstrap)",
            "true_weights": truth.tolist(),
            "predicted_weights": {key: value.tolist() for key, value in predictions.items()}}


def matched_sweep_job(job):
    seed, n = job
    ages, truth = generate_dataset(n_samples=n, dirichlet_alpha=.5, seed=seed)
    counts = np.array([len(a) for a in ages])
    rows = []
    for bw in (8, 10, 12, 15, 20):
        X = spectra(ages, bw)
        for smoothing in ("analytic", "matched"):
            H = gaussian_endmembers(smoothing, bw)
            methods = {}
            for name, function, kwargs in (
                    ("KL_EM", supervised_unmix, {"alpha": 1., "n_grains": counts, "seed": 0}),
                    ("SIMPLEX_LS", simplex_ls, {})):
                pred, seconds = timed(function, X, H, **kwargs)
                methods[name] = {**metrics(truth, pred), "runtime_seconds": seconds}
            rows.append({"seed": seed, "alpha_data": .5, "bw": bw,
                         "smoothing": smoothing, "methods": methods})
    return rows


def run_matched(quick, workers):
    """Paired smoothing sensitivity, separate from the original --part all.

    Generate and fit the original main protocol once, including fresh DMIX and
    held-out NMF fits. Those three H-independent references are shared across
    variants; only the three analytic-library estimators need refitting.
    """
    analytic = run_main(quick)
    n = analytic["config"]["n_samples"]
    B = analytic["bootstrap"]["B"]
    ages, truth = generate_dataset(n_samples=n, dirichlet_alpha=.5, seed=42)
    X = spectra(ages, 12.)
    counts = np.array([len(a) for a in ages])
    variants = {"analytic": analytic}
    for smoothing, noise in (("matched", 0.), ("matched_noise", GENERATOR_NOISE_PCT)):
        print(f"matched: main benchmark {smoothing}", flush=True)
        H = build_matched_endmembers(DEFAULT_SOURCES, 12., T_GRID, noise_pct=noise)
        predictions = {name: np.asarray(pred) for name, pred in analytic["predicted_weights"].items()}
        runtime = {name: row["runtime_seconds"] for name, row in analytic["methods"].items()}
        folds = []
        for original in analytic["folds"]:
            test = np.array(original["test_indices"])
            for name, alpha in (("KL_EM", 1.), ("TRUNC05", .5)):
                if original["fold"] == 1:
                    runtime[name] = 0.
                predictions[name][test], seconds = timed(
                    supervised_unmix, X[test], H, alpha=alpha, n_grains=counts[test], seed=0)
                runtime[name] += seconds
            folds.append({"fold": original["fold"], "train_indices": original["train_indices"],
                          "test_indices": original["test_indices"], "nmf_seed": original["nmf_seed"]})
        predictions["SIMPLEX_LS"], runtime["SIMPLEX_LS"] = timed(simplex_ls, X, H)
        variants[smoothing] = {
            "config": {**analytic["config"], "smoothing": smoothing,
                       "H": "Gaussian sources convolved with KDE kernel",
                       "sigma_eff_Ma": [float(np.sqrt(s.sigma**2 + 12.**2 + (noise*s.mean_age)**2))
                                        for s in DEFAULT_SOURCES],
                       "noise_variance_approximation_pct": noise},
            "methods": {name: {**metrics(truth, pred), "runtime_seconds": runtime[name]}
                        for name, pred in predictions.items()},
            "folds": folds,
            "shared_reference_methods": ["UNSUP_NMF", "DMIX_R2KDE", "DMIX_DMAX"],
            "shared_reference_note": "Fresh analytic benchmark reference fits on identical samples; "
                                     "unchanged across smoothing variants. Runtime includes each shared fit.",
            "bootstrap": paired_bootstrap(truth, predictions, B),
            "true_weights": truth.tolist(),
            "predicted_weights": {name: pred.tolist() for name, pred in predictions.items()}}
    seeds = SEEDS[:2] if quick else SEEDS
    sweep_n = 12 if quick else 1000
    rows = [row for batch in jobs_in_order(matched_sweep_job, [(s, sweep_n) for s in seeds],
                                          workers, "matched bandwidth") for row in batch]
    cells = []
    for bw in (8, 10, 12, 15, 20):
        for smoothing in ("analytic", "matched"):
            selected = [row for row in rows if row["bw"] == bw and row["smoothing"] == smoothing]
            cells.append({"alpha_data": .5, "bw": bw, "smoothing": smoothing,
                          "methods": summarise_rows(selected)})
    rankings = {}
    for metric in METRICS:
        orders = {}
        tied_groups = {}
        for name, variant in variants.items():
            values = {method: row[metric] for method, row in variant["methods"].items()}
            order = sorted(values, key=lambda method: (
                values[method] is None,
                (values[method] if metric == "MAE" else -values[method])
                if values[method] is not None else 0., method))
            orders[name] = order
            groups = []
            for method in order:
                if groups and values[groups[-1][0]] == values[method]:
                    groups[-1].append(method)
                else:
                    groups.append([method])
            tied_groups[name] = groups
        rankings[metric] = {**orders, "tie_groups_best_first": tied_groups,
                            "ranking_changed": any(tied_groups[name] != tied_groups["analytic"]
                                                   for name in ("matched", "matched_noise")),
                            "ranking_changed_vs_analytic": {
                                name: tied_groups[name] != tied_groups["analytic"]
                                for name in ("matched", "matched_noise")}}
    return {"config": {"main_protocol": analytic["config"], "bandwidths": [8, 10, 12, 15, 20],
                        "sweep_alpha_data": .5, "sweep_alpha_est": 1., "sweep_seeds": seeds,
                        "sweep_n_samples": sweep_n, "seed_sd_ddof": 1,
                        "bootstrap_B": B, "bootstrap_sign_convention": SIGN,
                        "matched_variance": "sigma**2 + bw**2",
                        "matched_noise_variance": "sigma**2 + (noise_pct*mean_age)**2 + bw**2",
                        "generator_noise_pct_default": GENERATOR_NOISE_PCT,
                        "noise_note": "generate_sample multiplies ages by Normal(1, 0.05), then clips. "
                                      "matched_noise is a Gaussian variance approximation, omitting "
                                      "noise_pct**2*sigma**2 and boundary clipping.",
                        "ranking_order": "best first; exact ties broken alphabetically and also grouped"},
            "variants": variants, "bandwidth_sweep": {"cells": cells, "raw_per_seed": rows},
            "rankings": rankings}


def clean_json(value):
    """Emit strict JSON: undefined statistics become null, never NaN/Infinity."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write_summary():
    """Summarise available parts, clearly identifying quick versus full runs."""
    lines = ["# R2 rerun summary", "", "Evaluation R2: bootstrap_ci.r2_vw / weights_r2 "
             "(variance-weighted multioutput R2).", "", SIGN, "",
             "Seed summaries use sample SD (ddof=1); historical fold summaries use ddof=0.", ""]
    known_parts = ("main", "table2", "decoupled", "difficulty", "matched")
    extra_parts = sorted(p.stem for p in OUT.glob("*.json") if p.stem not in known_parts)
    for part in (*known_parts, *extra_parts):
        path = OUT / f"{part}.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        mode = ("QUICK smoke test" if result.get("quick") else "full") if "quick" in result else "unspecified"
        wall = f"Wall time: {result['wall_seconds']:.3f} s. " if "wall_seconds" in result else ""
        lines += [f"## {part}", "", f"Mode: {mode}. " + wall +
                  f"Details: [{part}.json]({part}.json).", ""]
        if "smoothing" in result.get("config", {}):
            lines += [f"Gaussian library smoothing: {result['config']['smoothing']}.", ""]
        if part in ("main", "difficulty"):
            lines += ["| Method | MAE | Top1 | Top1 dom | n dom / N | R2 | Fit seconds |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for name, row in result["methods"].items():
                dom = f"{row['Top1_dom']:.6f}" if row["Top1_dom"] is not None else "undefined"
                lines.append(f"| {name} | {row['MAE']:.6f} | {row['Top1']:.6f} | {dom} | "
                             f"{row['n_dom']}/{row['N']} | {row['R2']:.6f} | {row['runtime_seconds']:.3f} |")
            lines += [""]
        if part == "main":
            lines += ["R1 headline comparison uses fold mean ± population SD:", "",
                      "| Method | Reproduced Top1 dom | Archived R1 Top1 dom |",
                      "|---|---:|---:|"]
            for name, row in result["R1_headline_side_by_side"].items():
                if not isinstance(row, dict):
                    continue
                reproduced, archived = row["reproduced"]["Top1_dom"], row["archived_R1"]
                archived_text = f"{archived['top1_dom_mean']:.6f} ± {archived['top1_dom_std']:.6f}" if archived else "unavailable"
                lines.append(f"| {name} | {reproduced['mean']:.6f} ± {reproduced['sd']:.6f} | {archived_text} |")
            lines += ["", "Quick values are smoke results; archived R1 values use 1000 samples.", ""]
        if part == "table2":
            lines += ["| alpha data | bw | Method | Top1 dom mean ± SD | MAE mean ± SD | R2 mean ± SD |",
                      "|---:|---:|---|---:|---:|---:|"]
            for cell in result["cells"]:
                for name, row in cell["methods"].items():
                    values = [f"{row[key]['mean']:.6f} ± {row[key]['sd']:.6f}" for key in ("Top1_dom", "MAE", "R2")]
                    lines.append(f"| {cell['alpha_data']} | {cell['bw']} | {name} | " + " | ".join(values) + " |")
            lines += [""]
        if part == "decoupled":
            lines += ["Paired seed differences and t-statistics, and zero-weight fractions, are in the JSON.", ""]
        if part == "matched":
            lines += ["Matched: sigma_eff² = sigma² + bw². Matched noise adds "
                      "(0.05 × mean_age)² as a Gaussian approximation to the generator's "
                      "multiplicative age noise (clipping and the noise² × sigma² term omitted).", "",
                      "Fresh DMIX and held-out NMF fits are shared across variants on identical samples. "
                      "Paired bootstrap differences use KL_EM − other; full B=10000, quick B=100.", "",
                      "| Smoothing | Method | MAE | Top1 dom | R2 |",
                      "|---|---|---:|---:|---:|"]
            for smoothing, variant in result["variants"].items():
                for method, row in variant["methods"].items():
                    dom = f"{row['Top1_dom']:.6f}" if row["Top1_dom"] is not None else "undefined"
                    lines.append(f"| {smoothing} | {method} | {row['MAE']:.6f} | {dom} | {row['R2']:.6f} |")
            lines += ["", "| Metric | Analytic rank order | Matched rank order | Matched noise rank order | ranking_changed |",
                      "|---|---|---|---|---|"]
            for metric, row in result["rankings"].items():
                orders = [" > ".join(" = ".join(group) for group in row["tie_groups_best_first"][name])
                          for name in ("analytic", "matched", "matched_noise")]
                lines.append(f"| {metric} | " + " | ".join(orders) + f" | {row['ranking_changed']} |")
            lines += ["", "Bandwidth sweep (alpha_data=0.5; mean ± sample SD over seeds):", "",
                      "| bw | Smoothing | Method | MAE mean ± SD | Top1 dom mean ± SD |",
                      "|---:|---|---|---:|---:|"]
            for cell in result["bandwidth_sweep"]["cells"]:
                for method, row in cell["methods"].items():
                    values = [f"{row[key]['mean']:.6f} ± {row[key]['sd']:.6f}"
                              if row[key]["mean"] is not None and row[key]["sd"] is not None
                              else "undefined" for key in ("MAE", "Top1_dom")]
                    lines.append(f"| {cell['bw']} | {cell['smoothing']} | {method} | "
                                 + " | ".join(values) + " |")
            lines += [""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="tiny smoke datasets and B=100; not research results")
    parser.add_argument("--part", choices=("main", "table2", "decoupled", "difficulty", "matched", "all"), default="all")
    parser.add_argument("--smoothing", choices=("analytic", "matched"), default="analytic",
                        help="Gaussian source library for main/table2/decoupled; difficulty already uses parent KDEs. "
                             "Part matched always compares analytic, matched and matched_noise.")
    parser.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1),
                        help="independent seed workers (quick mode always uses one)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if DETRITALPY_VERSION is None:
        raise RuntimeError("Install detritalpy to run the complete R2 comparison")
    workers = 1 if args.quick else args.workers
    OUT.mkdir(exist_ok=True)
    dispatch = {"main": lambda: run_main(args.quick, args.smoothing),
                "table2": lambda: run_table2(args.quick, workers, args.smoothing),
                "decoupled": lambda: run_decoupled(args.quick, workers, args.smoothing),
                "difficulty": lambda: run_difficulty(args.quick, min(workers, 3)),
                "matched": lambda: run_matched(args.quick, workers)}
    parts = ["main", "table2", "decoupled", "difficulty"] if args.part == "all" else [args.part]
    total_start = perf_counter()
    with threadpool_limits(limits=1):
        for part in parts:
            print(f"Starting {part} ({'QUICK' if args.quick else 'FULL'})", flush=True)
            start = perf_counter()
            result = dispatch[part]()
            result.update({"part": part, "quick": args.quick, "workers": workers,
                           "wall_seconds": perf_counter() - start,
                           "detritalpy_version": DETRITALPY_VERSION,
                           "R2_definition": "bootstrap_ci.r2_vw == weights_r2: variance-weighted multioutput R2",
                           "detritalMixer_r2_objective": "squared Pearson correlation of age distributions, not weight evaluation R2",
                           "estimator_source_sha256_at_import": ESTIMATOR_SHA256,
                           "estimator_source_changed_on_disk": hashlib.sha256(
                               (ROOT / "dz_unmixing_experiment.py").read_bytes()).hexdigest() != ESTIMATOR_SHA256})
            (OUT / f"{part}.json").write_text(json.dumps(clean_json(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
            write_summary()
            print(f"Finished {part}: {result['wall_seconds']:.3f} s", flush=True)
    print(f"Total wall time: {perf_counter() - total_start:.3f} s; outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
