# -*- coding: utf-8 -*-
"""Detrital-zircon source unmixing with fixed-component KDE-KL EM.

Synthetic grain-age mixtures provide known source proportions for evaluating
weight recovery and dominant-source identification. The primary estimator uses
alpha_est=1 with fixed, normalised source components. An optional alpha_est<1
truncated sparsifying heuristic and an unsupervised NMF baseline are included.
Data-generation concentration alpha_data is independent of estimator alpha_est.
Supervised evaluation partitions do not fit components on training folds.

Run with Python 3.11+; dependencies are listed in requirements.txt.
"""

import json
import warnings
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.decomposition import NMF
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import KFold, train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

ALPHA_DATA = 0.5
ALPHA_EST = 1.0

# ----------------------------------------------------------------------------
# 1. Source definitions for NE Asian Cretaceous basin scenarios
# ----------------------------------------------------------------------------

@dataclass
class Source:
    name: str
    mean_age: float     # Peak age (Ma)
    sigma: float        # Gaussian standard deviation (Ma)
    geo_label: str

DEFAULT_SOURCES: List[Source] = [
    Source("S1_MesozoicArc",   130.0,  15.0,  "Mesozoic arc magmatism (Songliao Yingcheng Fm / Hailar volcanics)"),
    Source("S2_PaleozoicBase", 280.0,  30.0,  "Paleozoic basement (Central Asian Orogenic Belt, CAOB)"),
    Source("S3_ArcheanCraton", 1900.0, 100.0, "Archean-Proterozoic craton (northern North China Craton, NCC)"),
]

# Shared age grid (Ma): 50–2500, step 5 Ma
T_GRID = np.arange(50.0, 2500.0 + 1e-9, 5.0)


# ----------------------------------------------------------------------------
# 2. Synthetic data generation
# ----------------------------------------------------------------------------

def sample_ages_from_source(src: Source, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n ages from one source, clipping Gaussian draws to the age grid."""
    a = rng.normal(loc=src.mean_age, scale=src.sigma, size=n)
    a = np.clip(a, T_GRID[0], T_GRID[-1])
    return a


def generate_sample(
    weights: np.ndarray,
    n_grains_range: Tuple[int, int] = (100, 300),
    noise_pct: float = 0.05,
    sources: List[Source] = DEFAULT_SOURCES,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Draw one synthetic age sample with mixture weights = (w1,w2,w3).
    Steps:
      a) Draw grain count N uniformly from n_grains_range.
      b) Draw source counts from multinomial(N, weights).
      c) Draw source ages using sample_ages_from_source.
      d) Add multiplicative Gaussian measurement error with scale noise_pct.
    """
    if rng is None:
        rng = np.random.default_rng()
    n_grains = rng.integers(n_grains_range[0], n_grains_range[1] + 1)
    counts = rng.multinomial(n_grains, weights)
    ages_per_src = [sample_ages_from_source(s, c, rng) for s, c in zip(sources, counts)]
    ages = np.concatenate(ages_per_src)
    # Multiplicative measurement error.
    rel_err = rng.normal(loc=1.0, scale=noise_pct, size=ages.shape)
    ages = ages * rel_err
    ages = np.clip(ages, T_GRID[0], T_GRID[-1])
    rng.shuffle(ages)
    return ages


def generate_dataset(
    n_samples: int = 1000,
    dirichlet_alpha: float = ALPHA_DATA,
    seed: int = 42,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Generate the complete dataset.
    Returns:
      ages_list: n_samples variable-length arrays of grain ages.
      true_weights: weight matrix with shape (n_samples, 3).
    """
    rng = np.random.default_rng(seed)
    n_src = len(DEFAULT_SOURCES)
    true_weights = rng.dirichlet(alpha=np.ones(n_src) * dirichlet_alpha, size=n_samples)
    ages_list = [generate_sample(w, rng=rng) for w in true_weights]
    return ages_list, true_weights


# ----------------------------------------------------------------------------
# 3. KDE: map variable-length age samples to fixed-length density vectors
# ----------------------------------------------------------------------------

def kde_density(
    ages: np.ndarray,
    t_grid: np.ndarray = T_GRID,
    bandwidth: float = 12.0,
) -> np.ndarray:
    """
    Compute a Gaussian KDE on t_grid, normalised to unit area.
    Implemented in NumPy without SciPy.

    Use a fixed bandwidth (default 12 Ma). Scott's rule can oversmooth
    multimodal mixtures because their overall standard deviation includes
    between-mode separation, blurring the young mode (S1 sigma=15 Ma).
    A fixed bandwidth preserves the resolution used in this benchmark.

    Kernel:  K(u) = (1/sqrt(2π)) exp(-u²/2)
    Density: d(t) = (1/(n h)) Σ_i K((t - a_i)/h)
    """
    n = len(ages)
    if n < 1:
        return np.full_like(t_grid, 1.0 / (t_grid[-1] - t_grid[0]))
    h = bandwidth
    u = (t_grid[:, None] - ages[None, :]) / h
    K = np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)
    d = K.sum(axis=1) / (n * h)
    d = np.maximum(d, 0.0)
    area = np.trapezoid(d, t_grid)
    if area > 0:
        d = d / area
    return d


# ----------------------------------------------------------------------------
# 4. NMF fitting and weight prediction
# ----------------------------------------------------------------------------

def fit_nmf(X_train: np.ndarray, n_components: int = 3, seed: int = 0) -> NMF:
    """
    Fit NMF to X_train with shape (n_train, T).
    Each row of X_train is one sample KDE.
    NMF gives X ≈ W H, with W (n_train, k) and H (k, T).
    Rows of H are the k endmember densities.
    """
    nmf = NMF(
        n_components=n_components,
        init="nndsvda",
        beta_loss="frobenius",
        solver="cd",
        max_iter=2000,
        tol=1e-6,
        random_state=seed,
    )
    nmf.fit(X_train)
    return nmf


def predict_weights(X: np.ndarray, nmf: NMF) -> np.ndarray:
    """
    Convert NMF coefficients for new samples X into mixture fractions.

    NMF factors are identifiable only up to reciprocal rescaling (W D, D^-1 H),
    so raw coefficient rows are not mixture fractions. Each coefficient is
    multiplied by the grid mass of its learned component (row sum of H) before
    row normalisation, giving fractions of the reconstructed mass that are
    invariant to that rescaling.
    Return W_norm with shape (n_samples, k).
    """
    W = nmf.transform(X) * nmf.components_.sum(axis=1)[None, :]
    row_sum = W.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return W / row_sum


# ----------------------------------------------------------------------------
# 4b. Supervised unmixing: fixed endmembers, estimated weights
#     References: Sundell & Saylor 2017 G3 / Vermeesch 2018 IsoplotR
# ----------------------------------------------------------------------------

def analysis_grid(
    ages: np.ndarray,
    base: np.ndarray = T_GRID,
    pad: float = 200.0,
) -> np.ndarray:
    """Return an analysis grid covering all input ages.

    The grid must cover the data. Out-of-grid grains contribute little to the
    KDE; renormalisation then effectively drops them and inflates other grain
    contributions. This discretisation artifact can shift point estimates.
    Synthetic sources fit the default grid; measured samples may extend it.
    """
    step = float(base[1] - base[0])
    lo, hi = float(base[0]), float(base[-1])
    if np.max(ages) > hi:                    # Extend only when ages exceed the grid.
        hi = float(np.ceil((np.max(ages) + pad) / step) * step)
    if np.min(ages) < lo:
        lo = max(step, float(np.floor((np.min(ages) - pad) / step) * step))
    if lo == base[0] and hi == base[-1]:
        return base
    return np.arange(lo, hi + 1e-9, step)


def build_source_endmembers(
    sources: List[Source] = DEFAULT_SOURCES,
    t_grid: np.ndarray = T_GRID,
) -> np.ndarray:
    """
    Construct endmember density matrix H (k, T) from Gaussian source parameters.
    Normalise each row to unit area.
    """
    H = np.zeros((len(sources), len(t_grid)))
    for i, s in enumerate(sources):
        h = np.exp(-0.5 * ((t_grid - s.mean_age) / s.sigma) ** 2)
        h = h / np.trapezoid(h, t_grid)
        H[i] = h
    return H


def _grain_counts(n_grains, n):
    if n_grains is None:
        raise ValueError("n_grains is required when alpha != 1")
    counts = np.asarray(n_grains, dtype=float).reshape(-1)
    if counts.size == 1:
        counts = np.full(n, float(counts[0]))
    if counts.size != n:
        raise ValueError(f"n_grains length {counts.size} != sample count {n}")
    return counts[:, None]


def _working_objective(W, Xp, Hp, alpha, N):
    eps = np.finfo(float).tiny
    likelihood = np.sum(Xp * np.log(W @ Hp + eps), axis=1)
    if alpha == 1:
        return likelihood
    # For alpha<1, omit zero coordinates: the full posterior diverges there.
    # This support-restricted quantity can jump when truncation changes support.
    logs = np.zeros_like(W)
    np.log(W, out=logs, where=W > 0)
    if alpha > 1:
        logs[W == 0] = -np.inf
    return N[:, 0] * likelihood + (alpha - 1.0) * logs.sum(axis=1)


def supervised_objective(W, X, H, alpha=1.0, n_grains=None):
    """Return the per-sample KDE-KL log-posterior working objective.

    X and H are normalised by row sums, exactly as in supervised_unmix.
    For alpha=1 return sum_t x_tilde log(w h_tilde), since N cancels in EM.
    Otherwise return N times that likelihood plus (alpha-1) sum_k log w_k.
    For alpha<1 the prior sum includes only positive weights: the full
    posterior is unbounded at simplex faces, so no finite MAP exists.
    Comparisons of this restricted objective apply only on a fixed support.
    """
    W, X, H = (np.asarray(a, dtype=float) for a in (W, X, H))
    eps = np.finfo(float).tiny
    Xp = X / (X.sum(axis=1, keepdims=True) + eps)
    Hp = H / (H.sum(axis=1, keepdims=True) + eps)
    N = None if alpha == 1 else _grain_counts(n_grains, len(X))
    return _working_objective(W, Xp, Hp, alpha, N)


def supervised_unmix(
    X: np.ndarray,
    H: np.ndarray,
    alpha: float | None = 1.0,
    n_grains: np.ndarray | int | None = None,
    n_iter: int = 500,
    tol: float = 1e-7,
    seed: int = 0,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Estimate mixture proportions using a KDE-KL working objective.

    With alpha=1 this is EM for mixture proportions with fixed components:
    the Lee-Seung KL multiplicative update for fixed, row-normalised H,
    followed by row normalisation. Its working objective is monotone
    non-decreasing. Grain count N cancels, so n_grains is optional.

    For alpha!=1, n_grains scales the likelihood relative to the symmetric
    Dirichlet prior. The update is normalize([N*c + alpha-1]_+), where
    c = W * ((X_tilde / (W H_tilde)) H_tilde.T). For alpha>=1 this is the
    exact MAP-EM M-step: N*c>=0, so truncation is never active. For alpha<1
    the posterior is unbounded at simplex faces and no finite MAP exists.
    Truncation is a sparsifying heuristic, monotone only while the support
    is fixed. alpha=None preserves the legacy v1.0 ML path.

    return_info records the per-sample objective after EVERY iteration;
    support_changes counts iterations in which any positive weight became
    exactly zero. Convergence is checked every 25 iterations in both modes;
    the default path also evaluates the objective only at those checks.
    """
    n, _ = X.shape
    k = H.shape[0]
    rng = np.random.default_rng(seed)
    # Keep the numerical floor below meaningful model densities. In age regions
    # with little endmember coverage, row-normalised (w h)_j can be about 1e-12.
    # A larger floor acts as an implicit background component and can reduce
    # estimated source weights by absorbing poorly explained observations.
    # Measured samples can be sensitive to this effect, so use the smallest
    # positive normal floating-point value.
    eps = np.finfo(float).tiny

    if alpha is None:
        # ---------- Legacy v1.0 ML path ----------
        W = rng.uniform(0.1, 1.0, size=(n, k))
        Hsum = H.sum(axis=1, keepdims=True).T   # (1, k): column normalisation term
        prev_loss = np.inf
        trace = []
        support_changes = 0
        converged = False
        completed = 0
        for it in range(n_iter):
            old_positive = W > 0 if return_info else None
            WH = W @ H + eps
            # multiplicative update (KL)
            numerator = (X / WH) @ H.T
            W = W * numerator / (Hsum + eps)
            completed = it + 1
            if return_info:
                support_changes += int(np.any(old_positive & (W == 0)))
                normalised = W / np.maximum(W.sum(axis=1, keepdims=True), eps)
                trace.append(supervised_objective(normalised, X, H))
            # monitor: KL divergence
            if it % 25 == 0:
                WH = W @ H + eps
                loss = np.sum(X * np.log((X + eps) / WH) - X + WH)
                if abs(prev_loss - loss) < tol * max(1.0, abs(prev_loss)):
                    converged = True
                    break
                prev_loss = loss
        row_sum = W.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        W = W / row_sum
        if return_info:
            return W, {"n_iter": completed, "converged": converged,
                       "objective_trace": np.asarray(trace).reshape(-1, n),
                       "support_changes": support_changes}
        return W

    N = None if alpha == 1 else _grain_counts(n_grains, n)
    Xp = X / (X.sum(axis=1, keepdims=True) + eps)
    Hp = H / (H.sum(axis=1, keepdims=True) + eps)

    W = rng.dirichlet(alpha=np.full(k, alpha), size=n)
    W = np.maximum(W, 1e-12)
    W = W / W.sum(axis=1, keepdims=True)

    prev_obj = -np.inf
    trace = []
    support_changes = 0
    converged = False
    completed = 0
    for it in range(n_iter):
        old_positive = W > 0 if return_info else None
        WH = W @ Hp + eps
        c = W * ((Xp / WH) @ Hp.T)
        if alpha == 1:
            W = c  # N cancels exactly; no truncation.
        else:
            update = N * c + (alpha - 1.0)
            # For alpha>=1 this exact MAP-EM M-step cannot need truncation.
            if alpha >= 1:
                assert np.all(update >= 0)
            W = np.maximum(update, 0.0)
        row_sum = W.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        W = W / row_sum
        completed = it + 1
        if return_info:
            support_changes += int(np.any(old_positive & (W == 0)))
        if return_info or it % 25 == 0:
            objectives = _working_objective(W, Xp, Hp, alpha, N)
            if return_info:
                trace.append(objectives.copy())
            if it % 25 == 0:
                obj = float(np.mean(objectives))
                if abs(obj - prev_obj) < tol * max(1.0, abs(prev_obj)):
                    converged = True
                    break
                prev_obj = obj
    if return_info:
        return W, {"n_iter": completed, "converged": converged,
                   "objective_trace": np.asarray(trace).reshape(-1, n),
                   "support_changes": support_changes}
    return W


# ----------------------------------------------------------------------------
# 5. Align NMF endmembers to sources by density-weighted mean age
# ----------------------------------------------------------------------------

def align_endmembers(
    nmf: NMF,
    sources: List[Source] = DEFAULT_SOURCES,
    t_grid: np.ndarray = T_GRID,
) -> np.ndarray:
    """
    Return perm so nmf.components_[perm[k]] corresponds to sources[k].
    Match density-weighted endmember mean ages to the nearest source.mean_age.
    """
    H = nmf.components_   # (k, T)
    k = H.shape[0]
    endmember_means = []
    for h in H:
        # Treat each H row as an unnormalised density to compute mean age.
        if h.sum() <= 0:
            endmember_means.append(np.nan)
        else:
            endmember_means.append(np.sum(t_grid * h) / np.sum(h))
    endmember_means = np.array(endmember_means)
    # Greedily find each source's nearest unused endmember.
    target = np.array([s.mean_age for s in sources])
    used = set()
    perm = np.zeros(k, dtype=int)
    for i, tgt in enumerate(target):
        distances = np.array([
            (np.inf if j in used else abs(endmember_means[j] - tgt))
            for j in range(k)
        ])
        j_star = int(np.argmin(distances))
        perm[i] = j_star
        used.add(j_star)
    return perm


# ----------------------------------------------------------------------------
# 6. Evaluation metrics
# ----------------------------------------------------------------------------

def top1_accuracy(true_w: np.ndarray, pred_w: np.ndarray) -> float:
    """Fraction of all evaluated samples with matching true and predicted argmax."""
    return float(np.mean(np.argmax(true_w, axis=1) == np.argmax(pred_w, axis=1)))


def top1_accuracy_dominant(true_w: np.ndarray, pred_w: np.ndarray, thresh: float = 0.5) -> float:
    """
    Compute Top-1 accuracy for samples with max(w_true) >= thresh.
    This subset excludes mixtures with less distinct dominant sources.
    """
    mask = np.max(true_w, axis=1) >= thresh
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.argmax(true_w[mask], axis=1) == np.argmax(pred_w[mask], axis=1)))


def weights_mae(true_w: np.ndarray, pred_w: np.ndarray) -> float:
    """Mean absolute error across all three weight components."""
    return float(mean_absolute_error(true_w, pred_w))


def weights_r2(true_w: np.ndarray, pred_w: np.ndarray) -> float:
    """Variance-weighted multi-output R²."""
    return float(r2_score(true_w, pred_w, multioutput="variance_weighted"))


def report(true_w: np.ndarray, pred_w: np.ndarray) -> dict:
    return {
        "top1_accuracy":          top1_accuracy(true_w, pred_w),
        "top1_accuracy_dominant": top1_accuracy_dominant(true_w, pred_w, thresh=0.5),
        "weights_MAE":            weights_mae(true_w, pred_w),
        "weights_R2":             weights_r2(true_w, pred_w),
    }


# ----------------------------------------------------------------------------
# 7. Benchmark: holdout, evaluation partitions, and unsupervised CV
# ----------------------------------------------------------------------------

def run_holdout(seed: int = 42, method: str = "supervised",
                alpha: float | None = ALPHA_EST,
                alpha_data: float = ALPHA_DATA) -> dict:
    """Evaluate a 200-sample subset; only unsupervised NMF uses training data.

    alpha controls the estimator; alpha_data controls synthetic generation.
    """
    ages_list, true_w = generate_dataset(n_samples=1000,
                                         dirichlet_alpha=alpha_data, seed=seed)
    X = np.array([kde_density(a) for a in ages_list])
    n_grains = np.array([len(a) for a in ages_list])

    idx = np.arange(len(X))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=seed)
    X_tr, X_te, w_te = X[idx_tr], X[idx_te], true_w[idx_te]
    if method == "unsupervised":
        nmf = fit_nmf(X_tr, n_components=3, seed=seed)
        perm = align_endmembers(nmf)
        pred_w_te = predict_weights(X_te, nmf)[:, perm]
    elif method == "supervised":
        H = build_source_endmembers()
        pred_w_te = supervised_unmix(X_te, H, alpha=alpha, n_grains=n_grains[idx_te])
    else:
        raise ValueError(f"unknown method: {method}")
    return report(w_te, pred_w_te)


def run_cv(seed: int = 42, n_folds: int = 5, method: str = "supervised",
           alpha: float | None = ALPHA_EST,
           alpha_data: float = ALPHA_DATA) -> dict:
    """Report means and SDs over evaluation partitions for fixed-H estimation.

    Only the unsupervised branch fits training folds and performs CV.
    alpha controls the estimator; alpha_data controls synthetic generation.
    The historical function name is retained for callers.
    """
    ages_list, true_w = generate_dataset(n_samples=1000,
                                         dirichlet_alpha=alpha_data, seed=seed)
    X = np.array([kde_density(a) for a in ages_list])
    n_grains = np.array([len(a) for a in ages_list])

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_top1, fold_top1_dom, fold_mae, fold_r2 = [], [], [], []
    for fold_i, (tr_idx, te_idx) in enumerate(kf.split(X), start=1):
        if method == "unsupervised":
            nmf = fit_nmf(X[tr_idx], n_components=3, seed=seed + fold_i)
            perm = align_endmembers(nmf)
            pred_w = predict_weights(X[te_idx], nmf)[:, perm]
        elif method == "supervised":
            H = build_source_endmembers()
            pred_w = supervised_unmix(X[te_idx], H, alpha=alpha,
                                      n_grains=n_grains[te_idx])
        else:
            raise ValueError(f"unknown method: {method}")
        r = report(true_w[te_idx], pred_w)
        fold_top1.append(r["top1_accuracy"])
        fold_top1_dom.append(r["top1_accuracy_dominant"])
        fold_mae.append(r["weights_MAE"])
        fold_r2.append(r["weights_R2"])
        partition_label = "evaluation partition" if method == "supervised" else "fold"
        print(f"  {partition_label} {fold_i}: top1={r['top1_accuracy']:.4f}  "
              f"top1_dom={r['top1_accuracy_dominant']:.4f}  "
              f"MAE={r['weights_MAE']:.4f}  R²={r['weights_R2']:.4f}")

    return {
        "top1_mean":     float(np.mean(fold_top1)),
        "top1_std":      float(np.std(fold_top1)),
        "top1_dom_mean": float(np.mean(fold_top1_dom)),
        "top1_dom_std":  float(np.std(fold_top1_dom)),
        "MAE_mean":      float(np.mean(fold_mae)),
        "MAE_std":       float(np.std(fold_mae)),
        "R2_mean":       float(np.mean(fold_r2)),
        "R2_std":        float(np.std(fold_r2)),
        ("per_partition_top1" if method == "supervised" else "per_fold_top1"): fold_top1,
        ("per_partition_top1_dominant" if method == "supervised"
         else "per_fold_top1_dominant"): fold_top1_dom,
    }


# ----------------------------------------------------------------------------
# 8. Command-line entry point
# ----------------------------------------------------------------------------

def main() -> None:
    print("=" * 64)
    print("Detrital-zircon source unmixing benchmark")
    print(f"alpha_data={ALPHA_DATA}; primary alpha_est={ALPHA_EST}")
    print("=" * 64)

    print("\n[A] Unsupervised NMF (sklearn, fit on training folds)")
    print("    5-fold CV:")
    cv_unsup = run_cv(seed=42, n_folds=5, method="unsupervised")

    print("\n[B] Supervised KDE-KL EM (primary, alpha_est=1.0)")
    print("    5 evaluation partitions (fixed components):")
    eval_sup = run_cv(seed=42, n_folds=5, method="supervised", alpha=ALPHA_EST)

    print("\n[C] Supervised truncated heuristic (supplementary), alpha_est=0.5")
    print("    5 evaluation partitions (fixed components):")
    eval_heuristic = run_cv(seed=42, n_folds=5, method="supervised", alpha=0.5)

    for label, result in [("Unsupervised NMF", cv_unsup),
                          ("Primary KL-EM", eval_sup),
                          ("Truncated heuristic (supplementary)", eval_heuristic)]:
        print(f"\n{label}")
        print(f"    Top-1 (all)      : {result['top1_mean']:.4f} ± {result['top1_std']:.4f}")
        print(f"    Top-1 (dominant) : {result['top1_dom_mean']:.4f} ± {result['top1_dom_std']:.4f}")
        print(f"    Weights MAE      : {result['MAE_mean']:.4f} ± {result['MAE_std']:.4f}")
        print(f"    Weights R²       : {result['R2_mean']:.4f} ± {result['R2_std']:.4f}")

    out = {
        "experiment": "DZ-Unmixing",
        "release": "v1.2.0 (R2 revision: KL-EM estimator)",
        "seed": 42,
        "n_samples": 1000,
        "alpha_data": ALPHA_DATA,
        "alpha_est": ALPHA_EST,
        "estimator": "supervised KDE-KL EM (fixed components, no truncation)",
        "n_sources": 3,
        "sources": [
            {"name": s.name, "mean_age": s.mean_age, "sigma": s.sigma, "geo_label": s.geo_label}
            for s in DEFAULT_SOURCES
        ],
        "cv_5fold_unsupervised_NMF": cv_unsup,
        "evaluation_partitions_supervised_KL_EM": eval_sup,
        "evaluation_partitions_truncated_heuristic_supplementary": {
            "alpha_est": 0.5, **eval_heuristic},
        "primary_metric_top1_dominant_supervised": eval_sup["top1_dom_mean"],
    }
    with open("dz_unmixing_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nResults written to dz_unmixing_results.json")


if __name__ == "__main__":
    main()
