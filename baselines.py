"""Simplex least squares and cached detritalMixer reference baselines.

The detritalMixer path retains its objective, uniform start, finite-difference
SLSQP and default tolerance. Only distribution construction is cached/batched.
"""
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
import warnings

import numpy as np
from scipy.optimize import minimize

try:
    DETRITALPY_VERSION = version("detritalpy")
except PackageNotFoundError:
    DETRITALPY_VERSION = None


def simplex_ls(X, H):
    """Minimise squared error on the simplex after row probability normalisation.

    For up to ten sources, enumerate all nonempty active faces and solve each
    equality-constrained quadratic exactly, vectorised over samples. Selecting
    the best feasible face gives the global simplex QP solution, including
    boundary optima; this is not NNLS followed by normalisation. Larger source
    libraries use SLSQP with an analytic gradient and tight tolerance.
    """
    X, H = np.asarray(X, dtype=float), np.asarray(H, dtype=float)
    if X.ndim != 2 or H.ndim != 2 or X.shape[1] != H.shape[1] or not len(H):
        raise ValueError("X and H must be compatible 2D arrays with nonempty H")
    if (not np.isfinite(X).all() or not np.isfinite(H).all()
            or (X < 0).any() or (H < 0).any()
            or (X.sum(1) <= 0).any() or (H.sum(1) <= 0).any()):
        raise ValueError("Rows must be finite, nonnegative and have positive mass")
    X = X / X.sum(axis=1, keepdims=True)
    H = H / H.sum(axis=1, keepdims=True)
    n, k = len(X), len(H)
    G, q = H @ H.T, X @ H.T
    scale = max(float(np.max(np.diag(G))), np.finfo(float).tiny)
    G, q = G / scale, q / scale
    W = np.zeros((n, k))
    if k > 10:
        for i in range(n):
            result = minimize(lambda w: w @ G @ w - 2 * q[i] @ w,
                              np.full(k, 1 / k), jac=lambda w: 2 * (G @ w - q[i]),
                              method="SLSQP", bounds=[(0, 1)] * k,
                              constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                                           "jac": lambda w: np.ones(k)},
                              options={"ftol": 1e-13, "maxiter": 2000})
            if not result.success:
                raise RuntimeError(f"Simplex QP failed: {result.message}")
            W[i] = result.x
    else:
        best = np.full(n, np.inf)
        for size in range(1, k + 1):
            for face in combinations(range(k), size):
                ix = np.array(face)
                g = G[np.ix_(ix, ix)]
                system = np.block([[g, np.ones((size, 1))],
                                   [np.ones((1, size)), np.zeros((1, 1))]])
                inverse = np.linalg.pinv(system, rcond=1e-14)
                w = q[:, ix] @ inverse[:size, :size].T + inverse[:size, size]
                feasible = (w.min(axis=1) >= -1e-11) & (np.abs(w.sum(1) - 1) < 1e-9)
                loss = np.sum(w * (w @ g - 2 * q[:, ix]), axis=1)
                improve = feasible & (loss < best)
                W[improve] = 0
                W[np.ix_(improve, ix)] = w[improve]
                best[improve] = loss[improve]
    # Remove floating-point equality/inequality residuals only.
    W = np.maximum(W, 0)
    W /= W.sum(axis=1, keepdims=True)
    return W


def detritalmixer_unmix(child_ages_list, parent_ages_list, metric="r2-kde",
                       bw=12.0, x1=50, x2=2500, xdif=5,
                       child_err_frac=0.0, parent_err_frac=0.0):
    """Fit detritalMixer weights, constructing parent distributions only once.

    Uses the installed detritalpy version (DETRITALPY_VERSION). KDE metrics with
    fixed bandwidth and CDF metrics ignore errors in detritalpy's lookup
    closures, so zero errors are accepted unchanged. PDP metrics require
    positive uncertainties and use a 1e-6 Ma floor. Otherwise errors are
    ``fraction * age``. The optimiser exactly follows
    find_best_fit_parent_mixture: same objective (including reciprocal for
    maximised metrics), initialisation, bounds, constraints and tolerance.
    Equivalence is checked by tests and by the rerun script on five children.
    """
    from detritalpy import detritalMixer as dm

    parents = [np.asarray(a, dtype=float) for a in parent_ages_list]
    children = [np.asarray(a, dtype=float) for a in child_ages_list]
    if not parents or any(a.ndim != 1 or not len(a) or not np.isfinite(a).all()
                          for a in parents + children):
        raise ValueError("Each age array must be finite, one-dimensional and nonempty")
    if child_err_frac < 0 or parent_err_frac < 0:
        raise ValueError("Error fractions must be nonnegative")
    metric = metric.lower()
    def errors(arrays, fraction):
        values = [fraction * a for a in arrays]
        return [np.maximum(e, 1e-6) for e in values] if "pdp" in metric else values
    distribution, comparison, small = dm.lookup_functions_for_metric(
        metric, x1=x1, x2=x2, xdif=xdif, bw=bw)
    k = len(parents)
    if not children:
        return np.empty((0, k))
    _, parent_dist = distribution(parents, errors(parents, parent_err_frac))
    _, child_dist = distribution(children, errors(children, child_err_frac))
    weights = np.empty((len(children), k))
    failures = []
    for i, child in enumerate(child_dist):
        def objective(w):
            value = comparison(child, dm.mix_parents(parent_dist, w))
            return value if small else 1.0 / value
        result = minimize(objective, np.ones(k) / k, method="SLSQP",
                          bounds=[(0, 1)] * k,
                          constraints={"type": "eq", "fun": lambda w: 1 - sum(w)},
                          options={"disp": False, "maxiter": 1_000_000})
        if not result.success:
            # The reference returns result.x even after a line-search failure.
            # Preserve feasible reference fits but expose the solver status.
            feasible = (np.isfinite(result.x).all() and result.x.min() >= -1e-8
                        and result.x.max() <= 1 + 1e-8
                        and abs(result.x.sum() - 1) <= 1e-6)
            if not feasible:
                raise RuntimeError(f"detritalMixer {metric}, child {i}: {result.message}")
            failures.append({"child": i, "status": int(result.status),
                             "message": str(result.message)})
            warnings.warn(f"detritalMixer {metric}, child {i}: {result.message}; "
                          "using feasible weights as the reference does", RuntimeWarning)
        weights[i] = result.x
    detritalmixer_unmix.last_diagnostics = {
        "detritalpy_version": DETRITALPY_VERSION, "metric": metric,
        "n_children": len(children), "non_successful_feasible_fits": failures}
    return weights
