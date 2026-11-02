"""R2 regression checks for KL-EM and the optional truncated heuristic."""

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dz_unmixing_experiment import (
    build_source_endmembers,
    generate_dataset,
    generate_sample,
    kde_density,
    supervised_objective,
    supervised_unmix,
)


@pytest.fixture(scope="module")
def synthetic_batch():
    ages, _ = generate_dataset(n_samples=30, dirichlet_alpha=0.5, seed=17)
    X = np.asarray([kde_density(a, bandwidth=12.0) for a in ages])
    return X, build_source_endmembers(), np.asarray([len(a) for a in ages])


@pytest.mark.parametrize("alpha", [1.0, 0.5, None])
def test_weights_on_simplex(synthetic_batch, alpha):
    X, H, counts = synthetic_batch
    W = supervised_unmix(X, H, alpha=alpha, n_grains=counts)
    observed, _ = supervised_unmix(X, H, alpha=alpha, n_grains=counts,
                                    return_info=True)
    # Diagnostics must not alter the update or the convergence schedule.
    np.testing.assert_array_equal(W, observed)
    assert np.isfinite(W).all()
    assert (W >= 0).all()
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-12)


def _assert_nondecreasing(previous, current):
    tolerance = 1e-10 * np.maximum(1.0, np.abs(previous))
    assert np.all(current >= previous - tolerance)


def test_alpha_one_trace_is_monotone_every_iteration(synthetic_batch):
    X, H, _ = synthetic_batch
    W, info = supervised_unmix(X, H, alpha=1.0, n_iter=1000,
                               tol=1e-12, return_info=True)
    trace = info["objective_trace"]
    assert trace.shape == (info["n_iter"], len(X))
    assert trace.shape[0] >= 2
    assert isinstance(info["converged"], bool)
    assert isinstance(info["support_changes"], int)
    _assert_nondecreasing(trace[:-1], trace[1:])
    np.testing.assert_allclose(trace[-1], supervised_objective(W, X, H))
    # N has no effect on the alpha=1 objective.
    np.testing.assert_allclose(trace[-1], supervised_objective(W, X, H, n_grains=999))


def test_truncated_objective_monotone_on_unchanged_support(synthetic_batch):
    X, H, counts = synthetic_batch
    X, counts = X[:4], counts[:4]
    # Repeated deterministic prefixes expose each support without adding a
    # solver-only trace API or reimplementing the update in the test.
    n_steps = 35
    W, info = supervised_unmix(X, H, alpha=0.5, n_grains=counts,
                               n_iter=n_steps, tol=0, return_info=True)
    trace = info["objective_trace"]
    previous_support = None
    checked = 0
    transition_count = 0
    for step in range(1, n_steps + 1):
        prefix = supervised_unmix(X, H, alpha=0.5, n_grains=counts,
                                  n_iter=step, tol=0)
        support = prefix > 0
        if previous_support is not None:
            unchanged = np.all(support == previous_support, axis=1)
            _assert_nondecreasing(trace[step - 2, unchanged], trace[step - 1, unchanged])
            checked += int(unchanged.sum())
            transition_count += int(np.any(previous_support & ~support))
        else:
            # Initial Dirichlet weights are all strictly positive.
            transition_count += int(np.any(~support))
        previous_support = support
    assert checked > 0
    assert info["support_changes"] == transition_count
    np.testing.assert_allclose(trace[-1], supervised_objective(W, X, H,
                                                              alpha=0.5, n_grains=counts))


def test_two_source_boundary_converges_and_truncates():
    ages = generate_sample(np.array([0.6, 0.4, 0.0]),
                           rng=np.random.default_rng(31))
    X = kde_density(ages, bandwidth=12.0)[None, :]
    H = build_source_endmembers()
    W, info = supervised_unmix(X, H, alpha=1.0, n_iter=3000,
                               tol=1e-12, return_info=True)
    sparse = supervised_unmix(X, H, alpha=0.5, n_grains=len(ages),
                              n_iter=3000, tol=1e-12)
    assert info["converged"]
    assert W[0, 2] < 0.02
    assert sparse[0, 2] == 0
    assert sparse[0, 2] <= W[0, 2]


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_zero_density_regions_are_finite(alpha):
    H = np.array([[1, 0, 0, 1, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], float)
    X = np.array([[0.3, 0.7, 0, 0, 0], [0.5, 0, 0.5, 0, 0]], float)
    W, info = supervised_unmix(X, H, alpha=alpha, n_grains=100,
                               return_info=True)
    assert np.isfinite(W).all()
    assert np.isfinite(info["objective_trace"]).all()
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-12)


def test_alpha_one_agrees_with_legacy_ml(synthetic_batch):
    X, H, _ = synthetic_batch
    em = supervised_unmix(X, H, alpha=1.0, n_iter=5000, tol=1e-12)
    legacy = supervised_unmix(X, H, alpha=None, n_iter=5000, tol=1e-12)
    assert np.max(np.abs(em - legacy)) < 1e-3


def test_grain_counts_only_required_when_alpha_differs_from_one(synthetic_batch):
    X, H, _ = synthetic_batch
    W = supervised_unmix(X[:1], H)
    assert W.shape == (1, 3)
    with pytest.raises(ValueError, match="n_grains"):
        supervised_unmix(X[:1], H, alpha=0.5)
    with pytest.raises(ValueError, match="n_grains"):
        supervised_objective(W, X[:1], H, alpha=0.5)
