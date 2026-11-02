"""Numerical and reference-equivalence checks for the R2 baselines."""

import numpy as np
import pytest
from scipy.optimize import minimize

from baselines import detritalmixer_unmix, simplex_ls


@pytest.mark.parametrize("n_sources", [3, 5])
def test_simplex_ls_exact_mixtures_and_boundaries(n_sources):
    """Recover interior mixtures and faces, including zero source weights."""
    rng = np.random.default_rng(731 + n_sources)
    H = rng.gamma(0.7, 1.0, size=(n_sources, 73))
    H /= H.sum(axis=1, keepdims=True)
    interior = rng.dirichlet(np.ones(n_sources), size=25)
    boundary = rng.dirichlet(np.ones(n_sources - 1), size=10)
    boundary = np.column_stack([boundary, np.zeros(len(boundary))])
    truth = np.vstack([interior, boundary, np.eye(n_sources)])
    result = simplex_ls(truth @ H, H)
    assert result.shape == truth.shape
    assert np.min(result) >= 0
    np.testing.assert_allclose(result.sum(axis=1), 1.0, atol=1e-12)
    assert np.max(np.abs(result - truth)) < 1e-6
    assert np.max(result[len(interior):len(interior) + len(boundary), -1]) < 1e-8


def test_simplex_ls_normalises_each_input_row():
    """Input mass cannot change probability-mixture estimates."""
    rng = np.random.default_rng(67)
    H = rng.gamma(0.8, 1.0, size=(5, 51))
    H /= H.sum(axis=1, keepdims=True)
    truth = rng.dirichlet(np.ones(5), size=15)
    X = truth @ H
    result = simplex_ls(X * rng.uniform(0.1, 20, (15, 1)),
                        H * rng.uniform(0.1, 20, (5, 1)))
    np.testing.assert_allclose(result, truth, atol=1e-6)


@pytest.mark.parametrize("n_sources", [3, 5])
def test_simplex_ls_matches_independent_constrained_optimisation(n_sources):
    """The chosen active face reaches the independently solved QP minimum."""
    rng = np.random.default_rng(911 + n_sources)
    H = rng.gamma(0.6, 1, (n_sources, 39))
    H /= H.sum(axis=1, keepdims=True)
    X = rng.gamma(0.6, 1, (7, 39))
    X /= X.sum(axis=1, keepdims=True)
    result = simplex_ls(X, H)
    for x, weights in zip(X, result):
        objective = lambda w: np.sum((w @ H - x) ** 2)
        reference = minimize(
            objective, np.full(n_sources, 1 / n_sources), method="SLSQP",
            jac=lambda w: 2 * (w @ H - x) @ H.T,
            bounds=[(0, 1)] * n_sources,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                         "jac": lambda w: np.ones(n_sources)},
            options={"ftol": 1e-13, "maxiter": 1000},
        )
        assert reference.success
        assert objective(weights) <= reference.fun + 1e-11
        np.testing.assert_allclose(weights, reference.x, atol=1e-5)


@pytest.mark.parametrize("metric", ["r2-kde", "dmax"])
def test_detritalmixer_cached_path_matches_official(metric):
    """Cached parents preserve the official result for three children."""
    dm = pytest.importorskip("detritalpy.detritalMixer")
    rng = np.random.default_rng(2026)
    parents = [rng.normal(mu, sigma, 200)
               for mu, sigma in [(130, 15), (280, 30), (1900, 100)]]
    children = []
    for weights in ([0.7, 0.2, 0.1], [0.2, 0.65, 0.15], [0.1, 0.3, 0.6]):
        counts = rng.multinomial(120, weights)
        children.append(np.concatenate([rng.choice(a, n) for a, n in zip(parents, counts)]))
    distribution, comparison, small = dm.lookup_functions_for_metric(
        metric, x1=50, x2=2500, xdif=5, bw=12)
    reference = np.stack([
        dm.find_best_fit_parent_mixture(
            parents, [np.zeros_like(a) for a in parents], child,
            np.zeros_like(child), distribution, comparison, small)[0]
        for child in children
    ])
    result = detritalmixer_unmix(children, parents, metric=metric, bw=12)
    assert np.max(np.abs(result - reference)) < 1e-3
    assert np.min(result) >= -1e-12
    np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-10)


def test_detritalmixer_preserves_feasible_failed_fit_and_caches_parents(monkeypatch):
    """Reference-compatible solver failures remain visible without refitting KDEs."""
    from types import SimpleNamespace
    import baselines

    dm = pytest.importorskip("detritalpy.detritalMixer")
    original_lookup = dm.lookup_functions_for_metric
    distribution_batch_sizes = []

    def lookup(*args, **kwargs):
        distribution, comparison, small = original_lookup(*args, **kwargs)

        def counted_distribution(ages, errors):
            distribution_batch_sizes.append(len(ages))
            return distribution(ages, errors)

        return counted_distribution, comparison, small

    expected = np.array([0.2, 0.3, 0.5])
    monkeypatch.setattr(dm, "lookup_functions_for_metric", lookup)
    monkeypatch.setattr(baselines, "minimize", lambda *args, **kwargs:
                        SimpleNamespace(x=expected.copy(), success=False, status=8,
                                        message="Positive directional derivative"))
    parents = [np.linspace(mu - 10, mu + 10, 30) for mu in (130, 280, 1900)]
    children = [parents[0], parents[1]]
    with pytest.warns(RuntimeWarning, match="using feasible weights") as caught:
        result = detritalmixer_unmix(children, parents)
    np.testing.assert_array_equal(result, np.tile(expected, (2, 1)))
    assert len(caught) == 2
    assert distribution_batch_sizes == [3, 2]
    diagnostics = detritalmixer_unmix.last_diagnostics
    assert diagnostics["n_children"] == 2
    assert diagnostics["metric"] == "r2-kde"
    assert diagnostics["detritalpy_version"] == baselines.DETRITALPY_VERSION
    assert diagnostics["non_successful_feasible_fits"] == [
        {"child": i, "status": 8, "message": "Positive directional derivative"}
        for i in range(2)
    ]


def test_nmf_predict_weights_invariant_to_factor_rescaling():
    """Mixture fractions from NMF must not depend on the W/H scale split."""
    import copy
    import numpy as np
    from dz_unmixing_experiment import predict_weights

    rng = np.random.default_rng(0)
    H = rng.random((3, 40)); H /= H.sum(axis=1, keepdims=True)
    W = rng.dirichlet(np.ones(3), size=60)
    X = W @ H
    from dz_unmixing_experiment import fit_nmf
    nmf = fit_nmf(X, n_components=3, seed=0)
    base = predict_weights(X[:10], nmf)
    scaled = copy.deepcopy(nmf)
    D = np.array([0.5, 2.0, 7.0])
    scaled.components_ = nmf.components_ * D[:, None]
    np.testing.assert_allclose(predict_weights(X[:10], scaled), base, atol=1e-4)
    # the masses of the reconstruction, not raw coefficients, define fractions
    Wt = nmf.transform(X[:10]) * nmf.components_.sum(axis=1)[None, :]
    np.testing.assert_allclose(base, Wt / Wt.sum(axis=1, keepdims=True))
