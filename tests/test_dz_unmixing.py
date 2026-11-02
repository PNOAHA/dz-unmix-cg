# -*- coding: utf-8 -*-
"""
Unit tests for core dz_unmixing_experiment operators.

Tested invariants:
  1. Endmembers peak near their source mean ages.
  2. supervised_unmix identifies pure-source samples.
  3. KDE curves have unit area.
  4. Perfect predictions have Top-1 accuracy = 1.0.
  5. Random predictions have accuracy near 1/3 for three classes.
"""

import os
import sys
import unittest

import numpy as np

# Allow tests to import modules from the repository root.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dz_unmixing_experiment import (
    DEFAULT_SOURCES, T_GRID,
    generate_sample, kde_density,
    build_source_endmembers, supervised_unmix,
    top1_accuracy, top1_accuracy_dominant,
    weights_mae, weights_r2,
)


class TestEndmembers(unittest.TestCase):
    def test_endmember_peaks_at_mean_age(self):
        """Each endmember should peak near its source mean_age."""
        H = build_source_endmembers()
        for i, src in enumerate(DEFAULT_SOURCES):
            j_max = int(np.argmax(H[i]))
            peak_age = T_GRID[j_max]
            self.assertAlmostEqual(peak_age, src.mean_age, delta=10,
                msg=f"S{i+1} peak {peak_age} Ma is far from source mean {src.mean_age} Ma")

    def test_endmember_unit_area(self):
        """Each endmember should have unit area."""
        H = build_source_endmembers()
        for i in range(H.shape[0]):
            area = np.trapezoid(H[i], T_GRID)
            self.assertAlmostEqual(area, 1.0, places=3,
                msg=f"S{i+1} endmember area {area:.4f} != 1.0")


class TestKDE(unittest.TestCase):
    def test_kde_unit_area(self):
        """KDE output should have unit area."""
        rng = np.random.default_rng(0)
        ages = rng.normal(loc=130, scale=15, size=200)
        d = kde_density(ages)
        area = np.trapezoid(d, T_GRID)
        self.assertAlmostEqual(area, 1.0, places=2)

    def test_kde_peak_near_input_mean(self):
        """The KDE peak should be near the mean of a unimodal input."""
        rng = np.random.default_rng(42)
        ages = rng.normal(loc=280, scale=30, size=300)
        d = kde_density(ages)
        peak_age = T_GRID[int(np.argmax(d))]
        self.assertAlmostEqual(peak_age, 280, delta=25)


class TestSupervisedUnmix(unittest.TestCase):
    def test_pure_source_identification(self):
        """Pure-source samples with one-hot weights should be identified correctly."""
        rng = np.random.default_rng(0)
        H = build_source_endmembers()
        for i in range(3):
            w_true = np.eye(3)[i]
            ages = generate_sample(w_true, rng=rng)
            X = np.array([kde_density(ages)])
            w_pred = supervised_unmix(X, H)
            self.assertEqual(int(np.argmax(w_pred[0])), i,
                msg=f"Pure S{i+1} sample predicted as S{int(np.argmax(w_pred[0]))+1}")
            self.assertGreater(w_pred[0, i], 0.85,
                msg=f"Pure S{i+1} sample dominant weight {w_pred[0,i]:.3f} should exceed 0.85")

    def test_weights_normalize_to_one(self):
        """Each row of supervised_unmix weights should sum to one."""
        rng = np.random.default_rng(7)
        H = build_source_endmembers()
        weights_true = np.array([[0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.33, 0.33, 0.34]])
        X = np.array([kde_density(generate_sample(w, rng=rng)) for w in weights_true])
        w_pred = supervised_unmix(X, H)
        for i in range(len(weights_true)):
            self.assertAlmostEqual(w_pred[i].sum(), 1.0, places=4)
            self.assertTrue(np.all(w_pred[i] >= 0))


class TestMAPEstimator(unittest.TestCase):
    """Invariants for the regularised estimator path (alpha is not None)."""

    def _make_batch(self, weights_true, seed=11):
        rng = np.random.default_rng(seed)
        ages_list = [generate_sample(np.asarray(w, float), rng=rng) for w in weights_true]
        X = np.array([kde_density(a) for a in ages_list])
        n_grains = np.array([len(a) for a in ages_list])
        return X, n_grains

    def test_alpha1_matches_ml(self):
        """At alpha=1 the prior vanishes; the two paths should agree."""
        H = build_source_endmembers()
        weights_true = [[0.6, 0.3, 0.1], [0.2, 0.2, 0.6], [0.45, 0.45, 0.10]]
        X, n_grains = self._make_batch(weights_true)
        # R2 defaults to alpha=1; select None explicitly to retain the legacy ML comparison.
        w_ml = supervised_unmix(X, H, alpha=None)
        w_map1 = supervised_unmix(X, H, alpha=1.0, n_grains=n_grains, n_iter=2000)
        self.assertLess(float(np.max(np.abs(w_ml - w_map1))), 5e-3,
            msg=f"alpha=1 and legacy ML maximum difference {np.max(np.abs(w_ml - w_map1)):.4f} is too large")

    def test_prior_washout_large_n(self):
        """Increasing n_grains reduces the alpha=0.5 prior effect toward ML."""
        H = build_source_endmembers()
        weights_true = [[0.6, 0.3, 0.1], [0.1, 0.7, 0.2]]
        X, n_grains = self._make_batch(weights_true, seed=23)
        # R2 defaults to alpha=1; this washout check still compares against legacy ML.
        w_ml = supervised_unmix(X, H, alpha=None)
        w_map_bign = supervised_unmix(X, H, alpha=0.5,
                                      n_grains=n_grains * 1000, n_iter=2000)
        self.assertLess(float(np.max(np.abs(w_ml - w_map_bign))), 5e-3)

    def test_sparsity_on_pure_source(self):
        """For alpha<1, the heuristic should identify pure sources with sparse weights."""
        H = build_source_endmembers()
        rng = np.random.default_rng(5)
        for i in range(3):
            ages = generate_sample(np.eye(3)[i], rng=rng)
            X = np.array([kde_density(ages)])
            w = supervised_unmix(X, H, alpha=0.5, n_grains=len(ages))[0]
            self.assertEqual(int(np.argmax(w)), i)
            self.assertGreater(w[i], 0.9)

    def test_map_requires_n_grains(self):
        """Using alpha=0.5 without n_grains should raise an explicit error."""
        H = build_source_endmembers()
        X = np.array([kde_density(generate_sample(np.array([0.5, 0.3, 0.2]),
                                  rng=np.random.default_rng(1)))])
        with self.assertRaises(ValueError):
            supervised_unmix(X, H, alpha=0.5)

    def test_map_rows_on_simplex(self):
        """Regularised weights should be nonnegative and sum to one."""
        H = build_source_endmembers()
        weights_true = [[0.4, 0.4, 0.2], [0.05, 0.05, 0.9]]
        X, n_grains = self._make_batch(weights_true, seed=31)
        W = supervised_unmix(X, H, alpha=0.5, n_grains=n_grains)
        self.assertTrue(np.all(W >= 0))
        np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-6)


class TestMetrics(unittest.TestCase):
    def test_top1_perfect_prediction(self):
        """Perfect predictions should have top1_accuracy = 1.0."""
        true_w = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.3, 0.5]])
        pred_w = true_w.copy()
        self.assertEqual(top1_accuracy(true_w, pred_w), 1.0)

    def test_top1_random_baseline(self):
        """Uniform random predictions for three classes should score near 1/3."""
        rng = np.random.default_rng(0)
        n = 3000
        true_w = rng.dirichlet([0.5, 0.5, 0.5], size=n)
        pred_w = rng.dirichlet([1.0, 1.0, 1.0], size=n)
        acc = top1_accuracy(true_w, pred_w)
        self.assertAlmostEqual(acc, 1/3, delta=0.05)

    def test_top1_dominant_filters_near_uniform(self):
        """The dominant subset filters samples with less distinct dominant weights."""
        rng = np.random.default_rng(0)
        n = 1000
        true_w = rng.dirichlet([1.0, 1.0, 1.0], size=n)
        pred_w = true_w + rng.normal(0, 0.02, true_w.shape)
        all_acc = top1_accuracy(true_w, pred_w)
        dom_acc = top1_accuracy_dominant(true_w, pred_w, thresh=0.5)
        # This dominant subset should be at least as accurate for these inputs.
        self.assertGreaterEqual(dom_acc, all_acc - 1e-6)

    def test_mae_zero_for_perfect(self):
        """Perfect predictions should have MAE = 0."""
        true_w = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
        self.assertAlmostEqual(weights_mae(true_w, true_w), 0.0, places=6)

    def test_r2_one_for_perfect(self):
        """Perfect predictions should have R² = 1."""
        true_w = np.array([[0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.33, 0.33, 0.34]])
        self.assertAlmostEqual(weights_r2(true_w, true_w), 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestAnalysisGrid(unittest.TestCase):
    """Regression tests: the analysis grid must cover all data."""

    def test_grid_extends_beyond_default_when_needed(self):
        from dz_unmixing_experiment import analysis_grid, T_GRID
        ages = np.array([100.0, 1900.0, 2928.0])
        grid = analysis_grid(ages)
        self.assertGreater(grid[-1], T_GRID[-1])
        self.assertGreaterEqual(grid[-1], ages.max())

    def test_grid_unchanged_when_data_fit(self):
        from dz_unmixing_experiment import analysis_grid, T_GRID
        ages = np.array([130.0, 280.0, 1900.0])
        self.assertIs(analysis_grid(ages), T_GRID)

    def test_out_of_grid_grains_shift_the_point_estimate(self):
        """Truncating the age grid shifts point estimates."""
        from dz_unmixing_experiment import (
            analysis_grid, build_source_endmembers, kde_density,
            supervised_unmix, T_GRID)
        rng = np.random.default_rng(3)
        ages = np.concatenate([rng.normal(280, 30, 200),
                               rng.normal(2700, 60, 40)])   # 40 grains beyond the default grid
        w_trunc = supervised_unmix(
            kde_density(ages).reshape(1, -1), build_source_endmembers(),
            alpha=0.5, n_grains=len(ages))[0]
        g = analysis_grid(ages)
        w_full = supervised_unmix(
            kde_density(ages, t_grid=g).reshape(1, -1),
            build_source_endmembers(t_grid=g), alpha=0.5, n_grains=len(ages))[0]
        self.assertGreater(w_full[2], w_trunc[2] + 0.02)     # Truncation reduces the old-source weight.
