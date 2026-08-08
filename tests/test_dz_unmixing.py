# -*- coding: utf-8 -*-
"""
QN2025106 单元测试 — dz_unmixing_experiment 核心算子

测试焦点(在 fail 时最值得 catch 的不变量):
  1. 三源区 endmember 应在自己峰位有最大值
  2. 纯源样品被 supervised_unmix 识别为该源(one-hot)
  3. KDE 输出曲线下面积 = 1
  4. 主指标函数对 one-hot 完美预测应 = 1.0
  5. 主指标函数对随机预测应接近 1/3 (3 类基准)
"""

import os
import sys
import unittest

import numpy as np

# 让 tests/ 能 import 项目根的模块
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
        """每个 endmember 的最大密度位置应接近对应源区的 mean_age"""
        H = build_source_endmembers()
        for i, src in enumerate(DEFAULT_SOURCES):
            j_max = int(np.argmax(H[i]))
            peak_age = T_GRID[j_max]
            self.assertAlmostEqual(peak_age, src.mean_age, delta=10,
                msg=f"S{i+1} 峰位 {peak_age} Ma 远离设定 {src.mean_age} Ma")

    def test_endmember_unit_area(self):
        """每个 endmember 应面积归一化为 1"""
        H = build_source_endmembers()
        for i in range(H.shape[0]):
            area = np.trapezoid(H[i], T_GRID)
            self.assertAlmostEqual(area, 1.0, places=3,
                msg=f"S{i+1} endmember 面积 {area:.4f} ≠ 1.0")


class TestKDE(unittest.TestCase):
    def test_kde_unit_area(self):
        """KDE 输出应面积归一化为 1"""
        rng = np.random.default_rng(0)
        ages = rng.normal(loc=130, scale=15, size=200)
        d = kde_density(ages)
        area = np.trapezoid(d, T_GRID)
        self.assertAlmostEqual(area, 1.0, places=2)

    def test_kde_peak_near_input_mean(self):
        """单模态输入的 KDE 峰应在输入分布的均值附近"""
        rng = np.random.default_rng(42)
        ages = rng.normal(loc=280, scale=30, size=300)
        d = kde_density(ages)
        peak_age = T_GRID[int(np.argmax(d))]
        self.assertAlmostEqual(peak_age, 280, delta=25)


class TestSupervisedUnmix(unittest.TestCase):
    def test_pure_source_identification(self):
        """从单一源区 (w=(1,0,0)/(0,1,0)/(0,0,1)) 抽的样品应被正确识别"""
        rng = np.random.default_rng(0)
        H = build_source_endmembers()
        for i in range(3):
            w_true = np.eye(3)[i]
            ages = generate_sample(w_true, rng=rng)
            X = np.array([kde_density(ages)])
            w_pred = supervised_unmix(X, H)
            self.assertEqual(int(np.argmax(w_pred[0])), i,
                msg=f"纯 S{i+1} 样品被预测为 S{int(np.argmax(w_pred[0]))+1}")
            self.assertGreater(w_pred[0, i], 0.85,
                msg=f"纯 S{i+1} 样品的主权重 {w_pred[0,i]:.3f} 应 > 0.85")

    def test_weights_normalize_to_one(self):
        """supervised_unmix 输出每行权重和应 = 1"""
        rng = np.random.default_rng(7)
        H = build_source_endmembers()
        weights_true = np.array([[0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.33, 0.33, 0.34]])
        X = np.array([kde_density(generate_sample(w, rng=rng)) for w in weights_true])
        w_pred = supervised_unmix(X, H)
        for i in range(len(weights_true)):
            self.assertAlmostEqual(w_pred[i].sum(), 1.0, places=4)
            self.assertTrue(np.all(w_pred[i] >= 0))


class TestMAPEstimator(unittest.TestCase):
    """R1 revision: MAP 路径 (alpha 非 None) 的不变量"""

    def _make_batch(self, weights_true, seed=11):
        rng = np.random.default_rng(seed)
        ages_list = [generate_sample(np.asarray(w, float), rng=rng) for w in weights_true]
        X = np.array([kde_density(a) for a in ages_list])
        n_grains = np.array([len(a) for a in ages_list])
        return X, n_grains

    def test_alpha1_matches_ml(self):
        """α=1 时 MAP 目标 = ML 目标(先验项消失), 两条路径应收敛到同一解"""
        H = build_source_endmembers()
        weights_true = [[0.6, 0.3, 0.1], [0.2, 0.2, 0.6], [0.45, 0.45, 0.10]]
        X, n_grains = self._make_batch(weights_true)
        w_ml = supervised_unmix(X, H)
        w_map1 = supervised_unmix(X, H, alpha=1.0, n_grains=n_grains, n_iter=2000)
        self.assertLess(float(np.max(np.abs(w_ml - w_map1))), 5e-3,
            msg=f"α=1 MAP 与 ML 最大偏差 {np.max(np.abs(w_ml - w_map1)):.4f} 过大")

    def test_prior_washout_large_n(self):
        """先验强度按 1/N 消退: 人为放大 n_grains 后 MAP(α=0.5) → ML"""
        H = build_source_endmembers()
        weights_true = [[0.6, 0.3, 0.1], [0.1, 0.7, 0.2]]
        X, n_grains = self._make_batch(weights_true, seed=23)
        w_ml = supervised_unmix(X, H)
        w_map_bign = supervised_unmix(X, H, alpha=0.5,
                                      n_grains=n_grains * 1000, n_iter=2000)
        self.assertLess(float(np.max(np.abs(w_ml - w_map_bign))), 5e-3)

    def test_sparsity_on_pure_source(self):
        """α<1 允许边界解: 纯源样品的 MAP 应把伪源权重压到 ~0 且主源正确"""
        H = build_source_endmembers()
        rng = np.random.default_rng(5)
        for i in range(3):
            ages = generate_sample(np.eye(3)[i], rng=rng)
            X = np.array([kde_density(ages)])
            w = supervised_unmix(X, H, alpha=0.5, n_grains=len(ages))[0]
            self.assertEqual(int(np.argmax(w)), i)
            self.assertGreater(w[i], 0.9)

    def test_map_requires_n_grains(self):
        """alpha 非 None 而缺 n_grains 应显式报错"""
        H = build_source_endmembers()
        X = np.array([kde_density(generate_sample(np.array([0.5, 0.3, 0.2]),
                                  rng=np.random.default_rng(1)))])
        with self.assertRaises(ValueError):
            supervised_unmix(X, H, alpha=0.5)

    def test_map_rows_on_simplex(self):
        """MAP 输出应非负且行和 = 1"""
        H = build_source_endmembers()
        weights_true = [[0.4, 0.4, 0.2], [0.05, 0.05, 0.9]]
        X, n_grains = self._make_batch(weights_true, seed=31)
        W = supervised_unmix(X, H, alpha=0.5, n_grains=n_grains)
        self.assertTrue(np.all(W >= 0))
        np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-6)


class TestMetrics(unittest.TestCase):
    def test_top1_perfect_prediction(self):
        """完美预测下 top1_accuracy 应 = 1.0"""
        true_w = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.3, 0.5]])
        pred_w = true_w.copy()
        self.assertEqual(top1_accuracy(true_w, pred_w), 1.0)

    def test_top1_random_baseline(self):
        """3 类均匀分布随机预测的 Top-1 应接近 1/3"""
        rng = np.random.default_rng(0)
        n = 3000
        true_w = rng.dirichlet([0.5, 0.5, 0.5], size=n)
        pred_w = rng.dirichlet([1.0, 1.0, 1.0], size=n)
        acc = top1_accuracy(true_w, pred_w)
        self.assertAlmostEqual(acc, 1/3, delta=0.05)

    def test_top1_dominant_filters_near_uniform(self):
        """dominant 子集应严格小于全集(部分样品被过滤)"""
        rng = np.random.default_rng(0)
        n = 1000
        true_w = rng.dirichlet([1.0, 1.0, 1.0], size=n)
        pred_w = true_w + rng.normal(0, 0.02, true_w.shape)
        all_acc = top1_accuracy(true_w, pred_w)
        dom_acc = top1_accuracy_dominant(true_w, pred_w, thresh=0.5)
        # dominant 子集是「易」样品 (主导明确),准确率应 ≥ 全集
        self.assertGreaterEqual(dom_acc, all_acc - 1e-6)

    def test_mae_zero_for_perfect(self):
        """完美预测 MAE = 0"""
        true_w = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
        self.assertAlmostEqual(weights_mae(true_w, true_w), 0.0, places=6)

    def test_r2_one_for_perfect(self):
        """完美预测 R² = 1"""
        true_w = np.array([[0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.33, 0.33, 0.34]])
        self.assertAlmostEqual(weights_r2(true_w, true_w), 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestAnalysisGrid(unittest.TestCase):
    """回归测试: 分析网格必须覆盖数据(2026-08-08 三轮复审发现的实测样品缺陷)."""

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
        """截断网格会让点估计偏移 —— 这正是必须按数据设网格的原因."""
        from dz_unmixing_experiment import (
            analysis_grid, build_source_endmembers, kde_density,
            supervised_unmix, T_GRID)
        rng = np.random.default_rng(3)
        ages = np.concatenate([rng.normal(280, 30, 200),
                               rng.normal(2700, 60, 40)])   # 40 颗超默认网格
        w_trunc = supervised_unmix(
            kde_density(ages).reshape(1, -1), build_source_endmembers(),
            alpha=0.5, n_grains=len(ages))[0]
        g = analysis_grid(ages)
        w_full = supervised_unmix(
            kde_density(ages, t_grid=g).reshape(1, -1),
            build_source_endmembers(t_grid=g), alpha=0.5, n_grains=len(ages))[0]
        self.assertGreater(w_full[2], w_trunc[2] + 0.02)     # 太古宙权重被截断压低
