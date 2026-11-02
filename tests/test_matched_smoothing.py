"""Exact convolution checks for matching source and sample KDE smoothing."""

import numpy as np
import pytest
from scipy.stats import norm

from baselines import simplex_ls
from dz_unmixing_experiment import (
    DEFAULT_SOURCES, T_GRID, Source, build_source_endmembers, supervised_unmix,
)
from r2_rerun import build_matched_endmembers


@pytest.mark.parametrize("bandwidth", [8.0, 12.0, 20.0])
@pytest.mark.parametrize("noise_pct", [0.0, 0.05])
def test_matched_endmembers_integrate_to_one(bandwidth, noise_pct):
    """Finite-grid densities use the same unit-area convention as the KDE."""
    components = build_matched_endmembers(
        DEFAULT_SOURCES, bandwidth, T_GRID, noise_pct=noise_pct)
    assert components.shape == (len(DEFAULT_SOURCES), len(T_GRID))
    assert np.isfinite(components).all()
    assert (components >= 0).all()
    np.testing.assert_allclose(
        np.trapezoid(components, T_GRID, axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("noise_pct", [0.0, 0.05])
def test_matched_endmembers_have_expected_effective_sigma(noise_pct):
    """An independent Gaussian and its moments verify the variance formula."""
    sources = [Source("narrow", 800.0, 12.0, ""),
               Source("broad", 1100.0, 45.0, "")]
    grid = np.arange(0.0, 2000.1, 0.5)
    bandwidth = 30.0
    components = build_matched_endmembers(
        sources, bandwidth, grid, noise_pct=noise_pct)
    for source, density in zip(sources, components):
        effective_sigma = np.sqrt(source.sigma ** 2 + bandwidth ** 2
                                  + (noise_pct * source.mean_age) ** 2)
        expected = norm.pdf(grid, loc=source.mean_age, scale=effective_sigma)
        expected /= np.trapezoid(expected, grid)
        np.testing.assert_allclose(density, expected, rtol=1e-12, atol=1e-15)
        mean = np.trapezoid(grid * density, grid)
        variance = np.trapezoid((grid - mean) ** 2 * density, grid)
        np.testing.assert_allclose(mean, source.mean_age, atol=1e-10)
        np.testing.assert_allclose(np.sqrt(variance), effective_sigma, rtol=1e-10)


@pytest.fixture
def exact_convolved_mixtures():
    """Analytic infinite-sample KDE mixtures, independent of the builder.

    The overlapping peaks have different widths, so leaving their kernels
    unmatched changes the inferred weights. All peaks are far from the grid
    boundaries; trapezoid and row-sum normalisation thus have equal row mass.
    """
    sources = [Source("A", 800.0, 12.0, ""),
               Source("B", 850.0, 25.0, ""),
               Source("C", 920.0, 18.0, "")]
    grid = np.arange(500.0, 1200.1, 1.0)
    bandwidth = 30.0
    truth = np.array([[0.70, 0.20, 0.10], [0.15, 0.70, 0.15],
                      [0.10, 0.25, 0.65], [0.25, 0.25, 0.50],
                      [0.50, 0.40, 0.10]])
    convolution = np.array([
        norm.pdf(grid, loc=source.mean_age,
                 scale=np.sqrt(source.sigma ** 2 + bandwidth ** 2))
        for source in sources
    ])
    convolution /= np.trapezoid(convolution, grid, axis=1)[:, None]
    return sources, grid, bandwidth, truth, truth @ convolution


def test_kl_em_recovers_exact_convolved_mixtures(exact_convolved_mixtures):
    sources, grid, bandwidth, truth, samples = exact_convolved_mixtures
    matched = build_matched_endmembers(sources, bandwidth, grid)
    recovered = supervised_unmix(
        samples, matched, alpha=1.0, n_iter=1000, tol=1e-13)
    assert np.max(np.abs(recovered - truth)) < 1e-3

    analytic = build_source_endmembers(sources, grid)
    unmatched = supervised_unmix(
        samples, analytic, alpha=1.0, n_iter=1000, tol=1e-13)
    assert np.max(np.abs(unmatched - truth)) > 0.02


def test_simplex_ls_recovers_exact_convolved_mixtures(exact_convolved_mixtures):
    sources, grid, bandwidth, truth, samples = exact_convolved_mixtures
    matched = build_matched_endmembers(sources, bandwidth, grid)
    recovered = simplex_ls(samples, matched)
    assert np.max(np.abs(recovered - truth)) < 1e-6
