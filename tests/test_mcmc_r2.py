"""Fast checks for the R2 posterior target and chain diagnostics."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmc_validation import (
    ALPHA_POST,
    effective_sample_size,
    make_log_target,
    source_pdf_matrix,
    z_to_w,
)


def test_default_target_is_uniform_prior_grain_likelihood_with_alr_jacobian():
    ages = np.array([125.0, 310.0, 1850.0])
    z = np.array([-0.3, 0.5])
    weights = z_to_w(z)
    grain_loglikelihood = np.log(source_pdf_matrix(ages) @ weights).sum()
    log_jacobian = np.log(weights).sum()
    assert ALPHA_POST == 1.0
    assert make_log_target(ages)(z) == pytest.approx(grain_loglikelihood + log_jacobian)
    # An explicit alternative prior contributes its own Dirichlet exponent.
    assert make_log_target(ages, alpha=0.5)(z) == pytest.approx(
        grain_loglikelihood + 0.5 * log_jacobian
    )


@pytest.mark.parametrize("z", [[1e6, -1e6], [-1e6, 1e6], [-1e6, -1e6]])
def test_alr_inverse_handles_extreme_logits(z):
    weights = z_to_w(np.asarray(z))
    assert np.isfinite(weights).all()
    assert (weights >= 0).all()
    assert weights.sum() == pytest.approx(1.0)


def test_ess_detects_autocorrelation_and_chain_offsets():
    rng = np.random.default_rng(20261102)
    independent = rng.normal(size=(4, 4096, 2))
    total = independent.shape[0] * independent.shape[1]
    iid_ess = effective_sample_size(independent)
    assert np.all((iid_ess > 0.65 * total) & (iid_ess <= total))

    correlated = np.empty_like(independent)
    correlated[:, 0] = independent[:, 0]
    for step in range(1, independent.shape[1]):
        correlated[:, step] = 0.9 * correlated[:, step - 1] + np.sqrt(1 - 0.9**2) * independent[:, step]
    ar1_ess = effective_sample_size(correlated)
    # AR(1) rho=0.9 has integrated autocorrelation time approximately 19.
    assert np.all((ar1_ess > 0.02 * total) & (ar1_ess < 0.15 * total))
    assert np.all(ar1_ess < iid_ess)

    separated_chains = independent + 4 * (np.arange(4) - 1.5)[:, None, None]
    assert np.all(effective_sample_size(separated_chains) < ar1_ess)
    # Splitting also exposes a shift between halves of otherwise independent chains.
    shifted_halves = independent.copy()
    shifted_halves[:, independent.shape[1] // 2:] += 8
    assert np.all(effective_sample_size(shifted_halves) < ar1_ess)
