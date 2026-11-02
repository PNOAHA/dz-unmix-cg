# R2 comment 2: additional baselines and rerun protocol

Created files only:

- `baselines.py`: simplex-constrained least squares and cached detritalMixer fits.
- `tests/test_baselines.py`: eight baseline correctness/equivalence regression tests.
- `r2_rerun.py`: deterministic main, Table 2, decoupled-prior, and combined-difficulty runners.
- `CHANGES_R2_C2.md`: this implementation and validation record.

No existing source files were edited by this work. The requested quick run also
created `r2_results/{main,table2,decoupled,difficulty}.json` and
`r2_results/SUMMARY.md`. Existing files are being revised independently by another
agent; the full-suite test count below includes those concurrent additions.

## Numerical and experimental choices

**Simplex least squares.** Both X and H are normalised by row sums. For up to ten
sources, every nonempty active face is considered, its equality-constrained
quadratic is solved by a small KKT pseudoinverse, and the best feasible candidate
is selected. Samples are processed together. This solves the simplex QP, including
boundary solutions. The final cleanup removes floating-point constraint residuals;
it is not NNLS followed by renormalisation. Above ten sources, the fallback is
SLSQP with an analytic gradient and `ftol=1e-13`.

**detritalMixer.** Installed version: **1.4.14**, exposed as
`baselines.DETRITALPY_VERSION` and recorded in the JSON. The wrapper obtains the
library's distribution and comparison functions and retains its `mix_parents`,
uniform initialisation, bounds, equality constraint, reciprocal objective for
maximised metrics, default tolerance, and SLSQP iteration limit. Parent
distributions are constructed once per wrapper call; child distributions are
constructed in one separate batch. KDE metrics with fixed bandwidth and Dmax
ignore age uncertainties in the library's lookup closures, so exactly zero errors
are accepted. Other errors are `fraction * age`; PDP metrics use a 1e-6 Ma floor.
Feasible results with unsuccessful solver status are retained as in the reference,
with a RuntimeWarning and recorded diagnostics; infeasible failures raise.

The library's numeric-bandwidth KDE uses its own FFT implementation; the repo KDE
uses direct Gaussian sums. Both are used unchanged. The `r2-kde` fitting objective
is squared Pearson correlation of age distributions. Evaluation R2 is
`bootstrap_ci.r2_vw`, equivalent to `weights_r2`: variance-weighted multioutput
weight R2. These are distinct quantities.

**Fairness.** In main, detritalMixer receives independent 5,000-grain parent samples
from DEFAULT_SOURCES, with seed 2026 and no extra measurement noise: near-oracle
parents. KL_EM, TRUNC05 and SIMPLEX_LS use the repo's analytic Gaussian endmembers.
This explicitly retains the requested main protocol, rather than treating finite
parent sampling as identical to analytic endmembers. In difficulty, all fitted
methods use the same independent 100-grain source libraries: repo KDEs form H and
the exact same age arrays are passed to detritalMixer. Parent grains are never
shared with mixed samples. Each seed has a separate parent stream,
`SeedSequence([2026, seed])`. Mixtures retain `generate_sample`'s default 5%
multiplicative Gaussian age noise and clipping; each mixture has exactly 30 grains.
The five source means, common sigma, seeds and sample counts match the requested
single pre-registered combined condition. Unsupervised NMF is skipped there.

**R1 reproduction.** Main uses KFold(5, shuffle=True, random_state=42), NMF fitting
only on training folds, NMF seeds 43–47, the repo's alignment, and held-out
predictions. Current supervised estimators reset seed 0 per held-out fold. The
historical headline additionally uses a frozen alpha=.5 R1 routine because the
concurrently revised estimator changes the convergence objective at zero weights.
This preserves historical computation without modifying the existing estimator.
The historical MAP label is retained only to identify the archived result; the
alpha<1 procedure is described as a truncated heuristic. JSON includes all four
metrics for archived and reproduced R1 values side by side, as well as current
fold summaries and pooled OOF metrics. Historical fold SD uses ddof=0.

**Sensitivity and inference.** Table 2 generates ages only once per (seed,
alpha_data) and reuses them across all five bandwidths, with analytic H unchanged
as in R1. It includes both KL_EM and inexpensive SIMPLEX_LS. Seed summaries use
sample SD (ddof=1) and retain raw values. Decoupled runs use the same data and seed
0 for every alpha_est; the repo's Dirichlet initialisation depends on alpha_est,
so equal random seeds do not imply identical initial weights. Truncation means
any exactly zero final weight; zeros are absorbing under the update. Paired
seed differences are metric(alpha_est) minus metric(alpha_est=1), with t-statistics
and degrees of freedom; zero-variance t-statistics are explicitly undefined.

Main and difficulty use B=10,000 paired sample bootstrap draws with seed 42 in
full mode. Every comparison shares the same draws, and dominant denominators and
R2 centering are recomputed for each draw. Delta is always KL_EM minus the other
method: negative MAE and positive accuracy/R2 favor KL_EM. Runtime is measured
wall time, not a per-sample statistic, and is not bootstrapped. Difficulty pools
samples across seeds as requested, rather than using a seed-cluster bootstrap.
Runtime scope and dominant n/N are recorded. Undefined statistics use JSON null.

Independent seed jobs use up to five processes (three for difficulty), with one
BLAS thread each. Numerical results have fixed seeds; wall-clock timings naturally
vary. Quick mode uses one process, B=100, main n=30, Table 2 and decoupled n=12 with
seeds 7/13, and difficulty 12 mixtures per seed for all three seeds. All results
are labelled QUICK and must not be used as full research estimates. Source hashes
are captured at import, with a flag if the estimator changes on disk during a run.

## Equivalence, speed and validation

Five independent main-like children with 5,000-grain parents were checked against
`find_best_fit_parent_mixture`. Maximum absolute weight differences were **0.0**
for both `r2-kde` and `dmax`, below the required 1e-3. The quick script independently
repeats this five-child check and records the same zero differences in main.json.
Tests separately check three children per metric and verify parent distributions
are constructed only once. The frozen historical alpha=.5 helper was also compared
against `git show HEAD:dz_unmixing_experiment.py` on 30 smoke samples: bitwise equal,
maximum difference **0.0**.

A 1,000-sample, five-source, 491-bin simplex benchmark took **0.0643 seconds**;
maximum noise-free weight error was **1.22e-15**. Five-child detritalMixer timings
were 0.136 s for r2-kde and 0.0422 s for dmax, including first-call overhead.
Conservative multiplication by 200 estimates **27.2 s** and **8.44 s** for 1,000
children, comfortably inside six minutes per metric. These are small-batch
extrapolations, not full-run measurements.

Executed smoke command:

```text
python r2_rerun.py --quick --part all
main:       1.771 s
table2:     0.444 s
decoupled:  0.037 s
difficulty: 0.786 s
Total wall time: 3.059 s
```

The timer covers the runner after imports. The process completed in a few seconds,
well below three minutes. Matplotlib reported its expected non-writable home-cache
fallback to /tmp; this did not affect completion. The earlier smoke pass also
checked strict JSON and all 100-draw bootstrap intervals against direct paired
resampling (agreement within 1e-12). Saved-output checks confirmed complete disjoint
held-out coverage, all Table 2 cells/raw seed records, zero alpha=1 self-differences,
and 100 independent parent ages per source in difficulty.

Pytest output:

```text
python -m pytest -q tests/test_baselines.py
8 passed in 2.85s

python -m pytest -q
38 passed in 2.80s
```

Estimated full `--part all` runtime on eight cores: **3–8 minutes**, allowing for
larger NMF fits, B=10,000 bootstrap draws, and concurrent seed jobs. This estimate
is based on smoke and small-batch baseline timings and is not a measured full-run
time. **The full non-quick experiment was not run.**
