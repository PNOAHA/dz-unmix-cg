# R2 C1 changes — v1.2.0

## Files changed by this task

| File | Changes |
|---|---|
| `dz_unmixing_experiment.py` | Neutral English module description; separate `ALPHA_DATA=0.5` and `ALPHA_EST=1.0`; revised estimator, public objective, diagnostics, benchmark defaults, labels, and output schema. |
| `bootstrap_ci.py` | Independent generation/estimator constants; KL-EM predictions; uniform supervised-minus-unsupervised differences and explicit output keys/notes; evaluation-partition wording. |
| `robustness_experiments.py` | Independent generation/estimator constants in ordinary and multimodal conditions; KL-EM defaults and matching metadata/labels. |
| `sensitivity_scan.py` | Separate generation and estimation arguments; retain seeds and grids; remove threshold decisions and automatic parameter selection; summarize variability across seeds. |
| `case_study_demo.py` | `ALPHA_EST=1.0` point estimates, output metadata, KL-EM labels, and renamed CLI example. Scenario mixture weights remain fixed. |
| `measured_samples_demo.py` | Separate `ALPHA_EST` and `ALPHA_POST` imported from the MCMC module; use each for its respective computation; update output metadata and labels. |
| `mcmc_validation.py` | `ALPHA_EST=1.0` for point estimates and `ALPHA_POST=1.0` for posterior sampling; document the alr Jacobian; update metadata and labels. |
| `dzunmix_cli.py` | Renamed full CLI implementation; English help and program name; KL-EM/evaluation-partition descriptions; remove metric threshold verdict; `test` runs pytest over `tests`. |
| the former grant-named CLI alias (removed in the release) | Tiny compatibility shim: visible `DeprecationWarning` on stderr at import/execution, and the same `main` as `dzunmix_cli`. |
| `README.md` | Rename CLI references; briefly identify R2 defaults, link this log, and distinguish historical R1 results. |
| `fig_paper_cg_figures_en.py` | Read new sensitivity `alpha_data` columns with fallback for historical `alpha` columns; label generation alpha; average actual recorded seeds; remove threshold lines and fixed threshold color limit. |
| `tests/test_estimator_r2.py` | New regression tests for all requested estimator and CLI-alias properties. |
| `tests/test_dz_unmixing.py` | Two legacy-comparison calls now explicitly pass `alpha=None`; each change has a comment explaining the changed default. |
| `CHANGES_R2_C1.md` | This change inventory and validation record. |

## Estimator behavior

- The public signature is `supervised_unmix(X, H, alpha=1.0, n_grains=None, n_iter=500, tol=1e-7, seed=0, return_info=False)`.
- The primary `alpha=1` path uses the row-normalized fixed-component KDE-KL EM update `W = normalize(c)`, where `c = W * ((Xp / (W @ Hp)) @ Hp.T)`. Grain count cancels, so `n_grains` is optional and no truncation is applied.
- Explicit `alpha=None` retains the legacy v1.0 ML arithmetic, initialization, convergence monitoring, and final normalization. Existing comparisons select it explicitly now that the default changed.
- For `alpha!=1`, grain counts remain required (scalar or one value per sample). The update remains `normalize(max(N*c + alpha - 1, 0))`. For `alpha>=1` this is the exact MAP-EM M-step; the nonnegativity assertion documents that truncation is inactive. The `alpha<1` update is unchanged.
- `alpha<1` is described as an optional truncated sparsifying heuristic: the full posterior is unbounded at simplex faces and has no finite MAP maximizer. Monotonicity applies only while support is fixed.
- `supervised_objective` returns one working objective per sample, normalizing X and H by their row sums. At `alpha=1` it returns the unscaled log likelihood; otherwise it includes the grain-count scale and prior. For `alpha<1` the prior sum includes only positive weights, so values may jump when support changes.
- `return_info=True` returns `(W, info)` with completed iteration count, an overall convergence flag, every-iteration per-sample objective trace, and the count of iterations in which any positive weight became exactly zero. Convergence is checked every 25 iterations in both modes, so enabling diagnostics does not change the returned weights; the default path evaluates the objective only at those checks.
- The main benchmark now uses `alpha_est=1.0` as primary and labels `alpha_est=0.5` as “truncated heuristic (supplementary)”. Output uses `alpha_data` and `alpha_est`, removes `threshold_met`, and uses evaluation-partition names/keys for supervised estimates. Only the unsupervised baseline fits training folds and retains CV wording. Holdout/evaluation helpers also default to the primary estimator and accept independent `alpha_data`.

## Analysis and CLI behavior

- Data-generation concentration, point-estimator concentration, and posterior-prior concentration are independent. Defaults are respectively 0.5, 1.0, and 1.0 where applicable. Fixed-weight case studies and measured ages have no Dirichlet generation parameter.
- The grain-level target retains `alpha * sum(log(w))`: Dirichlet(alpha) supplies `(alpha-1) * sum(log(w))` and the alr Jacobian supplies `sum(log(w))`.
- Every bootstrap difference is `metric(supervised) - metric(unsupervised)`. In particular, negative delta MAE favors supervised estimation. CI and p-value keys are `delta_top1_dom_sup_minus_unsup`, `delta_mae_sup_minus_unsup`, and `delta_r2_sup_minus_unsup`.
- Sensitivity uses `run_one(seed, alpha_data, bandwidth, alpha_est=1.0)`. Generation uses only `alpha_data`, estimation only `alpha_est`. The original seeds `[7, 13, 21, 42, 99]`, generation-alpha grid `[0.3, 0.5, 1.0]`, bandwidth grid `[8, 10, 12, 15, 20]`, and partition count are unchanged.
- Sensitivity CSV retains per-seed rows with distinct alpha fields. JSON adds `seed_summary`, and console/Markdown report means and population SD across seeds. Threshold flags, failure lists, and the automatic best-parameter recommendation are removed.
- Existing `map`, `map_pipeline`, and related sample-result keys in measured/MCMC outputs remain for consumer compatibility; their labels and estimator metadata now identify KL-EM.
- The CLI is `python dzunmix_cli.py <subcommand>`. The old filename forwards to it with a deprecation notice. `git mv` was attempted but `.git` is read-only in this workspace, preventing creation of `index.lock`; the filesystem rename and compatibility shim were completed without staging or committing.
- Existing CRLF line endings were preserved in edited original files. Unrelated Chinese comments were retained.

## Validation

Final command:

```text
python -m pytest -q tests
.....................................                                    [100%]
37 passed in 2.80s
```

The full suite included the concurrently supplied `tests/test_baselines.py`; no exclusions were necessary. This task did not create or edit `baselines.py`, `r2_rerun.py`, or `tests/test_baselines.py`, nor their output artifacts.

The regression tests cover nonnegative simplex rows and identical results with/without diagnostics for alpha 1, 0.5, and None; per-sample monotonicity at every recorded iteration for alpha 1; support-restricted monotonicity for alpha 0.5; absent-source convergence and exact heuristic truncation; zero-density regions without NaNs; agreement with converged legacy ML; grain-count requirements; and deprecated CLI imports.

Tiny checks also passed for the explicit objective formula, alpha>1 monotonicity, mocked benchmark output schema, bootstrap difference signs, small sensitivity/robustness calls, CLI help/alias forwarding, and MCMC log-target construction. A whitespace check passed with `git -c core.whitespace=cr-at-eol diff --check` to account for the original CRLF files.

No long benchmark, bootstrap, sensitivity, robustness, or MCMC main runs were executed. Existing result JSON/CSV/Markdown files and figure artifacts were not regenerated by this task; they remain historical R1 results. All changes are uncommitted.
