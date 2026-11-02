# R2 phase 3e: fixes from the independent audit

1. **NMF coefficient-to-fraction conversion (correctness fix).**
   `dz_unmixing_experiment.predict_weights` previously row-normalized raw
   `nmf.transform` coefficients. NMF factors are defined only up to reciprocal
   rescaling (W D, D^-1 H), so those rows were not mixture fractions. Each
   coefficient is now multiplied by its learned component mass
   (`components_.sum(axis=1)`) before normalization. Regression test:
   `tests/test_baselines.py::test_nmf_predict_weights_invariant_to_factor_rescaling`.
   Effect (main benchmark, pooled): UNSUP_NMF MAE 0.0466 -> 0.0218,
   R2 0.9549 -> 0.9899, Top1_dom 0.9497 -> 0.9874; difficulty condition
   MAE 0.0596 -> 0.0581. All KL_EM, LS and detritalMixer values are unchanged.
   Rerun: `dz_unmixing_experiment.py`, `bootstrap_ci.py`,
   `r2_rerun.py --part main|difficulty|matched`, `fig_r2_baselines.py`.
2. `r2_rerun.py` now reads the R1 headline values from
   `archive/R1_v1.1.5_dz_unmixing_results.json` (unmodified v1.1.5 file; not
   distributed in the public release, available from the author on request)
   instead of the regenerated root-level JSON.
3. `fig4_workflow.py`: removed the endmember-refinement feedback loop (not
   implemented), source row labelled as fixed sources, KL target written as
   `w H~`, grain-level MCMC shown as a separate analysis.
4. Subscription-derived Erlian per-grain extract removed from the tracked tree
   (`case_study_data/measured/Erlian_Yu2025_composite.csv`). `measured_samples_demo.py`
   now requires the locally rebuilt, git-ignored `case_study_data/measured/local/`
   extract and raises an instructive error otherwise; the extraction test and the
   CLI listing point to the local path. Ages in the local extract are identical
   (231 values); `measured_samples_results.json` is unchanged on rerun.
   NOTE: the file remains in earlier git history; the public release must be
   built from a history that excludes it (e.g. a fresh squashed export).

# R2 phase 4 (figure and metadata fixes)
5. Figs. 8, 10–12 and Fig. 1: S1 labelled "magmatic belt" (Great Xing'an Range) instead of "arc";
   Fig. 8 basin legend "Cretaceous basins (tectonic setting debated)"; Fig. 8 kinematic legend overlap fixed.
   Case-study interpretation strings updated accordingly (numbers unchanged).
6. Fig. 1 (fig3_forward_model.py): header text no longer clipped.
7. Fig. 2 (fig2_framework.py): grain-level likelihood and MCMC drawn as a separate (dashed) analysis;
   box text overflow fixed.
8. Fig. 11 (mcmc_validation.py): panel titles wrap the grain count; source tick labels on two lines.
9. measured_samples_results.json: `rhat_max` is now the maximum over log-ratio coordinates and
   weights (as reported in Table 6); `rhat_z_max` and `rhat_weights_max` added. Other values unchanged.
