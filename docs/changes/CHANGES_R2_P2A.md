# R2 phase 2A — measured traceability and illustration scripts

Date: 2026-11-02 (Asia/Shanghai). Verified facts were read from
`../audit/E5_AUDIT.md` before edits. Private source documents remain outside the
repository. The concurrently owned `r2_rerun.py`, `baselines.py`,
`fig_paper_cg_figures_en.py`, `fig1_NEAsia_basemap.py`, and `fig_r2_*.py` were not
edited by this task.

## Files and behavior

- `tools/extract_songliao_onedz.py`: selects exactly SL0929–SL0932 in OneDZ row
  order, uses t68 below 1000 Ma and t76 otherwise, and applies the documented
  10% discordance rule. Current OneDZ lacks t75, so an explicit `--esm` supplies
  QC ages only; every spot's integer t68/t76 and order are checked against
  OneDZ. Without t75 or `--esm`, extraction fails clearly instead of using
  OneDZ's unsuitable `disc_pct`. If a future OneDZ has complete `age_207_235`,
  extraction can use OneDZ alone. Output ages come exclusively from OneDZ.
- `case_study_data/measured/Songliao_Li2012_OneDZ_disc10.csv`: rebuilt 236-grain
  composite, with per-sample formations and coordinates, both source and
  compiler DOIs, CC-BY compilation attribution, explicit QC, counts, script,
  and extraction date. The old 306-grain Songliao CSV remains in place but is
  no longer the measured demo input.
- `case_study_data/measured/measured_metadata.csv`: nine rows (four Songliao,
  five Erlian), including analysed/retained counts, rules, provenance, and
  licenses. Erlian coordinates and individual formation assignments remain
  pending; its rows are explicitly PROVISIONAL.
- `tools/extract_erlian_yu2025.py`: checks Table S1 age headers at cells
  12/14/16, extracts in table order, applies the same rule, and optionally
  verifies exact age-array equality with `--verify-against`. The default output
  is `case_study_data/measured/local/Erlian_Yu2025_composite.csv`; `.gitignore`
  excludes that directory. The tracked provisional CSV has corrected formation
  and license headers; its 231 numeric values and order are unchanged.
- `tools/requirements-extraction.txt`: optional pandas, pyarrow, and
  python-docx dependencies for rebuilding data. `dzunmix_cli.py` status now
  names the filtered Songliao input and identifies Erlian as provisional
  subscription content.
- `measured_samples_demo.py`: uses the new Songliao CSV and prefers locally
  extracted Erlian, falling back to the provisional tracked file. Erlian is
  marked `provisional: true` in either case. Reports exact requested labels,
  grain counts and per-sample counts, grid extension, log-ratio and weight
  R-hat, weight ESS, KDE-KL point estimates, posterior medians, and 95% intervals.
  Point estimates and exact grain-level posterior summaries are identified
  separately in JSON, text, and figures. No threshold lines or posterior-mode
  confirmation claims are used.
- `mcmc_validation.py`: imports shared `ALPHA_EST=1`, uses `ALPHA_POST=1` in
  the actual target (including the additive-log-ratio Jacobian), retains all
  four semi-synthetic scenarios and posterior predictive KDE-band coverage,
  and reports weight R-hat/ESS. Coverage is explicitly a fraction of grid
  points inside the pointwise 90% band. Also saves `P(w1>w2)` for reuse.
  Inverse-log-ratio calculations now use a stabilized softmax.
- `case_study_demo.py`: shared `ALPHA_EST=1`; the Erlian 0.4/0.4/0.2 target
  is a tie, so Top-1 is `N/A (tie)` and it is excluded from aggregate Top-1.
  Every scenario records `dominant_domain = max(w_true) >= 0.5`. Hailar records
  `author-assigned scenario weights (illustrative)` and no longer cites Meng
  2024 as support for the Damoguaihe scenario. Figures report descriptive
  Top-1 and MAE without pass/fail language. Normal output includes
  `Fig_CS_overview` and compatibility copies named `Fig_CS_overview_en`.
  A matching, non-quick production MCMC summary can supply tied-case
  `P(w1>w2)` without additional sampling; old-prior or mismatched summaries
  are skipped. Run full MCMC before the case script to populate this field.
- `robustness_experiments.py`: shared `ALPHA_EST=1`, all original robustness
  conditions retained, and threshold figure lines removed. JSON and the
  recycling guide identify `gen_w3-w3=rho*(1-w3)` as a construction identity;
  fitted bias additionally includes estimation error. Undefined dominant
  Top-1 in tiny smoke batches is JSON `null`, not NaN.
- `tests/test_extraction.py`: source-conditional extraction checks plus actual
  Git-ignore behavior. Missing private inputs cause source-dependent tests to
  skip. `tests/test_mcmc_r2.py` checks prior/Jacobian algebra, stable softmax,
  and ESS response to autocorrelation and chain offsets.

All four analysis scripts support `--quick` and `--output-dir`. Quick MCMC
uses four chains, 1200 steps, 400 burn-in, thinning 2, and 12 predictive draws
(validation script); full defaults remain 30000 steps, 5000 burn-in, thinning
5, and 200 predictive draws. Robustness quick uses three samples and seed 7
across the entire condition matrix. Case-study quick retains all scenarios
and reduces figure resolution. Quick runs default to separate
`quick_outputs/<script>/` directories; explicit `/tmp` locations were used here.
The `quick_outputs/` directory is Git-ignored.
The ESS estimator uses split-chain autocorrelations and initial positive
monotone paired sums; it is not rank-normalized bulk/tail ESS.

## Quick checks actually run

Both extraction commands succeeded with the audit files present:

```bash
python tools/extract_songliao_onedz.py --esm ../audit/conv/C01_Li2012_mmc1.docx
python tools/extract_erlian_yu2025.py --verify-against case_study_data/measured/Erlian_Yu2025_composite.csv
```

Songliao retained/analysed: SL0929 55/76, SL0930 63/74, SL0931 64/81,
SL0932 54/75 (236/306 total). Erlian: B02-GS02 47/50, B02-GS07 53/55,
B05-GS02 51/54, B05-GS05 45/47, B08-GS06 35/45 (231/251 total).
Erlian verification matched every age and its position exactly.

```bash
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python mcmc_validation.py --quick --output-dir <tmp>/r2_p2a_mcmc_smoke
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python measured_samples_demo.py --quick --output-dir <tmp>/r2_p2a_measured_smoke
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python case_study_demo.py --quick --output-dir <tmp>/r2_p2a_case
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python robustness_experiments.py --quick --output-dir <tmp>/r2_p2a_robustness
python -m pytest -q tests
```

All four smoke commands completed successfully in seconds and wrote their
JSON plus PNG/SVG figures beneath those `/tmp` directories. The test suite
reported **56 passed in 5.53 s**, including both private-source extraction
tests; a final integration run also passed **56 tests in 4.98 s**. Python
compilation and CRLF-aware `git diff --check` passed. The guarded case-study
posterior reader accepted a matching fixture and rejected smoke, old-prior,
and mismatched-count fixtures.

Measured smoke: Songliao n=236, KDE-KL point weights
`(0.179256, 0.464812, 0.355932)`, grid extended to 3135 Ma (30 grains above
2500 Ma); Erlian n=231, weights `(0.012576, 0.883528, 0.103896)`, local CSV
selected and provisional flag true. Smoke maximum log-ratio R-hat was 1.0168
and 1.0082 respectively; these short runs are not production convergence
evidence. Validation retained four scenarios and predictive coverage output.
Case smoke had three untied targets, all three predicted correctly, mean
weight MAE 0.0324, and dominant flags `[true, true, false, true]`. Robustness
smoke retained E1–E8 and produced strict JSON without NaN.

## Full reruns for the human

No full MCMC or robustness run was performed. Existing tracked analysis JSON
and figures were deliberately not replaced with smoke results; they still
require full R2 regeneration. In particular, the old MCMC JSON has alpha=0.5
and must not be presented as R2 output. From the repository root, run:

```bash
export MPLBACKEND=Agg
export MPLCONFIGDIR=<tmp>/r2_p2a_mpl
python tools/extract_songliao_onedz.py --onedz <publisher-ESM.docx> --esm ../audit/conv/C01_Li2012_mmc1.docx
python tools/extract_erlian_yu2025.py --esm <publisher-ESM.docx> --verify-against case_study_data/measured/Erlian_Yu2025_composite.csv
python mcmc_validation.py
python measured_samples_demo.py
python case_study_demo.py
python robustness_experiments.py
python -m pytest -q tests
```

These regenerate `mcmc_validation_results.json`, `measured_samples_results.json`,
`case_study_results.json`, `robustness_results.json` and their corresponding
figures in `figures/`. Check full-run R-hat and ESS before using posterior
summaries. The tracked provisional Erlian per-grain file still needs removal
from the public release; individual sample formations and coordinates need
the main text, as requested in the audit.
