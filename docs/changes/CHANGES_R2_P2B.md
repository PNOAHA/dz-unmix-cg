# R2 phase 2B: matched smoothing and English figures

## Files

- `r2_rerun.py`: matched Gaussian libraries, `--smoothing`, the separate
  `matched` part, paired bootstrap comparisons, bandwidth sweep, rankings,
  and summary regeneration from available JSON results.
- `fig_paper_cg_figures_en.py`: Fig6 and Fig7 now read `r2_results/table2.json`;
  Fig5 retains its source curves. Missing or malformed input has a clear error.
- `fig_r2_baselines.py` (new): main, difficulty, and optional matched panels,
  using MAE and Top-1_dom with per-method sample-bootstrap 95% intervals.
- `fig1_NEAsia_basemap.py`: neutral tectonic interpretation wording in the
  docstring and legend; map geometry unchanged.
- `tests/test_matched_smoothing.py` (new): ten normalization, effective-width,
  and independent analytical-convolution recovery checks.
- `CHANGES_R2_P2B.md`: this record. `baselines.py` required no changes.

Source edits were confined to the authorized files. The other agent's measured
data, extraction, case study, MCMC, and robustness work was left to that agent.

## Design

`--smoothing analytic` is the default. Its predictions and estimators retain
the original behavior. `--smoothing matched` replaces the analytic Gaussian
library in main/table2/decoupled with sources having
`sigma_eff = sqrt(sigma**2 + bw**2)`. Rows integrate to one on the common
analysis grid. The difficulty condition already uses KDE parent libraries and
keeps that design. The historical R1 headline calculation always retains the
original analytic library.

`--part all` still runs only main/table2/decoupled/difficulty. The new
`--part matched` always compares analytic, matched, and matched_noise,
independently of `--smoothing`. It reproduces main's seed 42 dataset and five
held-out partitions, including seed 0 initialization within each test fold.
Both detritalMixer objectives and the held-out NMF reference are freshly fit
once on these samples, then shared unchanged across variants. Only KL_EM,
TRUNC05, and SIMPLEX_LS are refit when the library changes. This avoids
repeating the expensive reference optimizations.

The optional matched_noise variant uses the requested approximation
`sigma_eff**2 = sigma**2 + (noise_pct*mean_age)**2 + bw**2`. The generator's
`noise_pct` default is read from its signature and is currently **0.05**.
`generate_sample` multiplies ages by Normal(1, 0.05), then clips to the grid.
Thus matched_noise is a Gaussian approximation: it omits the
`noise_pct**2 * sigma**2` variance term and clipping effects.

Every main variant stores truth, all six prediction arrays, method metrics,
fold indices, and paired bootstrap results. Full bootstrap B=10000; quick
B=100. Every accuracy difference is **KL_EM minus other**: negative MAE and
positive Top1/Top1_dom/R2 favor KL_EM. All comparisons share sample draws.
Rankings are best first for each accuracy metric, with explicit tie groups;
`ranking_changed` also detects ties being created or resolved.

The bandwidth sweep reuses a generated age dataset across all five bandwidths
and both smoothing choices. Full: alpha_data=0.5, seeds 7/13/21/42/99,
1000 samples per seed, KL_EM alpha_est=1 versus SIMPLEX_LS. Quick: first two
seeds, 12 samples per seed. Summaries use sample SD (ddof=1). Sweep seed jobs
run concurrently, with one BLAS thread per worker. Shared reference fits and
five independent sweep jobs keep the full design comfortably below the
requested six-minute budget based on existing main/table2 timings; full
runtime was deliberately not measured in this change.

Fig6 shows KL_EM Top-1_dom mean ± SD over seeds on the alpha_data × bandwidth
grid at alpha_est=1. Fig7 isolates generation concentration at fixed bw=12 Ma,
showing Top-1_dom and MAE for KL_EM versus SIMPLEX_LS. Its axis explicitly
says `alpha_data (generation)`.

The baseline figure computes per-method percentile intervals from stored
predictions using 10000 deterministic sample-bootstrap draws (seed 2026).
Difficulty intervals pool samples across seeds, matching the runner's stated
pooling convention. It uses the Okabe–Ito palette, marker shapes for smoothing
variants, 300 dpi PNG, and SVG with `svg.fonttype=none`. If matched.json is
absent, panel c is omitted with a note. Quick matched data are visibly marked
as smoke data. None of the figures has threshold or pass/fail annotations.

## Quick checks and generated outputs

Executed with `python`:

```bash
python r2_rerun.py --quick --part matched
python r2_rerun.py --quick --part all
python -m pytest -q tests
python fig_paper_cg_figures_en.py
python fig_r2_baselines.py
python fig1_NEAsia_basemap.py
```

- Final matched smoke run: **1.840 s** (initial smoke run: 2.332 s), 30 main
  samples, B=100, two 12-sample sweep seeds; wrote `r2_results/matched.json`.
- Quick all: **3.107 s**; all four original parts completed and matched was
  excluded. Quick snapshots were saved under
  `<tmp>/r2_p2b_quick_all_f81a_kpm/quick_*.json`. Existing full main/table2/
  decoupled/difficulty JSONs were backed up and restored **byte-for-byte**.
- An additional quick all run with `--smoothing matched` passed in **2.979 s**
  using an isolated temporary output directory; all three Gaussian-library
  parts recorded matched smoothing and the separate matched part stayed
  excluded. Existing results were untouched.
- Full test directory: **51 passed in 7.70 s**, including all ten new matched
  tests. Initial extraction-test failures occurred during the other agent's
  concurrent file creation and resolved on rerun without edits to that work.
- A quick regression against `git show HEAD:r2_rerun.py` confirmed exact
  equality of all six default-analytic prediction arrays, accuracy metrics,
  true weights, and complete bootstrap results.
- New recovery tests use independently computed Gaussian convolutions on
  overlapping sources: matched KL_EM error <1e-3 and matched SIMPLEX_LS error
  <1e-6; the unmatched analytic KL library demonstrably biases the weights.
- All figure scripts ran successfully. Fig5/6/7 use existing full table2
  results; baseline panels a/b use full main/difficulty, while panel c clearly
  identifies the new quick matched results. The basemap rendered in under a
  minute without extra dependencies. Outputs are in `figures/`, including
  `Fig_baselines.png` and `.svg`.
- `r2_results/SUMMARY.md` retains the existing full sections and adds matched
  benchmark, ranking, and bandwidth-sweep tables, clearly marked QUICK.
- Compilation passed for all edited Python files. Whitespace checks passed
  with `core.whitespace=cr-at-eol`, preserving the figure scripts' existing
  CRLF convention. Matplotlib's temporary-cache notice and the EPS backend's
  transparency notice did not prevent rendering.

## Human full runs

No full experiments were run here. To add full matched results while keeping
the existing main/table2/decoupled/difficulty data:

```bash
python r2_rerun.py --part matched --workers 8
python fig_paper_cg_figures_en.py
python fig_r2_baselines.py
python fig1_NEAsia_basemap.py
```

To reproduce the original full analytic suite separately:

```bash
python r2_rerun.py --part all --workers 8
```

For a standalone matched-library version of an original part, use e.g.
`--part main --smoothing matched`. That command replaces `main.json`; use
`--part matched` for a comparison that preserves the original four JSONs.
