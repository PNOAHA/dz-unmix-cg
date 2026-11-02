# P2C English translation and behavior-equivalence record

Completed for R2 version `1.2.0-dev` with `python` (Python 3.13; detritalpy 1.4.14). No Git-writing commands or commits were used.

## Scope and files

All tracked `.py`, `.md`, `.txt`, `.cff`, `.js`, and `.html` files were scanned with `rg` using the Unicode Han property. Data (`.csv`, `.json`, `.parquet`), `figures/`, and existing `CHANGES_R2_*.md` were excluded from translation. Final protected-file audit: all 62 checked files match committed bytes.

Chinese-containing lines: **299 before; 0 after** outside exclusions. Nothing remains untranslated in scope.

| File touched | Chinese lines before | Chinese lines after |
|---|---:|---:|
| `CITATION.cff` | 0 | 0 |
| `README.md` | 2 | 0 |
| `bootstrap_ci.py` | 5 | 0 |
| `build_cg_manuscript.js` | 0 | 0 |
| `case_study_demo.py` | 50 | 0 |
| `dz_unmixing_experiment.py` | 64 | 0 |
| `dzunmix_cli.py` | 0 | 0 |
| `fig1_NEAsia_basemap.py` | 17 | 0 |
| `fig2_framework.py` | 5 | 0 |
| `fig3_forward_model.py` | 4 | 0 |
| `fig4_workflow.py` | 4 | 0 |
| `fig_paper_cg_figures_en.py` | 3 | 0 |
| `mcmc_validation.py` | 35 | 0 |
| `measured_samples_demo.py` | 11 | 0 |
| `polish_audit.py` | 13 | 0 |
| `render_equations_cg.py` | 1 | 0 |
| `requirements.txt` | 4 | 0 |
| `robustness_experiments.py` | 37 | 0 |
| `sensitivity_scan.py` | 1 | 0 |
| `sensitivity_summary.md` | 8 | 0 |
| `tests/__init__.py` | 0 | 0 |
| `tests/test_dz_unmixing.py` | 35 | 0 |
| `CHANGES_R2_P2C.md` | New report | Excluded audit record |

Internal project/task/acceptance narrative and obsolete thesis-section references were removed from prose. Machine identifiers and output filenames retain their spelling, including the deprecated compatibility CLI alias and the existing case-study `experiment` value. Scientific manuscript cross-references remain in the archival JavaScript builder. The pure-source test retains its numeric `0.85` assertion and original test name; only its message was translated.

## Behavior-equivalence evidence

- Original tracked source was saved before edits at `<tmp>/p2c_source_before`. All five requested quick runners completed against the original source and again after translation; outputs are under `<tmp>/p2c_before` and `<tmp>/p2c_after`.
- `r2_rerun.py` has no output-directory flag. Both runs imported the module, set `r.OUT` to the temporary directory, and called `r.main()` with `--quick --part all`. This runs main, table2, decoupled, and difficulty; matched is separate.
- Compared all eight analysis JSON files recursively: **5,863 numeric values identical**, **zero numeric differences**, **zero key/type/list-structure differences**. Excluded 97 numeric timing/runtime values plus date and runtime-description fields (103 excluded field paths total).
- The only changed non-metadata JSON strings observed in the quick results are seven case-study label/description values listed below. Four `estimator_source_sha256_at_import` values change as expected because estimator text changed. On-disk-change flags remain unchanged.
- Final pytest: **56 passed before; 56 passed after**. The isolated baseline used read-only `GIT_DIR` / `GIT_WORK_TREE` for the Git-ignore check and a `<audit-dir>` symlink to the same external source inputs for optional extraction tests. The local Erlian CSV was copied unchanged so both measured runs select identical input data. Initial snapshot-only attempts lacked this context; final logs contain aligned runs.
- **All 30 tracked Python files compile** with `python -m py_compile` (temporary `PYTHONPYCACHEPREFIX=<tmp>/p2c_pycache`). Full Python AST comparison after replacing string constants confirms identical executable structure, numeric constants, signatures, and dictionary keys. The test value `0.85` is unchanged.
- `node --check build_cg_manuscript.js` passed. `git -c core.whitespace=cr-at-eol diff --check` passed; original source CRLF line endings were preserved.
- `CITATION.cff` parsed with the real official `js-yaml` 4.1.0 parser: development version, original release date, and three references confirmed. PyYAML and Ruby were unavailable. Official parser source: https://raw.githubusercontent.com/nodeca/js-yaml/4.1.0/dist/js-yaml.js; local parser: `<tmp>/p2c_js_yaml.js`.

Exact quick commands, from the relevant before/after source root (set `STAGE=before` or `STAGE=after`):

```bash
PY=python
STAGE=before
$PY -c 'import sys; from pathlib import Path; import r2_rerun as r; r.OUT=Path(sys.argv[1]); sys.argv=["r2_rerun.py","--quick","--part","all"]; r.main()' "<tmp>/p2c_${STAGE}/r2"
$PY robustness_experiments.py --quick --output-dir "<tmp>/p2c_${STAGE}/rob"
$PY measured_samples_demo.py --quick --output-dir "<tmp>/p2c_${STAGE}/measured"
$PY case_study_demo.py --quick --output-dir "<tmp>/p2c_${STAGE}/case"
$PY mcmc_validation.py --quick --output-dir "<tmp>/p2c_${STAGE}/mcmc"
$PY -m pytest -q -p no:cacheprovider
```

Both stages used `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`, and stage-specific temporary `MPLCONFIGDIR` directories. Commands and exit codes are in each stage's `runs.json`; per-command logs are alongside the outputs. The baseline pytest Git/input context is described above.

Audit artifacts: `<tmp>/p2c_comparison.json`, `<tmp>/p2c_compare.py`, `<tmp>/p2c_run.py`, `<tmp>/p2c_python_audit.json`, `<tmp>/p2c_protected_audit.json`, `<tmp>/p2c_yaml_validation.json`, and `<tmp>/p2c_han_before.txt` / `<tmp>/p2c_han_after.txt`.

## JSON label and description values

No tracked JSON file was edited. These source string changes affect future generated JSON only. `interpretation` is a prose description field; its translations make the illustrative author-assigned status explicit. No machine identifiers, JSON keys, or output filenames changed.

- `case/case_study_results.json.samples[0].label`:
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Songliao Yingcheng Formation (K1)

- `case/case_study_results.json.samples[0].interpretation`:
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Illustrative author-assigned weights represent a dominant eastern Great Xing’an arc (~130 Ma; ~70%), with CAOB Paleozoic basement (~20%) and older cratonic sources (~10%).

- `case/case_study_results.json.samples[1].label`:
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Hailar Damoguaihe Formation (K1)

- `case/case_study_results.json.samples[2].label`:
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Erlian Bayanhua Formation (K1)

- `case/case_study_results.json.samples[2].interpretation`:
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Illustrative author-assigned weights divide the contribution between Mesozoic arc (~40%) and CAOB Paleozoic basement (~40%), with ~20% cratonic input. Yu et al. (2025) report a dominant CAOB peak at 250–270 Ma in western Erlian; source attribution in this interval is uncertain.

- `case/case_study_results.json.samples[3].label`:
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Craton-dominated synthetic endmember (K1)

- `case/case_study_results.json.samples[3].interpretation`:
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: A synthetic control with author-assigned S3-dominated weights illustrates proximity to cratonic basement and distance from the arc; it does not represent a measured basin.

- `dz_unmixing_results.json.sources[0].geo_label` (geological label; not emitted by the R2 quick runner):
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Mesozoic arc magmatism (Songliao Yingcheng Fm / Hailar volcanics)

- `dz_unmixing_results.json.sources[1].geo_label` (geological label; not emitted by the R2 quick runner):
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Paleozoic basement (Central Asian Orogenic Belt, CAOB)

- `dz_unmixing_results.json.sources[2].geo_label` (geological label; not emitted by the R2 quick runner):
  - Before: (original Chinese-language string; replaced by the English text below)
  - After: Archean-Proterozoic craton (northern North China Craton, NCC)

The case-study labels also appear in metadata when generating absent scenario CSVs. Existing tracked CSVs were left byte-identical. MCMC uses existing English `label_en` values, so its output labels do not change.

## Documentation

`README.md` now describes the fixed-endmember benchmark, primary monotone KDE-KL EM estimator (`alpha_est=1`), supplementary truncated sparsifying heuristic, baselines, matched smoothing, independent alpha roles, evaluation partitions, bootstrap signs, exact commands, script outputs, and measured-data provenance. Erlian remains provisional and requires local ESM reconstruction for public releases. `sensitivity_summary.md` was regenerated from `r2_results/table2.json` for KL_EM and SIMPLEX_LS, reporting mean ± sample SD with no pass/fail thresholds or recommendations.

`CITATION.cff` retains the existing DOI and release date, marks their release-update plans, sets the requested development version/titles, and adds detritalPy, Sharman & Johnstone (2017), and OneDZ references. Installed detritalpy metadata identifies the package article authors as **Sharman, Sharman & Sylvester (2018)**, DOI `10.1002/dep2.45`.
