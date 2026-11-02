# dz-unmix-cg — version 1.2.0

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23884766.svg)](https://doi.org/10.5281/zenodo.23884766) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible benchmark of fixed-endmember (supervised NMF / mixing-proportion) unmixing of detrital-zircon age spectra. Source age distributions are supplied to the supervised estimator; it estimates their mixture weights. Synthetic benchmarks assess recovery against known weights. Literature-motivated scenarios and measured composites illustrate the workflow and its limitations.

The associated manuscript, **Fixed-endmember (supervised NMF) unmixing of detrital-zircon age spectra: a reproducible benchmark with literature-motivated scenarios**, by Lujia Pan, is under revision at *Computers & Geosciences*. The repository is available at [GitHub](https://github.com/PNOAHA/dz-unmix-cg); the v1.2.0 release is archived at Zenodo, DOI [10.5281/zenodo.23884766](https://doi.org/10.5281/zenodo.23884766) (concept DOI for all versions: [10.5281/zenodo.20371891](https://doi.org/10.5281/zenodo.20371891)).

## Estimators and evaluation

The primary estimator is **KDE-KL EM with `alpha_est=1`**: a multiplicative/EM update on simplex-constrained mixing proportions with fixed endmembers. The update monotonically decreases the discretized KL objective, subject to numerical precision. The optional `alpha_est<1` branch truncates negative adjusted counts and renormalizes; it is a supplementary sparsifying heuristic and does not inherit the monotonicity guarantee of the primary EM estimator.

Baselines include simplex-constrained least squares (`SIMPLEX_LS`), detritalPy's detritalMixer with KDE correlation and maximum CDF-distance objectives (`DMIX_R2KDE`, `DMIX_DMAX`), and an unsupervised NMF reference (`UNSUP_NMF`). The detritalMixer comparison follows [Sharman & Johnstone (2017), *Sediment unmixing using detrital geochronology*](https://doi.org/10.1016/j.epsl.2017.07.044), using [detritalPy](https://github.com/grsharman/detritalPy). Cite the package article as [Sharman, Sharman & Sylvester (2018)](https://doi.org/10.1002/dep2.45), as specified by the installed package metadata.

The parameters have separate roles:

- `alpha_data`: Dirichlet concentration used to generate synthetic mixture weights.
- `alpha_est`: estimator setting; the primary benchmark uses `1`.
- `alpha_post`: Dirichlet prior for the exact grain-level posterior sampled by MCMC; independent of the KDE estimator.

For fixed-endmember supervised estimation, the five partitions are **evaluation partitions**, not cross-validation: no components are learned from training partitions. The unsupervised reference retains held-out NMF fitting, with component alignment for evaluation. Weight R² is variance-weighted multioutput R²; detritalMixer's distribution-correlation objective is a different quantity.

Paired bootstrap differences in `r2_rerun.py` use **Δ = metric(KL_EM) − metric(other)**. Negative MAE differences and positive Top1, Top1_dom, and weight-R² differences favor KL_EM. The separate historical `bootstrap_ci.py` uses **supervised − unsupervised**. Runtime is measured wall time and is not bootstrapped. See [r2_results/SUMMARY.md](r2_results/SUMMARY.md) and the linked JSON files for numerical results, sample counts, uncertainty summaries, and optimizer diagnostics.

Matched-smoothing sensitivity compares the analytic source library with sources convolved by the same Gaussian KDE kernel used for mixtures. A further `matched_noise` variant approximates the generator's multiplicative age noise by an added Gaussian variance; it omits boundary clipping and the noise-variance times source-variance term. Method rankings therefore depend on how smoothing and source uncertainty are represented. The bandwidth sweep compares KL_EM and SIMPLEX_LS on identical generated samples.

## Environment

The checked environment uses Python 3.13 and **detritalpy 1.4.14** (`python -m pip show detritalpy`). Core dependencies are listed in [requirements.txt](requirements.txt); the R2 baseline runner also requires detritalPy. Extraction additionally uses pandas, a Parquet engine, and python-docx. For a new environment:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install detritalpy==1.4.14 pytest
# Only needed to rebuild source extracts:
python -m pip install pandas pyarrow python-docx
```

Run commands from the repository root with the same Python environment.

## Reproduce the R2 benchmark

```bash
# main, table2, decoupled, difficulty; writes r2_results/*.json and SUMMARY.md
python r2_rerun.py --part all --workers 1
# Separate matched-smoothing comparison and bandwidth sweep
python r2_rerun.py --part matched --workers 1
python fig_r2_baselines.py --results-dir r2_results --output-dir reproduced/figures

# Other analyses; writes JSON and figures beneath the specified directories
python robustness_experiments.py --output-dir reproduced/robustness
python case_study_demo.py --output-dir reproduced/case_study
python mcmc_validation.py --output-dir reproduced/mcmc
# Requires the local Erlian extract described below
python measured_samples_demo.py --output-dir reproduced/measured

python -m pytest -q
```

`r2_rerun.py --part all` excludes the separate `matched` part. The runner has no `--output-dir` flag and writes to `r2_results/`; copy that directory first if retaining the bundled results. Each named part can also be run individually. `--smoothing matched` selects matched endmembers for `main`, `table2`, and `decoupled`; `difficulty` already uses sampled-parent KDEs, and `matched` compares its own smoothing variants.

For smoke checks in `quick_outputs/` (ignored by Git) without overwriting bundled R2 results:

```bash
mkdir -p quick_outputs/r2
python -c 'from pathlib import Path; import r2_rerun as r; r.OUT=Path("quick_outputs/r2"); r.main()' --quick --part all
python -c 'from pathlib import Path; import r2_rerun as r; r.OUT=Path("quick_outputs/r2"); r.main()' --quick --part matched
python robustness_experiments.py --quick --output-dir quick_outputs/robustness
python case_study_demo.py --quick --output-dir quick_outputs/case_study
python mcmc_validation.py --quick --output-dir quick_outputs/mcmc
python measured_samples_demo.py --quick --output-dir quick_outputs/measured
```

Quick outputs are smoke-test results and do not reproduce full benchmark estimates. Seeds are fixed; wall times vary by machine. Root-level historical JSON files remain available for comparison; the R2 benchmark is documented in `r2_results/`.

## Scripts and outputs

| Script | Produces |
|---|---|
| `r2_rerun.py --part main` | Fixed-endmember and unsupervised baseline comparison, predictions, evaluation partitions, paired bootstrap intervals, historical comparison, detritalMixer equivalence checks; `r2_results/main.json`. |
| `r2_rerun.py --part table2` | `alpha_data` × bandwidth sensitivity for KL_EM (`alpha_est=1`) and SIMPLEX_LS; `r2_results/table2.json`. |
| `r2_rerun.py --part decoupled` | Independent generation/estimation-alpha comparison, paired seed differences, and zero-weight fractions; `r2_results/decoupled.json`. |
| `r2_rerun.py --part difficulty` | Harder source-overlap, grain-count, and mixture settings with parent KDEs; `r2_results/difficulty.json`. |
| `r2_rerun.py --part matched` | Analytic/matched/matched-noise comparison, paired bootstrap results, ranking changes, bandwidth sweep; `r2_results/matched.json`. |
| `robustness_experiments.py` | Adverse-condition matrix; `robustness_results.json`, `figures/Fig_robustness.png/.svg`. |
| `case_study_demo.py` | Literature-motivated scenarios, scenario CSVs if absent, `case_study_results.json`, `figures/Fig_CS_overview.png/.svg`. |
| `mcmc_validation.py` | Exact grain-level posterior summaries, chain diagnostics, posterior predictive checks; `mcmc_validation_results.json`, `figures/Fig_MCMC_validation.png/.svg`. |
| `measured_samples_demo.py` | Measured-composite KL-EM estimates and grain-level posterior intervals; `measured_samples_results.json`, `figures/Fig_measured.png/.svg`. |
| `sensitivity_scan.py` | Fixed-estimator sensitivity scan; root-level `sensitivity_results.csv`, `sensitivity_results.json`, and `sensitivity_scan_summary.md` (per-seed means of evaluation-partition means, population SD). Manuscript Table 3 uses `r2_results/table2.json` (pooled per seed, sample SD), summarised in `sensitivity_summary.md`. |
| `dz_unmixing_experiment.py` | Core generators, KDEs, fixed-endmember estimator, unsupervised reference, and root-level `dz_unmixing_results.json`. |
| `bootstrap_ci.py` | Historical supervised–unsupervised bootstrap comparison; `bootstrap_ci_results.json`. |
| `fig3_forward_model.py`, `fig2_framework.py`, `fig4_workflow.py` | Forward-model, framework, and workflow diagrams in `figures/`. |
| `fig_paper_cg_figures_en.py` | Sensitivity, alpha-effect, and source-distribution plots from root-level results in `figures/`. |
| `fig_r2_baselines.py` | Reads R2 `main.json`, `difficulty.json`, and optional `matched.json`; plots individual-method sample-bootstrap intervals in `Fig_baselines.png/.svg`. |
| `fig1_NEAsia_basemap.py` | Regional tectonic basemap in `figures/`; drawing primitives are vendored in `geo_primitives.py`. |
| `dzunmix_cli.py` | Convenience dispatcher (`list`, `status`, individual analyses, `core`, `all`, `figures`, `test`); `all` runs the root-level pipeline and does not invoke the separate R2 runner. |
| `tools/extract_songliao_onedz.py` | Songliao ages exported from OneDZ and measured-sample metadata. |
| `tools/extract_erlian_yu2025.py` | Local-only Erlian extract from user-downloaded supplementary material. |

For example, `python dzunmix_cli.py figures` runs the standalone figure scripts, and `python dzunmix_cli.py all` runs the root-level analysis chain. The measured step requires locally rebuilt Erlian data.

## Data provenance and scope

**Songliao.** The public measured composite contains OneDZ CC-BY-4.0 best ages for **SL0929–SL0932**, originating in [Li et al. (2012), doi:10.1016/j.gr.2012.04.002](https://doi.org/10.1016/j.gr.2012.04.002), compiled by [Li et al. (2026), *OneDZ: a global detrital zircon database and implications for constructing giant geoscience database*, Earth System Science Data](https://doi.org/10.5194/essd-18-3671-2026). The ≤10% discordance filter retains **n=236**. Best age uses 206Pb/238U below 1000 Ma and 207Pb/206Pb otherwise; filtering uses the corresponding age-system discordance. See `case_study_data/measured/measured_metadata.csv` for formations, sample coordinates, retained counts, age rules, and licenses. The extractor checks user-downloaded Li supplementary ages when OneDZ lacks complete 207Pb/235U ages; exported ages remain exclusively OneDZ values.

```bash
python tools/extract_songliao_onedz.py --onedz /path/to/onedz_upb.parquet \
  --esm /path/to/Li2012_ESM.docx
```

**Erlian (measured illustration).** [Yu et al. (2025), doi:10.1007/s12583-023-1820-8](https://doi.org/10.1007/s12583-023-1820-8), western Erlian Basin (Baiyanhua area, Sanggendalai sag, Chuanjing Depression). Per-sample formations follow Yu et al. (2025) Table 5 and Fig. 3: B02-GS02 and B05-GS02 = Erlian Formation (K2e, Upper Cretaceous); B02-GS07, B05-GS05 and B08-GS06 = Saihantala Formation (K1s, Lower Cretaceous). Numeric latitudes/longitudes are not reported in the source and are recorded as NR in `measured_metadata.csv`. Grain ages are not redistributed in the public release. Download the supplementary material independently and rebuild the local CSV:

```bash
python tools/extract_erlian_yu2025.py --esm /path/to/Yu2025_ESM1.docx
```

The default output is `case_study_data/measured/local/Erlian_Yu2025_composite.csv`, which the measured-sample script requires; the extract is not part of the repository. Keep the downloaded ESM and local extract outside public distributions. Earlier versions (v1.1 to v1.1.5, on GitHub and Zenodo) included these grain ages as `case_study_data/measured/Erlian_Yu2025_composite.csv` with an incorrect CC-BY-4.0 label; v1.2.0 removes the file and corrects the licence statement. The earlier versions and the Git history are unchanged.

**Semi-synthetic case studies.** The Songliao, Hailar, Erlian, and craton-dominated scenario CSVs are literature-motivated scenarios with **author-assigned weights**. Their weights are illustrative, not inferred from those basins. Measured composites have no independent quantitative source-weight ground truth and are illustrations, not recovery benchmarks. The geological interpretation depends on the supplied endmember library.

## Citation and license

Use [CITATION.cff](CITATION.cff) for software and manuscript metadata. Cite detritalPy and Sharman & Johnstone when using the detritalMixer comparison, and Li et al. (2012) plus OneDZ when using the Songliao extract. Code is distributed under [MIT](LICENSE); third-party data retain their source terms, including OneDZ CC-BY-4.0. Erlian grain ages require local reconstruction and are not part of the public data release.

Contact: Lujia Pan, School of Mathematical Sciences, Hebei Normal University; [peter205834@hebtu.edu.cn](mailto:peter205834@hebtu.edu.cn); [ORCID 0009-0004-2103-0193](https://orcid.org/0009-0004-2103-0193).
