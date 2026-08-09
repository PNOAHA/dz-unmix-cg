# Detrital-Zircon Provenance Unmixing with Supervised NMF — Code Repository

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20371891.svg)](https://doi.org/10.5281/zenodo.20371891) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)

This repository contains the analysis and figure-generation scripts that underlie the paper:

> **Detrital-Zircon Provenance Unmixing with Supervised NMF: A Forward Modelling Framework with Synthetic Benchmarks and Literature-Calibrated Illustrations from Cretaceous Basins of Northeast Asia**
>
> Lujia Pan (潘路加). School of Mathematical Sciences, Hebei Normal University, Shijiazhuang, China.
> Submitted to *Computers & Geosciences* (Elsevier), 2026 (revision R1).

The primary distribution channel is this public GitHub repository — anonymously browsable and downloadable without registration. An archived snapshot is additionally deposited on Zenodo:

> Pan, L. (2026). *Detrital-zircon provenance unmixing with supervised NMF — supplementary code and data.* Zenodo. https://doi.org/10.5281/zenodo.20371891 (concept DOI; resolves to the latest archived version)

**Release v1.1.5 (R1 revision).** The supervised estimator is now the Dirichlet MAP-EM iteration exactly as derived in the manuscript (Eqs. 5–6); v1.0 implemented the α = 1 maximum-likelihood special case only. This release further adds grain-level MCMC posterior verification, an eight-condition robustness matrix (including multimodal endmembers), sample-level bootstrap confidence intervals, and a first application to two published measured composites (CC-BY per-grain extracts included). Since v1.1.1 the map-drawing primitives (geo_primitives.py) are vendored so a fresh clone is fully self-contained; v1.1.3 fixes two numerical defects: the analysis grid is now set from the data rather than fixed at the synthetic 50–2,500 Ma range, and the update floor no longer acts as an implicit background component. They materially displace measured-sample estimates. Synthetic results are unaffected at the precision reported — the Table 1 and Table 3 headline figures are unchanged — but two conditions of the robustness matrix (20% analytical noise, 0.027 → 0.026; misspecified unimodal endmember row, 0.025 → 0.021) and four cells of the Table 2 sensitivity grid (fourth decimal place) were updated accordingly.

## What is in here

```
.
├── README.md                         this file
├── LICENSE                           MIT
├── CITATION.cff                      citation metadata
├── requirements.txt                  Python dependencies (numpy, scikit-learn, matplotlib)
│
├── Python pipeline (flat root layout — run from this directory)
│   ├── qn2025106_cli.py              entry point: python qn2025106_cli.py all
│   ├── dz_unmixing_experiment.py     core algorithm (supervised MAP-EM + unsupervised NMF)
│   ├── sensitivity_scan.py           75-config sensitivity scan harness (Section 5)
│   ├── robustness_experiments.py     eight-condition adverse-conditions matrix (Section 5.5)
│   ├── case_study_demo.py            four literature-calibrated K1 scenarios (Section 6)
│   ├── mcmc_validation.py            grain-level MCMC posterior verification (Section 6.4)
│   ├── measured_samples_demo.py      measured-composite application (Section 6.5)
│   ├── bootstrap_ci.py               bootstrap CIs + significance tests (Section 4.4)
│   ├── fig3_forward_model.py         Fig. 1  forward-operator schematic
│   ├── fig2_framework.py             Fig. 2  three-layer architecture
│   ├── fig4_workflow.py              Fig. 3  end-to-end workflow
│   ├── fig_paper_cg_figures_en.py    Figs. 4/5/8  heatmap, alpha effect, endmember KDEs
│   ├── fig1_NEAsia_basemap.py        Fig. 7  NE Asia tectonic basemap
│   ├── geo_primitives.py             vendored FGDC map-drawing primitives (used by fig1)
│   ├── render_equations_cg.py        LaTeX equations → PNG (archival)
│   ├── check_citations.py            in-text vs reference-list bidirectional audit
│   └── polish_audit.py               language / discourse audit helper
│
├── Result files (repository root)
│   ├── dz_unmixing_results.json      5-fold CV benchmark (Section 4, Table 1)
│   ├── sensitivity_results.{csv,json}  75-config scan (Section 5, Table 2)
│   ├── robustness_results.json       robustness matrix (Section 5.5, Fig. 6)
│   ├── case_study_results.json       four scenarios (Section 6, Table 3)
│   ├── mcmc_validation_results.json  MCMC chains summary (Section 6.4, Fig. 10)
│   ├── measured_samples_results.json measured composites (Section 6.5, Fig. 11)
│   └── bootstrap_ci_results.json     bootstrap CIs (Section 4.4)
│
├── case_study_data/
│   ├── Songliao_Yingcheng_K1.csv     scenario grain ages (semi-synthetic)
│   ├── Hailar_Damoguaihe_K1.csv
│   ├── Erlian_Bayanhua_K1.csv
│   ├── Craton_dominated_K1_synthetic.csv
│   └── measured/                     published per-grain extracts (original CC-BY terms)
│       ├── Erlian_Yu2025_composite.csv     Yu et al. (2025), doi:10.1007/s12583-023-1820-8
│       └── Songliao_Li2012_composite.csv   Li et al. (2012) via OneDZ, doi:10.1016/j.gr.2012.04.002
│
├── figures/                          all 11 manuscript figures (PNG + vector)
│   ├── Fig3_forward_model.*          Fig. 1     ├── Fig_robustness.*        Fig. 6
│   ├── Fig2_framework.*              Fig. 2     ├── Fig1_NEAsia_basemap.*   Fig. 7
│   ├── Fig4_workflow.*               Fig. 3     ├── Fig5_sources_en.*       Fig. 8
│   ├── Fig6_sensitivity_en.*         Fig. 4     ├── Fig_CS_overview_en.*    Fig. 9
│   ├── Fig7_alpha_effect_en.*        Fig. 5     ├── Fig_MCMC_validation.*   Fig. 10
│   └── (file names are historical;   └── Fig_measured.*          Fig. 11
│        the mapping to manuscript figure numbers is given here and in the CLI `status` output)
│
└── tests/
    └── test_dz_unmixing.py           unit tests (MAP-EM correctness, simplex invariants)
```

Data CSV/JSON files sit alongside the Python scripts at the repository root (matching the convention used by the analysis pipeline). Figure outputs are written to `figures/`.

## Quick-start reproduction

```bash
# Install Python dependencies
pip install -r requirements.txt

# Core pipeline (~3 minutes): benchmark -> sensitivity scan -> case study -> figures
python qn2025106_cli.py core

# Full reproduction of every reported number, table and figure
# (adds MCMC verification, robustness matrix, measured composites, bootstrap CIs)
python qn2025106_cli.py all

# Unit tests
python qn2025106_cli.py test
```

All experiments are seed-deterministic: re-running reproduces the manuscript numbers bit-for-bit. `python qn2025106_cli.py status` lists every deliverable and its presence.

`build_cg_manuscript.js` is the archival v1.0 manuscript builder and is not part of the analysis pipeline.

## Key results (from the paper, R1 revision)

| Result | Number | Section |
|---|---|---|
| Weight MAE (supervised MAP, α = 0.5) | **0.0205 ± 0.001** | §4 Table 1 |
| Weight R² (supervised MAP) | **0.9912 ± 0.001** | §4 Table 1 |
| Top-1 dominant-source accuracy (supervised MAP) | 0.9897 ± 0.004 | §4 Table 1 |
| Unsupervised baseline (MAE / R² / Top-1 dom.) | 0.0466 / 0.9546 / 0.9495 | §4 Table 1 |
| 75-configuration sensitivity grid (5 seeds × 3 α × 5 bandwidths) | [0.9745, 0.9960] | §5 Table 2 |
| Robustness: endmember omission (the binding failure mode) | MAE 0.224 | §5.5 Fig. 6 |
| Four-scenario case study: dominant-source recovery | 3 of 4 (overall MAE 0.033) | §6 Table 3 |
| MCMC verification: MAP within 95% credible intervals | all scenarios | §6.4 Fig. 10 |
| Measured Erlian composite (Yu et al., 2025) | ŵ = (0.01, 0.89, 0.10) | §6.5 Fig. 11 |
| Default configuration | α = 0.5, bandwidth = 12 Ma | §5.4 |

## Citing this work

If you use the code, data, or figures from this repository, please cite both the paper and the dataset:

```bibtex
@article{pan2026detrital,
  author  = {Pan, Lujia},
  title   = {Detrital-Zircon Provenance Unmixing with Supervised NMF:
             A Forward Modelling Framework with Synthetic Benchmarks and
             Literature-Calibrated Illustrations from Cretaceous Basins
             of Northeast Asia},
  journal = {Computers \& Geosciences},
  year    = {2026},
  note    = {Manuscript in revision}
}

@dataset{pan2026detrital_data,
  author    = {Pan, Lujia},
  title     = {Detrital-zircon provenance unmixing with supervised NMF
               --- supplementary code and data},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20371891}
}
```

## Funding

This research was supported by the Hebei Provincial Department of Education Research Project (Grant No. QN2025106, 2024–2027) and by the Doctoral Research Start-up Fund of Hebei Normal University (Grant No. L2024B05).

## License

MIT License — see [LICENSE](LICENSE) for full text. Free for academic and commercial use with attribution. The measured per-grain extracts under `case_study_data/measured/` are redistributed under their original CC-BY terms with full source attribution in the file headers.

## Contact

Lujia Pan (潘路加)
- Institutional: peter205834@hebtu.edu.cn
- Personal: panlujia234@gmail.com
- ORCID: [0009-0004-2103-0193](https://orcid.org/0009-0004-2103-0193)
- Affiliation: School of Mathematical Sciences, Hebei Normal University, Shijiazhuang, China
