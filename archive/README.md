# Archived R1 results

The unmodified R1 result file (`dz_unmixing_results.json` from v1.1.5, the R1
submission) is not distributed with this release. It is retained by the author
and is available on request (peter205834@hebtu.edu.cn).

If the file is placed here as `archive/R1_v1.1.5_dz_unmixing_results.json`,
`r2_rerun.py --part main` prints the R1 headline values next to the reproduced
values (`R1_headline_side_by_side`); without it those fields are reported as
unavailable. The bundled `r2_results/` were produced with the file present.

The R1 unsupervised NMF values in that file were computed by normalizing raw NMF
coefficient rows without the learned component masses. That conversion is not
invariant to the W/H scale split and understates the NMF reference; v1.2.0
multiplies each coefficient by its component mass before normalizing
(`dz_unmixing_experiment.predict_weights`). The archived values are kept for
traceability only and are not used as results.
