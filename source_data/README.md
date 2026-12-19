# Source Data

Lightweight numerical source tables underlying all main and supplementary figures of the **scMeReg** manuscript (**Figs. 2–7** and **Figs. S1–S10**):

- [`Fig2_integration/`](Fig2_integration/) — 10-method cross-species integration metrics, UMAP coordinates, PBMC label-free geometry, and `CUX2` subpopulation enrichment tables.
- [`Fig3_unseen_cell_prediction/`](Fig3_unseen_cell_prediction/) — 5-fold unseen-cell regional prediction metrics (`C ≥ 5` and `C ≥ 1`), enhancer $\Delta\mathrm{mCG}$ calibration, and 20-type DMR F1 tables.
- [`Fig4_same_cell_imputation/`](Fig4_same_cell_imputation/) — 10%–90% same-cell sparse regional masking metrics, cell-type ARI/NMI recovery, and DMR F1 tables.
- [`Fig5_cross_donor_and_OF1A_transfer/`](Fig5_cross_donor_and_OF1A_transfer/) — Cross-donor LODO and zero-shot `GSE140493 (hg19) → OF1A (GRCh38)` cross-platform transfer summaries.
- [`Fig6_postnatal_development/`](Fig6_postnatal_development/) — Postnatal PFC donor trajectories (`Herring`), `GSE213950` validation, matched snATAC-seq concordances, and TF motif enrichment tables.
- [`Fig7_ablation_mechanism_uncertainty/`](Fig7_ablation_mechanism_uncertainty/) — 5-fold ablation tables, human & mouse coverage-gating and $\kappa_r$ tables, uncertainty decile calibration, HVG sensitivity, and 3-cohort wall-clock runtime & VRAM benchmarks.

For a complete file-by-file mapping to each manuscript panel, see [../docs/SOURCE_DATA.md](../docs/SOURCE_DATA.md). For raw GEO accessions and large processed matrices/checkpoints, see [../docs/DATA_AVAILABILITY.md](../docs/DATA_AVAILABILITY.md).
