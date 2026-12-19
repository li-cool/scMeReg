# Training, Evaluation, and Plotting Scripts

This directory separates core model entrypoints from figure-generation scripts:

- [`core/`](core/)
  - `run_integration.py` — End-to-end `scMeReg` training and embedding extraction from a locked JSON configuration under [`../configs/`](../configs/).
  - `recompute_metrics.py` — Standardized integration and cross-modal evaluation metrics.
- [`plotting/`](plotting/)
  - `Fig2_integration/` — Cross-species integration benchmarks, UMAPs, PBMC label-free geometry, and `CUX2` epigenomic subpopulations (**Fig. 2, Figs. S1–S3**).
  - `Fig3_unseen_cell_prediction/` — Unseen-cell regional prediction and enhancer $\Delta\mathrm{mCG}$ DMR preservation (**Fig. 3, Figs. S4–S5**).
  - `Fig4_same_cell_imputation/` — 10%–90% sparse regional masking imputation (**Fig. 4, Figs. S7–S8**).
  - `Fig5_cross_donor_and_OF1A_transfer/` — Cross-donor LODO and zero-shot `GSE140493 → OF1A` cross-platform/cross-genome transfer (**Fig. 5**).
  - `Fig6_postnatal_development/` — Pure-RNA postnatal PFC epigenetic decoding and snATAC-seq / `GSE213950` validation (**Fig. 6, Fig. S6**).
  - `Fig7_ablation_mechanism_uncertainty/` — Causal ablations, cross-species gating & $\kappa_r$, uncertainty calibration, HVG sensitivity, and runtime benchmarks (**Fig. 7, Figs. S9–S10**).
