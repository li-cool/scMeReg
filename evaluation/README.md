# Method Evaluation and Benchmarks

Standardized benchmarking entrypoints, plotting scripts, and lightweight numerical benchmark tables organized strictly by computational task:

## Core Evaluation CLI

- [`run_integration.py`](run_integration.py) — Dry-run inspection, preprocessing preparation, and end-to-end `scMeReg` training from any locked configuration in [`../data/configs/`](../data/configs/).
- [`recompute_metrics.py`](recompute_metrics.py) — Reproducible raw-embedding k-means clustering (`ARI`, `NMI`, `AMI`, `FMI`, `ACC`) and optional `scIB` biological conservation / batch mixing evaluation.

## Benchmark Task Suites (`scripts/` + `tables/`)

| Benchmark Task | Contents | Manuscript Figures |
| :--- | :--- | :--- |
| [`integration/`](integration/) | 10-method cross-species integration (`GSE140493`, `MouseEmbryo`, `PBMC`), UMAPs, label-free geometry, and `CUX2` subpopulations | **Fig. 2, Figs. S1–S3** |
| [`unseen_cell_prediction/`](unseen_cell_prediction/) | 5-core-method unseen-cell RNA → DNAm prediction, enhancer $\Delta\mathrm{mCG}$ calibration, 10-view DMR F1, and RNA enrichment | **Fig. 3, Figs. S4–S5** |
| [`same_cell_imputation/`](same_cell_imputation/) | 10%–90% same-cell sparse regional masking imputation, clustering recovery, and DMR F1 | **Fig. 4, Figs. S7–S8** |
| [`cross_platform_transfer/`](cross_platform_transfer/) | Reciprocal cross-donor LODO and zero-shot `GSE140493 (hg19) → OF1A (GRCh38)` transfer | **Fig. 5** |
| [`ablation_and_uncertainty/`](ablation_and_uncertainty/) | 4-variant causal ablations, human & mouse gating/$\kappa_r$ audits, calibrated $\mathrm{SD}_{\mathrm{total}}$ uncertainty, HVG sensitivity, and 3-cohort runtime/VRAM | **Fig. 7, Figs. S9–S10** |

See [`../docs/SOURCE_DATA.md`](../docs/SOURCE_DATA.md) for the complete panel-to-table index.
