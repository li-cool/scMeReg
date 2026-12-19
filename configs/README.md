# Experiment Configurations

Locked JSON configuration files for all cohorts and evaluation protocols reported in the **scMeReg** manuscript.

| Cohort | Configuration | Task |
| :--- | :--- | :--- |
| **Human brain (`GSE140493`)** | [`GSE140493/integration_full_seed42.json`](GSE140493/integration_full_seed42.json) | 6-view paired multimodal integration (mCG + mCH, **Fig. 2**) |
| **Human brain (`GSE140493`)** | [`GSE140493/integration_common_seed42.json`](GSE140493/integration_common_seed42.json) | 3-view mCG common-feature integration (**Fig. 2**) |
| **Human brain (`GSE140493`)** | [`GSE140493/unseen_cell_fold0.json`](GSE140493/unseen_cell_fold0.json) | 5-fold unseen-cell RNA → DNAm prediction (**Fig. 3, Fig. 7**) |
| **Human brain (`GSE140493`)** | [`GSE140493/same_cell_mask50.json`](GSE140493/same_cell_mask50.json) | Same-cell sparse regional masking imputation (**Fig. 4**) |
| **Mouse embryo (`scNMT-seq`)** | [`MouseEmbryo/integration_common_seed42.json`](MouseEmbryo/integration_common_seed42.json) | 3-view mCG integration (`batch_size=64`, **Fig. 2, Fig. 7b**) |
| **Mouse embryo (`scNMT-seq`)** | [`MouseEmbryo/unseen_cell_bs16_fold0.json`](MouseEmbryo/unseen_cell_bs16_fold0.json) | 5-fold unseen-cell prediction (`batch_size=16`, **Fig. 3, Fig. 7c**) |
| **Mouse embryo (`scNMT-seq`)** | [`MouseEmbryo/same_cell_mask50_bs16.json`](MouseEmbryo/same_cell_mask50_bs16.json) | Same-cell sparse regional masking (`batch_size=16`, **Fig. 4**) |
| **Human PBMC (`SeekGene`)** | [`PBMC/integration_common_seed42.json`](PBMC/integration_common_seed42.json) | 3-view mCG label-free integration (**Fig. 2**) |
| **Human PBMC (`SeekGene`)** | [`PBMC/unseen_cell_fold0.json`](PBMC/unseen_cell_fold0.json) | 5-fold unseen-cell RNA → DNAm prediction (**Fig. 3**) |
| **Cross-donor / OF1A** | [`OF1A/lodo_UMB5580_to_UMB5577.json`](OF1A/lodo_UMB5580_to_UMB5577.json) | Leave-one-donor-out transfer (**Fig. 5a**) |
| **Cross-donor / OF1A** | [`OF1A/source_gse140493_fold0.json`](OF1A/source_gse140493_fold0.json) | Zero-shot `GSE140493 (hg19) → OF1A (GRCh38)` transfer (**Fig. 5b–c**) |

See [../docs/EXPERIMENTS_AND_HYPERPARAMETERS.md](../docs/EXPERIMENTS_AND_HYPERPARAMETERS.md) for the complete hyperparameter summary across all cohorts and ablations.
