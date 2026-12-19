# Experiment Configurations

Locked JSON configuration snapshots for all cohorts, tasks, and causal ablations reported in the **scMeReg** manuscript. Every configuration passes `scmereg_full.config.validate_config()`.

## Primary Cohort & Task Configs

| Cohort | Configuration | Active Views (`RNA + DNAm`) | `n_hvg` / `batch_size` | Task |
| :--- | :--- | :--- | :---: | :--- |
| **`GSE140493`** | [`GSE140493/integration_common_seed42.json`](GSE140493/integration_common_seed42.json) | RNA + 2 mCG views (Promoter, Gene body) | `4,000` / `64` | Strict common-panel 10-method integration (**Fig. 2**) |
| **`GSE140493`** | [`GSE140493/integration_full_seed42.json`](GSE140493/integration_full_seed42.json) | RNA + 6 mCG/mCH views | `4,000` / `64` | Full 6-view integration & `CUX2` subpopulations (**Fig. 2, Fig. 7b**) |
| **`GSE140493`** | [`GSE140493/unseen_cell_fold0.json`](GSE140493/unseen_cell_fold0.json) | RNA + 6 mCG/mCH views | `8,000` / `64` | 5-fold unseen-cell RNA → DNAm prediction (**Fig. 3, Fig. 7**) |
| **`GSE140493`** | [`GSE140493/same_cell_mask50.json`](GSE140493/same_cell_mask50.json) | RNA + 6 mCG/mCH views | `8,000` / `64` | Same-cell 10%–90% sparse regional masking (**Fig. 4**) |
| **`MouseEmbryo`** | [`MouseEmbryo/integration_common_seed42.json`](MouseEmbryo/integration_common_seed42.json) | RNA + 2 mCG views (Promoter, Gene body) | `4,000` / `64` | Strict common-panel 10-method integration (**Fig. 2**) |
| **`MouseEmbryo`** | [`MouseEmbryo/integration_full_seed42.json`](MouseEmbryo/integration_full_seed42.json) | RNA + 3 mCG views (+ Enhancer) | `4,000` / `64` | Full 3-view integration & gating/$\kappa_r$ audit (**Fig. 7b**) |
| **`MouseEmbryo`** | [`MouseEmbryo/unseen_cell_bs16_fold0.json`](MouseEmbryo/unseen_cell_bs16_fold0.json) | RNA + 3 mCG views (+ Enhancer) | `4,000` / `16` | 5-fold unseen-cell prediction, step-matched (**Fig. 3, Fig. 7c**) |
| **`MouseEmbryo`** | [`MouseEmbryo/same_cell_mask50_bs16.json`](MouseEmbryo/same_cell_mask50_bs16.json) | RNA + 3 mCG views (+ Enhancer) | `4,000` / `16` | Same-cell 10%–90% sparse regional masking (**Fig. 4**) |
| **`PBMC WTJW969`** | [`PBMC/integration_common_seed42.json`](PBMC/integration_common_seed42.json) | RNA + 2 mCG views (Promoter, Gene body) | `4,000` / `64` | Strict common-panel label-free integration (**Fig. 2, Fig. S2**) |
| **`PBMC WTJW969`** | [`PBMC/integration_full_seed42.json`](PBMC/integration_full_seed42.json) | RNA + 3 mCG views (+ Enhancer) | `2,000` / `64` | Full 3-view PBMC integration (**Fig. S2**) |
| **`PBMC WTJW969`** | [`PBMC/unseen_cell_fold0.json`](PBMC/unseen_cell_fold0.json) | RNA + 3 mCG views (+ Enhancer) | `7,000` / `64` | 5-fold unseen-cell RNA → DNAm prediction (**Fig. 3d**) |
| **`PBMC WTJW969`** | [`PBMC/same_cell_mask50.json`](PBMC/same_cell_mask50.json) | RNA + 3 mCG views (+ Enhancer) | `7,000` / `64` | Same-cell 10%–90% sparse regional masking (**Fig. 4**) |
| **`OF1A` / LODO** | [`OF1A/lodo_UMB5580_to_UMB5577.json`](OF1A/lodo_UMB5580_to_UMB5577.json) | RNA + 6 mCG/mCH views | `8,000` / `64` | Reciprocal cross-donor LODO transfer (**Fig. 5a**) |
| **`OF1A` / Zero-shot** | [`OF1A/source_gse140493_fold0.json`](OF1A/source_gse140493_fold0.json) | RNA + 6 mCG/mCH views | `8,000` / `64` | Zero-shot `GSE140493 (hg19) → OF1A (GRCh38)` transfer (**Fig. 5b–c**) |

## Causal Ablation Configs (**Fig. 7a, Fig. S9**)

| Ablation Variant | Configuration | Key Switch vs. `scMeReg-Full` |
| :--- | :--- | :--- |
| **`w/o gate`** | [`Ablations/unseen_no_gate_fold0.json`](Ablations/unseen_no_gate_fold0.json) | `model.gate_mode = "uniform"`, `loss_weights.gate_entropy = 0.0` |
| **`w/o cov.`** | [`Ablations/unseen_no_explicit_coverage_fold0.json`](Ablations/unseen_no_explicit_coverage_fold0.json) | `model.gate_mode = "uniform"`, `model.explicit_coverage_conditioning = false`, `loss_weights.gate_entropy = 0.0` |
| **`w/o GCCA + graph`** | [`Ablations/integration_no_cell_structure_seed24.json`](Ablations/integration_no_cell_structure_seed24.json) | `loss_weights.cca_anchor = 0.0`, `loss_weights.cell_graph = 0.0` |
| **`w/o InfoNCE`** | [`Ablations/integration_no_contrastive_seed24.json`](Ablations/integration_no_contrastive_seed24.json) | `loss_weights.paired_contrastive = 0.0` |

See [../../docs/EXPERIMENTS_AND_HYPERPARAMETERS.md](../../docs/EXPERIMENTS_AND_HYPERPARAMETERS.md) for full training schedules, preprocessing thresholds, and downstream statistical criteria.
