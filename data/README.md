# Data and Configurations

## Public Datasets

Public single-cell datasets used in the benchmarks and experiments:

| Cohort | Assay & Genome | Accession / Portal |
| :--- | :--- | :--- |
| Human frontal cortex (`GSE140493`) | snmCAT-seq (hg19) | [GSE140493](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140493) |
| Mouse gastrulation (`MouseEmbryo`) | scNMT-seq (mm10) | [GSE121708](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE121708) / [GSE121650](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE121650) |
| Human BA46 cortex (`OF1A`) | snmCT-seq (GRCh38) | [GSE193274](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193274) |
| Postnatal human PFC (`Herring`) | snRNA-seq & snATAC-seq (GRCh38) | [GSE168408](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE168408) |
| Developing human brain DMRs | snm3C-seq (GRCh38) | [GSE213950](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE213950) |
| Human PBMC (`WTJW969`) | SeekOne DD scMethyl+RNA (GRCh38) | [SeekGene Portal](https://www.seekgene.com/datasetsdetail/scMethyl-RNA-seq-Human-PBMC-Demo-Dataset.html) |

## Input Formatting & Locked Configurations

- Use [`prepare_paired_h5ad.py`](prepare_paired_h5ad.py) to package raw integer RNA counts and sparse regional `(mc, cov)` matrices into the unified `scMeReg` `.h5ad` layout.
- The [`configs/`](configs/) directory provides 12 locked JSON configuration files across the three paired training cohorts (`GSE140493/`, `MouseEmbryo/`, and `PBMC/`). Cross-dataset transfer (`OF1A`, `Herring`) and ablation experiments programmatically adapt the primary `GSE140493` configuration. Paths use `<PROJECT_ROOT>` and resolve automatically via `scmereg.config.load_config()`.
