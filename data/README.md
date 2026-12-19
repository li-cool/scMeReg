# Data Preparation and Experiment Configurations

This directory contains public dataset download instructions, genomic annotation specifications, and locked JSON configuration snapshots across all cohorts and evaluation tasks:

- [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md) — Public GEO accessions (`GSE140493`, `GSE121650`/`GSE121708`, `GSE193274`/`GSM5778239`, `GSE168408`, `GSE213950`), SeekGene PBMC portal, reference genomic annotations (`GENCODE`, `Ensembl`, `PsychENCODE DER-03a`, `ENCODE cCREs`, `JASPAR 2024`), and Zenodo large-asset checklist.
- [`configs/`](configs/README.md) — 18 locked JSON configuration files covering:
  - `GSE140493/` (human frontal cortex snmCAT-seq)
  - `MouseEmbryo/` (mouse gastrulation scNMT-seq)
  - `PBMC/` (human PBMC SeekGene ultra-shallow cohort)
  - `OF1A/` (cross-donor LODO and zero-shot `hg19 → GRCh38` transfer)
  - `Ablations/` (causal ablation switches for gating, coverage conditioning, GCCA + cell-graph, and paired InfoNCE)

All 18 configurations are validated automatically in CI via `scmereg_full.config.load_config()`.
