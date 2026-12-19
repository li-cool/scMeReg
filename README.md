# scMeReg

**Coverage-aware multi-view variational modeling for paired single-cell transcriptomics and regional DNA methylation.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-orange.svg)](https://pytorch.org/)

`scMeReg` is a probabilistic multi-view variational autoencoder tailored to paired single-cell RNA and functionally annotated regional DNA methylation assays (e.g., snmCAT-seq, snmCT-seq, scNMT-seq). By decoupling promoter, gene-body, and enhancer views across CpG (mCG) and non-CpG (mCH) contexts, fusing available modalities via coverage-adaptive gating, and modeling observed methylated counts natively with a **sparse conditional Beta–Binomial count likelihood** (strictly omitting unobserved $C_{ir}=0$ entries without zero- or mean-imputation), `scMeReg` unifies:

1. **Cross-species multimodal integration** and epigenomics-driven subpopulation discovery (Fig. 2)
2. **Unseen-cell multi-region mCG/mCH prediction** preserving high-dynamic-range enhancer $\Delta\mathrm{mCG}$ and DMRs (Fig. 3)
3. **Same-cell 10%–90% sparse regional masking imputation** preserving cell structure and DMRs (Fig. 4)
4. **Cross-donor and zero-shot cross-platform/cross-genome transfer** (`snmCAT-seq hg19 → snmCT-seq GRCh38`, Fig. 5)
5. **Pure-RNA zero-shot developmental epigenetic decoding** corroborated by real methylomes and snATAC-seq (Fig. 6)
6. **Mechanistic interpretability and calibrated per-entry predictive uncertainty** ($\mathrm{SD}_{\mathrm{total}}$, Fig. 7)

---

## Installation

We recommend a clean Conda environment (Python `3.8.20` and PyTorch `2.4.1` with CUDA `12.1` were used for all recorded benchmarks):

```bash
git clone https://github.com/li-cool/scMeReg.git
cd scMeReg

conda create -n scmereg python=3.8.20 -y
conda activate scmereg

# Install core model package
pip install -e .

# Optional: pinned dependencies for training / evaluation / scIB
pip install -r requirements-training.txt
pip install -r requirements-evaluation.txt
# Optional for Fig. 2c scIB metrics:
# pip install -r requirements-scib.txt
```

## Quick Start (30-second CPU Smoke Test)

Verify installation, `ScMeRegFull` paired forward pass, RNA-only cross-modal inference, Beta–Binomial + Monte Carlo uncertainty computation, and bundled manuscript source-data integrity:

```bash
python examples/run_smoke_test.py
```

## Repository Structure

```text
scMeReg/
├── README.md                              # Project overview and reproducibility guide
├── LICENSE                                # MIT License
├── pyproject.toml                         # Editable Python package metadata
├── requirements-training.txt              # Training environment (PyTorch 2.4.1)
├── requirements-evaluation.txt            # Evaluation & plotting dependencies
├── requirements-scib.txt                  # Optional scIB 1.1.5 benchmark environment
├── src/scmereg_full/                      # Locked scMeReg core implementation (model.py SHA-256: c195b6e2d90a)
├── configs/                               # Locked JSON experiment configs across all cohorts & tasks
├── examples/
│   └── run_smoke_test.py                  # Self-contained CPU verification script
├── scripts/
│   ├── core/                              # Training and metric recomputation entrypoints
│   └── plotting/                          # Publication figure scripts (Figs. 2–7 & FigS9–S10)
├── source_data/                           # Lightweight numerical source tables organized by Figure (Figs. 2–7)
└── docs/
    ├── EXPERIMENTS_AND_HYPERPARAMETERS.md # Complete architecture, loss, batch_size, and benchmark specs
    ├── SOURCE_DATA.md                     # Figure-by-figure source data and script mapping
    └── DATA_AVAILABILITY.md               # Public GEO/dataset accessions & Zenodo archive guide
```

---

## Reproducing Manuscript Figures & Analyses

| Manuscript Figure | Core Scope | Source Data | Plotting / Analysis Scripts |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | Method overview & statistical mismatches | Model code [`src/scmereg_full/model.py`](src/scmereg_full/model.py) & [`configs/`](configs/) | Conceptual schematic |
| **Fig. 2** & **Figs. S1–S3** | Unified 10-method cross-species integration (`GSE140493`, `MouseEmbryo`, `PBMC`) & `CUX2` subpopulations | [`source_data/Fig2_integration/`](source_data/Fig2_integration/) | [`scripts/plotting/Fig2_integration/`](scripts/plotting/Fig2_integration/) |
| **Fig. 3** & **Figs. S4–S5** | 5-core-method unseen-cell prediction, enhancer $\Delta\mathrm{mCG}$ collapse resolution, & 10-view DMR recovery | [`source_data/Fig3_unseen_cell_prediction/`](source_data/Fig3_unseen_cell_prediction/) | [`scripts/plotting/Fig3_unseen_cell_prediction/`](scripts/plotting/Fig3_unseen_cell_prediction/) |
| **Fig. 4** & **Figs. S7–S8** | 10%–90% same-cell sparse regional masking imputation, clustering recovery, & DMR fidelity | [`source_data/Fig4_same_cell_imputation/`](source_data/Fig4_same_cell_imputation/) | [`scripts/plotting/Fig4_same_cell_imputation/`](scripts/plotting/Fig4_same_cell_imputation/) |
| **Fig. 5** & **Suppl. OF1A** | Cross-donor LODO (`UMB5580 ↔ UMB5577`) & zero-shot transfer (`GSE140493 → OF1A`) | [`source_data/Fig5_cross_donor_and_OF1A_transfer/`](source_data/Fig5_cross_donor_and_OF1A_transfer/) | [`scripts/plotting/Fig5_cross_donor_and_OF1A_transfer/`](scripts/plotting/Fig5_cross_donor_and_OF1A_transfer/) |
| **Fig. 6** & **Fig. S6** | Pure-RNA postnatal PFC decoding (`Herring`), `GSE213950` ROC, snATAC-seq, `EGR` motifs, & gene-body GO | [`source_data/Fig6_postnatal_development/`](source_data/Fig6_postnatal_development/) | [`scripts/plotting/Fig6_postnatal_development/`](scripts/plotting/Fig6_postnatal_development/) |
| **Fig. 7** & **Figs. S9–S10** | 35 causal ablations, cross-species gating/$\kappa_r$ audits, uncertainty calibration, HVG sweep, & runtime | [`source_data/Fig7_ablation_mechanism_uncertainty/`](source_data/Fig7_ablation_mechanism_uncertainty/) | [`scripts/plotting/Fig7_ablation_mechanism_uncertainty/`](scripts/plotting/Fig7_ablation_mechanism_uncertainty/) |

See [`docs/EXPERIMENTS_AND_HYPERPARAMETERS.md`](docs/EXPERIMENTS_AND_HYPERPARAMETERS.md) for all model hyperparameters and dataset-specific settings, [`docs/SOURCE_DATA.md`](docs/SOURCE_DATA.md) for table-level mappings, and [`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md) for raw dataset links and Zenodo checkpoint archiving instructions.

---

## Hardware & Runtime Summary

All experiments run comfortably on a **single workstation GPU** (benchmarked on 1× NVIDIA A100-40GB PCIe; peak VRAM **0.9–1.1 GB** across all tasks):

| Cohort | Cells / Nuclei | Methylation Views | Unseen-Cell Runtime / Fold (`scMeReg-Full`) | Peak GPU VRAM |
| :--- | :---: | :---: | :---: | :---: |
| `MouseEmbryo` (scNMT-seq, mm10) | 690 | 3 (mCG) | **6.3 min** (`batch_size = 16`) | 1.1 GB (0.9 GB integ.) |
| `PBMC WTJW969` (SeekGene, GRCh38) | 2,196 | 3 (mCG) | **14.4 min** (`batch_size = 64`) | 1.1 GB |
| `GSE140493` (snmCAT-seq, hg19) | 4,357 | 6 (mCG + mCH) | **35.7 min** (`batch_size = 64`) | 1.1 GB |

## License

This project is released under the [MIT License](LICENSE).
