# scMeReg

[![CI](https://github.com/li-cool/scMeReg/actions/workflows/ci.yml/badge.svg)](https://github.com/li-cool/scMeReg/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/li-cool/scMeReg?style=flat)](https://github.com/li-cool/scMeReg/stargazers)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**scMeReg** (**s**ingle-**c**ell **Me**thylation **Reg**ulatory modeling) is a coverage-aware multi-view variational autoencoder for paired single-cell transcriptomics and functionally annotated regional DNA methylation (snmCAT-seq, snmCT-seq, scNMT-seq).

By decoupling promoter, gene-body, and enhancer views across CpG (mCG) and non-CpG (mCH) contexts, fusing available modalities via coverage-adaptive gating, and modeling observed methylated counts with a **sparse conditional Beta–Binomial likelihood** (strictly omitting unobserved $C_{ir} = 0$ entries without zero- or mean-imputation), **scMeReg** unifies:

- **Cross-species multimodal integration** and epigenomics-driven subpopulation discovery (**Fig. 2**)
- **Unseen-cell multi-region mCG/mCH prediction** resolving enhancer $\Delta\mathrm{mCG}$ mean collapse (**Fig. 3**)
- **Same-cell 10%–90% sparse regional masking imputation** preserving cell structure and DMRs (**Fig. 4**)
- **Cross-donor and zero-shot cross-platform/cross-genome transfer** (`snmCAT-seq hg19 → snmCT-seq GRCh38`, **Fig. 5**)
- **Pure-RNA zero-shot developmental epigenetic decoding** corroborated by real methylomes and snATAC-seq (**Fig. 6**)
- **Mechanistic interpretability and calibrated per-entry predictive uncertainty** ($\mathrm{SD}_{\mathrm{total}}$, **Fig. 7**)

---

## Directory structure

```text
scMeReg/
├── src/scmereg_full/    # Core scMeReg Python package (model.py SHA-256: c195b6e2d90a)
├── configs/             # Locked JSON experiment configurations across all cohorts & tasks
├── source_data/         # Lightweight numerical source tables organized by Figure (Figs. 2–7)
├── scripts/             # Core training/evaluation entrypoints and manuscript plotting scripts
├── examples/            # Self-contained CPU smoke test (run_smoke_test.py)
├── tests/               # Unit tests for model, preprocessing, and cross-validation (pytest)
├── docs/                # Tutorials, hyperparameter specs, source-data map, and data availability
├── env/                 # Optional pinned pip requirement lists (training / evaluation / scib)
├── env.yaml             # Reproducible Conda environment specification
├── pyproject.toml       # Editable package metadata
├── LICENSE              # MIT License
└── README.md            # Project overview
```

---

## Installation

We recommend installing `scMeReg` in a dedicated Conda environment (Python `3.8.20`, PyTorch `2.4.1`, CUDA `12.1` for GPU training):

### Conda (Recommended)

```bash
git clone https://github.com/li-cool/scMeReg.git
cd scMeReg

conda env create -f env.yaml
conda activate scmereg
pip install -e . --no-deps
```

### Pip

```bash
git clone https://github.com/li-cool/scMeReg.git
cd scMeReg

# Core package (CPU or existing PyTorch GPU environment)
pip install -e .

# Optional pinned requirements for training / evaluation / scIB
pip install -r env/requirements-training.txt
pip install -r env/requirements-evaluation.txt
# pip install -r env/requirements-scib.txt   # optional for Fig. 2c scIB metrics
```

---

## Usage and tutorials

Run the self-contained CPU smoke test (~5 seconds) to verify installation, paired coverage-adaptive gating, zero-shot RNA-only inference, Beta–Binomial + Monte Carlo uncertainty ($\mathrm{SD}_{\mathrm{total}}$), and bundled source tables:

```bash
python examples/run_smoke_test.py
```

For step-by-step usage examples (data formatting, paired integration, RNA-only cross-modal prediction, uncertainty QC filtering, and practical cohort guidance), see **[docs/TUTORIAL.md](docs/TUTORIAL.md)**.

---

## Development

To install testing dependencies and run the unit test suite (23 tests, ~4 seconds on CPU):

```bash
pip install -e ".[test]"
pytest -q
```

---

## Reproduce results

To reproduce the exact codebase and locked configurations used in the manuscript, check out release tag `v1.0.0`:

```bash
git checkout tags/v1.0.0
```

All experiments run on a **single GPU** (benchmarked on 1× NVIDIA A100-40GB PCIe; peak VRAM **0.9–1.1 GB** across all tasks: **6.3 min/fold** on `MouseEmbryo`, **14.4 min/fold** on `PBMC`, **35.7 min/fold** on `GSE140493`).

| Manuscript Figure | Core Analysis | Source Data | Scripts |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | Method overview & statistical mismatches | [`src/scmereg_full/model.py`](src/scmereg_full/model.py), [`configs/`](configs/) | Conceptual schematic |
| **Fig. 2** & **Figs. S1–S3** | 10-method cross-species integration & `CUX2` subpopulations | [`source_data/Fig2_integration/`](source_data/Fig2_integration/) | [`scripts/plotting/Fig2_integration/`](scripts/plotting/Fig2_integration/) |
| **Fig. 3** & **Figs. S4–S5** | 5-core-method unseen-cell prediction & enhancer $\Delta\mathrm{mCG}$ DMRs | [`source_data/Fig3_unseen_cell_prediction/`](source_data/Fig3_unseen_cell_prediction/) | [`scripts/plotting/Fig3_unseen_cell_prediction/`](scripts/plotting/Fig3_unseen_cell_prediction/) |
| **Fig. 4** & **Figs. S7–S8** | 10%–90% same-cell sparse regional masking imputation | [`source_data/Fig4_same_cell_imputation/`](source_data/Fig4_same_cell_imputation/) | [`scripts/plotting/Fig4_same_cell_imputation/`](scripts/plotting/Fig4_same_cell_imputation/) |
| **Fig. 5** & **Suppl. OF1A** | Cross-donor LODO & zero-shot `GSE140493 → OF1A` transfer | [`source_data/Fig5_cross_donor_and_OF1A_transfer/`](source_data/Fig5_cross_donor_and_OF1A_transfer/) | [`scripts/plotting/Fig5_cross_donor_and_OF1A_transfer/`](scripts/plotting/Fig5_cross_donor_and_OF1A_transfer/) |
| **Fig. 6** & **Fig. S6** | Pure-RNA postnatal PFC decoding (`Herring`, `GSE213950`, snATAC-seq) | [`source_data/Fig6_postnatal_development/`](source_data/Fig6_postnatal_development/) | [`scripts/plotting/Fig6_postnatal_development/`](scripts/plotting/Fig6_postnatal_development/) |
| **Fig. 7** & **Figs. S9–S10** | Causal ablations, cross-species gating/$\kappa_r$, uncertainty, HVG & runtime | [`source_data/Fig7_ablation_mechanism_uncertainty/`](source_data/Fig7_ablation_mechanism_uncertainty/) | [`scripts/plotting/Fig7_ablation_mechanism_uncertainty/`](scripts/plotting/Fig7_ablation_mechanism_uncertainty/) |

Detailed documentation:
- Full hyperparameter and training specifications: **[docs/EXPERIMENTS_AND_HYPERPARAMETERS.md](docs/EXPERIMENTS_AND_HYPERPARAMETERS.md)**
- Complete figure-to-table index: **[docs/SOURCE_DATA.md](docs/SOURCE_DATA.md)**
- Public GEO accessions and Zenodo large-asset guide: **[docs/DATA_AVAILABILITY.md](docs/DATA_AVAILABILITY.md)**

---

## Citation

If you find **scMeReg** useful in your research, please cite:

```bibtex
@article{scMeReg2026,
  title   = {Coverage-aware multi-view variational modeling resolves the sparsity--resolution trade-off in paired single-cell transcriptomics and regional DNA methylation},
  author  = {Li, et al.},
  journal = {Manuscript submitted},
  year    = {2026},
  url     = {https://github.com/li-cool/scMeReg}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
