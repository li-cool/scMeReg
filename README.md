# scMeReg

[![CI](https://github.com/li-cool/scMeReg/actions/workflows/ci.yml/badge.svg)](https://github.com/li-cool/scMeReg/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/li-cool/scMeReg?style=flat)](https://github.com/li-cool/scMeReg/stargazers)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**scMeReg** (**s**ingle-**c**ell **Me**thylation **Reg**ulatory modeling) is a coverage-aware multi-view variational autoencoder for paired single-cell transcriptomics and functionally annotated regional DNA methylation (snmCAT-seq, snmCT-seq, scNMT-seq).

By decoupling promoter, gene-body, and enhancer views across CpG (mCG) and non-CpG (mCH) contexts, fusing available modalities via coverage-adaptive gating, and modeling observed methylated counts with a **sparse conditional Beta–Binomial likelihood** (strictly omitting unobserved $C_{ir} = 0$ entries without zero- or mean-imputation), **scMeReg** unifies:

- **Cross-species multimodal integration** and epigenomics-driven subpopulation discovery
- **Unseen-cell multi-region mCG/mCH prediction** resolving enhancer $\Delta\mathrm{mCG}$ mean collapse
- **Same-cell 10%–90% sparse regional masking imputation** preserving cell structure and DMRs
- **Cross-donor and zero-shot cross-platform/cross-genome transfer** (`snmCAT-seq hg19 → snmCT-seq GRCh38`)
- **Pure-RNA zero-shot developmental epigenetic decoding** corroborated by real methylomes and snATAC-seq
- **Mechanistic interpretability and calibrated per-entry predictive uncertainty** ($\mathrm{SD}_{\mathrm{total}}$)

---

## Directory structure

```text
scMeReg/
├── scmereg_full/        # Main scMeReg Python package (model.py SHA-256: c195b6e2d90a)
├── data/                # Dataset accession guide and locked cohort/task JSON configs
├── evaluation/          # Method benchmarking CLI, task evaluation scripts, and numerical tables
├── experiments/         # Biological case studies (postnatal PFC decoding) and CPU smoke test
├── docs/                # Usage tutorials, hyperparameter specs, and figure-to-table index
├── tests/               # Unit tests for model, preprocessing, and cross-validation (pytest)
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
# pip install -r env/requirements-scib.txt   # optional for scIB graph metrics
```

---

## Usage and tutorials

Run the self-contained CPU smoke test (~5 seconds) to verify installation, paired coverage-adaptive gating, zero-shot RNA-only inference, Beta–Binomial + Monte Carlo uncertainty ($\mathrm{SD}_{\mathrm{total}}$), and bundled benchmark tables:

```bash
python experiments/run_smoke_test.py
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

To reproduce the exact codebase, benchmarks, and case studies reported in the manuscript, follow the workflow below (analogous to `gao-lab/GLUE`):

1. Check out release tag `v1.0.0`:
   ```bash
   git checkout tags/v1.0.0
   ```
2. Create the Python environment from `env.yaml` and install `scmereg_full` in editable mode.
3. Prepare input datasets following **[data/README.md](data/README.md)** and **[data/DATA_AVAILABILITY.md](data/DATA_AVAILABILITY.md)** (locked configurations are under [`data/configs/`](data/configs/)).
4. Run method benchmarks under **[evaluation/](evaluation/README.md)** (single GPU; peak VRAM **0.9–1.1 GB** across all tasks: **6.3 min/fold** on `MouseEmbryo`, **14.4 min/fold** on `PBMC`, **35.7 min/fold** on `GSE140493`).
5. Run biological case studies under **[experiments/](experiments/README.md)**.

| Task Module | Directory | Manuscript Correspondence |
| :--- | :--- | :--- |
| **Core Model & Architecture** | [`scmereg_full/model.py`](scmereg_full/model.py), [`data/configs/`](data/configs/) | **Fig. 1** |
| **Multimodal Integration** | [`evaluation/integration/`](evaluation/integration/) | **Fig. 2** & **Figs. S1–S3** |
| **Unseen-Cell Prediction** | [`evaluation/unseen_cell_prediction/`](evaluation/unseen_cell_prediction/) | **Fig. 3** & **Figs. S4–S5** |
| **Same-Cell Masking Imputation** | [`evaluation/same_cell_imputation/`](evaluation/same_cell_imputation/) | **Fig. 4** & **Figs. S7–S8** |
| **Cross-Donor & Cross-Platform Transfer** | [`evaluation/cross_platform_transfer/`](evaluation/cross_platform_transfer/) | **Fig. 5** |
| **Postnatal PFC Developmental Decoding** | [`experiments/postnatal_development/`](experiments/postnatal_development/) | **Fig. 6** & **Fig. S6** |
| **Causal Ablations, Audits & Uncertainty** | [`evaluation/ablation_and_uncertainty/`](evaluation/ablation_and_uncertainty/) | **Fig. 7** & **Figs. S9–S10** |

Detailed documentation:
- Full hyperparameter and training specifications: **[docs/EXPERIMENTS_AND_HYPERPARAMETERS.md](docs/EXPERIMENTS_AND_HYPERPARAMETERS.md)**
- Complete figure-to-table index: **[docs/SOURCE_DATA.md](docs/SOURCE_DATA.md)**
- Public GEO accessions and Zenodo large-asset guide: **[data/DATA_AVAILABILITY.md](data/DATA_AVAILABILITY.md)**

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
