# scMeReg

[![CI](https://github.com/li-cool/scMeReg/actions/workflows/ci.yml/badge.svg)](https://github.com/li-cool/scMeReg/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**scMeReg** is a coverage-aware multi-view deep generative model for single-cell transcriptomic and regional DNA methylation integration, sparse imputation, and RNA-only cross-modal prediction.

## Installation

```bash
git clone https://github.com/li-cool/scMeReg.git
cd scMeReg

conda env create -f env.yaml
conda activate scmereg
pip install -e . --no-deps
```

Or install directly with `pip` into an existing PyTorch environment:

```bash
pip install -e .
```

## Usage and tutorials

Verify the installation with a fast CPU smoke test (~5 s):

```bash
python experiments/run_smoke_test.py
```

See **[docs/TUTORIAL.md](docs/TUTORIAL.md)** for input formatting, multimodal integration, RNA-only cross-modal prediction, and error-risk scoring examples.

## Development

```bash
pip install -e ".[test]"
pytest -q
```

## Reproduce results

1. Set up the Python environment using [`env.yaml`](env.yaml) and install `scmereg` in editable mode.
2. Follow [`data/README.md`](data/README.md) to obtain public datasets, build paired `.h5ad` inputs via [`data/prepare_paired_h5ad.py`](data/prepare_paired_h5ad.py), and inspect locked configurations under [`data/configs/`](data/configs/).
3. Run method evaluation pipelines under [`evaluation/`](evaluation/) (integration, unseen-cell prediction, same-cell masking imputation, cross-dataset transfer, and ablations/risk ranking).
4. Run downstream postnatal cortical development decoding under [`experiments/`](experiments/).

## License

This project is licensed under the [MIT License](LICENSE).
