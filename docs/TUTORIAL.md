# scMeReg Tutorials and Usage Guide

This guide walks through the five standard workflows of `scMeReg`: input data structure, paired multimodal integration, zero-shot RNA-only cross-modal prediction, same-cell sparse regional masking imputation, and calibrated per-entry uncertainty filtering.

---

## 1. Input Data Format

`scMeReg` operates on paired single-cell RNA and functionally annotated regional DNA methylation assays stored in a unified `AnnData` (`.h5ad`) format:

- **RNA (`adata.X`)**: Raw non-negative integer UMI/read counts (`cells × genes`). Do not pre-log-transform `adata.X` before passing it to `scMeReg`; internal log-normalization and library-size scaling are handled inside `scmereg_full.preprocessing`.
- **Regional DNA methylation views**: Sparse `(mc, cov)` count blocks (`cells × regions`) for each functional region and cytosine context (e.g., `promoter_mCG`, `gene_body_mCG`, `enhancer_mCG`, and optionally `promoter_mCH`, `gene_body_mCH`, `enhancer_mCH` for neuronal tissues).
  - $C_{ir} > 0, M_{ir} = 0$ is preserved strictly as an observed unmethylated zero.
  - $C_{ir} = 0$ is treated strictly as structural missingness (`NA`) and omitted from the conditional Beta–Binomial likelihood.

See [`../data/DATA_AVAILABILITY.md`](../data/DATA_AVAILABILITY.md) for raw GEO downloads and regional aggregation rules.

---

## 2. Paired Multimodal Integration

Prepare fold/view features and train a joint representation using any locked configuration under `data/configs/`:

```bash
# Dry-run inspection of planned inputs and outputs
python evaluation/run_integration.py prepare --config data/configs/GSE140493/integration_common_seed42.json
python evaluation/run_integration.py train   --config data/configs/GSE140493/integration_common_seed42.json

# Execute once local input H5AD paths are populated in the config
python evaluation/run_integration.py train   --config data/configs/GSE140493/integration_common_seed42.json --execute
```

To recompute raw-embedding clustering metrics (`ARI`, `NMI`, `AMI`, `FMI`) and optional `scIB` biological conservation / batch mixing scores:

```bash
python evaluation/recompute_metrics.py --level major
python evaluation/recompute_metrics.py --level major --with-scib
```

---

## 3. Zero-Shot RNA-Only Cross-Modal Prediction

At inference time, `scMeReg` predicts promoter, gene-body, and enhancer methylation solely from gene expression by deactivating methylation encoders (`view_activation`) while keeping methylation decoders active (`decoder_view_activation`):

```python
import torch
from scmereg_full.model import ScMeRegFull

model.eval()
rna_only_enc = {"rna": 1.0, "promoter_mCG": 0.0, "gene_body_mCG": 0.0, "enhancer_mCG": 0.0}
all_dec = {"rna": 1.0, "promoter_mCG": 1.0, "gene_body_mCG": 1.0, "enhancer_mCG": 1.0}

with torch.no_grad():
    out = model(
        batch,
        sample=False,
        view_activation=rna_only_enc,
        decoder_view_activation=all_dec,
    )
enhancer_pred = out["methylation_probability"]["enhancer_mCG"]  # shape: (n_cells, n_enhancers)
```

For cross-platform or developmental zero-shot transfer (e.g., adult snmCAT-seq → external snmCT-seq or pure snRNA-seq), map shared Ensembl gene IDs, standardize test RNA against training-fold statistics, and average predictions across the frozen five-fold ensemble.

---

## 4. Calibrated Per-Entry Uncertainty & Quality Control Filtering

`scMeReg` natively decomposes predictive uncertainty into epistemic Monte Carlo posterior variance ($\mathrm{Var}_{\mathrm{MC}}$, $S = 25$ stochastic passes) and aleatoric Beta–Binomial count variance ($\mathrm{Var}_{\mathrm{BB}}$):

```python
import numpy as np
import torch.nn.functional as F

probs = []
with torch.no_grad():
    for _ in range(25):
        o = model(batch, sample=True, view_activation=rna_only_enc, decoder_view_activation=all_dec)
        probs.append(o["methylation_probability"]["enhancer_mCG"].cpu().numpy())

probs = np.stack(probs, axis=0)
p_hat = probs.mean(axis=0)
var_mc = probs.var(axis=0)
kappa = F.softplus(model.methylation_log_concentration["enhancer_mCG"]).detach().cpu().numpy()

# Given observed or reference coverage C >= 1
var_bb = (p_hat * (1.0 - p_hat) / cov_obs) * ((cov_obs + kappa[None, :]) / (1.0 + kappa[None, :]))
sd_total = np.sqrt(var_bb + var_mc)

# Example high-confidence QC filter (lowest 20% SD_total quintile)
high_conf_mask = sd_total <= np.quantile(sd_total, 0.20)
```

In five-fold out-of-fold benchmarks, filtering by the lowest-20% vs. highest-20% $\mathrm{SD}_{\mathrm{total}}$ quintile achieves **12.9×** enhancer MAE separation on human cortex (`GSE140493`) and **10.1×** on mouse gastrulation (`MouseEmbryo`).

---

## 5. Practical Recommendations

- **Small paired cohorts (< 500 training cells/fold, e.g., `MouseEmbryo`)**: Match per-epoch gradient steps by lowering `batch_size` from `64` to `16` (see [`../data/configs/MouseEmbryo/unseen_cell_bs16_fold0.json`](../data/configs/MouseEmbryo/unseen_cell_bs16_fold0.json)).
- **Ultra-shallow cohorts (e.g., SeekGene PBMC)**: Prioritize variable distal enhancers and cell-cluster-level DMR analyses.
- **Extreme masking ($\ge 70\%$–$90\%$ dropout)**: Switch to RNA-only inference and apply $\mathrm{SD}_{\mathrm{total}}$ confidence filtering for downstream candidate prioritization.
