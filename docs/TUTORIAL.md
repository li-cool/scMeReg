# scMeReg Tutorials and Usage Guide

This guide walks through the five standard workflows of `scMeReg`: input data structure, paired multimodal integration, RNA-only cross-modal prediction, same-cell sparse regional masking imputation, and coverage-conditioned per-entry risk scoring.

---

## 1. Input Data Format

`scMeReg` operates on paired single-cell RNA and functionally annotated regional DNA methylation assays stored in a unified `AnnData` (`.h5ad`) format:

- **RNA (`adata.X`)**: Raw non-negative integer UMI/read counts (`cells × genes`). Do not pre-log-transform `adata.X` before passing it to `scMeReg`; internal log-normalization and library-size scaling are handled inside `scmereg.preprocessing`.
- **Regional DNA methylation views**: Sparse `(mc, cov)` count blocks (`cells × regions`) for each functional region and cytosine context (e.g., `promoter_mCG`, `gene_body_mCG`, `enhancer_mCG`, and optionally `promoter_mCH`, `gene_body_mCH`, `enhancer_mCH` for neuronal tissues).
  - $C_{ir} > 0, M_{ir} = 0$ is preserved strictly as an observed unmethylated zero.
  - $C_{ir} = 0$ is treated strictly as structural missingness (`NA`) and omitted from the conditional Beta–Binomial likelihood (encoder inputs use empirical-Bayes shrinkage toward the training-fold region prior $\pi_r$).

See [`../data/README.md`](../data/README.md) for public dataset accessions and locked configuration files.

---

## 2. Paired Multimodal Integration

Prepare fold/view features and train a joint representation using any locked configuration under `data/configs/`:

```bash
# Dry-run inspection of planned inputs and outputs
python evaluation/integration/run_integration.py prepare --config data/configs/GSE140493/integration_common_seed42.json
python evaluation/integration/run_integration.py train   --config data/configs/GSE140493/integration_common_seed42.json

# Execute once local input H5AD paths are populated in the config
python evaluation/integration/run_integration.py train   --config data/configs/GSE140493/integration_common_seed42.json --execute
```

To recompute raw-embedding clustering metrics (`ARI`, `NMI`, `AMI`, `FMI`) and optional `scIB` biological conservation / batch mixing scores:

```bash
python evaluation/integration/recompute_metrics.py \
  --embedding outputs/latent.npy \
  --metadata outputs/cell_metadata.tsv \
  --label-key major_label \
  --with-scib
```

---

## 3. RNA-Only Cross-Modal Prediction

At inference time, always use `model.rna_only_forward(batch, sample=False)` (or `scmereg.rna_only_forward`). It automatically zeros and disables **every** methylation encoder registered on the model—including both `mCG` and `mCH` views in six-view neuronal models—while keeping all methylation decoders active:

```python
import torch
from scmereg import ScMeReg, rna_only_forward

model.eval()
with torch.no_grad():
    out = rna_only_forward(model, batch, sample=False)
enhancer_pred = out["methylation_probability"]["enhancer_mCG"]  # shape: (n_cells, n_enhancers)
```

For direct cross-dataset or developmental generalization without target retraining (e.g., adult snmCAT-seq → external `GSE193274` snmCT-seq or pure snRNA-seq), map shared Ensembl gene IDs, standardize test RNA against training-fold statistics, and average predictions across the frozen five-fold ensemble.

---

## 4. Coverage-Conditioned Per-Entry Risk Scoring ($\mathrm{SD}_{\mathrm{total}}$)

When target or reference regional coverage $C_{ir} \ge 1$ is available, `scMeReg` computes a plug-in per-entry risk score combining analytic Beta–Binomial count variance ($\mathrm{Var}_{\mathrm{BB}}$) at the predicted probability $\hat{p}_{ir}$ with Monte Carlo latent-sampling variance ($\mathrm{Var}_{\mathrm{MC}}$, $S = 25$ stochastic passes):

```python
import numpy as np
import torch.nn.functional as F

probs = []
with torch.no_grad():
    for _ in range(25):
        o = rna_only_forward(model, batch, sample=True)
        probs.append(o["methylation_probability"]["enhancer_mCG"].cpu().numpy())

probs = np.stack(probs, axis=0)
p_hat = probs.mean(axis=0)
var_mc = probs.var(axis=0)
kappa = F.softplus(model.methylation_log_concentration["enhancer_mCG"]).detach().cpu().numpy()

# Given observed or reference coverage C >= 1
var_bb = (p_hat * (1.0 - p_hat) / cov_obs) * ((cov_obs + kappa[None, :]) / (1.0 + kappa[None, :]))
sd_total = np.sqrt(var_bb + var_mc)

# Example low-risk QC filter (lowest 20% SD_total quintile)
low_risk_mask = sd_total <= np.quantile(sd_total, 0.20)
```

> **Note**: $\mathrm{SD}_{\mathrm{total}}$ is conditioned on target regional coverage $C_{ir}$. In pure-RNA settings without target coverage, use $\mathrm{Var}_{\mathrm{MC}}$ or evaluate $\mathrm{Var}_{\mathrm{BB}}$ on a reference coverage grid.

---

## 5. Practical Recommendations

- **Small paired cohorts (< 500 training cells/fold, e.g., `MouseEmbryo`)**: Match per-epoch gradient steps by lowering `batch_size` from `64` to `16` (see [`../data/configs/MouseEmbryo/unseen_cell_bs16_fold0.json`](../data/configs/MouseEmbryo/unseen_cell_bs16_fold0.json)).
- **Ultra-shallow cohorts (e.g., SeekGene PBMC)**: Prioritize variable distal enhancers and cell-cluster-level DMR analyses.
- **High regional dropout (70%–90% masking)**: Leverage paired RNA context via `scMeReg` imputation to preserve cell-type DMR structure where unimputed calls collapse.
