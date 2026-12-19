# Experiments and Hyperparameters

This document records the exact architecture, loss weights, training schedules, preprocessing thresholds, and evaluation protocols underlying all experiments in the `scMeReg` manuscript. Locked JSON configuration snapshots are provided in [`../data/configs/`](../data/configs/).

---

## 1. Curated Datasets and Regional Quantification

| Cohort | Assay & Genome | Cells / Nuclei | Methylation Views | Primary Role |
| :--- | :--- | :---: | :--- | :--- |
| **`GSE140493`** | Human PFC snmCAT-seq (hg19) | 4,357 (4,314 labeled, 20 classes / 64 subtypes) | 6 views: Promoter (TSS ± 2 kb), Gene body (GENCODE v28lift37), Enhancer (PsychENCODE DER-03a) × HCG/HCH | Primary human benchmark (Figs. 2–5, 7) |
| **`MouseEmbryo`** | Mouse gastrulation scNMT-seq (mm10) | 690 ($\ge 1,000$ CpGs, $\ge 500$ genes; E4.5–E7.5) | 3 mCG views: Promoter, Gene body (Ensembl GRCm38.102), Enhancer (ENCODE V3 mm10-cCREs ± 500 bp) | Cross-species benchmark (Figs. 2–4, 7) |
| **`OF1A`** (`GSM5778239`) | Human BA46 snmCT-seq (GRCh38) | 3,269 (3,232 labeled) | 6 views: GENCODE v37 Promoter/Gene body + `liftOver` PsychENCODE Enhancers × CG/CH | Zero-shot 4-fold domain-shift transfer (Fig. 5) |
| **`Herring` (`GSE168408`) + `GSE213950`** | Postnatal human PFC snRNA-seq + snATAC-seq + snm3C-seq (GRCh38) | 42,252 RNA nuclei (24 donors, 2d–40y); 15 ATAC libraries (31,541 excitatory nuclei) | Adult-variable panel: 3,541 promoters, 3,531 gene bodies, 4,692 enhancers | Pure-RNA developmental decoding & validation (Fig. 6) |
| **`PBMC WTJW969`** | SeekGene scMethyl+RNA (GRCh38) | 2,196 (median RNA library 1,865) | 3 mCG views: GENCODE v44 Promoter/Gene body + ENCODE SCREEN v4 Enhancers | Ultra-shallow boundary cohort (Supplements & Fig. 3d) |

All raw RNA inputs were verified as non-negative integer counts (`non_int = 0`, zero double-normalization); all regional methylation observations strictly preserved $C_{ir} > 0, M_{ir} = 0$ as unmethylated zero and $C_{ir} = 0$ as structural missingness (`NA`).

---

## 2. Feature Selection (Strict Fold-Internal Fitting)

- **RNA HVG Selection**:
  - Eligibility: expressed in $\ge \max(20, \lceil 0.01 n \rceil)$ fitting cells with total count $\ge 50$.
  - Normalization: $X_{ig} = \log[1 + 10^4 Y_{ig} / \max(L_i, 1)]$, binned into $\le 20$ mean-expression quantiles and ranked by within-bin standardized variance-to-mean ratio.
  - Selected counts: **4,000 HVGs** (`GSE140493` Common/Full integration, `PBMC` Common integration, and all `MouseEmbryo` tasks), **8,000 HVGs** (`GSE140493` prediction/masking and `OF1A`/LODO transfer), **2,000 HVGs** (`PBMC` Full integration), and **7,000 HVGs** (`PBMC` prediction/masking), standardized ($\mathrm{sd} \ge 10^{-3}$) and clipped to $[-10, 10]$.
- **Regional DNA Methylation Selection**:
  - Eligibility: observed in $\ge \max(20, \lceil f n \rceil)$ fitting cells with total coverage $\ge 50$, where $f = 0.10$ for `GSE140493` / `PBMC` integration and $f = 0$ for all fold-internal prediction, masking, `OF1A` transfer, and `MouseEmbryo` protocols.
  - RBF-kernel SVR ($C = 2, \varepsilon = 0.05$) regressing $D_r = \log[1 + s_r^2 / \max\{\mu_r(1-\mu_r), 10^{-6}\}]$ on $\mathrm{logit}(\mu_r)$, $\log(1+\bar{C}_r)$, and observed cell fraction; retaining top 10% positive residuals (capped at 4,000–8,000 promoters/gene bodies on human cohorts, 6,000 on `MouseEmbryo`, and 10,000 enhancers).

---

## 3. Model Architecture and Loss Hyperparameters (`ScMeRegFull`)

Core implementation: [`../scmereg_full/model.py`](../scmereg_full/model.py) (SHA-256: `c195b6e2d90a`).

| Component | Parameter | Value |
| :--- | :--- | :--- |
| **Encoders** | Architecture | Per-view 2-hidden-layer MLP (`width = 256`, LayerNorm, GELU, `dropout = 0.1`) |
| **Latent Spaces** | Shared / Private dim | `latent_dim = 32`, `private_dim = 16` (log-variance clipped to $[-8, 8]$) |
| **Methylation Inputs** | Dual channels | Posterior-shrunk rate $\widetilde{y}_{ir} = (M_{ir}+10\pi_r)/(C_{ir}+10)$ + normalized log-coverage $b_{ir} \in [0, 1]$ |
| **Coverage-Adaptive Gating** | Mix & view priors | $z_i = \sum_{v \in \mathcal{A}_i} (0.75 a_{iv} + 0.25 t_{iv}) z_{iv}$; $\rho_v = 1.0$ (core views), $0.5$ (enhancer mCG, promoter/body mCH), $0.25$ (enhancer mCH) |
| **RNA Likelihood** | Distribution | Negative Binomial with gene-specific dispersion $\theta_g$ |
| **Methylation Likelihood** | Distribution | Sparse conditional Beta–Binomial over $C_{ir} > 0$ only with region-specific concentration $\kappa_r$ (initialized at $\kappa_r = 10$) |
| **Auxiliary Losses** | Weights & curricula | KL (`0.001`, 0–25%); 32-d MAXVAR-GCCA anchor MSE (`0.2`, 10–40%); bidirectional InfoNCE ($\tau=0.2$, `0.1`, 10–40%); 15-NN cosine cell graph (`0.05`, 35–65%); Ensembl gene–region linear prior (`0.01`, 45–75%); gating KL + entropy (`0.001`, 10–30%) |
| **Optimizer & Precision** | Schedule | AdamW (`lr = 5e-4`, `weight_decay = 1e-4`), bfloat16 mixed precision (float32 special functions), ReduceLROnPlateau from epoch 150 |

---

## 4. Task-Specific Training Settings and Random Seeds

| Task | Cohort | Active DNAm Views | `n_hvg` | `batch_size` | `max / min / curr` Epochs | Splits / Seeds | Locked Config Snapshot |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **Integration (Common)** | `GSE140493` | 2 mCG (Prom, Body) | 4,000 | 64 | `400 / 180 / 200` | 5 model seeds × 5 k-means seeds | [`data/configs/GSE140493/integration_common_seed42.json`](../data/configs/GSE140493/integration_common_seed42.json) |
| **Integration (Full / CUX2)** | `GSE140493` | 6 mCG/mCH | 4,000 | 64 | `400 / 180 / 200` | seed 42 (Leiden res 1.45) | [`data/configs/GSE140493/integration_full_seed42.json`](../data/configs/GSE140493/integration_full_seed42.json) |
| **Integration (Common)** | `MouseEmbryo` | 2 mCG (Prom, Body) | 4,000 | 64 | `260 / 140 / 150` | 3 model seeds (`42, 73, 101`) × 5 k-means seeds | [`data/configs/MouseEmbryo/integration_common_seed42.json`](../data/configs/MouseEmbryo/integration_common_seed42.json) |
| **Integration (Full / Fig. 7b)** | `MouseEmbryo` | 3 mCG (+ Enh) | 4,000 | 64 | `260 / 140 / 150` | 3 model seeds (`42, 73, 101`) | [`data/configs/MouseEmbryo/integration_full_seed42.json`](../data/configs/MouseEmbryo/integration_full_seed42.json) |
| **Integration (Common)** | `PBMC WTJW969` | 2 mCG (Prom, Body) | 4,000 | 64 | `400 / 180 / 200` | seed 42 (label-free 15-NN & Leiden res 0.7) | [`data/configs/PBMC/integration_common_seed42.json`](../data/configs/PBMC/integration_common_seed42.json) |
| **Integration (Full)** | `PBMC WTJW969` | 3 mCG (+ Enh) | 2,000 | 64 | `400 / 180 / 200` | seed 42 | [`data/configs/PBMC/integration_full_seed42.json`](../data/configs/PBMC/integration_full_seed42.json) |
| **Unseen-Cell Prediction** | `GSE140493` | 6 mCG/mCH | 8,000 | 64 | `400 / 180 / 200` | `KFold(5, shuffle=True, random_state=42)` + 10% inner val | [`data/configs/GSE140493/unseen_cell_fold0.json`](../data/configs/GSE140493/unseen_cell_fold0.json) |
| **Unseen-Cell Prediction** | `PBMC WTJW969` | 3 mCG (+ Enh) | 7,000 | 64 | `400 / 180 / 200` | 5-fold + 10% inner val | [`data/configs/PBMC/unseen_cell_fold0.json`](../data/configs/PBMC/unseen_cell_fold0.json) |
| **Unseen-Cell Prediction** | `MouseEmbryo` | 3 mCG (+ Enh) | 4,000 | **16** (step-matched) | `260 / 70 / 80` | 5-fold (`31` steps/epoch vs `49` on `GSE140493`) | [`data/configs/MouseEmbryo/unseen_cell_bs16_fold0.json`](../data/configs/MouseEmbryo/unseen_cell_bs16_fold0.json) |
| **Same-Cell Masking (10–90%)** | `GSE140493` | 6 mCG/mCH | 8,000 | 64 | `400 / 180 / 200` | 5 nested mask levels (`10, 30, 50, 70, 90%`; 3 seeds) | [`data/configs/GSE140493/same_cell_mask50.json`](../data/configs/GSE140493/same_cell_mask50.json) |
| **Same-Cell Masking (10–90%)** | `PBMC WTJW969` | 3 mCG (+ Enh) | 7,000 | 64 | `400 / 180 / 200` | 5 nested mask levels (`10, 30, 50, 70, 90%`) | [`data/configs/PBMC/same_cell_mask50.json`](../data/configs/PBMC/same_cell_mask50.json) |
| **Same-Cell Masking (10–90%)** | `MouseEmbryo` | 3 mCG (+ Enh) | 4,000 | **16** | `200 / 25 / 40` | 5 nested mask levels (`10, 30, 50, 70, 90%`) | [`data/configs/MouseEmbryo/same_cell_mask50_bs16.json`](../data/configs/MouseEmbryo/same_cell_mask50_bs16.json) |
| **Cross-Donor LODO & OF1A** | `GSE140493 ↔ OF1A` | 6 mCG/mCH | 8,000 | 64 | `400 / 180 / 200` | 2-fold reciprocal LODO + 5-fold frozen zero-shot ensemble | [`data/configs/OF1A/lodo_UMB5580_to_UMB5577.json`](../data/configs/OF1A/lodo_UMB5580_to_UMB5577.json) |
| **Causal Ablations (Fig. 7a, S9)** | `GSE140493` | 6 mCG/mCH | 8,000 / 4,000 | 64 | `400 / 180 / 200` | 5-fold (`w/o gate`, `w/o cov.`, `MSE`) & 5-seed (`GCCA+graph`, `InfoNCE`) | [`data/configs/Ablations/`](../data/configs/Ablations/) |

---

## 5. Standardized Downstream Statistical Thresholds

- **DMR Calling (`dmr.contrast()`)**: $C \ge 5$, fold-stratified Welch $t$-test, BH FDR $q \le 0.05$, effect size $|\Delta\mathrm{mCG}| \ge 0.25$ or $|\Delta\mathrm{mCH}| \ge 0.10$ (`GSE140493` 20-type, `MouseEmbryo` 6-lineage, `PBMC`, `OF1A`).
- **Postnatal Developmental Strong Declines (Fig. 6)**: Late (`10–40 y`, Adolescence + Adult) minus Early (`<1 y`, Neonatal + Infancy) $\Delta\mathrm{mCG} \le -0.25$, age Spearman $\rho < 0$, and BH $q < 0.05$.
- **snATAC-seq & JASPAR 2024 Controls**: 1:1 controls matched on log length, GC, and childhood accessibility (post-matching standardized differences $< 0.04$); exact two-sided 210-permutation BH `q` for ATAC; exact matched McNemar BH `q` across 879 JASPAR 2024 CORE vertebrate motifs (MOODS $P < 10^{-4}$).
- **Uncertainty Calibration (Fig. 7c)**: $S = 25$ stochastic posterior forward passes ($\mathrm{Var}_{\mathrm{MC}}$) + analytic Beta–Binomial variance ($\mathrm{Var}_{\mathrm{BB}}$) $\rightarrow \mathrm{SD}_{\mathrm{total}}$; exact discrete interval coverage via `scipy.stats.betabinom.cdf` on 200,000 stratified entries per view.
- **Software Environment**: Python 3.8.20, PyTorch 2.4.1 (CUDA 12.1), NumPy 1.23.5, SciPy 1.10.1, scikit-learn 1.3.2, AnnData 0.9.2, scIB 1.1.5 (`scVAEIT` in Python 3.9 / TensorFlow 2.15).
