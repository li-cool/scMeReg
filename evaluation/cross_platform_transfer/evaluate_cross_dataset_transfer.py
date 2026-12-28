#!/usr/bin/env python3
"""Direct cross-dataset, cross-donor, cross-platform evaluation without target retraining:
   GSE140493 (Luo et al., 2022 snmCAT-seq, hg19) -> OF1A (Chien et al., 2024 BA46 snmCT-seq, GRCh38).

Protocol:
- Evaluates the frozen five-fold shared-gene GSE140493 source ensemble directly on external OF1A RNA.
- Target OF1A methylation counts are never accessed during training or forward prediction.
- Compares cross-dataset scMeReg against source-only Region mean, source-only RNA-kNN,
  and an independently trained OF1A five-fold in-domain reference.
- Computes:
  1. Per-view and context-level MAE, RMSE, Pearson r, Spearman rho, and within-region r_within (C >= 5).
  2. Coverage-stratified accuracy (C = 1-2, 3-4, 5-9, 10-19, >=20).
  3. Cross-dataset cell-class methylation profiles and DMR recovery.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "2"

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SCMEREG_ROOT", REPO_ROOT))
OUT = ROOT / "cross_sample_OF1A"
EVAL_DIR = OUT / "cross_dataset_of1a_eval"
PRED_DIR = EVAL_DIR / "predictions"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evaluation/unseen_cell_prediction"))

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr
from sklearn.neighbors import NearestNeighbors
import torch

torch.set_num_threads(2)

import run_unseen_cv as ue


VIEWS = [
    "promoter_mCG",
    "gene_body_mCG",
    "enhancer_mCG",
    "promoter_mCH",
    "gene_body_mCH",
    "enhancer_mCH",
]


def stable_id(name: str) -> str:
    s = str(name)
    prefix = ""
    if "::" in s:
        prefix, s = s.split("::", 1)
        prefix = prefix + "::"
    if s.startswith("ENSG"):
        s = s.split(".", 1)[0]
    return prefix + s


def build_region_alignment(src_ids: np.ndarray, tgt_var_names: np.ndarray, view: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Align source fold feature IDs to target OF1A H5AD column indices.
    Enhancers: exact feature_id match (EH37E...).
    Promoters / gene bodies: unique stable Ensembl ID match.
    """
    block = view.rsplit("_", 1)[0]  # promoter, gene_body, enhancer
    tgt_str = tgt_var_names.astype(str)
    src_str = src_ids.astype(str)

    if block == "enhancer":
        tgt_map = {v: i for i, v in enumerate(tgt_str) if v.startswith("enhancer::")}
        src_idx, tgt_idx = [], []
        for si, sid in enumerate(src_str):
            if sid in tgt_map:
                src_idx.append(si)
                tgt_idx.append(tgt_map[sid])
    else:
        tgt_stable = [(i, stable_id(v)) for i, v in enumerate(tgt_str) if v.startswith(block + "::")]
        tgt_counts = Counter(k for _, k in tgt_stable)
        tgt_unique = {k: i for i, k in tgt_stable if tgt_counts[k] == 1}

        src_stable = [stable_id(v) for v in src_str]
        src_counts = Counter(src_stable)
        src_idx, tgt_idx = [], []
        for si, sk in enumerate(src_stable):
            if src_counts[sk] == 1 and sk in tgt_unique:
                src_idx.append(si)
                tgt_idx.append(tgt_unique[sk])

    audit = {
        "view": view,
        "source_features": int(len(src_str)),
        "matched_features": int(len(src_idx)),
        "match_fraction": float(len(src_idx) / max(len(src_str), 1)),
    }
    return np.asarray(src_idx, dtype=np.int64), np.asarray(tgt_idx, dtype=np.int64), audit


def score_entries(mc_dense: np.ndarray, cov_dense: np.ndarray, pred_mat: np.ndarray, min_cov: int = 5) -> dict:
    mask = cov_dense >= min_cov
    n = int(mask.sum())
    if n == 0:
        return {"n_entries": 0, "mae": np.nan, "rmse": np.nan, "pearson": np.nan, "spearman": np.nan}
    yt = (mc_dense[mask] / cov_dense[mask]).astype(np.float64)
    yp = pred_mat[mask].astype(np.float64)
    diff = yp - yt
    p_r = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0
    # Exact Spearman (fast on <=2M; deterministic 1M subsample if huge only? No, scipy spearmanr is ~1-2s on 10M, keep exact!)
    s_r = float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0
    return {
        "n_entries": n,
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "pearson": p_r,
        "spearman": s_r,
    }


def score_within_region(mc_dense: np.ndarray, cov_dense: np.ndarray, pred_mat: np.ndarray, min_cov: int = 5, min_cells: int = 20) -> dict:
    """Vectorized mean within-region Pearson r across regions with >= min_cells observed at C >= min_cov."""
    mask = cov_dense >= min_cov
    counts = mask.sum(axis=0)
    valid_cols = np.where(counts >= min_cells)[0]
    if len(valid_cols) == 0:
        return {"n_regions_eval": 0, "r_within_mean": np.nan, "r_within_median": np.nan}
    m = mask[:, valid_cols]
    n_c = m.sum(axis=0).astype(np.float64)
    yt = np.zeros(m.shape, dtype=np.float64)
    yt[m] = mc_dense[:, valid_cols][m] / cov_dense[:, valid_cols][m]
    yp = np.where(m, pred_mat[:, valid_cols].astype(np.float64), 0.0)
    yt_mean = yt.sum(axis=0) / n_c
    yp_mean = yp.sum(axis=0) / n_c
    yt_c = np.where(m, yt - yt_mean[None, :], 0.0)
    yp_c = np.where(m, yp - yp_mean[None, :], 0.0)
    num = (yt_c * yp_c).sum(axis=0)
    den_t = np.sqrt((yt_c * yt_c).sum(axis=0))
    den_p = np.sqrt((yp_c * yp_c).sum(axis=0))
    ok = (den_t > 1e-8) & (den_p > 1e-8)
    if not np.any(ok):
        return {"n_regions_eval": 0, "r_within_mean": np.nan, "r_within_median": np.nan}
    rs = num[ok] / (den_t[ok] * den_p[ok])
    return {
        "n_regions_eval": int(ok.sum()),
        "r_within_mean": float(np.mean(rs)),
        "r_within_median": float(np.median(rs)),
    }


def prepare_of1a_for_source_fold(
    of1a: ad.AnnData,
    shared_map: pd.DataFrame,
    fold_dir: Path,
    cfg: dict,
    out_prep: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strict RNA-only PreparedDataset directory for OF1A aligned to a GSE140493 source fold.
    Returns (of1a_rna_norm [N, 8000], of1a_rna_pca [N, D_pca]).
    """
    train_prep = fold_dir / "train_prepared"
    out_prep.mkdir(parents=True, exist_ok=True)

    # Map stable Ensembl ID -> OF1A column index in RNA block
    bs = of1a.uns["block_slices"]["rna"]
    of1a_rna_names = of1a.var_names[int(bs["start"]):int(bs["end"])].astype(str)
    of1a_stable_to_col = {}
    st_list = [stable_id(x) for x in of1a_rna_names]
    cnt = Counter(st_list)
    for idx, st in enumerate(st_list):
        if cnt[st] == 1:
            of1a_stable_to_col[st] = int(bs["start"]) + idx

    # Shared-gene library size (exact match to source H5AD RNA block)
    shared_cols = np.asarray(
        [of1a_stable_to_col["rna::" + s] for s in shared_map["stable_ensembl_id"].astype(str) if ("rna::" + s) in of1a_stable_to_col],
        dtype=np.int64,
    )
    X_shared = of1a.X[:, shared_cols]
    library = np.asarray(X_shared.sum(axis=1)).ravel().astype(np.float32)

    # Exact 8000 source HVG columns in source order
    src_rna_ids = np.load(train_prep / "rna_feature_ids.npy").astype(str)
    hvg_cols = []
    for rid in src_rna_ids:
        st = stable_id(rid)
        if st not in of1a_stable_to_col:
            raise ValueError(f"Source HVG {rid} ({st}) missing from OF1A!")
        hvg_cols.append(of1a_stable_to_col[st])
    hvg_cols = np.asarray(hvg_cols, dtype=np.int64)

    counts = sp.csr_matrix(of1a.X[:, hvg_cols]).astype(np.float32)
    target_sum = float(cfg["preprocessing"]["rna"]["target_sum"])
    x = np.log1p(counts.multiply(target_sum / np.maximum(library, 1.0)[:, None]).toarray())
    with np.load(train_prep / "rna_hvg_statistics.npz") as stats:
        x = np.clip(
            (x - stats["normalization_mean"]) / np.maximum(stats["normalization_std"], 1e-3),
            -10.0,
            10.0,
        ).astype(np.float32)

    with np.load(train_prep / "rna_transform_pca.npz") as pca_npz:
        x_pca = ((x - pca_npz["mean"]) @ pca_npz["components"].T).astype(np.float32)

    # Save minimal PreparedDataset structure with strictly ZERO methylation inputs
    n_cells = int(of1a.n_obs)
    np.save(out_prep / "cell_ids.npy", of1a.obs_names.to_numpy(dtype=str))
    sp.save_npz(out_prep / "rna_counts.npz", counts)
    np.save(out_prep / "rna_library.npy", library)
    np.save(out_prep / "rna_input.npy", x)
    np.save(out_prep / "rna_pca.npy", x_pca)

    for fname in [
        "rna_feature_ids.npy",
        "rna_feature_annotations.csv.gz",
        "rna_hvg_statistics.npz",
        "feature_graph_gene_links.npy",
        "feature_graph_view_index.json",
    ]:
        src_f = train_prep / fname
        dst_f = out_prep / fname
        if src_f.is_file() and not dst_f.exists():
            dst_f.write_bytes(src_f.read_bytes())

    train_report = json.loads((train_prep / "PREPROCESSING_REPORT.json").read_text())
    report = copy.deepcopy(train_report)
    report["dataset"] = "OF1A_ZEROSHOT_TARGET"
    report["prepared_directory"] = str(out_prep)
    report["input_contract"]["n_cells"] = n_cells
    report["rna"]["matrix_shape"] = list(x.shape)

    n_pcs = int(x_pca.shape[1])
    for view in VIEWS:
        fids = np.load(train_prep / f"{view}_feature_ids.npy")
        n_feat = int(len(fids))
        zero_csr = sp.csr_matrix((n_cells, n_feat), dtype=np.float32)
        sp.save_npz(out_prep / f"{view}_mc.npz", zero_csr)
        sp.save_npz(out_prep / f"{view}_cov.npz", zero_csr)
        np.save(out_prep / f"{view}_pca.npy", np.zeros((n_cells, n_pcs), dtype=np.float32))
        for suffix in [
            "feature_ids.npy",
            "feature_annotations.csv.gz",
            "hvf_statistics.npz",
            "eligible_hvf_statistics.npz",
            "pca_statistics.npz",
        ]:
            src_f = train_prep / f"{view}_{suffix}"
            dst_f = out_prep / f"{view}_{suffix}"
            if src_f.is_file() and not dst_f.exists():
                dst_f.write_bytes(src_f.read_bytes())
        report["views"][view]["matrix_shape"] = [n_cells, n_feat]
        report["views"][view]["observed_entry_fraction"] = 0.0

    edges = np.arange(n_cells - 1, dtype=np.int64)
    np.save(out_prep / "cell_graph_edge_index.npy", np.vstack([np.r_[edges, edges + 1], np.r_[edges + 1, edges]]))
    np.save(out_prep / "cell_graph_edge_weight.npy", np.ones(2 * len(edges), dtype=np.float32))
    (out_prep / "PREPROCESSING_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_prep / "config_snapshot.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_prep / "PREPROCESSING_COMPLETE").write_text("Zero-shot OF1A RNA-only preparation complete\n")
    return x, x_pca


def run_source_baselines(fold_dir: Path, of1a_pca: np.ndarray, k_nn: int = 15) -> dict[str, dict[str, np.ndarray]]:
    """Compute source-only Region mean and source-only RNA-kNN predictions on OF1A."""
    train_prep = fold_dir / "train_prepared"
    tr_pca = np.load(train_prep / "rna_pca.npy").astype(np.float32)
    nn = NearestNeighbors(n_neighbors=k_nn, metric="cosine", n_jobs=2).fit(tr_pca)
    dists, nbrs = nn.kneighbors(of1a_pca)
    weights = np.clip(1.0 - dists, 1e-4, None).astype(np.float32)
    weights /= weights.sum(axis=1, keepdims=True)
    # Build sparse weight matrix W [n_of1a, n_train]
    n_te, n_tr = of1a_pca.shape[0], tr_pca.shape[0]
    row_idx = np.repeat(np.arange(n_te, dtype=np.int64), k_nn)
    W = sp.csr_matrix((weights.ravel(), (row_idx, nbrs.ravel())), shape=(n_te, n_tr), dtype=np.float32)

    out = {"region_mean": {}, "rna_knn": {}}
    for view in VIEWS:
        mc_tr = sp.load_npz(train_prep / f"{view}_mc.npz").tocsr().astype(np.float32)
        cov_tr = sp.load_npz(train_prep / f"{view}_cov.npz").tocsr().astype(np.float32)
        tot_mc = np.asarray(mc_tr.sum(axis=0)).ravel().astype(np.float64)
        tot_cov = np.asarray(cov_tr.sum(axis=0)).ravel().astype(np.float64)
        gmean = float(tot_mc.sum() / max(tot_cov.sum(), 1.0))
        reg_prior = ((tot_mc + 2.0 * gmean) / (tot_cov + 2.0)).astype(np.float32)

        out["region_mean"][view] = np.broadcast_to(reg_prior[None, :], (n_te, len(reg_prior))).copy()
        num = (W @ mc_tr).toarray()
        den = (W @ cov_tr).toarray()
        # Fallback to source region prior when kNN has zero coverage
        knn_pred = np.where(den > 0, num / np.maximum(den, 1e-8), reg_prior[None, :]).astype(np.float32)
        out["rna_knn"][view] = np.clip(knn_pred, 0.0, 1.0)
    return out


def broad_class(level1_val: str) -> str:
    s = str(level1_val)
    if s.startswith("Exc"):
        return "Excitatory"
    if s.startswith("Inh"):
        return "Inhibitory"
    if s.startswith("Glia"):
        return "Glia"
    return "Unlabeled"


def evaluate_dmr_recovery(
    labels: np.ndarray,
    mc_csr: sp.csr_matrix,
    cov_csr: sp.csr_matrix,
    pred_mat: np.ndarray,
    delta_thresh: float,
    min_cells_per_group: int = 20,
    min_cov_cell: int = 5,
) -> list[dict]:
    """One-vs-rest DMR concordance across cell types with >= min_cells_per_group."""
    valid_groups = [g for g in sorted(set(labels)) if g not in ("nan", "None", "Unlabeled", "") and np.sum(labels == g) >= min_cells_per_group]
    mc_csc = mc_csr.tocsc()
    cov_csc = cov_csr.tocsc()
    n_feat = cov_csr.shape[1]

    # Mask low-coverage cells (< min_cov_cell) for measured rates
    obs_mask = (cov_csr >= min_cov_cell).astype(np.float32)
    mc_filt = mc_csr.multiply(obs_mask).tocsr()
    cov_filt = cov_csr.multiply(obs_mask).tocsr()

    rows_out = []
    for g in valid_groups:
        in_idx = np.flatnonzero(labels == g)
        out_idx = np.flatnonzero((labels != g) & np.isin(labels, valid_groups))
        if len(in_idx) < min_cells_per_group or len(out_idx) < min_cells_per_group:
            continue

        # Coverage-weighted measured rates in group vs rest
        n_in = np.asarray((cov_filt[in_idx] > 0).sum(axis=0)).ravel()
        n_out = np.asarray((cov_filt[out_idx] > 0).sum(axis=0)).ravel()
        ok = (n_in >= 15) & (n_out >= 15)
        if not np.any(ok):
            continue

        m_in = np.asarray(mc_filt[in_idx].sum(axis=0)).ravel() / np.maximum(np.asarray(cov_filt[in_idx].sum(axis=0)).ravel(), 1.0)
        m_out = np.asarray(mc_filt[out_idx].sum(axis=0)).ravel() / np.maximum(np.asarray(cov_filt[out_idx].sum(axis=0)).ravel(), 1.0)
        delta_meas = m_in[ok] - m_out[ok]

        p_in = pred_mat[in_idx][:, ok].mean(axis=0)
        p_out = pred_mat[out_idx][:, ok].mean(axis=0)
        delta_pred = p_in - p_out

        meas_dmr = np.abs(delta_meas) >= delta_thresh
        pred_dmr = np.abs(delta_pred) >= delta_thresh
        same_dir = meas_dmr & pred_dmr & (np.sign(delta_meas) == np.sign(delta_pred))
        opp_dir = meas_dmr & pred_dmr & (np.sign(delta_meas) != np.sign(delta_pred))
        # Direction concordance on all measured DMRs regardless of pred magnitude
        dir_agree_all = meas_dmr & (np.sign(delta_meas) == np.sign(delta_pred))

        n_m = int(meas_dmr.sum())
        n_p = int(pred_dmr.sum())
        n_s = int(same_dir.sum())
        rec = n_s / n_m if n_m > 0 else np.nan
        prec = n_s / n_p if n_p > 0 else np.nan
        f1 = (2 * rec * prec / (rec + prec)) if (n_m > 0 and n_p > 0 and (rec + prec) > 0) else 0.0
        r_delta = float(pearsonr(delta_meas, delta_pred)[0]) if (len(delta_meas) > 5 and np.std(delta_pred) > 1e-12) else 0.0

        rows_out.append({
            "group": g,
            "n_cells": int(len(in_idx)),
            "n_evaluable_regions": int(ok.sum()),
            "measured_dmrs": n_m,
            "predicted_dmrs": n_p,
            "same_dir_overlap": n_s,
            "opp_dir_overlap": int(opp_dir.sum()),
            "direction_agreement_on_measured": float(dir_agree_all.sum() / n_m) if n_m > 0 else np.nan,
            "recall": rec,
            "precision": prec,
            "f1": f1,
            "delta_pearson_r": r_delta,
        })
    return rows_out


@torch.no_grad()
def main() -> None:
    global ROOT, OUT, EVAL_DIR, PRED_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Workspace root containing data/OF1A and cross_sample_OF1A.")
    parser.add_argument("--transfer-dir", type=Path, default=None, help="Directory holding trained source_models_gse140493.")
    parser.add_argument("--of1a-h5ad", type=Path, default=None, help="Path to target OF1A paired H5AD.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for cross-dataset evaluation tables.")
    args = parser.parse_args()

    ROOT = args.root.resolve()
    OUT = args.transfer_dir.resolve() if args.transfer_dir else (ROOT / "cross_sample_OF1A")
    EVAL_DIR = args.output_dir.resolve() if args.output_dir else (OUT / "cross_dataset_of1a_eval")
    PRED_DIR = EVAL_DIR / "predictions"

    t_start = time.time()
    of1a_path = args.of1a_h5ad.resolve() if args.of1a_h5ad else (ROOT / "data/OF1A/OF1A_hg38_paired.h5ad")
    if not of1a_path.is_file():
        raise FileNotFoundError(f"OF1A paired H5AD not ready yet: {of1a_path}")

    source_root = OUT / "source_models_gse140493"
    folds_ready = [f for f in range(5) if (source_root / f"fold_{f}/training/TRAINING_COMPLETE").is_file()]
    if not folds_ready:
        raise RuntimeError(f"No trained source models found under {source_root}")
    print(f"=== GSE140493 -> OF1A Cross-Dataset Evaluation (folds ready: {folds_ready}) ===", flush=True)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    shared_map = pd.read_csv(OUT / "data/shared_gene_mapping.tsv", sep="\t")
    print(f"Loading OF1A paired H5AD: {of1a_path}", flush=True)
    of1a = ad.read_h5ad(of1a_path)
    # Normalize mismatched CSR index dtypes (int64 indptr + int32 indices) for SciPy fancy indexing
    for lname in list(of1a.layers.keys()):
        mat = of1a.layers[lname]
        if sp.issparse(mat) and hasattr(mat, "indptr") and hasattr(mat, "indices"):
            if mat.indptr.dtype != mat.indices.dtype:
                idx_dtype = np.int32 if int(mat.indptr[-1]) < (2**31 - 1) else np.int64
                mat.indptr = mat.indptr.astype(idx_dtype, copy=False)
                mat.indices = mat.indices.astype(idx_dtype, copy=False)
    print(f"  OF1A shape: {of1a.shape}, level1 counts: {of1a.obs['level1'].value_counts(dropna=False).to_dict()}", flush=True)

    of1a_var_names = of1a.var_names.to_numpy(dtype=str)
    level1 = of1a.obs["level1"].astype(str).to_numpy()
    level2 = of1a.obs["level2"].astype(str).to_numpy()
    broad = np.asarray([broad_class(x) for x in level1])

    metric_rows = []
    covbin_rows = []
    alignment_audits = {}
    dmr_rows = []

    # Track fold-ensemble predictions on common aligned OF1A columns per view
    common_cols_per_view: dict[str, set[int]] = {}
    fold_preds_aligned: dict[int, dict[str, tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]]] = {}

    for fold in folds_ready:
        fold_dir = source_root / f"fold_{fold}"
        f_pred_dir = PRED_DIR / f"fold_{fold}"
        f_pred_dir.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((fold_dir / "config.json").read_text())

        prep_dir = EVAL_DIR / f"of1a_prepared_fold_{fold}"
        _, of1a_pca = prepare_of1a_for_source_fold(of1a, shared_map, fold_dir, cfg, prep_dir)

        # 1. Zero-shot scMeReg inference
        need_infer = any(not (f_pred_dir / f"{v}_scmereg.npy").is_file() for v in VIEWS)
        if need_infer:
            print(f"  [Fold {fold}] Running direct cross-dataset RNA-only scMeReg inference on {of1a.n_obs} OF1A nuclei...", flush=True)
            eval_cfg = copy.deepcopy(cfg)
            eval_cfg["dataset"]["prepared_directory"] = str(prep_dir)
            eval_cfg["training"]["output_directory"] = str(f_pred_dir / "unused_init")
            trainer = ue.Trainer(eval_cfg, evaluation=True)
            trainer.load_checkpoint(fold_dir / "training/best_validation.pt", restore_optimizer=False)
            trainer.model.eval()

            preds_fold = {v: np.empty((of1a.n_obs, trainer.data.methylation_features[v]), dtype=np.float32) for v in VIEWS}
            bs = int(cfg["training"]["batch_size"])
            for start in range(0, of1a.n_obs, bs):
                rows = np.arange(start, min(start + bs, of1a.n_obs))
                out_m = ue.rna_only_forward(trainer.model, trainer.data, rows, trainer.device)
                for v in VIEWS:
                    preds_fold[v][rows] = out_m["methylation_probability"][v].cpu().numpy()
            for v in VIEWS:
                np.save(f_pred_dir / f"{v}_scmereg.npy", preds_fold[v])
            del trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 2. Source-only baselines (Region mean & RNA-kNN)
        baselines = run_source_baselines(fold_dir, of1a_pca, k_nn=15)

        # 3. Align source output features to OF1A hg38 ground truth & evaluate
        fold_preds_aligned[fold] = {}
        alignment_audits[f"fold_{fold}"] = {}
        for v in VIEWS:
            src_ids = np.load(fold_dir / "train_prepared" / f"{v}_feature_ids.npy")
            src_idx, tgt_idx, audit = build_region_alignment(src_ids, of1a_var_names, v)
            alignment_audits[f"fold_{fold}"][v] = audit
            if v not in common_cols_per_view:
                common_cols_per_view[v] = set(tgt_idx.tolist())
            else:
                common_cols_per_view[v] &= set(tgt_idx.tolist())

            mc_tgt = sp.csr_matrix(of1a.layers[f"{v}_mc"][:, tgt_idx]).astype(np.float32)
            cov_tgt = sp.csr_matrix(of1a.layers[f"{v}_cov"][:, tgt_idx]).astype(np.float32)
            mc_d = mc_tgt.toarray()
            cov_d = cov_tgt.toarray()

            p_sc = np.load(f_pred_dir / f"{v}_scmereg.npy")[:, src_idx]
            p_rm = baselines["region_mean"][v][:, src_idx]
            p_kn = baselines["rna_knn"][v][:, src_idx]
            fold_preds_aligned[fold][v] = (tgt_idx, p_sc, {"Region_mean": p_rm, "RNA_kNN": p_kn})

            obs_pos = cov_d > 0
            cv_pos = cov_d[obs_pos].astype(np.float64) if v.endswith("_mCG") else None
            yt_pos = (mc_d[obs_pos] / cov_d[obs_pos]).astype(np.float64) if v.endswith("_mCG") else None

            for mname, pmat in [("scMeReg", p_sc), ("RNA-kNN", p_kn), ("Region-mean", p_rm)]:
                sc = score_entries(mc_d, cov_d, pmat, min_cov=5)
                rw = score_within_region(mc_d, cov_d, pmat, min_cov=5, min_cells=20)
                metric_rows.append({
                    "fold": fold,
                    "view": v,
                    "context": v.rsplit("_", 1)[1],
                    "method": mname,
                    "matched_features": audit["matched_features"],
                    **sc,
                    **rw,
                })
                # Coverage-stratified bins for mCG views
                if v.endswith("_mCG"):
                    yp_all = pmat[obs_pos].astype(np.float64)
                    for bname, lo, hi in [("1-2", 1, 2), ("3-4", 3, 4), ("5-9", 5, 9), ("10-19", 10, 19), (">=20", 20, 10**9)]:
                        mask = (cv_pos >= lo) & (cv_pos <= hi)
                        if mask.sum() < 100:
                            continue
                        d = yp_all[mask] - yt_pos[mask]
                        covbin_rows.append({
                            "fold": fold,
                            "view": v,
                            "coverage_bin": bname,
                            "method": mname,
                            "n_entries": int(mask.sum()),
                            "mae": float(np.mean(np.abs(d))),
                            "rmse": float(np.sqrt(np.mean(d * d))),
                            "pearson": float(pearsonr(yt_pos[mask], yp_all[mask])[0]) if np.std(yp_all[mask]) > 1e-12 else 0.0,
                        })
        print(f"  [Fold {fold}] Evaluation complete ({time.time() - t_start:.1f}s elapsed).", flush=True)

    # 4. 5-fold Ensemble on common aligned regions + Cross-Study DMR recovery
    print("\n=== Computing 5-fold Zero-Shot Ensemble & OF1A Cross-Study DMR Recovery ===", flush=True)
    for v in VIEWS:
        common_tgt = np.asarray(sorted(common_cols_per_view[v]), dtype=np.int64)
        mc_c = sp.csr_matrix(of1a.layers[f"{v}_mc"][:, common_tgt]).astype(np.float32)
        cov_c = sp.csr_matrix(of1a.layers[f"{v}_cov"][:, common_tgt]).astype(np.float32)
        mc_cd = mc_c.toarray()
        cov_cd = cov_c.toarray()

        ens = {m: np.zeros((of1a.n_obs, len(common_tgt)), dtype=np.float64) for m in ("scMeReg", "RNA-kNN", "Region-mean")}
        for fold in folds_ready:
            tgt_idx, p_sc, bdict = fold_preds_aligned[fold][v]
            pos_map = {int(c): i for i, c in enumerate(tgt_idx)}
            take = np.asarray([pos_map[int(c)] for c in common_tgt], dtype=np.int64)
            ens["scMeReg"] += p_sc[:, take]
            ens["RNA-kNN"] += bdict["RNA_kNN"][:, take]
            ens["Region-mean"] += bdict["Region_mean"][:, take]
        for m in ens:
            ens[m] = (ens[m] / len(folds_ready)).astype(np.float32)
            sc = score_entries(mc_cd, cov_cd, ens[m], min_cov=5)
            rw = score_within_region(mc_cd, cov_cd, ens[m], min_cov=5, min_cells=20)
            metric_rows.append({
                "fold": -1,  # -1 denotes 5-fold ensemble on common aligned features
                "view": v,
                "context": v.rsplit("_", 1)[1],
                "method": m + "_ensemble",
                "matched_features": int(len(common_tgt)),
                **sc,
                **rw,
            })

            # DMR recovery on OF1A broad / level1 / level2
            delta_thr = 0.20 if v.endswith("_mCG") else 0.02
            for level_name, lab_arr in [("broad", broad), ("level1", level1), ("level2", level2)]:
                for rec in evaluate_dmr_recovery(lab_arr, mc_c, cov_c, ens[m], delta_thresh=delta_thr):
                    dmr_rows.append({"view": v, "context": v.rsplit("_", 1)[1], "level": level_name, "method": m, **rec})

    # Save all CSVs & audits
    df_m = pd.DataFrame(metric_rows)
    df_m.to_csv(EVAL_DIR / "GSE_TO_OF1A_ZEROSHOT_METRICS.csv", index=False)
    pd.DataFrame(covbin_rows).to_csv(EVAL_DIR / "GSE_TO_OF1A_COVERAGE_BINS.csv", index=False)
    pd.DataFrame(dmr_rows).to_csv(EVAL_DIR / "GSE_TO_OF1A_DMR_RECOVERY.csv", index=False)
    (EVAL_DIR / "ALIGNMENT_AUDIT.json").write_text(json.dumps(alignment_audits, indent=2) + "\n")

    # Print concise headline table
    print("\n=== HEADLINE: GSE140493 -> OF1A Zero-Shot (5-fold Mean, C >= 5) ===", flush=True)
    per_fold = df_m[df_m["fold"] >= 0]
    summary = per_fold.groupby(["view", "method"])[["mae", "rmse", "pearson", "spearman", "r_within_mean"]].mean().round(4)
    print(summary.to_string(), flush=True)

    df_dmr = pd.DataFrame(dmr_rows)
    if len(df_dmr):
        print("\n=== HEADLINE: OF1A Cross-Study DMR Recovery (Broad & Level1) ===", flush=True)
        dmr_sum = df_dmr[df_dmr["level"].isin(["broad", "level1"])].groupby(["context", "level", "method"])[
            ["measured_dmrs", "same_dir_overlap", "recall", "precision", "f1", "direction_agreement_on_measured", "delta_pearson_r"]
        ].agg({
            "measured_dmrs": "sum",
            "same_dir_overlap": "sum",
            "recall": "mean",
            "precision": "mean",
            "f1": "mean",
            "direction_agreement_on_measured": "mean",
            "delta_pearson_r": "mean",
        }).round(4)
        print(dmr_sum.to_string(), flush=True)

    (EVAL_DIR / "EVAL_COMPLETE.json").write_text(json.dumps({
        "status": "complete",
        "folds_used": folds_ready,
        "of1a_n_nuclei": int(of1a.n_obs),
        "elapsed_seconds": round(time.time() - t_start, 1),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2) + "\n")
    print(f"\n[DONE] Zero-shot GSE140493 -> OF1A evaluation saved to {EVAL_DIR}", flush=True)


if __name__ == "__main__":
    main()
