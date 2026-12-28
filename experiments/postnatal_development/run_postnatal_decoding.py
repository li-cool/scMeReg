#!/usr/bin/env python3
"""Postnatal human prefrontal cortex developmental methylome decoding from unimodal snRNA-seq
(Herring et al., Cell 2022, GSE168408; 24 postnatal donors) benchmarked against published
developmental DMR references (Heffel et al., Nature 2024, GSE213950).

Workflow:
1. Train a five-fold GSE140493 source ensemble on the 26,095 unique Ensembl genes shared with Herring
   and freeze checkpoints prior to external inference without target retraining.
2. Infer single-nucleus regional mCG and mCH across postnatal Herring cortical nuclei
   across nine major cortical cell types (L2-3_CUX2, L4_RORB, L5-6_TLE4, L5-6_THEMIS, PV, SST, VIP,
   Astro, Oligo) and aggregate donor-level trajectories.
3. Quantify age-associated regional mCG trajectories via donor-level Spearman correlation with
   log1p(age) (BH-FDR < 0.05).
4. Evaluate predicted infant-to-adult delta-mCG against published GSE213950 PFC developmental DMRs
   using GRCh38 coordinates from data/annotations/regions_hg38.tsv.
5. Run focal-gene exclusion sensitivity checks at inference time.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
import sys
import tarfile
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "2"

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SCMEREG_ROOT", REPO_ROOT))
OUT = ROOT / "biology_herring"
DATA_DIR = OUT / "data"
SRC_MODELS = OUT / "source_models_gse140493"
RES_DIR = OUT / "results"
FIG_DIR = OUT / "figures"
STATUS_PATH = OUT / "HERRING_STATUS.json"

HERRING_H5AD = ROOT / "data/herring_GSE168408/RNA-all_full-counts-and-downsampled-CPM.h5ad"
GSE_SHARED_H5AD = DATA_DIR / "gse140493_herring_shared_genes.h5ad"
SHARED_MAP = DATA_DIR / "herring_shared_gene_mapping.tsv"
GSE213950_TAR = ROOT / "data/gse213950_validation/GSE213950_L3_trajectory_dmrs.tar.gz"
HG38_REGIONS = ROOT / "data/annotations/regions_hg38.tsv"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evaluation/unseen_cell_prediction"))

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import fisher_exact, mannwhitneyu, pearsonr, spearmanr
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

TARGET_CLUSTERS = [
    "L2-3_CUX2",
    "L4_RORB",
    "L5-6_TLE4",
    "L5-6_THEMIS",
    "PV",
    "SST",
    "VIP",
    "Astro",
    "Oligo",
]


def save_status(payload: dict) -> None:
    payload["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(STATUS_PATH)


def stable_id(name: str) -> str:
    s = str(name)
    if "::" in s:
        s = s.split("::", 1)[1]
    return s.split(".", 1)[0]


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    fdr = ranked * n / np.arange(1, n + 1)
    fdr = np.minimum.accumulate(fdr[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(fdr, 0.0, 1.0)
    return out


class CompactValidationTrainer(ue.ValidationTrainer):
    def save_checkpoint(self, path, epoch):
        if Path(path).parent.name != "checkpoints":
            super().save_checkpoint(path, epoch)


def step1_train_source_models() -> None:
    print("=== [Step 1] Training 5-fold GSE140493 Herring-shared source models ===", flush=True)
    cfg_path = ROOT / "runs/unseen_cell/GSE140493/fold_0/config.json"
    if not cfg_path.is_file():
        cfg_path = REPO_ROOT / "data/configs/GSE140493/unseen_cell_fold0.json"
    base_cfg = json.loads(cfg_path.read_text())
    base_cfg["preprocessing"]["row_chunk_size"] = 512
    base_cfg["preprocessing"]["feature_chunk_size"] = 16384

    for fold in range(5):
        save_status({"stage": "step1_train_source", "fold": fold})
        fdir = SRC_MODELS / f"fold_{fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        orig_fold = ROOT / f"runs/unseen_cell/GSE140493/fold_{fold}"
        for role in ("train", "validation", "test"):
            p = fdir / f"{role}_indices.npy"
            if not p.exists():
                np.save(p, np.load(orig_fold / f"{role}_indices.npy"))

        cfg = copy.deepcopy(base_cfg)
        cfg["dataset"]["input_h5ad"] = str(GSE_SHARED_H5AD)
        cfg["dataset"]["name"] = f"GSE140493_HERRING_SHARED_FOLD{fold}"
        cfg["dataset"]["prepared_directory"] = str(fdir / "train_prepared")
        cfg["training"]["output_directory"] = str(fdir / "training")
        cfg["training"]["max_epochs"] = 400
        cfg["validation_selection"]["prepared_directory"] = str(fdir / "validation_prepared")
        cfg["validation_selection"]["truth_directory"] = str(fdir / "validation_truth")
        cfg["training"]["cell_holdout"]["fold"] = fold
        ue.write_json(fdir / "config.json", cfg)

        job = {
            "dataset": "GSE140493_HERRING_SHARED", "fold": fold, "directory": str(fdir),
            "config_value": cfg, "config": str(fdir / "config.json"),
            "prepared": str(fdir / "train_prepared"), "training": str(fdir / "training"),
            "evaluation": str(fdir / "evaluation"),
            "validation_prepared": str(fdir / "validation_prepared"), "validation_truth": str(fdir / "validation_truth"),
            "test_prepared": str(fdir / "test_prepared"), "test_truth": str(fdir / "test_truth"),
        }
        if not (fdir / "PREPARATION_COMPLETE").is_file():
            print(f"  [Fold {fold}] Preparing...", flush=True)
            ue.prepare_job(job)
        if not (fdir / "training/TRAINING_COMPLETE").is_file():
            print(f"  [Fold {fold}] Training...", flush=True)
            CompactValidationTrainer(cfg).fit()
        if not (fdir / "evaluation/EVALUATION_COMPLETE").is_file():
            print(f"  [Fold {fold}] Evaluating on GSE held-out test fold...", flush=True)
            ue.evaluate_job(job)
        print(f"  [Fold {fold}] Source model complete.", flush=True)


@torch.no_grad()
def step2_infer_herring_postnatal(max_cells_per_donor_cluster: int = 300) -> dict:
    """Infer 5-fold ensemble predicted regional mCG and mCH across all 24 postnatal Herring donors
    and aggregate directly to donor x major_clust pseudobulk means (avoiding massive disk bloat).
    Also captures single-cell RNA expression for focal candidate genes (CUX2, CAMK2A, GRIN2A, BHLHE22, RORB, TLE4, GAD1, PVALB, SST).
    """
    print("\n=== [Step 2] Inferring postnatal cortical regional DNAm across 24 Herring donors ===", flush=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = RES_DIR / "herring_postnatal_donor_cluster_predictions.npz"
    out_meta = RES_DIR / "herring_postnatal_donor_cluster_meta.csv"

    # Common output feature panel across all 5 source folds
    common_feats = {}
    fold_pos = {v: [] for v in VIEWS}
    for v in VIEWS:
        cset = set(np.load(SRC_MODELS / f"fold_0/train_prepared/{v}_feature_ids.npy").astype(str))
        for f in range(1, 5):
            cset &= set(np.load(SRC_MODELS / f"fold_{f}/train_prepared/{v}_feature_ids.npy").astype(str))
        common_feats[v] = sorted(cset)
        for f in range(5):
            fids = list(np.load(SRC_MODELS / f"fold_{f}/train_prepared/{v}_feature_ids.npy").astype(str))
            fold_pos[v].append(np.asarray([fids.index(x) for x in common_feats[v]], dtype=np.int64))
        print(f"  Common panel {v}: {len(common_feats[v])} regions across 5 folds", flush=True)

    if out_npz.is_file() and out_meta.is_file():
        print(f"  Cached donor x cluster predictions found: {out_npz}", flush=True)
        return {"common_feats": common_feats, "meta_path": out_meta, "npz_path": out_npz}

    # Select balanced postnatal nuclei per (donor, major_clust)
    save_status({"stage": "step2_load_herring"})
    h_ad = ad.read_h5ad(HERRING_H5AD, backed="r")
    obs = h_ad.obs[["RL#", "age", "numerical_age", "stage_id", "Sex", "Brain Regions*", "major_clust", "sub_clust"]].copy()
    obs["orig_idx"] = np.arange(len(obs), dtype=np.int64)
    post = obs[(obs["stage_id"].astype(str) != "Fetal") & (obs["major_clust"].astype(str).isin(TARGET_CLUSTERS))].copy()

    rng = np.random.default_rng(42)
    sel_indices = []
    group_records = []
    group_slices = []
    cursor = 0
    for (donor, clust), g in post.groupby(["RL#", "major_clust"], sort=True):
        idxs = g["orig_idx"].to_numpy(dtype=np.int64)
        if len(idxs) < 10:
            continue
        if len(idxs) > max_cells_per_donor_cluster:
            idxs = np.sort(rng.choice(idxs, size=max_cells_per_donor_cluster, replace=False))
        sel_indices.append(idxs)
        group_slices.append((cursor, cursor + len(idxs)))
        cursor += len(idxs)
        row0 = g.iloc[0]
        group_records.append({
            "donor": str(donor),
            "major_clust": str(clust),
            "stage_id": str(row0["stage_id"]),
            "age_label": str(row0["age"]),
            "numerical_age": float(row0["numerical_age"]),
            "sex": str(row0["Sex"]),
            "brain_region": str(row0["Brain Regions*"]),
            "n_nuclei_total": int(len(g)),
            "n_nuclei_sampled": int(len(idxs)),
        })

    sel_idx = np.concatenate(sel_indices)
    n_sel = len(sel_idx)
    n_groups = len(group_records)
    print(f"  Selected {n_sel} postnatal nuclei across {n_groups} (donor x major_clust) groups", flush=True)

    # Load selected raw RNA counts matrix into RAM (fast chunked read from backed H5AD)
    h_gene_ids = h_ad.var["gene_ids"].astype(str).to_numpy()
    h_stable = [stable_id(x) for x in h_gene_ids]
    h_cnt = Counter(h_stable)
    h_st_to_col = {st: i for i, st in enumerate(h_stable) if h_cnt[st] == 1}

    smap = pd.read_csv(SHARED_MAP, sep="\t")
    shared_cols = np.asarray([h_st_to_col[s] for s in smap["stable_ensembl_id"].astype(str)], dtype=np.int64)

    # Read X in sorted index order then invert permutation for fast HDF5 I/O
    order = np.argsort(sel_idx)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_sel)
    sorted_idx = sel_idx[order]

    print("  Reading raw RNA counts for selected postnatal nuclei...", flush=True)
    chunks = []
    for st in range(0, n_sel, 2000):
        sub_x = h_ad.X[sorted_idx[st:st + 2000]]
        if not sp.issparse(sub_x):
            sub_x = sp.csr_matrix(sub_x)
        chunks.append(sub_x.astype(np.float32))
    X_sel = sp.vstack(chunks, format="csr")[inv_order]
    h_ad.file.close()

    # Shared-gene library size (matching GSE140493 shared-gene H5AD contract)
    lib_shared = np.asarray(X_sel[:, shared_cols].sum(axis=1)).ravel().astype(np.float32)

    # Extract donor x cluster log1p-CP10k RNA expression for key marker/maturation genes
    focal_genes = ["CUX2", "CAMK2A", "GRIN2A", "GRIN2B", "BHLHE22", "RORB", "TLE4", "THEMIS", "MEF2C", "SATB2", "SLC17A7", "GAD1", "PVALB", "SST", "VIP", "DNMT3A", "TET1", "TET2", "TET3", "BDNF", "SYN1", "DLG4", "SHANK3", "RBFOX3", "MBP", "AQP4"]
    sym_to_col = {}
    for _, r in smap.iterrows():
        sym = str(r["herring_symbol"])
        st = str(r["stable_ensembl_id"])
        if sym in focal_genes and st in h_st_to_col:
            sym_to_col[sym] = h_st_to_col[st]
    for gname, gcol in sym_to_col.items():
        vals = X_sel[:, gcol].toarray().ravel().astype(np.float32)
        vals_norm = np.log1p(vals * (10000.0 / np.maximum(lib_shared, 1.0)))
        for gi, (gs, ge) in enumerate(group_slices):
            group_records[gi][f"rna_{gname}"] = float(vals_norm[gs:ge].mean())

    # Accumulate 5-fold ensemble donor x cluster mean predictions per view
    group_preds = {v: np.zeros((n_groups, len(common_feats[v])), dtype=np.float64) for v in VIEWS}
    # Also run focal-gene exclusion sensitivity on fold 0 for pre-specified candidates
    focal_excl_genes = {"CUX2", "CAMK2A", "GRIN2A", "BHLHE22"}
    focal_excl_st = {str(r["stable_ensembl_id"]) for _, r in smap.iterrows() if str(r["herring_symbol"]) in focal_excl_genes}
    group_preds_excl = {v: np.zeros((n_groups, len(common_feats[v])), dtype=np.float64) for v in ("promoter_mCG", "gene_body_mCG", "enhancer_mCG")}

    for fold in range(5):
        save_status({"stage": "step2_infer_herring", "fold": fold})
        fdir = SRC_MODELS / f"fold_{fold}"
        tprep = fdir / "train_prepared"
        cfg = json.loads((fdir / "config.json").read_text())

        src_rna_ids = np.load(tprep / "rna_feature_ids.npy").astype(str)
        hvg_cols = np.asarray([h_st_to_col[stable_id(rid)] for rid in src_rna_ids], dtype=np.int64)
        counts_hvg = X_sel[:, hvg_cols].astype(np.float32)
        target_sum = float(cfg["preprocessing"]["rna"]["target_sum"])
        x_norm = np.log1p(counts_hvg.multiply(target_sum / np.maximum(lib_shared, 1.0)[:, None]).toarray())
        with np.load(tprep / "rna_hvg_statistics.npz") as stats:
            x_norm = np.clip((x_norm - stats["normalization_mean"]) / np.maximum(stats["normalization_std"], 1e-3), -10.0, 10.0).astype(np.float32)

        # Build lightweight in-memory evaluation trainer (reuse train_prepared structure + load checkpoint)
        eval_cfg = copy.deepcopy(cfg)
        eval_cfg["dataset"]["prepared_directory"] = str(tprep)
        eval_cfg["training"]["output_directory"] = str(RES_DIR / f"unused_init_f{fold}")
        trainer = ue.Trainer(eval_cfg, evaluation=True)
        trainer.load_checkpoint(fdir / "training/best_validation.pt", restore_optimizer=False)
        trainer.model.eval()
        device = trainer.device

        # Build dummy zero methylation dict once for batch size
        bs = 256
        activation = {v: 0.0 for v in trainer.model.methylation_views}
        activation["rna"] = 1.0
        decoded = {v: 1.0 for v in trainer.model.view_names}

        def make_rna_only_batch(xb_t: torch.Tensor) -> dict:
            nb = xb_t.shape[0]
            meth_zero = {}
            rel0 = torch.zeros((nb, 1), dtype=torch.float32, device=device)
            for v in trainer.model.methylation_views:
                nf = trainer.data.methylation_features[v]
                z = torch.zeros((nb, nf), dtype=torch.float32, device=device)
                meth_zero[v] = {"mc": z, "cov": z, "rate_input": z, "coverage_input": z, "reliability": rel0}
            return {
                "indices": torch.arange(nb, dtype=torch.long, device=device),
                "rna_input": xb_t,
                "rna_counts": torch.zeros_like(xb_t),
                "rna_library": torch.ones((nb, 1), dtype=torch.float32, device=device),
                "joint_anchor": torch.zeros((nb, trainer.data.anchor.shape[1]), dtype=torch.float32, device=device),
                "methylation": meth_zero,
            }

        print(f"  [Fold {fold}] Running RNA-only forward pass on {n_sel} postnatal nuclei...", flush=True)
        # Process group-by-group in mini-batches to keep peak RAM tiny
        for gi, (gs, ge) in enumerate(group_slices):
            gx = x_norm[gs:ge]
            g_sum = {v: np.zeros(len(common_feats[v]), dtype=np.float64) for v in VIEWS}
            for st in range(0, len(gx), bs):
                xb = torch.from_numpy(gx[st:st + bs]).to(device)
                batch = make_rna_only_batch(xb)
                out_m = trainer.model(batch, sample=False, view_activation=activation, decoder_view_activation=decoded)
                for v in VIEWS:
                    p = out_m["methylation_probability"][v].cpu().numpy()[:, fold_pos[v][fold]]
                    g_sum[v] += p.sum(axis=0)
            for v in VIEWS:
                group_preds[v][gi] += (g_sum[v] / len(gx)) / 5.0

        # Fold 0 focal-gene exclusion sensitivity (zeroing CUX2, CAMK2A, GRIN2A, BHLHE22 normalized input)
        if fold == 0:
            zero_mask_cols = [i for i, rid in enumerate(src_rna_ids) if stable_id(rid) in focal_excl_st]
            print(f"  [Sensitivity] Zeroing {len(zero_mask_cols)} focal candidate RNA columns on fold 0...", flush=True)
            x_excl = x_norm.copy()
            x_excl[:, zero_mask_cols] = 0.0
            for gi, (gs, ge) in enumerate(group_slices):
                gx = x_excl[gs:ge]
                g_sum = {v: np.zeros(len(common_feats[v]), dtype=np.float64) for v in group_preds_excl}
                for st in range(0, len(gx), bs):
                    xb = torch.from_numpy(gx[st:st + bs]).to(device)
                    batch = make_rna_only_batch(xb)
                    out_m = trainer.model(batch, sample=False, view_activation=activation, decoder_view_activation=decoded)
                    for v in group_preds_excl:
                        p = out_m["methylation_probability"][v].cpu().numpy()[:, fold_pos[v][0]]
                        g_sum[v] += p.sum(axis=0)
                for v in group_preds_excl:
                    group_preds_excl[v][gi] = g_sum[v] / len(gx)

        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pd.DataFrame(group_records).to_csv(out_meta, index=False)
    save_dict = {v: group_preds[v].astype(np.float32) for v in VIEWS}
    for v in VIEWS:
        save_dict[f"{v}_ids"] = np.asarray(common_feats[v], dtype=object)
    for v, arr in group_preds_excl.items():
        save_dict[f"{v}_focal_excl_f0"] = arr.astype(np.float32)
    np.savez_compressed(out_npz, **save_dict)
    print(f"  Saved donor x cluster predictions to {out_npz}", flush=True)
    return {"common_feats": common_feats, "meta_path": out_meta, "npz_path": out_npz}


def load_bed_intervals(tar_path: Path, member_suffix: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    by_chr = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        matches = [m for m in tf.getmembers() if m.name.endswith(member_suffix)]
        if not matches:
            return {}
        f = tf.extractfile(matches[0])
        for raw in f:
            parts = raw.decode("utf-8").strip().split("\t")
            if len(parts) < 3:
                continue
            c, s, e = parts[0], int(parts[1]), int(parts[2])
            by_chr.setdefault(c, []).append((s, e))
    out = {}
    for c, ivs in by_chr.items():
        arr = np.asarray(ivs, dtype=np.int64)
        order = np.argsort(arr[:, 0])
        out[c] = (arr[order, 0], arr[order, 1])
    return out


def has_overlap(chrom: str, start: int, end: int, bed_idx: dict[str, tuple[np.ndarray, np.ndarray]]) -> bool:
    if chrom not in bed_idx:
        return False
    starts, ends = bed_idx[chrom]
    # Any interval with s < end and e > start
    i = int(np.searchsorted(starts, end, side="left"))
    lo = max(0, i - 50)
    if i == 0:
        return False
    return bool(np.any((starts[lo:i] < end) & (ends[lo:i] > start)))


def step3_analyze_and_validate() -> None:
    print("\n=== [Step 3] Analyzing Postnatal Maturation Trajectories & GSE213950 Independent Validation ===", flush=True)
    save_status({"stage": "step3_analyze_validate"})
    meta = pd.read_csv(RES_DIR / "herring_postnatal_donor_cluster_meta.csv")
    npz = np.load(RES_DIR / "herring_postnatal_donor_cluster_predictions.npz", allow_pickle=True)

    # Load hg38 coordinates for GSE140493 regions (exact lifted enhancers + GENCODE promoters/gene bodies)
    reg38 = pd.read_csv(HG38_REGIONS, sep="\t", keep_default_na=False)
    enh38 = reg38[reg38["block"] == "enhancer"].set_index("region_id")[["chrom", "start", "end"]].to_dict(orient="index")
    reg38["stable_gene"] = reg38["gene_id"].astype(str).apply(lambda x: x.split(".", 1)[0])
    pr38 = reg38[reg38["block"] == "promoter"].drop_duplicates("stable_gene").set_index("stable_gene")[["chrom", "start", "end", "gene_name"]].to_dict(orient="index")
    gb38 = reg38[reg38["block"] == "gene_body"].drop_duplicates("stable_gene").set_index("stable_gene")[["chrom", "start", "end", "gene_name"]].to_dict(orient="index")

    # 1. Global age-associated trajectories per major_clust & view (donor-level Spearman rho & Infant vs Adult delta)
    traj_summary = []
    all_cux2_tables = {}
    for clust in ["L2-3_CUX2", "L4_RORB", "L5-6_TLE4", "L5-6_THEMIS", "PV", "SST", "VIP", "Astro", "Oligo"]:
        sub_m = meta[meta["major_clust"] == clust].copy()
        if len(sub_m) < 12:
            continue
        idx = sub_m.index.to_numpy()
        ages = np.log1p(sub_m["numerical_age"].to_numpy(dtype=np.float64))
        inf_idx = sub_m[sub_m["stage_id"].isin(["Neonatal", "Infancy"])].index.to_numpy()
        adu_idx = sub_m[sub_m["stage_id"].isin(["Adolescence", "Adult"])].index.to_numpy()

        for v in VIEWS:
            mat = npz[v]
            fids = npz[f"{v}_ids"].astype(str)
            sub_mat = mat[idx]
            rhos = np.empty(sub_mat.shape[1], dtype=np.float64)
            pvals = np.empty(sub_mat.shape[1], dtype=np.float64)
            for j in range(sub_mat.shape[1]):
                r, p = spearmanr(ages, sub_mat[:, j])
                rhos[j] = 0.0 if np.isnan(r) else r
                pvals[j] = 1.0 if np.isnan(p) else p
            fdrs = bh_fdr(pvals)
            delta_ai = mat[adu_idx].mean(axis=0) - mat[inf_idx].mean(axis=0)

            n_sig = int((fdrs < 0.05).sum())
            n_demeth = int(((fdrs < 0.05) & (rhos < 0)).sum())
            n_hyper = int(((fdrs < 0.05) & (rhos > 0)).sum())
            mean_val_inf = float(mat[inf_idx].mean())
            mean_val_adu = float(mat[adu_idx].mean())

            traj_summary.append({
                "major_clust": clust,
                "view": v,
                "n_donors": int(len(idx)),
                "n_regions": int(len(fids)),
                "mean_infant": round(mean_val_inf, 5),
                "mean_adult": round(mean_val_adu, 5),
                "mean_delta_adult_minus_infant": round(mean_val_adu - mean_val_inf, 5),
                "n_fdr05": n_sig,
                "n_demeth_fdr05": n_demeth,
                "n_hyper_fdr05": n_hyper,
                "median_spearman_rho": round(float(np.median(rhos)), 4),
            })

            if clust == "L2-3_CUX2":
                df_v = pd.DataFrame({
                    "feature_id": fids,
                    "spearman_rho": rhos,
                    "pvalue": pvals,
                    "fdr": fdrs,
                    "mean_infant": mat[inf_idx].mean(axis=0),
                    "mean_adult": mat[adu_idx].mean(axis=0),
                    "delta_adult_minus_infant": delta_ai,
                })
                all_cux2_tables[v] = df_v
                df_v.to_csv(RES_DIR / f"L23_CUX2_age_trajectories_{v}.csv", index=False)

    df_traj = pd.DataFrame(traj_summary)
    df_traj.to_csv(RES_DIR / "HERRING_POSTNATAL_TRAJECTORY_SUMMARY.csv", index=False)
    print("\n--- Postnatal Maturation Summary (Donor-Level Spearman rho, n=24 donors) ---", flush=True)
    print(df_traj[df_traj["major_clust"].isin(["L2-3_CUX2", "L5-6_TLE4", "PV", "Astro", "Oligo"])].to_string(index=False), flush=True)

    # 2. Pre-specified Candidate Gene Trajectories (CUX2, CAMK2A, GRIN2A, BHLHE22, RORB, MEF2C, SATB2)
    smap = pd.read_csv(SHARED_MAP, sep="\t")
    sym_to_ens = dict(zip(smap["herring_symbol"].astype(str), smap["stable_ensembl_id"].astype(str)))
    cand_rows = []
    for sym, v in [
        ("CUX2", "gene_body_mCG"), ("CUX2", "promoter_mCG"), ("CUX2", "gene_body_mCH"),
        ("CAMK2A", "gene_body_mCG"), ("CAMK2A", "promoter_mCG"), ("CAMK2A", "gene_body_mCH"),
        ("GRIN2A", "promoter_mCG"), ("GRIN2A", "gene_body_mCG"), ("GRIN2A", "gene_body_mCH"),
        ("BHLHE22", "gene_body_mCG"), ("BHLHE22", "promoter_mCG"),
        ("MEF2C", "gene_body_mCG"), ("SATB2", "gene_body_mCG"), ("GRIN2B", "gene_body_mCG"),
    ]:
        ens = sym_to_ens.get(sym)
        if not ens or v not in all_cux2_tables:
            continue
        df_v = all_cux2_tables[v]
        hits = df_v[df_v["feature_id"].apply(stable_id) == ens]
        if hits.empty:
            continue
        r = hits.iloc[0]
        # Check focal-gene exclusion correlation on fold 0
        f0_corr = np.nan
        if f"{v}_focal_excl_f0" in npz:
            cux_idx = meta[meta["major_clust"] == "L2-3_CUX2"].index.to_numpy()
            j = int(hits.index[0])
            f0_corr = float(pearsonr(npz[v][cux_idx, j], npz[f"{v}_focal_excl_f0"][cux_idx, j])[0])
        cand_rows.append({
            "gene": sym, "view": v, "feature_id": r["feature_id"],
            "mean_infant": round(float(r["mean_infant"]), 4),
            "mean_adult": round(float(r["mean_adult"]), 4),
            "delta_adult_minus_infant": round(float(r["delta_adult_minus_infant"]), 4),
            "spearman_rho": round(float(r["spearman_rho"]), 4),
            "pvalue": float(r["pvalue"]), "fdr": float(r["fdr"]),
            "focal_excl_r": round(f0_corr, 4) if not np.isnan(f0_corr) else np.nan,
        })
    df_cand = pd.DataFrame(cand_rows)
    df_cand.to_csv(RES_DIR / "L23_CUX2_PRESPECIFIED_CANDIDATES.csv", index=False)
    print("\n--- Pre-specified Candidate Trajectories in L2-3_CUX2 ---", flush=True)
    print(df_cand.to_string(index=False), flush=True)

    # 3. Independent Validation against GSE213950 PFC Infant -> Adult Developmental Trajectory DMRs!
    val_rows = []
    for clust, bed_prefix in [
        ("L2-3_CUX2", "PFC-infant-Exc-L1-3-CUX2_PFC-adult-Exc-L1-3-CUX2_dms2"),
        ("L4_RORB", "PFC-infant-Exc-L4-RORB_PFC-adult-Exc-L4-RORB_dms2"),
        ("Astro", "PFC-infant-Astro_PFC-adult-Astro_dms2"),
    ]:
        hypo_adult_bed = load_bed_intervals(GSE213950_TAR, f"{bed_prefix}_hypo_PFC-adult-{bed_prefix.split('PFC-adult-')[1].split('_dms2')[0]}.bed")
        hypo_infant_bed = load_bed_intervals(GSE213950_TAR, f"{bed_prefix}_hypo_PFC-infant-{bed_prefix.split('PFC-infant-')[1].split('_PFC-adult')[0]}.bed")
        if not hypo_adult_bed or not hypo_infant_bed:
            continue

        sub_m = meta[meta["major_clust"] == clust]
        inf_idx = sub_m[sub_m["stage_id"].isin(["Neonatal", "Infancy"])].index.to_numpy()
        adu_idx = sub_m[sub_m["stage_id"].isin(["Adolescence", "Adult"])].index.to_numpy()
        if len(inf_idx) < 3 or len(adu_idx) < 3:
            continue

        for v in ("enhancer_mCG", "promoter_mCG", "gene_body_mCG"):
            fids = npz[f"{v}_ids"].astype(str)
            delta = npz[v][adu_idx].mean(axis=0) - npz[v][inf_idx].mean(axis=0)
            ov_demeth = np.zeros(len(fids), dtype=bool)
            ov_hyper = np.zeros(len(fids), dtype=bool)
            mapped = np.zeros(len(fids), dtype=bool)

            for j, fid in enumerate(fids):
                if v.startswith("enhancer"):
                    rid = fid.split("::", 1)[1]
                    info = enh38.get(rid)
                elif v.startswith("promoter"):
                    info = pr38.get(stable_id(fid))
                else:
                    info = gb38.get(stable_id(fid))
                if not info:
                    continue
                mapped[j] = True
                c, s, e = str(info["chrom"]), int(info["start"]), int(info["end"])
                ov_demeth[j] = has_overlap(c, s, e, hypo_adult_bed)
                ov_hyper[j] = has_overlap(c, s, e, hypo_infant_bed)

            # Restrict to unambiguously overlapping DMRs (either adult-hypo OR infant-hypo, not both)
            only_demeth = mapped & ov_demeth & (~ov_hyper)
            only_hyper = mapped & ov_hyper & (~ov_demeth)
            if only_demeth.sum() < 20 or only_hyper.sum() < 20:
                continue

            d_dem = delta[only_demeth]
            d_hyp = delta[only_hyper]
            stat, mw_p = mannwhitneyu(d_dem, d_hyp, alternative="less")
            # Direction concordance among regions with |delta| >= 0.02 (and all overlapping regions)
            concord_all = float((np.sum(d_dem < 0) + np.sum(d_hyp > 0)) / (len(d_dem) + len(d_hyp)))
            strong_dem = d_dem[np.abs(d_dem) >= 0.02]
            strong_hyp = d_hyp[np.abs(d_hyp) >= 0.02]
            concord_strong = float((np.sum(strong_dem < 0) + np.sum(strong_hyp > 0)) / max(len(strong_dem) + len(strong_hyp), 1))

            # Fisher's exact test: predicted demethylating vs GSE213950 adult-hypo DMRs
            a_ct = int(np.sum(d_dem < 0))
            b_ct = int(np.sum(d_dem >= 0))
            c_ct = int(np.sum(d_hyp < 0))
            d_ct = int(np.sum(d_hyp >= 0))
            or_val, fish_p = fisher_exact([[a_ct, b_ct], [c_ct, d_ct]], alternative="greater")

            val_rows.append({
                "major_clust": clust,
                "view": v,
                "n_mapped_regions": int(mapped.sum()),
                "n_gse213950_adult_hypo": int(only_demeth.sum()),
                "n_gse213950_adult_hyper": int(only_hyper.sum()),
                "pred_mean_delta_on_adult_hypo": round(float(d_dem.mean()), 5),
                "pred_mean_delta_on_adult_hyper": round(float(d_hyp.mean()), 5),
                "direction_concordance_all": round(concord_all, 4),
                "direction_concordance_strong002": round(concord_strong, 4),
                "n_strong002": int(len(strong_dem) + len(strong_hyp)),
                "fisher_odds_ratio": round(float(or_val), 3),
                "fisher_p": float(fish_p),
                "mannwhitney_p": float(mw_p),
            })

    df_val = pd.DataFrame(val_rows)
    df_val.to_csv(RES_DIR / "GSE213950_INDEPENDENT_DMR_VALIDATION.csv", index=False)
    print("\n--- Independent GSE213950 Developmental DMR Validation (Infant -> Adult) ---", flush=True)
    print(df_val.to_string(index=False), flush=True)


def main() -> None:
    global ROOT, OUT, DATA_DIR, SRC_MODELS, RES_DIR, FIG_DIR, STATUS_PATH
    global HERRING_H5AD, GSE_SHARED_H5AD, SHARED_MAP, GSE213950_TAR, HG38_REGIONS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Workspace root containing data/ and runs/.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <root>/biology_herring).")
    parser.add_argument("--herring-h5ad", type=Path, default=None, help="Override path to Herring GSE168408 snRNA-seq H5AD.")
    parser.add_argument("--max-cells-per-donor-cluster", type=int, default=300, help="Maximum sampled nuclei per donor x cluster (default: 300).")
    args = parser.parse_args()

    ROOT = args.root.resolve()
    OUT = args.output_dir.resolve() if args.output_dir else (ROOT / "biology_herring")
    DATA_DIR = OUT / "data"
    SRC_MODELS = OUT / "source_models_gse140493"
    RES_DIR = OUT / "results"
    FIG_DIR = OUT / "figures"
    STATUS_PATH = OUT / "HERRING_STATUS.json"
    HERRING_H5AD = args.herring_h5ad.resolve() if args.herring_h5ad else (ROOT / "data/herring_GSE168408/RNA-all_full-counts-and-downsampled-CPM.h5ad")
    GSE_SHARED_H5AD = DATA_DIR / "gse140493_herring_shared_genes.h5ad"
    SHARED_MAP = DATA_DIR / "herring_shared_gene_mapping.tsv"
    GSE213950_TAR = ROOT / "data/gse213950_validation/GSE213950_L3_trajectory_dmrs.tar.gz"
    HG38_REGIONS = ROOT / "data/annotations/regions_hg38.tsv"

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step1_train_source_models()
    step2_infer_herring_postnatal(max_cells_per_donor_cluster=args.max_cells_per_donor_cluster)
    step3_analyze_and_validate()
    save_status({"stage": "COMPLETE", "elapsed_sec": round(time.time() - t0, 1)})
    print(f"\n=== ALL HERRING POSTNATAL DECODING ANALYSES COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
