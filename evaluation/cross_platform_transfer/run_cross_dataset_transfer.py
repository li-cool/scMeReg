#!/usr/bin/env python3
"""Cross-donor and cross-dataset transfer training pipeline:
1. Build a GSE140493 H5AD restricted to the unique Ensembl stable RNA genes shared with OF1A
   (keeping all methylation blocks untouched) and save the exact mapping receipt.
2. Train 5-fold GSE140493 shared-gene source models (standard scMeReg architecture, splits,
   validation Beta-Binomial NLL selection, and held-out evaluation) for direct cross-dataset
   inference onto external OF1A without target retraining.
3. Run 2-fold GSE140493 internal Leave-One-Donor-Out (LODO: UMB5580 <-> UMB5577)
   cross-donor RNA-only validation (90% train / 10% val in donor A -> 100% test in donor B).
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import gzip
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
STATUS_PATH = OUT / "TRANSFER_STATUS.json"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evaluation/unseen_cell_prediction"))

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit
import torch

torch.set_num_threads(2)

import run_unseen_cv as ue


def save_status(payload: dict) -> None:
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(STATUS_PATH)


class CompactValidationTrainer(ue.ValidationTrainer):
    """Retain only best_validation.pt and last.pt (skip bulky periodic checkpoints)."""
    def save_checkpoint(self, path, epoch):
        if Path(path).parent.name != "checkpoints":
            super().save_checkpoint(path, epoch)


def stable_ensembl(name: str) -> str:
    s = str(name)
    if "::" in s:
        s = s.split("::", 1)[1]
    return s.split(".", 1)[0]


def build_shared_gene_gse_h5ad() -> Path:
    data_dir = OUT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_h5ad = data_dir / "gse140493_of1a_shared_genes.h5ad"
    manifest_path = data_dir / "SHARED_GENE_MANIFEST.json"
    if out_h5ad.is_file() and manifest_path.is_file():
        print(f"[Step 1] Shared-gene GSE H5AD already exists: {out_h5ad}", flush=True)
        return out_h5ad

    print("[Step 1] Building GSE140493 H5AD restricted to OF1A-shared unique Ensembl genes...", flush=True)
    save_status({"stage": "build_shared_gene_h5ad", "updated": time.strftime("%Y-%m-%d %H:%M:%S")})

    # 1. Read OF1A RNA header
    of1a_rna_gz = ROOT / "data/OF1A/GSE193274_OF1A_TotalRNAData.csv.gz"
    with gzip.open(of1a_rna_gz, "rt") as f:
        of1a_cols = f.readline().strip().split(",")[1:]  # skip index column
    of1a_stable = [stable_ensembl(c) for c in of1a_cols]
    of1a_counts = Counter(of1a_stable)
    of1a_unique = {s: raw for s, raw in zip(of1a_stable, of1a_cols) if of1a_counts[s] == 1}

    # 2. Load GSE140493 H5AD
    src_h5ad = ROOT / "data/gse140493/gse140493.h5ad"
    adata = ad.read_h5ad(src_h5ad)
    bs = adata.uns["block_slices"]
    rna_start, rna_end = int(bs["rna"]["start"]), int(bs["rna"]["end"])
    gse_rna_names = list(adata.var_names[rna_start:rna_end].astype(str))
    gse_stable = [stable_ensembl(c) for c in gse_rna_names]
    gse_counts = Counter(gse_stable)

    kept_rna_idx = []
    mapping_rows = []
    for idx, (raw, st) in enumerate(zip(gse_rna_names, gse_stable)):
        if gse_counts[st] == 1 and st in of1a_unique:
            kept_rna_idx.append(rna_start + idx)
            mapping_rows.append({"stable_ensembl_id": st, "gse_var_name": raw, "of1a_col_name": of1a_unique[st]})

    n_shared = len(kept_rna_idx)
    print(f"  GSE RNA={len(gse_rna_names)}, OF1A RNA={len(of1a_cols)}, unique shared={n_shared}", flush=True)

    # Keep all non-RNA columns intact after the shared RNA block
    non_rna_idx = list(range(rna_end, adata.n_vars))
    keep_cols = np.asarray(kept_rna_idx + non_rna_idx, dtype=np.int64)
    sub = adata[:, keep_cols].copy()

    shift = len(gse_rna_names) - n_shared
    new_bs = {}
    new_bs["rna"] = {"start": 0, "end": n_shared, "n": n_shared}
    for k in ("gene_body", "promoter", "enhancer"):
        old_s, old_e, old_n = int(bs[k]["start"]), int(bs[k]["end"]), int(bs[k]["n"])
        new_bs[k] = {"start": old_s - shift, "end": old_e - shift, "n": old_n}
    sub.uns["block_slices"] = new_bs

    tmp_h5ad = out_h5ad.with_suffix(".h5ad.tmp")
    sub.write_h5ad(tmp_h5ad, compression="gzip")
    tmp_h5ad.replace(out_h5ad)

    pd.DataFrame(mapping_rows).to_csv(data_dir / "shared_gene_mapping.tsv", sep="\t", index=False)
    manifest_path.write_text(json.dumps({
        "source_h5ad": str(src_h5ad),
        "of1a_rna_source": str(of1a_rna_gz),
        "gse_rna_total": len(gse_rna_names),
        "of1a_rna_total": len(of1a_cols),
        "unique_shared_genes": n_shared,
        "new_block_slices": new_bs,
        "n_cells": int(sub.n_obs),
        "n_vars": int(sub.n_vars),
    }, indent=2) + "\n")
    print(f"  Saved shared-gene H5AD: {out_h5ad} (shape={sub.shape})", flush=True)
    return out_h5ad


def run_fold_job(
    job_dir: Path,
    h5ad_path: Path,
    dataset_label: str,
    fold_idx: int,
    split: dict[str, np.ndarray],
    base_cfg: dict,
) -> dict:
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(base_cfg)
    cfg["dataset"]["input_h5ad"] = str(h5ad_path)
    cfg["dataset"]["name"] = f"{dataset_label}_FOLD{fold_idx}"
    cfg["dataset"]["prepared_directory"] = str(job_dir / "train_prepared")
    cfg["seed"] = 42
    cfg["training"]["output_directory"] = str(job_dir / "training")
    cfg["training"]["max_epochs"] = 400
    cfg["validation_selection"]["prepared_directory"] = str(job_dir / "validation_prepared")
    cfg["validation_selection"]["truth_directory"] = str(job_dir / "validation_truth")
    cfg["training"]["cell_holdout"]["fold"] = int(fold_idx)

    for role, arr in split.items():
        p = job_dir / f"{role}_indices.npy"
        if not p.exists():
            np.save(p, np.asarray(arr, dtype=np.int64))

    cfg_path = job_dir / "config.json"
    ue.write_json(cfg_path, cfg)

    job = {
        "dataset": dataset_label,
        "fold": int(fold_idx),
        "directory": str(job_dir),
        "config_value": cfg,
        "config": str(cfg_path),
        "prepared": str(job_dir / "train_prepared"),
        "training": str(job_dir / "training"),
        "evaluation": str(job_dir / "evaluation"),
        "validation_prepared": str(job_dir / "validation_prepared"),
        "validation_truth": str(job_dir / "validation_truth"),
        "test_prepared": str(job_dir / "test_prepared"),
        "test_truth": str(job_dir / "test_truth"),
    }

    if not (job_dir / "PREPARATION_COMPLETE").is_file():
        print(f"  [Prepare] {dataset_label} fold_{fold_idx}...", flush=True)
        ue.prepare_job(job)

    if not (job_dir / "training/TRAINING_COMPLETE").is_file():
        print(f"  [Train] {dataset_label} fold_{fold_idx}...", flush=True)
        CompactValidationTrainer(cfg).fit()

    if not (job_dir / "evaluation/EVALUATION_COMPLETE").is_file():
        print(f"  [Evaluate] {dataset_label} fold_{fold_idx}...", flush=True)
        ue.evaluate_job(job)

    summary = json.loads((job_dir / "training/TRAINING_SUMMARY.json").read_text())
    return {
        "job": str(job_dir),
        "best_epoch": summary["best_epoch"],
        "best_val_bb_nll": summary["best_validation_bb_nll"],
        "elapsed_sec": round(summary["elapsed_seconds"], 1),
    }


def main() -> None:
    global ROOT, OUT, STATUS_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Workspace root containing data/ and runs/.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <root>/cross_sample_OF1A).")
    parser.add_argument("--skip-lodo", action="store_true", help="Train only shared-gene source models and skip internal LODO.")
    args = parser.parse_args()

    ROOT = args.root.resolve()
    OUT = args.output_dir.resolve() if args.output_dir else (ROOT / "cross_sample_OF1A")
    OUT.mkdir(parents=True, exist_ok=True)
    STATUS_PATH = OUT / "TRANSFER_STATUS.json"

    cfg_path = ROOT / "runs/unseen_cell/GSE140493/fold_0/config.json"
    if not cfg_path.is_file():
        cfg_path = REPO_ROOT / "data/configs/GSE140493/unseen_cell_fold0.json"
    base_cfg = json.loads(cfg_path.read_text())

    # Part 1: Build shared-gene GSE140493 H5AD & train 5 source folds for GSE -> OF1A
    shared_h5ad = build_shared_gene_gse_h5ad()
    source_root = OUT / "source_models_gse140493"
    completed = []

    for fold in range(5):
        save_status({
            "stage": "gse_shared_source_models",
            "fold": fold,
            "completed": completed,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        orig_fold = ROOT / "runs/unseen_cell/GSE140493" / f"fold_{fold}"
        split = {
            role: np.load(orig_fold / f"{role}_indices.npy")
            for role in ("train", "validation", "test")
        }
        info = run_fold_job(
            source_root / f"fold_{fold}",
            shared_h5ad,
            "GSE140493_OF1A_SHARED",
            fold,
            split,
            base_cfg,
        )
        completed.append(info)
        print(f"  [DONE] GSE->OF1A source fold_{fold}: {info}", flush=True)

    if args.skip_lodo:
        save_status({"stage": "complete", "completed": completed, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        print("\n=== Cross-dataset source models (5 folds) COMPLETE (LODO skipped) ===", flush=True)
        return

    # Part 2: GSE140493 internal Leave-One-Donor-Out (LODO: UMB5580 <-> UMB5577)
    print("\n=== [Step 2] Running GSE140493 Leave-One-Donor-Out (LODO) ===", flush=True)
    full_h5ad = ROOT / "data/gse140493/gse140493.h5ad"
    a = ad.read_h5ad(full_h5ad, backed="r")
    donors = a.obs["donor"].astype(str).to_numpy()
    a.file.close()

    unique_donors = sorted(np.unique(donors).tolist())
    assert len(unique_donors) == 2, f"Expected 2 donors, got {unique_donors}"
    lodo_root = OUT / "lodo_gse140493"

    for fold_idx, test_donor in enumerate(unique_donors):
        train_donor = [d for d in unique_donors if d != test_donor][0]
        save_status({
            "stage": "gse_lodo",
            "train_donor": train_donor,
            "test_donor": test_donor,
            "completed": completed,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        dev_idx = np.where(donors == train_donor)[0]
        test_idx = np.where(donors == test_donor)[0]
        tr_rel, va_rel = next(ShuffleSplit(n_splits=1, test_size=0.1, random_state=2042 + fold_idx).split(dev_idx))
        split = {
            "train": np.sort(dev_idx[tr_rel]),
            "validation": np.sort(dev_idx[va_rel]),
            "test": np.sort(test_idx),
        }
        info = run_fold_job(
            lodo_root / f"train_{train_donor}_test_{test_donor}",
            full_h5ad,
            f"GSE140493_LODO_{train_donor}_to_{test_donor}",
            fold_idx,
            split,
            base_cfg,
        )
        completed.append(info)
        print(f"  [DONE] LODO {train_donor} -> {test_donor}: {info}", flush=True)

    save_status({"stage": "complete", "completed": completed, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    print("\n=== Cross-dataset source models (5 folds) + 2 LODO folds COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
