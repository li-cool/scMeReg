#!/usr/bin/env python3
"""Component ablations on GSE140493 5-fold RNA-only unseen-cell prediction (8,000 HVGs):
1. no_contrastive: paired_contrastive = 0.0 (InfoNCE ablation)
2. no_gene_region_graph: feature_graph = 0.0 (gene-region prior graph ablation)
3. mse_rate_likelihood: replaces Beta-Binomial likelihood with coverage-masked rate MSE
   on y = mc / cov (evaluated overall and stratified by coverage C = 1-4 vs C >= 5).

Reuses the prepared train/validation/test fold directories under runs/unseen_cell/GSE140493/fold_{0..4}.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "2"

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SCMEREG_ROOT", REPO_ROOT))
OUT = ROOT / "ablation_extended"
STATUS_PATH = OUT / "ABLATION_EXT_STATUS.json"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evaluation/unseen_cell_prediction"))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr
import torch

torch.set_num_threads(2)

import scmereg.model as scm_model
import run_unseen_cv as ue

ORIG_BB_NLL = scm_model.beta_binomial_nll

VIEWS_GSE = [
    "promoter_mCG",
    "gene_body_mCG",
    "enhancer_mCG",
    "promoter_mCH",
    "gene_body_mCH",
    "enhancer_mCH",
]


def save_status(payload: dict) -> None:
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(STATUS_PATH)


def mse_rate_loss_replacement(
    mc: torch.Tensor,
    cov: torch.Tensor,
    probability: torch.Tensor,
    concentration: torch.Tensor,
) -> torch.Tensor:
    """Coverage-masked rate MSE (scaled x10 to keep gradient magnitude comparable to BB-NLL)."""
    mc = mc.float()
    cov = cov.float()
    probability = probability.float()
    mask = cov > 0
    if not torch.any(mask):
        return probability.sum() * 0.0
    rate = mc[mask] / cov[mask]
    pred = probability[mask]
    return 10.0 * torch.mean((pred - rate) ** 2)


class CompactValidationTrainer(ue.ValidationTrainer):
    def save_checkpoint(self, path, epoch):
        if Path(path).parent.name != "checkpoints":
            super().save_checkpoint(path, epoch)


class MSEValidationTrainer(CompactValidationTrainer):
    """Selects checkpoint by macro-view RNA-only validation MSE (fair to MSE likelihood)."""
    @torch.no_grad()
    def validation_score(self):
        training = self.model.training
        self.model.eval()
        totals = {v: {"n": 0, "mse": 0.0, "abs_error": 0.0} for v in self.model.methylation_views}
        try:
            for start in range(0, self.validation_data.n_cells, int(self.training["batch_size"])):
                rows = np.arange(start, min(start + int(self.training["batch_size"]), self.validation_data.n_cells))
                output = ue.rna_only_forward(self.model, self.validation_data, rows, self.device)
                for view in totals:
                    cov = self.validation_truth[view]["cov"][rows].tocsr()
                    rr, cc = cov.nonzero()
                    if not len(rr):
                        continue
                    mc = self.validation_truth[view]["mc"][rows][rr, cc].A1.astype(np.float64)
                    cv = cov[rr, cc].A1.astype(np.float64)
                    y = mc / cv
                    p = output["methylation_probability"][view].cpu().numpy()[rr, cc].astype(np.float64)
                    totals[view]["n"] += len(rr)
                    totals[view]["mse"] += float(np.square(p - y).sum())
                    totals[view]["abs_error"] += float(np.abs(p - y).sum())
            macro_mse = float(np.mean([t["mse"] / max(t["n"], 1) for t in totals.values()]))
            macro_mae = float(np.mean([t["abs_error"] / max(t["n"], 1) for t in totals.values()]))
            return {"validation_bb_nll": macro_mse, "validation_mae": macro_mae}
        finally:
            self.model.train(training)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    yt = y_true - y_true.mean()
    yp = y_pred - y_pred.mean()
    denom = float(np.sqrt(np.sum(yt * yt) * np.sum(yp * yp)))
    pearson = float(np.sum(yt * yp) / denom) if denom > 0 else np.nan
    spearman = float(spearmanr(y_true, y_pred).statistic) if denom > 0 else np.nan
    return {"n_entries": int(y_true.size), "mae": mae, "rmse": rmse, "pearson": pearson, "spearman": spearman}


def score_evaluation(eval_dir: Path, truth_dir: Path, variant: str, fold: int) -> list[dict]:
    rows = []
    for subset_name, lo, hi in [("cov_1_4", 1, 4), ("cov_ge5", 5, None), ("all", 1, None)]:
        for ctx, views in [
            ("mCG", ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"]),
            ("mCH", ["promoter_mCH", "gene_body_mCH", "enhancer_mCH"]),
        ]:
            yt_all, yp_all = [], []
            for v in views:
                cov = sp.load_npz(truth_dir / f"{v}_cov.npz").tocoo()
                mc = sp.load_npz(truth_dir / f"{v}_mc.npz").tocsr()
                mask = (cov.data >= lo) if hi is None else ((cov.data >= lo) & (cov.data <= hi))
                r, c = cov.row[mask], cov.col[mask]
                y = np.asarray(mc[r, c]).ravel().astype(np.float64) / cov.data[mask].astype(np.float64)
                p = np.load(eval_dir / f"{v}_full_probabilities.npy", mmap_mode="r")[r, c].astype(np.float64)
                yt_all.append(y)
                yp_all.append(p)
                rows.append({
                    "dataset": "GSE140493", "variant": variant, "fold": fold + 1,
                    "subset": subset_name, "scope": v, **compute_metrics(y, p),
                })
            rows.append({
                "dataset": "GSE140493", "variant": variant, "fold": fold + 1,
                "subset": subset_name, "scope": ctx,
                **compute_metrics(np.concatenate(yt_all), np.concatenate(yp_all)),
            })
    return rows


def run_variant_fold(variant: str, fold: int) -> list[dict]:
    orig_fold = ROOT / "runs/unseen_cell/GSE140493" / f"fold_{fold}"
    job_dir = OUT / "runs" / variant / f"fold_{fold}"
    job_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((orig_fold / "config.json").read_text())
    cfg["dataset"]["prepared_directory"] = str(orig_fold / "train_prepared")
    cfg["training"]["output_directory"] = str(job_dir / "training")
    cfg["training"]["max_epochs"] = 400
    cfg["validation_selection"]["prepared_directory"] = str(orig_fold / "validation_prepared")
    cfg["validation_selection"]["truth_directory"] = str(orig_fold / "validation_truth")

    if variant == "no_contrastive":
        cfg["training"]["loss_weights"]["paired_contrastive"] = 0.0
    elif variant == "no_gene_region_graph":
        cfg["training"]["loss_weights"]["feature_graph"] = 0.0
    elif variant == "mse_rate_likelihood":
        pass
    else:
        raise ValueError(f"Unknown variant: {variant}")

    ue.write_json(job_dir / "config.json", cfg)

    job = {
        "dataset": "GSE140493",
        "fold": fold,
        "directory": str(job_dir),
        "config_value": cfg,
        "config": str(job_dir / "config.json"),
        "prepared": str(orig_fold / "train_prepared"),
        "training": str(job_dir / "training"),
        "evaluation": str(job_dir / "evaluation"),
        "validation_prepared": str(orig_fold / "validation_prepared"),
        "validation_truth": str(orig_fold / "validation_truth"),
        "test_prepared": str(orig_fold / "test_prepared"),
        "test_truth": str(orig_fold / "test_truth"),
    }

    if not (job_dir / "training/TRAINING_COMPLETE").is_file():
        print(f"  [Train] {variant} fold_{fold}...", flush=True)
        if variant == "mse_rate_likelihood":
            scm_model.beta_binomial_nll = mse_rate_loss_replacement
            try:
                MSEValidationTrainer(cfg).fit()
            finally:
                scm_model.beta_binomial_nll = ORIG_BB_NLL
        else:
            scm_model.beta_binomial_nll = ORIG_BB_NLL
            CompactValidationTrainer(cfg).fit()

    if not (job_dir / "evaluation/EVALUATION_COMPLETE").is_file():
        print(f"  [Evaluate] {variant} fold_{fold}...", flush=True)
        scm_model.beta_binomial_nll = ORIG_BB_NLL
        ue.evaluate_job(job)

    return score_evaluation(job_dir / "evaluation", orig_fold / "test_truth", variant, fold)


def main() -> None:
    global ROOT, OUT, STATUS_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Workspace root containing runs/unseen_cell/GSE140493.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <root>/ablation_extended).")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["mse_rate_likelihood", "no_contrastive", "no_gene_region_graph"],
        choices=["mse_rate_likelihood", "no_contrastive", "no_gene_region_graph"],
        help="Ablation variants to run.",
    )
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Fold indices to evaluate.")
    args = parser.parse_args()

    ROOT = args.root.resolve()
    OUT = args.output_dir.resolve() if args.output_dir else (ROOT / "ablation_extended")
    OUT.mkdir(parents=True, exist_ok=True)
    STATUS_PATH = OUT / "ABLATION_EXT_STATUS.json"

    save_status({"stage": "starting", "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    variants = list(args.variants)
    all_rows = []

    # Also score formal Full reference in same format for paired deltas
    for fold in args.folds:
        orig_fold = ROOT / "runs/unseen_cell/GSE140493" / f"fold_{fold}"
        all_rows.extend(score_evaluation(orig_fold / "evaluation", orig_fold / "test_truth", "full_reference", fold))

    for variant in variants:
        for fold in args.folds:
            save_status({"stage": "running", "variant": variant, "fold": fold, "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
            rows = run_variant_fold(variant, fold)
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(OUT / "EXTENDED_ABLATION_BY_FOLD.csv", index=False)
            mcg5 = [r for r in rows if r["subset"] == "cov_ge5" and r["scope"] == "mCG"][0]
            mcg14 = [r for r in rows if r["subset"] == "cov_1_4" and r["scope"] == "mCG"][0]
            print(f"  [DONE] {variant} fold {fold+1}: cov>=5 MAE={mcg5['mae']:.4f} r={mcg5['pearson']:.4f} | cov1-4 MAE={mcg14['mae']:.4f} r={mcg14['pearson']:.4f}", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "EXTENDED_ABLATION_BY_FOLD.csv", index=False)
    summary = df.groupby(["variant", "subset", "scope"], sort=False).agg(
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
    ).reset_index()
    summary.to_csv(OUT / "EXTENDED_ABLATION_SUMMARY.csv", index=False)
    save_status({"stage": "complete", "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    print("\n=== Extended Ablation Summary (mCG) ===")
    print(summary[summary["scope"] == "mCG"].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
