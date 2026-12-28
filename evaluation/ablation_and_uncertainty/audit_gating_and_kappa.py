#!/usr/bin/env python3
"""Zero-retrain mechanism audit for scMeReg:
1. Coverage-stratified 5-fold RNA-only prediction performance (C = 1-2, 3-4, 5-9, 10-19, >=20)
   comparing scMeReg vs Region mean vs RNA-kNN on GSE140493 (mCG, mCH) and PBMC (mCG).
2. Coverage-aware gating weight interpretability: per-cell learned gate weights vs cellular
   methylation coverage & observed-region fraction in GSE140493 Full and PBMC Full.
3. Learned Beta-Binomial concentration (kappa_r) distributions across genomic regions.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

ROOT = Path(os.environ.get("SCMEREG_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "mechanism_audit"
DATA_OUT = OUT / "data"

COV_BINS = [
    ("1-2", 1, 2),
    ("3-4", 3, 4),
    ("5-9", 5, 9),
    ("10-19", 10, 19),
    (">=20", 20, None),
]

DATASET_VIEWS = {
    "GSE140493": {
        "mCG": ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"],
        "mCH": ["promoter_mCH", "gene_body_mCH", "enhancer_mCH"],
    },
    "PBMC": {
        "mCG": ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"],
    },
}


def fast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    n = y_true.size
    if n < 2:
        return {"n": int(n), "mae": np.nan, "rmse": np.nan, "pearson": np.nan}
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    yt = y_true - np.mean(y_true)
    yp = y_pred - np.mean(y_pred)
    denom = float(np.sqrt(np.sum(yt * yt) * np.sum(yp * yp)))
    pearson = float(np.sum(yt * yp) / denom) if denom > 0 else np.nan
    return {"n": int(n), "mae": mae, "rmse": rmse, "pearson": pearson}


def run_coverage_stratified_audit() -> pd.DataFrame:
    print("[1/3] Computing coverage-stratified 5-fold RNA-only metrics...", flush=True)
    rows = []
    for dataset, ctx_map in DATASET_VIEWS.items():
        for fold in range(5):
            fold_dir = ROOT / "runs/unseen_cell" / dataset / f"fold_{fold}"
            eval_dir = fold_dir / "evaluation"
            truth_dir = fold_dir / "test_truth"
            base_dir = fold_dir / "baselines"

            for ctx, views in ctx_map.items():
                # Collect per-bin pooled arrays across views in this context
                ctx_truth = {b[0]: [] for b in COV_BINS}
                ctx_preds = {m: {b[0]: [] for b in COV_BINS} for m in ("scMeReg", "Region mean", "RNA-kNN")}

                for view in views:
                    cov_csr = sp.load_npz(truth_dir / f"{view}_cov.npz").tocoo()
                    mc_csr = sp.load_npz(truth_dir / f"{view}_mc.npz").tocsr()
                    r_idx = cov_csr.row
                    c_idx = cov_csr.col
                    cov = cov_csr.data.astype(np.float64)
                    mc = np.asarray(mc_csr[r_idx, c_idx]).ravel().astype(np.float64)
                    y_true = mc / cov

                    pred_scmereg = np.load(eval_dir / f"{view}_full_probabilities.npy", mmap_mode="r")[r_idx, c_idx].astype(np.float64)
                    pred_rmean_vec = np.load(base_dir / f"{view}_region_mean.npy")
                    pred_rmean = pred_rmean_vec[c_idx].astype(np.float64)
                    pred_knn = np.load(base_dir / f"{view}_rna_knn.npy", mmap_mode="r")[r_idx, c_idx].astype(np.float64)

                    preds_by_method = {
                        "scMeReg": pred_scmereg,
                        "Region mean": pred_rmean,
                        "RNA-kNN": pred_knn,
                    }

                    for label, lo, hi in COV_BINS:
                        mask = (cov >= lo) if hi is None else ((cov >= lo) & (cov <= hi))
                        if not np.any(mask):
                            continue
                        yt_bin = y_true[mask]
                        ctx_truth[label].append(yt_bin)
                        for m_name, p_arr in preds_by_method.items():
                            yp_bin = p_arr[mask]
                            ctx_preds[m_name][label].append(yp_bin)
                            res = fast_metrics(yt_bin, yp_bin)
                            rows.append({
                                "dataset": dataset,
                                "fold": fold + 1,
                                "scope": view,
                                "context": ctx,
                                "coverage_bin": label,
                                "method": m_name,
                                **res,
                            })

                # Context overall per fold
                for label, _, _ in COV_BINS:
                    if not ctx_truth[label]:
                        continue
                    yt_all = np.concatenate(ctx_truth[label])
                    for m_name in ("scMeReg", "Region mean", "RNA-kNN"):
                        yp_all = np.concatenate(ctx_preds[m_name][label])
                        res = fast_metrics(yt_all, yp_all)
                        rows.append({
                            "dataset": dataset,
                            "fold": fold + 1,
                            "scope": ctx,
                            "context": ctx,
                            "coverage_bin": label,
                            "method": m_name,
                            **res,
                        })
            print(f"  done {dataset} fold {fold + 1}/5", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(DATA_OUT / "coverage_stratified_by_fold.csv", index=False)

    summary = (
        df.groupby(["dataset", "scope", "coverage_bin", "method"], sort=False)
        .agg(
            n_entries_mean=("n", "mean"),
            n_entries_total=("n", "sum"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
            pearson_mean=("pearson", "mean"),
            pearson_sd=("pearson", "std"),
        )
        .reset_index()
    )
    bin_order = {b[0]: i for i, b in enumerate(COV_BINS)}
    summary["bin_order"] = summary["coverage_bin"].map(bin_order)
    summary = summary.sort_values(["dataset", "scope", "bin_order", "method"]).drop(columns=["bin_order"])
    summary.to_csv(DATA_OUT / "coverage_stratified_summary.csv", index=False)
    return summary


def run_gating_interpretability_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[2/3] Analyzing coverage-aware gating weights vs per-cell coverage...", flush=True)
    corr_rows = []
    cell_tables = []

    for dataset in ("GSE140493", "PBMC"):
        gw_path = ROOT / "runs/integration" / dataset / "Full/seed_42/gate_weights.csv.gz"
        inp_dir = ROOT / "data/prepared" / dataset / "Full"
        if not gw_path.is_file():
            gw_path = ROOT / "integration/training" / dataset / "Full/seed_42/gate_weights.csv.gz"
        if not inp_dir.is_dir():
            inp_dir = ROOT / "integration/inputs" / dataset / "Full"
        gw = pd.read_csv(gw_path)
        cell_ids = np.load(inp_dir / "cell_ids.npy", allow_pickle=False).astype(str)
        assert list(gw["cell_id"].astype(str)) == list(cell_ids), f"Cell ID mismatch in {dataset}"

        meth_views = [c for c in gw.columns if c not in ("cell_id", "rna")]
        total_cov = np.zeros(len(cell_ids), dtype=np.float64)
        total_obs_regions = np.zeros(len(cell_ids), dtype=np.float64)
        total_possible_regions = 0

        for v in meth_views:
            cov_mat = sp.load_npz(inp_dir / f"{v}_cov.npz").tocsr()
            v_cov = np.asarray(cov_mat.sum(axis=1)).ravel().astype(np.float64)
            v_obs_frac = np.diff(cov_mat.indptr).astype(np.float64) / float(cov_mat.shape[1])
            gw[f"{v}_total_cov"] = v_cov
            gw[f"{v}_obs_frac"] = v_obs_frac
            total_cov += v_cov
            total_obs_regions += np.diff(cov_mat.indptr).astype(np.float64)
            total_possible_regions += cov_mat.shape[1]

            rho_c, p_c = stats.spearmanr(v_cov, gw[v].to_numpy())
            rho_f, p_f = stats.spearmanr(v_obs_frac, gw[v].to_numpy())
            corr_rows.append({
                "dataset": dataset,
                "gate_view": v,
                "x_feature": f"{v}_total_cov",
                "spearman_rho": float(rho_c),
                "p_value": float(p_c),
                "mean_gate_weight": float(gw[v].mean()),
                "sd_gate_weight": float(gw[v].std()),
            })
            corr_rows.append({
                "dataset": dataset,
                "gate_view": v,
                "x_feature": f"{v}_obs_frac",
                "spearman_rho": float(rho_f),
                "p_value": float(p_f),
                "mean_gate_weight": float(gw[v].mean()),
                "sd_gate_weight": float(gw[v].std()),
            })

        gw["methyl_gate_sum"] = gw[meth_views].sum(axis=1)
        gw["total_methyl_cov"] = total_cov
        gw["log10_total_methyl_cov"] = np.log10(1.0 + total_cov)
        gw["mean_methyl_obs_frac"] = total_obs_regions / float(total_possible_regions)
        gw["dataset"] = dataset

        for gv in ("rna", "methyl_gate_sum"):
            for xf in ("total_methyl_cov", "mean_methyl_obs_frac"):
                rho, p = stats.spearmanr(gw[xf].to_numpy(), gw[gv].to_numpy())
                corr_rows.append({
                    "dataset": dataset,
                    "gate_view": gv,
                    "x_feature": xf,
                    "spearman_rho": float(rho),
                    "p_value": float(p),
                    "mean_gate_weight": float(gw[gv].mean()),
                    "sd_gate_weight": float(gw[gv].std()),
                })

        # Compute deciles of total methylation coverage for clean summary
        gw["cov_decile"] = pd.qcut(gw["total_methyl_cov"], q=10, labels=False, duplicates="drop") + 1
        cell_tables.append(gw)

    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(DATA_OUT / "gating_vs_coverage_correlations.csv", index=False)
    all_cells = pd.concat(cell_tables, ignore_index=True)
    all_cells.to_csv(DATA_OUT / "gating_per_cell_table.csv.gz", index=False)
    return corr_df, all_cells


def run_concentration_audit() -> pd.DataFrame:
    print("[3/3] Summarizing learned Beta-Binomial concentration (kappa_r)...", flush=True)
    rows = []
    for dataset, ctx_map in DATASET_VIEWS.items():
        for ctx, views in ctx_map.items():
            for view in views:
                kappas = []
                for fold in range(5):
                    p = ROOT / "runs/unseen_cell" / dataset / f"fold_{fold}/evaluation/{view}_concentration.npy"
                    arr = np.load(p).astype(np.float64)
                    kappas.append(arr)
                all_k = np.concatenate(kappas)
                rows.append({
                    "dataset": dataset,
                    "context": ctx,
                    "view": view,
                    "n_region_folds": int(all_k.size),
                    "kappa_q10": float(np.quantile(all_k, 0.10)),
                    "kappa_q25": float(np.quantile(all_k, 0.25)),
                    "kappa_median": float(np.median(all_k)),
                    "kappa_mean": float(np.mean(all_k)),
                    "kappa_q75": float(np.quantile(all_k, 0.75)),
                    "kappa_q90": float(np.quantile(all_k, 0.90)),
                })
    kdf = pd.DataFrame(rows)
    kdf.to_csv(DATA_OUT / "concentration_kappa_summary.csv", index=False)
    return kdf


def main() -> None:
    global ROOT, OUT, DATA_OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Workspace root containing runs/ and prepared data.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <root>/mechanism_audit).")
    args = parser.parse_args()

    ROOT = args.root.resolve()
    OUT = args.output_dir.resolve() if args.output_dir else (ROOT / "mechanism_audit")
    DATA_OUT = OUT / "data"
    DATA_OUT.mkdir(parents=True, exist_ok=True)

    cov_sum = run_coverage_stratified_audit()
    corr_df, _ = run_gating_interpretability_audit()
    kdf = run_concentration_audit()
    (OUT / "AUDIT_COMPLETE.json").write_text(json.dumps({
        "status": "complete",
        "outputs": [
            "data/coverage_stratified_by_fold.csv",
            "data/coverage_stratified_summary.csv",
            "data/gating_vs_coverage_correlations.csv",
            "data/gating_per_cell_table.csv.gz",
            "data/concentration_kappa_summary.csv",
        ],
    }, indent=2) + "\n")
    print("\n=== KEY RESULTS PREVIEW ===")
    print("\n[GSE140493 overall mCG by coverage bin]")
    g = cov_sum[(cov_sum["dataset"] == "GSE140493") & (cov_sum["scope"] == "mCG")]
    print(g[["coverage_bin", "method", "mae_mean", "rmse_mean", "pearson_mean"]].round(4).to_string(index=False))
    print("\n[Gating vs coverage Spearman correlations (summary)]")
    gc = corr_df[corr_df["gate_view"].isin(["rna", "methyl_gate_sum"])]
    print(gc[["dataset", "gate_view", "x_feature", "spearman_rho", "p_value", "mean_gate_weight"]].to_string(index=False))
    print("\n[Concentration kappa_r summary]")
    print(kdf[["dataset", "view", "kappa_q25", "kappa_median", "kappa_q75"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
