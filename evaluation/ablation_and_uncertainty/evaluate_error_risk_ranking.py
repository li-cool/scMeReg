#!/usr/bin/env python3
"""Coverage-conditioned per-entry error-risk ranking evaluation for scMeReg on GSE140493 (5 folds)
and MouseEmbryo (5 folds).

Computes three complementary probabilistic uncertainty measures for every held-out test entry:
  1. Analytic Beta-Binomial Predictive SD:
       SD_BB(M/C) = sqrt( p*(1-p)/C * (C + kappa) / (1 + kappa) )
  2. Monte Carlo Variational Posterior Sampling SD (S=25 stochastic passes, sample=True):
       SD_MC(p) = std_s( p^(s) )
  3. Total Predictive SD:
       SD_total = sqrt( Var_BB + Var_MC )

Evaluates:
  - Decile calibration curves (D1..D10): mean predicted SD vs empirical MAE & RMSE
  - Exact nominal Beta-Binomial predictive interval coverage (50%, 80%, 90%, 95%)
  - High-confidence (lowest 20% uncertainty) vs low-confidence (highest 20%) accuracy stratification
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evaluation/unseen_cell_prediction"))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import betabinom, pearsonr, spearmanr
import torch

torch.set_num_threads(2)
import run_unseen_cv as ue

OUT = ROOT / "mechanism_audit/uncertainty_calibration"

DATASET_SPECS = {
    "GSE140493": {
        "run_root": ROOT / "runs/unseen_cell/GSE140493",
        "views": ["promoter_mCG", "gene_body_mCG", "enhancer_mCG", "promoter_mCH", "gene_body_mCH", "enhancer_mCH"],
    },
    "MouseEmbryo": {
        "run_root": ROOT / "runs/unseen_cell/MouseEmbryo",
        "views": ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"],
    },
}


@torch.no_grad()
def compute_mc_sd_for_fold(fold_dir: Path, views: list[str], n_samples: int = 25, seed: int = 42) -> dict[str, np.ndarray]:
    """Run S stochastic RNA-only forward passes (sample=True) to obtain epistemic posterior SD."""
    cfg = json.loads((fold_dir / "config.json").read_text())
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["dataset"]["prepared_directory"] = str(fold_dir / "test_prepared")
    eval_cfg["training"]["output_directory"] = str(OUT / "unused_init")
    trainer = ue.Trainer(eval_cfg, evaluation=True)
    trainer.load_checkpoint(fold_dir / "training/best_validation.pt", restore_optimizer=False)
    trainer.model.eval()
    device = trainer.device

    n_cells = trainer.data.n_cells
    bs = 128
    activation = {v: 0.0 for v in trainer.model.methylation_views}
    activation["rna"] = 1.0
    decoded = {v: 1.0 for v in trainer.model.view_names}

    sum_p = {v: np.zeros((n_cells, trainer.data.methylation_features[v]), dtype=np.float64) for v in views}
    sum_p2 = {v: np.zeros((n_cells, trainer.data.methylation_features[v]), dtype=np.float64) for v in views}

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    for s in range(n_samples):
        for st in range(0, n_cells, bs):
            rows = np.arange(st, min(st + bs, n_cells))
            batch = trainer.data.get_batch(rows, device=device)
            out = trainer.model(batch, sample=True, view_activation=activation, decoder_view_activation=decoded)
            for v in views:
                p = out["methylation_probability"][v].cpu().numpy().astype(np.float64)
                sum_p[v][rows] += p
                sum_p2[v][rows] += p * p

    mc_sd = {}
    for v in views:
        mean_p = sum_p[v] / n_samples
        var_p = np.maximum(sum_p2[v] / n_samples - mean_p * mean_p, 0.0)
        mc_sd[v] = np.sqrt(var_p).astype(np.float32)

    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return mc_sd


def eval_nominal_coverage(mc: np.ndarray, cov: np.ndarray, p: np.ndarray, kappa: np.ndarray, max_n: int = 200000, rng_seed: int = 42) -> dict[str, float]:
    """Compute exact empirical coverage of Beta-Binomial nominal 50/80/90/95% predictive intervals
    using vectorized betabinom.cdf (exact discrete equivalence to betabinom.ppf, >500x faster).
      m >= ppf(alpha/2)        <=>  F(m) >= alpha/2
      m <= ppf(1 - alpha/2)    <=>  F(m - 1) < 1 - alpha/2  (with F(-1) = 0)
    """
    n = len(mc)
    if n > max_n:
        rng = np.random.default_rng(rng_seed)
        idx = rng.choice(n, size=max_n, replace=False)
        mc, cov, p, kappa = mc[idx], cov[idx], p[idx], kappa[idx]
    p_c = np.clip(p, 1e-5, 1.0 - 1e-5)
    a = p_c * kappa
    b = (1.0 - p_c) * kappa
    c_int = np.round(cov).astype(np.int64)
    m_int = np.round(mc).astype(np.int64)
    cdf_m = betabinom.cdf(m_int, c_int, a, b)
    cdf_m1 = np.where(m_int > 0, betabinom.cdf(np.maximum(m_int - 1, 0), c_int, a, b), 0.0)
    out = {}
    for nom in (0.50, 0.80, 0.90, 0.95):
        alpha_tail = 0.5 * (1.0 - nom)
        cov_emp = float(np.mean((cdf_m >= alpha_tail) & (cdf_m1 < 1.0 - alpha_tail)))
        out[f"emp_cov_{int(nom*100)}"] = round(cov_emp, 4)
    return out


def analyze_deciles(abs_err: np.ndarray, sq_err: np.ndarray, unc: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> tuple[list[dict], dict]:
    qs = np.quantile(unc, np.linspace(0.0, 1.0, n_bins + 1))
    # Handle possible duplicate edges gracefully via rank binning
    order = np.argsort(unc, kind="mergesort")
    splits = np.array_split(order, n_bins)
    dec_rows = []
    pred_sds, emp_maes, emp_rmses = [], [], []
    for b, idx in enumerate(splits, start=1):
        ps = float(np.mean(unc[idx]))
        em = float(np.mean(abs_err[idx]))
        er = float(np.sqrt(np.mean(sq_err[idx])))
        pr = float(pearsonr(y_true[idx], y_pred[idx])[0]) if np.std(y_pred[idx]) > 1e-12 else np.nan
        pred_sds.append(ps)
        emp_maes.append(em)
        emp_rmses.append(er)
        dec_rows.append({
            "decile": b,
            "n_entries": int(len(idx)),
            "mean_pred_sd": round(ps, 5),
            "empirical_mae": round(em, 5),
            "empirical_rmse": round(er, 5),
            "pearson_r": round(pr, 4) if np.isfinite(pr) else np.nan,
        })
    # Entry-level Spearman (deterministic 200k subsample for speed)
    rng = np.random.default_rng(42)
    sub = rng.choice(len(unc), size=min(len(unc), 200000), replace=False)
    rho_entry, p_entry = spearmanr(unc[sub], abs_err[sub])
    rho_dec_mae = float(spearmanr(pred_sds, emp_maes)[0])
    rho_dec_rmse = float(spearmanr(pred_sds, emp_rmses)[0])
    r_dec_rmse = float(pearsonr(pred_sds, emp_rmses)[0])
    q_low = np.concatenate([splits[0], splits[1]])   # lowest 20% uncertainty (high confidence)
    q_high = np.concatenate([splits[-2], splits[-1]]) # highest 20% uncertainty (low confidence)
    summary = {
        "n_entries": int(len(unc)),
        "entry_spearman_sd_vs_abserr": round(float(rho_entry), 4),
        "entry_spearman_p": float(p_entry),
        "decile_spearman_sd_vs_mae": round(rho_dec_mae, 4),
        "decile_spearman_sd_vs_rmse": round(rho_dec_rmse, 4),
        "decile_pearson_sd_vs_rmse": round(r_dec_rmse, 4),
        "mean_pred_sd_all": round(float(np.mean(unc)), 5),
        "empirical_rmse_all": round(float(np.sqrt(np.mean(sq_err))), 5),
        "ratio_emp_rmse_to_pred_sd": round(float(np.sqrt(np.mean(sq_err)) / max(np.mean(unc), 1e-8)), 4),
        "high_conf_q20_mae": round(float(np.mean(abs_err[q_low])), 5),
        "low_conf_q20_mae": round(float(np.mean(abs_err[q_high])), 5),
        "mae_ratio_low_to_high_conf": round(float(np.mean(abs_err[q_high]) / max(np.mean(abs_err[q_low]), 1e-8)), 3),
        "high_conf_q20_rmse": round(float(np.sqrt(np.mean(sq_err[q_low]))), 5),
        "low_conf_q20_rmse": round(float(np.sqrt(np.mean(sq_err[q_high]))), 5),
    }
    return dec_rows, summary


def main() -> None:
    global ROOT, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Workspace root containing runs/unseen_cell/.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for risk-ranking tables.")
    parser.add_argument("--gse-run-root", type=Path, default=None, help="Override 5-fold run directory for GSE140493.")
    parser.add_argument("--mouse-run-root", type=Path, default=None, help="Override 5-fold run directory for MouseEmbryo.")
    parser.add_argument("--mc-samples", type=int, default=25, help="Number of stochastic MC forward passes (default: 25).")
    args = parser.parse_args()

    ROOT = args.root.resolve()
    OUT = args.output_dir.resolve() if args.output_dir else (ROOT / "mechanism_audit/uncertainty_calibration")
    DATASET_SPECS["GSE140493"]["run_root"] = args.gse_run_root.resolve() if args.gse_run_root else (ROOT / "runs/unseen_cell/GSE140493")
    DATASET_SPECS["MouseEmbryo"]["run_root"] = args.mouse_run_root.resolve() if args.mouse_run_root else (ROOT / "runs/unseen_cell/MouseEmbryo")
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    all_summary = []
    all_deciles = []
    all_coverage = []

    for ds, spec in DATASET_SPECS.items():
        print(f"\n================ Uncertainty Calibration: {ds} ================", flush=True)
        run_root = spec["run_root"]
        views = spec["views"]

        # Pool held-out test entries across all 5 folds per view (strict OOF, zero leakage)
        pooled = {
            v: {"mc": [], "cov": [], "p": [], "kappa": [], "sd_bb": [], "sd_mc": [], "sd_tot": []}
            for v in views
        }

        for fold in range(5):
            fdir = run_root / f"fold_{fold}"
            t_f = time.time()
            mc_sds = compute_mc_sd_for_fold(fdir, views, n_samples=args.mc_samples, seed=42 + fold)
            for v in views:
                mc_sp = sp.load_npz(fdir / f"test_truth/{v}_mc.npz").tocsr()
                cov_sp = sp.load_npz(fdir / f"test_truth/{v}_cov.npz").tocoo()
                p_mat = np.load(fdir / f"evaluation/{v}_full_probabilities.npy", mmap_mode="r")
                kap = np.load(fdir / f"evaluation/{v}_concentration.npy").astype(np.float64)

                r, c = cov_sp.row, cov_sp.col
                cv = cov_sp.data.astype(np.float64)
                mv = np.asarray(mc_sp[r, c]).ravel().astype(np.float64)
                pv = np.clip(p_mat[r, c].astype(np.float64), 1e-5, 1.0 - 1e-5)
                kv = kap[c]
                s_mc = mc_sds[v][r, c].astype(np.float64)

                # Exact Beta-Binomial predictive variance of observed rate M/C
                var_bb = (pv * (1.0 - pv) / cv) * ((cv + kv) / (1.0 + kv))
                s_bb = np.sqrt(np.maximum(var_bb, 0.0))
                s_tot = np.sqrt(np.maximum(var_bb + s_mc * s_mc, 0.0))

                pooled[v]["mc"].append(mv.astype(np.float32))
                pooled[v]["cov"].append(cv.astype(np.float32))
                pooled[v]["p"].append(pv.astype(np.float32))
                pooled[v]["kappa"].append(kv.astype(np.float32))
                pooled[v]["sd_bb"].append(s_bb.astype(np.float32))
                pooled[v]["sd_mc"].append(s_mc.astype(np.float32))
                pooled[v]["sd_tot"].append(s_tot.astype(np.float32))
            print(f"  [{ds}] fold {fold} MC posterior sampling (S=25) done in {time.time()-t_f:.1f}s", flush=True)

        # Evaluate per view & pooled context (mCG / mCH) at both all C>=1 and C>=5
        ctx_buckets: dict[str, dict[str, list]] = {}
        for v in views:
            ctx = v.rsplit("_", 1)[1]
            mc = np.concatenate(pooled[v]["mc"]).astype(np.float64)
            cov = np.concatenate(pooled[v]["cov"]).astype(np.float64)
            p = np.concatenate(pooled[v]["p"]).astype(np.float64)
            kap = np.concatenate(pooled[v]["kappa"]).astype(np.float64)
            sd_bb = np.concatenate(pooled[v]["sd_bb"]).astype(np.float64)
            sd_mc = np.concatenate(pooled[v]["sd_mc"]).astype(np.float64)
            sd_tot = np.concatenate(pooled[v]["sd_tot"]).astype(np.float64)

            ctx_buckets.setdefault(ctx, {"mc": [], "cov": [], "p": [], "kap": [], "sd_bb": [], "sd_mc": [], "sd_tot": []})
            for k, arr in [("mc", mc), ("cov", cov), ("p", p), ("kap", kap), ("sd_bb", sd_bb), ("sd_mc", sd_mc), ("sd_tot", sd_tot)]:
                ctx_buckets[ctx][k].append(arr)

            y_true = mc / cov
            abs_err = np.abs(p - y_true)
            sq_err = (p - y_true) ** 2

            for subset_name, mask in [("all_cov_ge1", cov >= 1), ("cov_ge5", cov >= 5)]:
                if mask.sum() < 1000:
                    continue
                for u_name, u_arr in [("total_bb_plus_mc", sd_tot), ("beta_binomial_sd", sd_bb), ("mc_posterior_sd", sd_mc)]:
                    dec_rows, summ = analyze_deciles(abs_err[mask], sq_err[mask], u_arr[mask], y_true[mask], p[mask])
                    all_summary.append({"dataset": ds, "scope": v, "subset": subset_name, "uncertainty_type": u_name, **summ})
                    for dr in dec_rows:
                        all_deciles.append({"dataset": ds, "scope": v, "subset": subset_name, "uncertainty_type": u_name, **dr})

                # Nominal Beta-Binomial interval coverage
                cov_stats = eval_nominal_coverage(mc[mask], cov[mask], p[mask], kap[mask])
                all_coverage.append({"dataset": ds, "scope": v, "subset": subset_name, "n_entries": int(mask.sum()), **cov_stats})
                print(
                    f"  [{ds} {v:14s} {subset_name:11s}] TotalSD_vs_MAE decile_rho={all_summary[-3]['decile_spearman_sd_vs_mae']:.3f}, "
                    f"entry_rho={all_summary[-3]['entry_spearman_sd_vs_abserr']:.3f}, "
                    f"Q20_high/low MAE={all_summary[-3]['high_conf_q20_mae']:.4f}/{all_summary[-3]['low_conf_q20_mae']:.4f} "
                    f"({all_summary[-3]['mae_ratio_low_to_high_conf']:.2f}x) | "
                    f"PI cov 50/80/90/95% = {cov_stats['emp_cov_50']:.3f}/{cov_stats['emp_cov_80']:.3f}/{cov_stats['emp_cov_90']:.3f}/{cov_stats['emp_cov_95']:.3f}",
                    flush=True,
                )

        # Also pooled mCG / mCH summary
        for ctx, b in ctx_buckets.items():
            mc = np.concatenate(b["mc"])
            cov = np.concatenate(b["cov"])
            p = np.concatenate(b["p"])
            kap = np.concatenate(b["kap"])
            sd_bb = np.concatenate(b["sd_bb"])
            sd_mc = np.concatenate(b["sd_mc"])
            sd_tot = np.concatenate(b["sd_tot"])
            y_true = mc / cov
            abs_err = np.abs(p - y_true)
            sq_err = (p - y_true) ** 2
            for subset_name, mask in [("all_cov_ge1", cov >= 1), ("cov_ge5", cov >= 5)]:
                for u_name, u_arr in [("total_bb_plus_mc", sd_tot), ("beta_binomial_sd", sd_bb), ("mc_posterior_sd", sd_mc)]:
                    dec_rows, summ = analyze_deciles(abs_err[mask], sq_err[mask], u_arr[mask], y_true[mask], p[mask])
                    all_summary.append({"dataset": ds, "scope": f"ALL_{ctx}", "subset": subset_name, "uncertainty_type": u_name, **summ})
                    for dr in dec_rows:
                        all_deciles.append({"dataset": ds, "scope": f"ALL_{ctx}", "subset": subset_name, "uncertainty_type": u_name, **dr})
                cov_stats = eval_nominal_coverage(mc[mask], cov[mask], p[mask], kap[mask])
                all_coverage.append({"dataset": ds, "scope": f"ALL_{ctx}", "subset": subset_name, "n_entries": int(mask.sum()), **cov_stats})
                print(
                    f"  [{ds} ALL_{ctx:10s} {subset_name:11s}] TotalSD decile_rho={all_summary[-3]['decile_spearman_sd_vs_mae']:.3f}, "
                    f"entry_rho={all_summary[-3]['entry_spearman_sd_vs_abserr']:.3f}, "
                    f"Q20 MAE={all_summary[-3]['high_conf_q20_mae']:.4f}->{all_summary[-3]['low_conf_q20_mae']:.4f} "
                    f"({all_summary[-3]['mae_ratio_low_to_high_conf']:.2f}x) | PI 50/80/90/95%={cov_stats['emp_cov_50']:.3f}/{cov_stats['emp_cov_80']:.3f}/{cov_stats['emp_cov_90']:.3f}/{cov_stats['emp_cov_95']:.3f}",
                    flush=True,
                )

    pd.DataFrame(all_summary).to_csv(OUT / "UNCERTAINTY_CALIBRATION_SUMMARY.csv", index=False)
    pd.DataFrame(all_deciles).to_csv(OUT / "UNCERTAINTY_CALIBRATION_DECILES.csv", index=False)
    pd.DataFrame(all_coverage).to_csv(OUT / "BETA_BINOMIAL_INTERVAL_COVERAGE.csv", index=False)
    print(f"\n=== ALL UNCERTAINTY CALIBRATION COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
