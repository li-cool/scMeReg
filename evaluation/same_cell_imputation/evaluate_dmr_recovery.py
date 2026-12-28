#!/usr/bin/env python3
"""Evaluate full-dataset (0% unmasked) ground-truth DMR recovery across 10%-90% masking.

Compares:
  1. Completed matrices (visible observed entries + model-imputed masked entries)
     for scMeReg and baseline imputers
  2. Visible unmasked baseline (no imputation)

Evaluated strictly on the C >= 5 full-dataset support (visible U validation U test)
against the fixed 0%-unmasked ground-truth DMR calls using two-sided Welch t-tests
with Benjamini-Hochberg FDR control (q <= 0.05, |Delta mCG| >= 0.25).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evaluation/unseen_cell_prediction"))

from dmr_statistics import MINIMUM_EFFECT, MINIMUM_GROUP_SIZE, bh_fdr, welch_two_sample

VIEWS = ("promoter_mCG", "gene_body_mCG", "enhancer_mCG")
MASKS = (10, 30, 50, 70, 90)
SEEDS = (42, 1042, 2042)


def load_visible_and_masked_c5(
    run_dir: Path,
    view: str,
    keep_cells: np.ndarray,
    n_features: int,
    min_cov: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load disjoint C >= min_cov visible and masked (val U test) entries sorted by entry key."""
    cov_coo = load_npz(run_dir / f"visible_prepared/{view}_cov.npz").tocoo()
    mc_csr = load_npz(run_dir / f"visible_prepared/{view}_mc.npz").tocsr()
    v_ok = (cov_coo.data >= min_cov) & keep_cells[cov_coo.row]
    vr = cov_coo.row[v_ok].astype(np.int32)
    vc = cov_coo.col[v_ok].astype(np.int32)
    vval = np.asarray(mc_csr[vr, vc]).ravel().astype(np.float64) / cov_coo.data[v_ok].astype(np.float64)
    vkeys = vr.astype(np.int64) * n_features + vc

    mr_list, mc_list, mval_list = [], [], []
    for role in ("validation_truth", "test_truth"):
        z = np.load(run_dir / f"{role}/{view}_entries.npz")
        m_ok = (z["cov"] >= min_cov) & keep_cells[z["rows"]]
        mr_list.append(z["rows"][m_ok].astype(np.int32))
        mc_list.append(z["columns"][m_ok].astype(np.int32))
        mval_list.append(z["mc"][m_ok].astype(np.float64) / z["cov"][m_ok].astype(np.float64))

    mr = np.concatenate(mr_list)
    mcol = np.concatenate(mc_list)
    mval = np.concatenate(mval_list)
    mkeys = mr.astype(np.int64) * n_features + mcol

    all_r = np.concatenate([vr, mr])
    all_c = np.concatenate([vc, mcol])
    all_val = np.concatenate([vval, mval])
    all_keys = np.concatenate([vkeys, mkeys])
    is_masked = np.concatenate([np.zeros(len(vr), dtype=bool), np.ones(len(mr), dtype=bool)])

    order = np.argsort(all_keys)
    all_keys = all_keys[order]
    if not np.all(np.diff(all_keys) > 0):
        raise ValueError(f"Duplicate visible/masked entries detected in {run_dir}/{view}")
    return all_keys, all_r[order], all_c[order], all_val[order], is_masked[order]


def call_one_vs_rest_dmrs_sparse(
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    n_features: int,
    *,
    donor_codes: np.ndarray | None = None,
    n_donors: int = 1,
    context: str = "mCG",
    min_group_size: int = MINIMUM_GROUP_SIZE,
    q_threshold: float = 0.05,
) -> np.ndarray:
    """Vectorized one-vs-rest Welch t-test DMR caller over sparse (row, col, value) entries.

    When `donor_codes` has `n_donors > 1` (e.g. human frontal cortex), requires each donor
    to meet `min_group_size` on both sides and share a consistent effect sign across donors.
    """
    effect_cutoff = MINIMUM_EFFECT[context]
    d_idx = np.zeros_like(rows, dtype=np.int64) if donor_codes is None else donor_codes[rows]
    g_idx = group_codes[rows]
    valid = (g_idx >= 0) & (d_idx >= 0)
    d_idx, g_idx, f_idx, vals = d_idx[valid], g_idx[valid], cols[valid], values[valid]

    n_bins = n_donors * n_groups * n_features
    flat = (d_idx * n_groups + g_idx) * n_features + f_idx
    cnt = np.bincount(flat, minlength=n_bins).reshape(n_donors, n_groups, n_features)
    s1 = np.bincount(flat, weights=vals, minlength=n_bins).reshape(n_donors, n_groups, n_features)
    s2 = np.bincount(flat, weights=vals * vals, minlength=n_bins).reshape(n_donors, n_groups, n_features)

    tot_cnt = cnt.sum(axis=1, keepdims=True)
    tot_s1 = s1.sum(axis=1, keepdims=True)
    tot_s2 = s2.sum(axis=1, keepdims=True)

    calls = np.zeros((n_groups, n_features), dtype=np.int8)
    for g in range(n_groups):
        n_a = cnt[:, g, :]
        n_b = tot_cnt[:, 0, :] - n_a
        s1_a, s2_a = s1[:, g, :], s2[:, g, :]
        s1_b, s2_b = tot_s1[:, 0, :] - s1_a, tot_s2[:, 0, :] - s2_a

        eligible_d = (n_a >= min_group_size) & (n_b >= min_group_size)
        eligible = eligible_d.all(axis=0)
        if not np.any(eligible):
            continue

        # Pool across donors for Welch test; enforce per-donor sign agreement when n_donors > 1
        na_p = n_a[:, eligible].sum(axis=0)
        nb_p = n_b[:, eligible].sum(axis=0)
        ma_p = s1_a[:, eligible].sum(axis=0) / na_p
        mb_p = s1_b[:, eligible].sum(axis=0) / nb_p
        va_p = np.maximum((s2_a[:, eligible].sum(axis=0) - na_p * ma_p * ma_p) / np.maximum(na_p - 1, 1), 0.0)
        vb_p = np.maximum((s2_b[:, eligible].sum(axis=0) - nb_p * mb_p * mb_p) / np.maximum(nb_p - 1, 1), 0.0)

        delta, pvals = welch_two_sample(ma_p, va_p, na_p, mb_p, vb_p, nb_p)
        qvals = bh_fdr(pvals)
        sign_ok = np.ones_like(delta, dtype=bool)
        if n_donors > 1:
            d_delta = (s1_a[:, eligible] / n_a[:, eligible]) - (s1_b[:, eligible] / n_b[:, eligible])
            sign_ok = np.all(d_delta > 0, axis=0) | np.all(d_delta < 0, axis=0)

        sig = (qvals <= q_threshold) & (np.abs(delta) >= effect_cutoff) & sign_ok
        el_idx = np.flatnonzero(eligible)
        calls[g, el_idx[sig & (delta > 0)]] = 1
        calls[g, el_idx[sig & (delta < 0)]] = -1
    return calls


def score_dmr_recovery(gt_calls: np.ndarray, pred_calls: np.ndarray) -> dict[str, float]:
    """Compute concordant-direction recall, precision, and F1 against ground-truth DMR calls."""
    measured = int((gt_calls != 0).sum())
    predicted = int((pred_calls != 0).sum())
    same_dir = int(((gt_calls != 0) & (gt_calls == pred_calls)).sum())
    opp_dir = int(((gt_calls != 0) & (pred_calls != 0) & (gt_calls != pred_calls)).sum())
    recall = same_dir / measured if measured > 0 else 0.0
    precision = same_dir / predicted if predicted > 0 else 0.0
    f1 = 2.0 * same_dir / (measured + predicted) if (measured + predicted) > 0 else 0.0
    return {
        "measured_dmrs": measured,
        "predicted_dmrs": predicted,
        "same_dir": same_dir,
        "opp_dir": opp_dir,
        "recall": recall,
        "precision": precision,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Masking run directory containing visible_prepared/, validation_truth/, and test_truth/.")
    parser.add_argument("--pred-dir", required=True, type=Path, help="Directory containing predicted <view>_predicted.npy dense matrices.")
    parser.add_argument("--labels-tsv", required=True, type=Path, help="Cell metadata TSV with columns `cell_id`, `label`, and optional `donor`.")
    parser.add_argument("--output-csv", required=True, type=Path, help="Path to write per-view DMR recovery summary CSV.")
    args = parser.parse_args()

    meta = pd.read_csv(args.labels_tsv, sep="\t").set_index("cell_id")
    cell_ids = np.load(args.run_dir / "visible_prepared/cell_ids.npy", allow_pickle=True).astype(str)
    aligned = meta.reindex(cell_ids)
    keep = aligned["label"].notna().to_numpy()
    labels = sorted(aligned.loc[keep, "label"].astype(str).unique())
    group_codes = pd.Categorical(aligned["label"].astype(str), categories=labels).codes.astype(np.int64)

    donor_codes = None
    n_donors = 1
    if "donor" in aligned.columns and aligned.loc[keep, "donor"].nunique() > 1:
        donors = sorted(aligned.loc[keep, "donor"].astype(str).unique())
        donor_codes = pd.Categorical(aligned["donor"].astype(str), categories=donors).codes.astype(np.int64)
        n_donors = len(donors)

    rows = []
    for view in VIEWS:
        feat_path = args.run_dir / f"visible_prepared/{view}_feature_ids.npy"
        if not feat_path.is_file():
            continue
        n_features = len(np.load(feat_path, allow_pickle=True))
        _, rr, cc, val_true, is_masked = load_visible_and_masked_c5(args.run_dir, view, keep, n_features)

        gt_calls = call_one_vs_rest_dmrs_sparse(
            rr, cc, val_true, group_codes, len(labels), n_features, donor_codes=donor_codes, n_donors=n_donors
        )
        vis = ~is_masked
        vis_calls = call_one_vs_rest_dmrs_sparse(
            rr[vis], cc[vis], val_true[vis], group_codes, len(labels), n_features, donor_codes=donor_codes, n_donors=n_donors
        )
        rows.append({"view": view, "method": "Unimputed (visible only)", **score_dmr_recovery(gt_calls, vis_calls)})

        pred_path = args.pred_dir / f"{view}_predicted.npy"
        if pred_path.is_file():
            pred_mat = np.load(pred_path, mmap_mode="r")
            completed = val_true.copy()
            m_idx = np.flatnonzero(is_masked)
            completed[m_idx] = np.asarray(pred_mat[rr[m_idx], cc[m_idx]], dtype=np.float64)
            comp_calls = call_one_vs_rest_dmrs_sparse(
                rr, cc, completed, group_codes, len(labels), n_features, donor_codes=donor_codes, n_donors=n_donors
            )
            rows.append({"view": view, "method": "scMeReg", **score_dmr_recovery(gt_calls, comp_calls)})

    df = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
