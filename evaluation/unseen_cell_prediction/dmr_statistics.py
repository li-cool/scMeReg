"""Unified regional DMR calling statistics (two-sided Welch t-test + BH FDR)."""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t

def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR with NaN treated as a non-significant test."""
    pvalues = np.asarray(pvalues, dtype=float)
    flat = np.nan_to_num(pvalues.ravel(), nan=1.0, posinf=1.0, neginf=1.0)
    flat = np.clip(flat, 0.0, 1.0)
    order = np.argsort(flat)
    ranked = flat[order]
    adjusted = ranked * ranked.size / np.arange(1, ranked.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result.reshape(pvalues.shape)

MINIMUM_EFFECT = {"mCG": 0.25, "mCH": 0.10}
MINIMUM_GROUP_SIZE = 5


def welch_two_sample(mean_a: np.ndarray, var_a: np.ndarray, n_a: np.ndarray,
                     mean_b: np.ndarray, var_b: np.ndarray, n_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized two-sided Welch t-test p-values and effect sizes (mean_a - mean_b)."""
    delta = mean_a - mean_b
    se_a = var_a / np.maximum(n_a, 1)
    se_b = var_b / np.maximum(n_b, 1)
    se = se_a + se_b
    valid = (n_a >= 2) & (n_b >= 2) & np.isfinite(delta)
    pvals = np.ones_like(delta, dtype=np.float64)
    nonzero = valid & (se > 0)
    if np.any(nonzero):
        t_stat = delta[nonzero] / np.sqrt(se[nonzero])
        num = se[nonzero] ** 2
        den = (se_a[nonzero] ** 2) / (n_a[nonzero] - 1) + (se_b[nonzero] ** 2) / (n_b[nonzero] - 1)
        df = np.maximum(num / np.maximum(den, 1e-12), 1.0)
        pvals[nonzero] = 2.0 * student_t.sf(np.abs(t_stat), df)
    zero_diff = valid & (se == 0) & (delta != 0)
    pvals[zero_diff] = 0.0
    return delta, pvals


def call_regional_dmrs(
    rates: np.ndarray,
    covered_mask: np.ndarray,
    group_mask: np.ndarray,
    *,
    context: str = "mCG",
    min_group_size: int = MINIMUM_GROUP_SIZE,
    q_threshold: float = 0.05,
    effect_threshold: float | None = None,
) -> dict[str, np.ndarray]:
    """Call one-vs-rest regional DMRs on covered entries (e.g. C >= 5)."""
    effect_cutoff = MINIMUM_EFFECT[context] if effect_threshold is None else float(effect_threshold)
    in_mask = covered_mask & group_mask[:, None]
    out_mask = covered_mask & (~group_mask[:, None])
    n_in = in_mask.sum(axis=0)
    n_out = out_mask.sum(axis=0)
    eligible = (n_in >= min_group_size) & (n_out >= min_group_size)

    mean_in = np.zeros(rates.shape[1], dtype=np.float64)
    var_in = np.zeros(rates.shape[1], dtype=np.float64)
    mean_out = np.zeros(rates.shape[1], dtype=np.float64)
    var_out = np.zeros(rates.shape[1], dtype=np.float64)

    for j in np.flatnonzero(eligible):
        a = rates[in_mask[:, j], j]
        b = rates[out_mask[:, j], j]
        mean_in[j], var_in[j] = float(a.mean()), float(a.var(ddof=1))
        mean_out[j], var_out[j] = float(b.mean()), float(b.var(ddof=1))

    delta, pvals = welch_two_sample(mean_in, var_in, n_in, mean_out, var_out, n_out)
    qvals = np.ones_like(pvals)
    if np.any(eligible):
        qvals[eligible] = bh_fdr(pvals[eligible])
    calls = np.zeros(rates.shape[1], dtype=np.int8)
    sig = eligible & (qvals <= q_threshold) & (np.abs(delta) >= effect_cutoff)
    calls[sig & (delta > 0)] = 1
    calls[sig & (delta < 0)] = -1
    return {
        "eligible": eligible,
        "delta": delta,
        "pvalue": pvals,
        "qvalue": qvals,
        "call": calls,
    }
