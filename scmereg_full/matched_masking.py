"""Reproducible observation masks that can precede feature selection.

Masks depend only on original cell/feature coordinates and a view seed. They
are invariant to feature selection, sparse storage order, and chunk size.
Uniform thresholds give nested MCAR masks without holding the full methylome
or its random permutation in memory. Actual fractions are audited separately.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def coordinate_uniform(rows: np.ndarray, columns: np.ndarray, *, seed: int) -> np.ndarray:
    """Stable U[0,1) draws for broadcastable non-negative source coordinates."""
    rows, columns = np.asarray(rows), np.asarray(columns)
    if np.any(rows < 0) or np.any(columns < 0) or int(seed) < 0:
        raise ValueError("coordinates and seed must be non-negative")
    with np.errstate(over="ignore"):
        value = (rows.astype(np.uint64) * np.uint64(0xD2B74407B1CE6E93)
                 ^ columns.astype(np.uint64) * np.uint64(0xCA5A826395121157)
                 ^ np.uint64(int(seed)))
        value = value + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        value = value ^ (value >> np.uint64(31))
    return (value >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def mask_observed_counts(
    mc: sp.spmatrix, cov: sp.spmatrix, *, row_ids: np.ndarray,
    column_ids: np.ndarray, fraction: float, seed: int,
) -> tuple[sp.csr_matrix, sp.csr_matrix, dict]:
    """Remove the same original coordinates from mC and coverage, preserving zeros."""
    if not 0 <= float(fraction) <= 1:
        raise ValueError("mask fraction must lie in [0,1]")
    mc, cov = mc.tocsr(copy=True), cov.tocsr(copy=True)
    mc.eliminate_zeros()
    cov.eliminate_zeros()
    row_ids, column_ids = np.asarray(row_ids), np.asarray(column_ids)
    if mc.shape != cov.shape or cov.shape != (row_ids.size, column_ids.size):
        raise ValueError("matrix shapes and coordinate mappings differ")
    if (mc > cov).nnz:
        raise ValueError("mC exceeds coverage")
    original_observed = cov.nnz
    original_total = float(cov.sum())
    if fraction > 0:
        for matrix in (mc, cov):
            if not matrix.nnz:
                continue
            local_rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
            draws = coordinate_uniform(row_ids[local_rows], column_ids[matrix.indices], seed=seed)
            matrix.data[draws < fraction] = 0
            matrix.eliminate_zeros()
    audit = {
        "original_observed_entries": int(original_observed),
        "visible_observed_entries": int(cov.nnz),
        "masked_entries": int(original_observed - cov.nnz),
        "requested_fraction": float(fraction),
        "actual_fraction": float(1 - cov.nnz / original_observed) if original_observed else 0.0,
        "original_total_coverage": original_total,
        "visible_total_coverage": float(cov.sum()),
    }
    return mc, cov, audit
