from __future__ import annotations

import zlib
from typing import Iterable

import numpy as np
import scipy.sparse as sp

def _positive_csr(matrix: sp.spmatrix, name: str) -> sp.csr_matrix:
    value = matrix.tocsr(copy=True)
    value.eliminate_zeros()
    if value.data.size and (
        not np.isfinite(value.data).all() or float(value.data.min()) < 0.0
    ):
        raise ValueError(f"{name} must contain finite non-negative values")
    return value


def _quantile_bins(values: np.ndarray, requested_bins: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("cannot bin an empty vector")
    if requested_bins <= 0:
        raise ValueError("requested_bins must be positive")
    edges = np.unique(
        np.quantile(values, np.linspace(0.0, 1.0, requested_bins + 1))
    )
    if edges.size <= 2:
        return np.zeros(values.size, dtype=np.int16)
    return np.digitize(values, edges[1:-1], right=True).astype(np.int16)


def balanced_stratified_folds(
    strata: Iterable[str], *, n_splits: int, seed: int
) -> np.ndarray:
    """Assign every cell to one deterministic approximately balanced fold.

    Labels are used only to balance the external evaluation split.  They are
    never passed to preprocessing, training, checkpoint selection, or model
    inference.
    """

    values = np.asarray(list(strata), dtype=str)
    if values.ndim != 1 or values.size < n_splits:
        raise ValueError("strata must be a vector with at least n_splits cells")
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    assignment = np.full(values.size, -1, dtype=np.int16)
    generator = np.random.default_rng(int(seed))
    offset = 0
    for level in np.unique(values):
        indices = np.flatnonzero(values == level)
        indices = generator.permutation(indices)
        local = (np.arange(indices.size, dtype=np.int64) + offset) % n_splits
        assignment[indices] = local.astype(np.int16)
        offset = (offset + indices.size) % n_splits
    if np.any(assignment < 0):
        raise AssertionError("some cells did not receive a fold")
    counts = np.bincount(assignment, minlength=n_splits)
    if np.any(counts == 0):
        raise AssertionError("at least one fold is empty")
    return assignment


def nested_stratified_observation_masks(
    cov: sp.spmatrix,
    *,
    fractions: Iterable[float],
    seed: int,
    coverage_bins: int = 4,
    support_bins: int = 4,
) -> dict[float, dict[str, np.ndarray]]:
    """Return nested observed-entry masks for one held-out cell matrix."""

    coverage = _positive_csr(cov, "coverage")
    requested_fractions = sorted({float(value) for value in fractions})
    if not requested_fractions or requested_fractions[0] <= 0.0:
        raise ValueError("mask fractions must be positive")
    if requested_fractions[-1] > 1.0:
        raise ValueError("mask fractions must not exceed one")
    if coverage.nnz == 0:
        raise ValueError("coverage contains no observed entries")

    rows = np.repeat(
        np.arange(coverage.shape[0], dtype=np.int64), np.diff(coverage.indptr)
    )
    columns = coverage.indices.astype(np.int64, copy=False)
    values = coverage.data.astype(np.float64, copy=False)
    observed_fraction = (
        np.asarray(coverage.getnnz(axis=0)).ravel().astype(np.float64)
        / float(coverage.shape[0])
    )
    coverage_bin = _quantile_bins(values, int(coverage_bins))
    feature_support_bin = _quantile_bins(observed_fraction, int(support_bins))
    n_support = int(feature_support_bin.max()) + 1
    stratum = (
        coverage_bin.astype(np.int32) * n_support
        + feature_support_bin[columns].astype(np.int32)
    )

    generator = np.random.default_rng(int(seed))
    ordered_by_stratum: dict[int, np.ndarray] = {}
    for level in np.unique(stratum):
        candidates = np.flatnonzero(stratum == level)
        ordered_by_stratum[int(level)] = generator.permutation(candidates)

    results: dict[float, dict[str, np.ndarray]] = {}
    previous = np.empty(0, dtype=np.int64)
    for fraction in requested_fractions:
        selected_parts: list[np.ndarray] = []
        for candidates in ordered_by_stratum.values():
            count = (
                candidates.size
                if np.isclose(fraction, 1.0)
                else int(np.floor(candidates.size * fraction))
            )
            if (
                count == 0
                and candidates.size >= int(np.ceil(1.0 / fraction))
            ):
                count = 1
            if count:
                selected_parts.append(candidates[:count])
        selected = np.sort(np.concatenate(selected_parts).astype(np.int64))
        if previous.size and not np.all(np.isin(previous, selected)):
            raise AssertionError("mask sequence is not nested")
        previous = selected
        results[fraction] = {
            "rows": rows[selected].copy(),
            "columns": columns[selected].copy(),
            "cov": values[selected].astype(np.float32),
            "coverage_bin": coverage_bin[selected].astype(np.int16),
            "support_bin": feature_support_bin[columns[selected]].astype(np.int16),
            "stratum": stratum[selected].astype(np.int32),
            "entry_index": selected,
            "observed_entries": np.asarray(coverage.nnz, dtype=np.int64),
            "requested_fraction": np.asarray(fraction, dtype=np.float64),
            "actual_fraction": np.asarray(
                selected.size / float(coverage.nnz), dtype=np.float64
            ),
        }
    return results


def view_seed(seed: int, view: str) -> int:
    return int(
        np.random.SeedSequence(
            [int(seed), int(zlib.crc32(view.encode("utf-8")))]
        ).generate_state(1)[0]
    )
