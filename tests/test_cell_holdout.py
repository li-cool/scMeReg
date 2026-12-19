from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scmereg_full.cell_holdout import (
    balanced_stratified_folds,
    nested_stratified_observation_masks,
)


def test_balanced_stratified_folds_are_complete_and_reproducible() -> None:
    strata = ["A"] * 13 + ["B"] * 9 + ["C"] * 3
    first = balanced_stratified_folds(strata, n_splits=5, seed=42)
    second = balanced_stratified_folds(strata, n_splits=5, seed=42)
    assert np.array_equal(first, second)
    assert set(first.tolist()) == set(range(5))
    assert np.bincount(first).max() - np.bincount(first).min() <= 1
    for level in np.unique(strata):
        local = first[np.asarray(strata) == level]
        counts = np.bincount(local, minlength=5)
        assert counts.max() - counts.min() <= 1


def test_nested_masks_include_rna_only_endpoint() -> None:
    cov = sp.csr_matrix(
        np.tile(np.arange(1, 9, dtype=np.float32), (20, 1))
    )
    masks = nested_stratified_observation_masks(
        cov,
        fractions=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
        seed=13,
        coverage_bins=4,
        support_bins=2,
    )
    previous: set[int] = set()
    for fraction in sorted(masks):
        current = set(masks[fraction]["entry_index"].tolist())
        assert previous.issubset(current)
        previous = current
    assert len(previous) == cov.nnz
    assert np.isclose(float(masks[1.0]["actual_fraction"]), 1.0)
