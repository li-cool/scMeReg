"""Fixed-panel entry-mask helpers; never fit using hidden target counts."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .masked_prediction import _positive_csr, _quantile_bins


def select_nested_stratified_mask(cov, *, fraction, seed, coverage_bins=4, support_bins=4):
    """A fixed random ordering per stratum makes all requested fractions nested.

    Original coverage/support are used only to define the evaluation sampling
    design. Neither labels nor methylated counts participate in mask selection.
    """
    cov = _positive_csr(cov, 'coverage')
    cov.sort_indices()
    if not 0 < fraction < 1 or cov.nnz == 0:
        raise ValueError('fraction must lie in (0,1) and coverage must be observed')
    rows = np.repeat(np.arange(cov.shape[0], dtype=np.int64), np.diff(cov.indptr))
    columns = cov.indices.astype(np.int64, copy=False)
    cb = _quantile_bins(cov.data, coverage_bins)
    sb_feature = _quantile_bins(np.asarray(cov.getnnz(axis=0)).ravel() / cov.shape[0], support_bins)
    sb = sb_feature[columns]
    strata = cb.astype(np.int32) * (int(sb_feature.max()) + 1) + sb
    rng = np.random.default_rng(int(seed))
    selected = []
    for level in np.unique(strata):
        candidates = np.flatnonzero(strata == level)
        # Always permute the full stratum, even when the selected count is zero.
        order = rng.permutation(candidates)
        count = int(np.floor(len(order) * fraction))
        if count:
            selected.append(order[:count])
    if not selected:
        raise ValueError('No entries selected; increase matrix size or mask fraction')
    index = np.sort(np.concatenate(selected))
    return {'rows': rows[index].copy(), 'columns': columns[index].copy(),
            'cov': cov.data[index].astype(np.float32), 'coverage_bin': cb[index],
            'support_bin': sb[index], 'stratum': strata[index], 'entry_index': index,
            'observed_entries': np.asarray(cov.nnz), 'requested_fraction': np.asarray(fraction),
            'actual_fraction': np.asarray(len(index) / cov.nnz)}


def rna_neighbors(rna_pca, *, k=15):
    """Exclude the query cell by its index, including exact-profile ties."""
    x = np.asarray(rna_pca)
    if len(x) < 2 or k < 1 or not np.isfinite(x).all():
        raise ValueError('RNA neighbors require finite PCA, two cells and k >= 1')
    count = min(k, len(x) - 1)
    found = NearestNeighbors(n_neighbors=count + 1, metric='cosine', n_jobs=2).fit(x).kneighbors(x, return_distance=False)
    return np.stack([row[row != i][:count] for i, row in enumerate(found)])
