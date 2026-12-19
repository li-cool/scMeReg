from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


MIXING_METRICS = (
    "observed_to_expected_different_neighbor_ratio",
    "batch_asw_mixing_score",
    "normalized_lisi",
    "normalized_neighbor_entropy",
)


def select_aligned_major_clusters(
    predictions: pd.DataFrame,
    cell_ids: Sequence[object],
    *,
    cluster_seed: int = 0,
) -> np.ndarray:
    """Select one major-cluster solution and verify exact cell alignment."""

    required = {"cell_id", "label_level", "cluster_seed", "cluster"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            "cluster predictions missing columns: {}".format(sorted(missing))
        )
    selected = predictions[
        predictions["label_level"].astype(str).eq("major")
        & predictions["cluster_seed"].astype(int).eq(int(cluster_seed))
    ].copy()
    expected = np.asarray(cell_ids).astype(str)
    observed = selected["cell_id"].astype(str).to_numpy()
    if len(observed) != len(expected) or not np.array_equal(observed, expected):
        raise ValueError("major cluster predictions are not in cell order")
    return selected["cluster"].astype(str).to_numpy()


def summarize_batch_mixing(per_label: pd.DataFrame) -> pd.DataFrame:
    """Report macro and cell-count-weighted batch metrics by method."""

    required = {
        "method",
        "biological_level",
        "nuisance_name",
        "n_cells",
        *MIXING_METRICS,
    }
    missing = required.difference(per_label.columns)
    if missing:
        raise ValueError(
            "batch mixing table missing columns: {}".format(sorted(missing))
        )
    rows = []
    group_columns = ["method", "biological_level", "nuisance_name"]
    for keys, group in per_label.groupby(group_columns, sort=True):
        weights = group["n_cells"].to_numpy(dtype=np.float64)
        if np.any(weights <= 0) or not np.isfinite(weights).all():
            raise ValueError("n_cells must contain positive finite weights")
        row = dict(zip(group_columns, keys))
        row["n_eligible_biological_labels"] = int(len(group))
        row["n_cells_sum"] = int(weights.sum())
        for metric in MIXING_METRICS:
            values = group[metric].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("{} contains non-finite values".format(metric))
            row["{}_macro".format(metric)] = float(values.mean())
            row["{}_weighted".format(metric)] = float(
                np.average(values, weights=weights)
            )
        rows.append(row)
    return pd.DataFrame(rows)
