from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    silhouette_samples,
)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler


def combine_nuisance_labels(
    components: dict[str, Sequence[object]],
) -> np.ndarray:
    """Build auditable joint nuisance labels from aligned components."""

    if not components:
        raise ValueError("at least one nuisance component is required")
    names = list(components)
    arrays = [np.asarray(components[name]).astype(str) for name in names]
    lengths = {len(values) for values in arrays}
    if len(lengths) != 1:
        raise ValueError("joint nuisance components must contain the same cells")
    return np.asarray(
        [
            "|".join(
                "{}={}".format(name, arrays[index][cell_index])
                for index, name in enumerate(names)
            )
            for cell_index in range(len(arrays[0]))
        ],
        dtype=str,
    )


def _validated_embedding(embedding: np.ndarray) -> np.ndarray:
    values = np.asarray(embedding, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < 2:
        raise ValueError("embedding must be a cells-by-dimensions matrix")
    if not np.isfinite(values).all():
        raise ValueError("embedding contains non-finite values")
    return values


def _knn_indices(embedding: np.ndarray, k: int) -> np.ndarray:
    values = _validated_embedding(embedding)
    if k < 1 or k >= values.shape[0]:
        raise ValueError("k must be between 1 and n_cells - 1")
    raw = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        n_jobs=-1,
    ).fit(values).kneighbors(values, return_distance=False)
    neighbors = np.empty((len(values), k), dtype=np.int64)
    for cell_index, candidates in enumerate(raw):
        without_self = candidates[candidates != cell_index]
        if len(without_self) < k:
            raise RuntimeError("nearest-neighbor search did not return enough cells")
        neighbors[cell_index] = without_self[:k]
    return neighbors


def nuisance_mixing_diagnostics(
    embedding: np.ndarray,
    biological_labels: Sequence[object],
    nuisance_labels: Sequence[object],
    *,
    biological_level: str,
    nuisance_name: str,
    k: int = 15,
    minimum_cells: int = 20,
) -> pd.DataFrame:
    """Evaluate nuisance mixing inside each biological label.

    Neighbors are reconstructed within a cell type so strong biological
    separation cannot masquerade as poor donor or plate-pair mixing.
    """

    values = _validated_embedding(embedding)
    biological = np.asarray(biological_labels).astype(str)
    nuisance = np.asarray(nuisance_labels).astype(str)
    if len(values) != len(biological) or len(values) != len(nuisance):
        raise ValueError("embedding and labels must contain the same cells")

    rows = []
    for label in sorted(np.unique(biological)):
        selected = np.flatnonzero(biological == label)
        group_nuisance = nuisance[selected]
        categories, counts = np.unique(group_nuisance, return_counts=True)
        if len(selected) < minimum_cells or len(categories) < 2:
            continue
        effective_k = min(int(k), len(selected) - 1)
        neighbors = _knn_indices(values[selected], effective_k)
        neighbor_nuisance = group_nuisance[neighbors]
        different_fraction = np.mean(
            neighbor_nuisance != group_nuisance[:, None], axis=1
        )
        category_proportions = counts.astype(np.float64) / len(selected)
        expected_different_fraction = (
            len(selected)
            / (len(selected) - 1.0)
            * (1.0 - np.square(category_proportions).sum())
        )
        observed_different_fraction = float(different_fraction.mean())
        observed_to_expected_ratio = (
            observed_different_fraction / expected_different_fraction
        )

        lisi = np.empty(len(selected), dtype=np.float64)
        entropy = np.empty(len(selected), dtype=np.float64)
        for cell_index, neighbor_values in enumerate(neighbor_nuisance):
            probabilities = np.asarray(
                [
                    np.mean(neighbor_values == category)
                    for category in categories
                ],
                dtype=np.float64,
            )
            lisi[cell_index] = 1.0 / np.square(probabilities).sum()
            positive = probabilities[probabilities > 0]
            entropy[cell_index] = (
                -np.sum(positive * np.log(positive)) / np.log(len(categories))
            )
        normalized_lisi = (lisi - 1.0) / (len(categories) - 1.0)

        if np.all(counts >= 2):
            nuisance_silhouette = silhouette_samples(
                values[selected],
                group_nuisance,
                metric="euclidean",
            )
            batch_asw_mixing = float(np.mean(1.0 - np.abs(nuisance_silhouette)))
            raw_nuisance_asw = float(np.mean(nuisance_silhouette))
        else:
            batch_asw_mixing = np.nan
            raw_nuisance_asw = np.nan

        rows.append(
            {
                "biological_level": str(biological_level),
                "biological_label": label,
                "nuisance_name": str(nuisance_name),
                "n_cells": int(len(selected)),
                "n_nuisance_categories": int(len(categories)),
                "minimum_nuisance_category_cells": int(counts.min()),
                "k": int(effective_k),
                "different_nuisance_neighbor_fraction": (
                    observed_different_fraction
                ),
                "expected_different_nuisance_neighbor_fraction": float(
                    expected_different_fraction
                ),
                "observed_to_expected_different_neighbor_ratio": float(
                    observed_to_expected_ratio
                ),
                "normalized_lisi": float(normalized_lisi.mean()),
                "normalized_neighbor_entropy": float(entropy.mean()),
                "batch_asw_mixing_score": batch_asw_mixing,
                "raw_nuisance_asw": raw_nuisance_asw,
            }
        )
    return pd.DataFrame(rows)


def bidirectional_label_transfer(
    embedding: np.ndarray,
    labels: Sequence[object],
    groups: Sequence[object],
    cell_ids: Sequence[object],
    *,
    label_level: str,
    k: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run fixed-k label transfer for every ordered pair of reference groups."""

    values = _validated_embedding(embedding)
    truth = np.asarray(labels).astype(str)
    group_values = np.asarray(groups).astype(str)
    cells = np.asarray(cell_ids).astype(str)
    if not (
        len(values) == len(truth) == len(group_values) == len(cells)
    ):
        raise ValueError("embedding, labels, groups and cells must align")
    unique_groups = sorted(np.unique(group_values))
    if len(unique_groups) < 2:
        raise ValueError("label transfer needs at least two groups")

    summary_rows = []
    class_rows = []
    prediction_frames = []
    for reference_group in unique_groups:
        for query_group in unique_groups:
            if reference_group == query_group:
                continue
            reference = group_values == reference_group
            query = group_values == query_group
            scaler = StandardScaler().fit(values[reference])
            reference_values = scaler.transform(values[reference])
            query_values = scaler.transform(values[query])
            effective_k = min(int(k), int(reference.sum()))
            classifier = KNeighborsClassifier(
                n_neighbors=effective_k,
                weights="distance",
                metric="euclidean",
                n_jobs=-1,
            )
            classifier.fit(reference_values, truth[reference])
            prediction = classifier.predict(query_values).astype(str)
            reference_labels = set(truth[reference])
            seen = np.asarray(
                [label in reference_labels for label in truth[query]],
                dtype=bool,
            )
            if not seen.any():
                raise RuntimeError(
                    "{} to {} has no shared labels".format(
                        reference_group, query_group
                    )
                )
            seen_truth = truth[query][seen]
            seen_prediction = prediction[seen]
            shared_labels = sorted(np.unique(seen_truth))
            precision, recall, f1, support = precision_recall_fscore_support(
                seen_truth,
                seen_prediction,
                labels=shared_labels,
                zero_division=0,
            )
            for class_index, label in enumerate(shared_labels):
                class_rows.append(
                    {
                        "label_level": str(label_level),
                        "reference_group": reference_group,
                        "query_group": query_group,
                        "label": label,
                        "precision": float(precision[class_index]),
                        "recall": float(recall[class_index]),
                        "f1": float(f1[class_index]),
                        "support": int(support[class_index]),
                    }
                )
            summary_rows.append(
                {
                    "label_level": str(label_level),
                    "reference_group": reference_group,
                    "query_group": query_group,
                    "k": int(effective_k),
                    "n_reference_cells": int(reference.sum()),
                    "n_query_cells": int(query.sum()),
                    "n_seen_query_cells": int(seen.sum()),
                    "n_unseen_query_cells": int((~seen).sum()),
                    "n_shared_labels": int(len(shared_labels)),
                    "seen_label_coverage": float(seen.mean()),
                    "accuracy_seen": float(
                        accuracy_score(seen_truth, seen_prediction)
                    ),
                    "balanced_accuracy_seen": float(
                        balanced_accuracy_score(seen_truth, seen_prediction)
                    ),
                    "macro_f1_seen": float(
                        f1_score(
                            seen_truth,
                            seen_prediction,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "weighted_f1_seen": float(
                        f1_score(
                            seen_truth,
                            seen_prediction,
                            average="weighted",
                            zero_division=0,
                        )
                    ),
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "cell_id": cells[query],
                        "label_level": str(label_level),
                        "reference_group": reference_group,
                        "query_group": query_group,
                        "true_label": truth[query],
                        "predicted_label": prediction,
                        "label_seen_in_reference": seen,
                    }
                )
            )
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(class_rows),
        pd.concat(prediction_frames, ignore_index=True),
    )
