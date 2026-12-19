from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)


GSE140493_CELL_PATTERN = re.compile(
    r"(UMB\d+_\d+_UMB\d+_\d+_[A-H]\d+_AD\d+)"
)

REQUIRED_METRIC_COLUMNS = (
    "method",
    "model_seed",
    "cluster_seed",
    "label_level",
    "n_cells",
    "n_clusters",
    "AMI",
    "NMI",
    "ARI",
    "ACC",
)

REQUIRED_MANIFEST_FIELDS = (
    "method",
    "implementation_status",
    "source_url",
    "source_version_or_commit",
    "environment",
    "command",
    "model_seed",
    "cell_ids_sha256",
    "input_contract_sha256",
    "output_embedding",
)

IMPLEMENTATION_STATUSES = {
    "official_package",
    "official_source",
    "faithful_reimplementation",
    "adapted_runner",
}


def apply_benchmark_config_overrides(
    config: Mapping,
    *,
    seed: int,
    output_directory: Path,
) -> dict:
    """Create an independent per-seed scMeReg benchmark configuration."""

    updated = deepcopy(config)
    updated["seed"] = int(seed)
    updated["preprocessing"]["methylation"]["svr_seed"] = int(seed)
    updated["training"]["output_directory"] = str(output_directory.resolve())
    return updated


def canonical_model_seed_directories(root: Path) -> list[Path]:
    """Return only canonical ``seed_<integer>`` benchmark directories."""

    selected = []
    for path in root.iterdir() if root.exists() else []:
        match = re.fullmatch(r"seed_(\d+)", path.name)
        if path.is_dir() and match:
            selected.append((int(match.group(1)), path))
    return [path for _, path in sorted(selected)]


def summarize_benchmark_metrics(
    raw_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate cluster seeds first, then independent model seeds.

    Treating K-means restarts as independent model fits understates uncertainty.
    This function preserves the two levels and ranks only the model-seed means.
    """

    missing = set(REQUIRED_METRIC_COLUMNS).difference(raw_metrics.columns)
    if missing:
        raise ValueError(
            "raw benchmark metrics are missing columns: {}".format(sorted(missing))
        )
    metrics = ["AMI", "NMI", "ARI", "ACC"]
    raw = raw_metrics.copy()
    if raw.duplicated(
        ["method", "model_seed", "cluster_seed", "label_level"]
    ).any():
        raise ValueError("duplicate method/model-seed/cluster-seed metric rows")
    if not np.isfinite(raw[metrics].to_numpy()).all():
        raise ValueError("benchmark metrics contain non-finite values")

    grouping = ["method", "model_seed", "label_level"]
    per_seed = raw.groupby(grouping, as_index=False)[metrics].mean()
    cluster_counts = (
        raw.groupby(grouping, as_index=False)["cluster_seed"]
        .nunique()
        .rename(columns={"cluster_seed": "n_cluster_seeds"})
    )
    per_seed = per_seed.merge(cluster_counts, on=grouping, validate="one_to_one")

    aggregate_rows = []
    for (method, label_level), group in per_seed.groupby(
        ["method", "label_level"], sort=True
    ):
        row = {
            "method": method,
            "label_level": label_level,
            "n_model_seeds": int(group["model_seed"].nunique()),
        }
        unique_cluster_counts = group["n_cluster_seeds"].unique()
        row["n_cluster_seeds_per_model"] = (
            int(unique_cluster_counts[0])
            if len(unique_cluster_counts) == 1
            else ",".join(map(str, sorted(unique_cluster_counts.tolist())))
        )
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            row["{}_mean".format(metric)] = float(values.mean())
            row["{}_std_model_seed".format(metric)] = (
                float(values.std(ddof=1)) if len(values) > 1 else np.nan
            )
            if len(values) > 1:
                generator = np.random.default_rng(20260729)
                bootstrap_indices = generator.integers(
                    0, len(values), size=(10000, len(values))
                )
                bootstrap_means = values[bootstrap_indices].mean(axis=1)
                low, high = np.quantile(bootstrap_means, [0.025, 0.975])
                row["{}_bootstrap_95ci_low".format(metric)] = float(low)
                row["{}_bootstrap_95ci_high".format(metric)] = float(high)
            else:
                row["{}_bootstrap_95ci_low".format(metric)] = np.nan
                row["{}_bootstrap_95ci_high".format(metric)] = np.nan
        aggregate_rows.append(row)
    aggregate = pd.DataFrame(aggregate_rows)

    rank_rows = []
    for label_level, group in aggregate.groupby("label_level", sort=True):
        ranked = group[["method"]].copy()
        ranked["label_level"] = label_level
        rank_columns = []
        for metric in metrics:
            column = "{}_rank".format(metric)
            ranked[column] = group["{}_mean".format(metric)].rank(
                method="average", ascending=False
            ).to_numpy()
            rank_columns.append(column)
        ranked["mean_rank"] = ranked[rank_columns].mean(axis=1)
        rank_rows.append(ranked)
    ranks = pd.concat(rank_rows, ignore_index=True).sort_values(
        ["label_level", "mean_rank", "method"], ignore_index=True
    )
    return per_seed, aggregate, ranks


def summarize_nested_seed_metrics(raw, groups, metrics=("AMI", "NMI", "ARI", "ACC")):
    """Average clustering seeds before estimating model-seed variation."""
    groups, metrics = list(groups), list(metrics)
    keys = groups + ['model_seed', 'cluster_seed']
    if raw.empty or raw.duplicated(keys).any():
        raise ValueError('Empty or duplicate nested seed metrics')
    if not np.isfinite(raw[metrics].to_numpy(float)).all():
        raise ValueError('Non-finite nested seed metrics')
    per_model = raw.groupby(groups + ['model_seed'], as_index=False)[metrics].mean()
    rows = []
    for values, part in per_model.groupby(groups, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        row = dict(zip(groups, values))
        row['n_model_seeds'] = int(part.model_seed.nunique())
        selected = raw
        for name, value in row.items():
            if name in groups:
                selected = selected[selected[name].eq(value)]
        counts = selected.groupby('model_seed').cluster_seed.nunique()
        if counts.nunique() != 1:
            raise ValueError('Clustering-seed counts differ between model seeds')
        row['n_cluster_seeds_per_model'] = int(counts.iloc[0])
        for metric in metrics:
            row[metric + '_mean'] = float(part[metric].mean())
            row[metric + '_std_model_seed'] = float(part[metric].std(ddof=1))
        rows.append(row)
    return per_model, pd.DataFrame(rows)


def build_preprocessing_view_subset_report(
    report: Mapping[str, object],
    requested_views: Sequence[str],
    *,
    source: str,
) -> dict:
    """Create an auditable report for a view-subset of frozen preprocessing."""

    result = deepcopy(dict(report))
    available = dict(result.get("views", {}))
    missing = [view for view in requested_views if view not in available]
    if missing:
        raise ValueError("requested preprocessing views are missing: {}".format(missing))
    result["views"] = {view: available[view] for view in requested_views}
    result["benchmark_subset"] = {
        "source_prepared_directory": str(source),
        "requested_views": list(requested_views),
        "matrices_recomputed": False,
        "purpose": "strict_common_input_scMeReg_retraining",
    }
    return result


def parse_scmagca_training_log(text: str) -> dict[str, Union[int, None]]:
    """Extract audited epoch and label-free cluster counts from official stdout."""

    pretrain = [
        int(value)
        for value in re.findall(r"^Pretrain epoch (\d+),", text, re.M)
    ]
    cluster = [
        int(value)
        for value in re.findall(r"^Training epoch (\d+),", text, re.M)
    ]
    estimated = re.findall(r"Estimated n_clusters is:\s+(\d+)", text)
    return {
        "actual_pretrain_epochs": max(pretrain) if pretrain else None,
        "actual_cluster_epochs": max(cluster) if cluster else None,
        "estimated_clusters": int(estimated[-1]) if estimated else None,
    }


def prepare_scvaeit_arrays(
    rna_log_normalized: np.ndarray,
    methyl_posterior_rate: np.ndarray,
    methyl_observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build scVAEIT data and full masks without turning missing mCG into zero."""

    rna = np.asarray(rna_log_normalized, dtype=np.float32)
    methyl = np.asarray(methyl_posterior_rate, dtype=np.float32)
    observed = np.asarray(methyl_observed)
    if rna.ndim != 2 or methyl.ndim != 2 or observed.ndim != 2:
        raise ValueError("RNA, methylation, and observed mask must be matrices")
    if rna.shape[0] != methyl.shape[0]:
        raise ValueError("RNA and methylation must have the same number of cells")
    if methyl.shape != observed.shape:
        raise ValueError("methylation and observed mask must have the same shape")
    if not np.isfinite(rna).all() or not np.isfinite(methyl).all():
        raise ValueError("scVAEIT input contains non-finite values")
    if np.min(rna, initial=0) < 0 or np.min(methyl, initial=0) < 0:
        raise ValueError("scVAEIT input must be non-negative")

    data = np.concatenate([rna, methyl], axis=1).astype(np.float32, copy=False)
    masks = np.zeros_like(data, dtype=np.float32)
    masks[:, rna.shape[1] :] = np.where(observed > 0, 0.0, -1.0)
    return data, masks


def validate_aligned_view_shapes(
    cell_ids: Sequence[object],
    views: Mapping[str, object],
    feature_ids: Mapping[str, Sequence[object]],
) -> None:
    """Fail early when benchmark views are not aligned or count-compatible."""

    cells = np.asarray(cell_ids)
    if cells.ndim != 1 or len(cells) == 0:
        raise ValueError("cell_ids must be a non-empty vector")
    if len(np.unique(cells.astype(str))) != len(cells):
        raise ValueError("cell_ids contain duplicate values")
    if not views:
        raise ValueError("at least one benchmark view is required")

    for name, matrix in views.items():
        if name not in feature_ids:
            raise ValueError("missing feature IDs for view {!r}".format(name))
        if getattr(matrix, "ndim", None) != 2:
            raise ValueError("view {!r} must be two-dimensional".format(name))
        if matrix.shape[0] != len(cells):
            raise ValueError(
                "view {!r} rows ({}) do not match cells ({})".format(
                    name, matrix.shape[0], len(cells)
                )
            )

        features = np.asarray(feature_ids[name]).astype(str)
        if features.ndim != 1 or len(features) != matrix.shape[1]:
            raise ValueError(
                "view {!r} feature IDs do not match matrix columns".format(name)
            )
        if len(np.unique(features)) != len(features):
            raise ValueError("view {!r} has duplicate feature IDs".format(name))

        values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
        if not np.isfinite(values).all():
            raise ValueError("view {!r} contains non-finite values".format(name))
        if values.size and np.min(values) < 0:
            raise ValueError("view {!r} must contain non-negative values".format(name))


def canonical_gse140493_cell_id(cell_id: object) -> str:
    """Extract the technology-independent GSE140493 well/adapter identifier."""

    match = GSE140493_CELL_PATTERN.search(str(cell_id))
    if match is None:
        raise ValueError("unrecognized GSE140493 cell ID: {!r}".format(cell_id))
    return match.group(1)


def align_author_labels(
    author_labels: pd.DataFrame,
    current_cell_ids: Sequence[object],
    technology_token: str = "_mCTseq_",
) -> pd.DataFrame:
    """Align Table S6 labels to the current mCTseq matrix without fuzzy joins.

    Table S6 also contains snm3C-seq records from the same donors.  Filtering
    the technology before canonicalizing is therefore mandatory.
    """

    required = {"Cell ID", "MajorType", "SubType"}
    missing_columns = required.difference(author_labels.columns)
    if missing_columns:
        raise ValueError(
            "author label table is missing columns: {}".format(
                sorted(missing_columns)
            )
        )

    table = author_labels.loc[
        author_labels["Cell ID"].astype(str).str.contains(
            technology_token, regex=False, na=False
        )
    ].copy()
    canonical = []
    for value in table["Cell ID"]:
        try:
            canonical.append(canonical_gse140493_cell_id(value))
        except ValueError:
            canonical.append(None)
    table["cell_id"] = canonical
    table = table.loc[table["cell_id"].notna()].copy()

    duplicated = table["cell_id"].duplicated(keep=False)
    if duplicated.any():
        examples = table.loc[duplicated, "cell_id"].astype(str).unique()[:5]
        raise ValueError(
            "duplicate author-label cell IDs after canonicalization: {}".format(
                examples.tolist()
            )
        )

    current = np.asarray(
        [canonical_gse140493_cell_id(value) for value in current_cell_ids],
        dtype=str,
    )
    if len(set(current.tolist())) != len(current):
        raise ValueError("duplicate current cell IDs")

    indexed = table.set_index("cell_id", drop=False)
    missing = [cell_id for cell_id in current if cell_id not in indexed.index]
    if missing:
        raise ValueError(
            "{} current cells are missing from author labels; examples={}".format(
                len(missing), missing[:5]
            )
        )

    aligned = indexed.loc[current, ["MajorType", "SubType"]].reset_index()
    aligned.columns = ["cell_id", "major_label", "subtype_label"]
    if aligned["cell_id"].tolist() != current.tolist():
        raise AssertionError("author-label alignment did not preserve cell order")
    if aligned[["major_label", "subtype_label"]].isna().any().any():
        raise ValueError("aligned author labels contain missing values")
    return aligned


def clustering_accuracy(
    labels_true: Sequence[object], labels_pred: Sequence[object]
) -> float:
    """Permutation-invariant clustering accuracy using Hungarian matching."""

    true = np.asarray(labels_true)
    pred = np.asarray(labels_pred)
    if true.ndim != 1 or pred.ndim != 1 or len(true) != len(pred):
        raise ValueError("labels_true and labels_pred must be equal-length vectors")
    if len(true) == 0:
        raise ValueError("labels cannot be empty")

    _, true_codes = np.unique(true, return_inverse=True)
    _, pred_codes = np.unique(pred, return_inverse=True)
    contingency = np.zeros(
        (int(true_codes.max()) + 1, int(pred_codes.max()) + 1),
        dtype=np.int64,
    )
    np.add.at(contingency, (true_codes, pred_codes), 1)
    row_ind, col_ind = linear_sum_assignment(
        contingency.max(initial=0) - contingency
    )
    return float(contingency[row_ind, col_ind].sum() / len(true))


def evaluate_embedding(
    embedding: np.ndarray,
    labels: Sequence[object],
    method: str,
    model_seed: int,
    cluster_seeds: Iterable[int],
    label_level: str,
    n_init: int = 50,
) -> pd.DataFrame:
    """Run the locked K-means protocol and return one row per cluster seed."""

    result, _ = evaluate_embedding_with_predictions(
        embedding,
        labels,
        method,
        model_seed,
        cluster_seeds,
        label_level,
        n_init=n_init,
    )
    return result


def evaluate_embedding_with_predictions(
    embedding: np.ndarray,
    labels: Sequence[object],
    method: str,
    model_seed: int,
    cluster_seeds: Iterable[int],
    label_level: str,
    n_init: int = 50,
):
    """Evaluate once and retain the exact cluster vectors used for scoring."""

    latent = np.asarray(embedding, dtype=np.float64)
    truth = np.asarray(labels)
    if latent.ndim != 2 or latent.shape[0] != len(truth):
        raise ValueError("embedding rows must equal label length")
    if not np.isfinite(latent).all():
        raise ValueError("embedding contains non-finite values")
    if label_level not in {"major", "subtype"}:
        raise ValueError("label_level must be 'major' or 'subtype'")

    n_clusters = int(np.unique(truth).size)
    rows = []
    predictions = {}
    for cluster_seed in cluster_seeds:
        prediction = KMeans(
            n_clusters=n_clusters,
            random_state=int(cluster_seed),
            n_init=int(n_init),
            algorithm="lloyd",
        ).fit_predict(latent)
        predictions[int(cluster_seed)] = prediction
        rows.append(
            {
                "method": str(method),
                "model_seed": int(model_seed),
                "cluster_seed": int(cluster_seed),
                "label_level": label_level,
                "n_cells": int(len(truth)),
                "n_clusters": n_clusters,
                "AMI": float(adjusted_mutual_info_score(truth, prediction)),
                "NMI": float(normalized_mutual_info_score(truth, prediction)),
                "ARI": float(adjusted_rand_score(truth, prediction)),
                "ACC": clustering_accuracy(truth, prediction),
            }
        )
    result = pd.DataFrame(rows, columns=REQUIRED_METRIC_COLUMNS)
    if not np.isfinite(result[["AMI", "NMI", "ARI", "ACC"]].to_numpy()).all():
        raise AssertionError("non-finite clustering metric")
    return result, predictions


def sha256_array(values: np.ndarray) -> str:
    """Hash an array together with shape and dtype for input auditing."""

    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def sha256_json(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_run_manifest(path_or_manifest: Union[Path, str, Mapping]) -> None:
    """Fail closed when a method run lacks reproducibility provenance."""

    if isinstance(path_or_manifest, Mapping):
        manifest = dict(path_or_manifest)
    else:
        with Path(path_or_manifest).open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    missing = [
        field
        for field in REQUIRED_MANIFEST_FIELDS
        if field not in manifest or manifest[field] in (None, "")
    ]
    if missing:
        raise ValueError("run manifest is missing: {}".format(", ".join(missing)))
    status = manifest["implementation_status"]
    if status not in IMPLEMENTATION_STATUSES:
        raise ValueError(
            "unknown implementation_status {!r}; expected one of {}".format(
                status, sorted(IMPLEMENTATION_STATUSES)
            )
        )
    for field in ("cell_ids_sha256", "input_contract_sha256"):
        value = str(manifest[field])
        if re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("{} must be a SHA-256 hex digest".format(field))
