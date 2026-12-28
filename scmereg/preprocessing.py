from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import IncrementalPCA, PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .config import validate_config


def minimum_required_cells(
    n_cells: int,
    minimum_cells: int,
    minimum_fraction: float,
) -> int:
    """Combine an absolute and fractional support requirement.

    The ceiling is deliberate: with 4,357 cells, a 10% requirement means at
    least 436 cells rather than 435.
    """

    if n_cells <= 0:
        raise ValueError("n_cells must be positive")
    if minimum_cells < 0:
        raise ValueError("minimum_cells must be non-negative")
    if not 0.0 <= minimum_fraction <= 1.0:
        raise ValueError("minimum_fraction must lie in [0, 1]")
    return max(int(minimum_cells), int(math.ceil(n_cells * minimum_fraction)))


def adaptive_feature_count(
    eligible_features: int,
    selection_fraction: float,
    minimum_features: int,
    maximum_features: int,
) -> int:
    """Choose a label-free feature budget from a fraction with safety bounds."""

    if eligible_features <= 0:
        raise ValueError("eligible_features must be positive")
    if not 0.0 < selection_fraction <= 1.0:
        raise ValueError("selection_fraction must lie in (0, 1]")
    if not 0 < minimum_features <= maximum_features:
        raise ValueError("Feature-count bounds are invalid")
    requested = int(math.ceil(eligible_features * selection_fraction))
    bounded = min(maximum_features, max(minimum_features, requested))
    return min(eligible_features, bounded)


def select_rna_hvgs(
    counts: sp.spmatrix,
    *,
    n_hvg: int,
    minimum_detected_cells: int,
    minimum_detected_fraction: float,
    minimum_total_counts: float,
    target_sum: float,
) -> dict[str, np.ndarray]:
    """Filter RNA genes before ranking normalized dispersion."""

    counts = _as_nonnegative_csr(counts, "RNA counts")
    n_cells, n_features = counts.shape
    required_cells = minimum_required_cells(
        n_cells, minimum_detected_cells, minimum_detected_fraction
    )
    detected = np.asarray(counts.getnnz(axis=0)).ravel().astype(np.int64)
    total = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
    eligible = (detected >= required_cells) & (total >= minimum_total_counts)
    eligible_local = np.flatnonzero(eligible)
    if eligible_local.size < n_hvg:
        raise ValueError(
            f"Only {eligible_local.size} RNA genes satisfy support filters; "
            f"cannot select {n_hvg} HVGs"
        )

    library = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    scale = target_sum / np.maximum(library, 1.0)
    normalized = counts[:, eligible_local].multiply(scale[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    mean_sq = np.asarray(normalized.power(2).mean(axis=0)).ravel()
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    raw_dispersion = variance / np.maximum(mean, 1e-8)
    score = _mean_bin_standardize(mean, np.log1p(raw_dispersion))

    order = np.lexsort((eligible_local, -score))
    selected_eligible = order[:n_hvg]
    selected_local = eligible_local[selected_eligible]
    return {
        "selected_local": selected_local.astype(np.int64),
        "score": score[selected_eligible].astype(np.float64),
        "detected_cells": detected[selected_local],
        "total_counts": total[selected_local],
        "required_cells": np.asarray(required_cells, dtype=np.int64),
    }


def rank_methylation_features(
    mc: sp.spmatrix,
    cov: sp.spmatrix,
    *,
    minimum_observed_cells: int,
    minimum_observed_fraction: float,
    minimum_total_coverage: float,
    n_select: int,
) -> dict[str, np.ndarray]:
    """Apply the hard coverage gate, then rank region overdispersion.

    This in-memory implementation is used by tests and smaller blocks. The
    dataset pipeline uses the same statistic in feature chunks.
    """

    mc = _as_nonnegative_csr(mc, "mC counts")
    cov = _as_nonnegative_csr(cov, "coverage")
    if mc.shape != cov.shape:
        raise ValueError(f"mC and coverage shapes differ: {mc.shape} vs {cov.shape}")
    if (mc > cov).nnz:
        raise ValueError("mC counts exceed coverage")

    required = minimum_required_cells(
        cov.shape[0], minimum_observed_cells, minimum_observed_fraction
    )
    observed = np.asarray(cov.getnnz(axis=0)).ravel().astype(np.int64)
    total_cov = np.asarray(cov.sum(axis=0)).ravel().astype(np.float64)
    eligible = (observed >= required) & (total_cov >= minimum_total_coverage)
    eligible_local = np.flatnonzero(eligible)
    if eligible_local.size < n_select:
        raise ValueError(
            f"Only {eligible_local.size} methylation regions satisfy support "
            f"filters; cannot select {n_select}"
        )

    score, mean_methylation = _methylation_overdispersion(mc, cov)
    eligible_score = score[eligible_local]
    order = np.lexsort((eligible_local, -eligible_score))
    selected_local = eligible_local[order[:n_select]]
    return {
        "selected_local": selected_local.astype(np.int64),
        "score": score[selected_local].astype(np.float64),
        "observed_cells": observed[selected_local],
        "total_coverage": total_cov[selected_local],
        "mean_methylation": mean_methylation[selected_local],
        "required_cells": np.asarray(required, dtype=np.int64),
        "eligible_features": np.asarray(eligible_local.size, dtype=np.int64),
    }


def svr_residual_scores(
    mean_methylation: np.ndarray,
    mean_coverage: np.ndarray,
    observed_fraction: np.ndarray,
    dispersion: np.ndarray,
    *,
    maximum_training_features: int = 12_000,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Fit an ALLCools-style SVR trend and return residual dispersion.

    The target is log normalized dispersion. Predictors encode methylation mean,
    average coverage, and observation fraction. Only a deterministic bounded
    subset is used to fit the RBF-SVR; all eligible features are scored.
    """

    arrays = [
        np.asarray(value, dtype=np.float64).ravel()
        for value in (
            mean_methylation,
            mean_coverage,
            observed_fraction,
            dispersion,
        )
    ]
    if len({value.size for value in arrays}) != 1:
        raise ValueError("SVR feature-statistic vectors must have equal lengths")
    mean_methylation, mean_coverage, observed_fraction, dispersion = arrays
    if mean_methylation.size < 4:
        raise ValueError("At least four regions are required for SVR ranking")
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("SVR feature statistics contain non-finite values")
    if (mean_coverage <= 0).any() or (dispersion < 0).any():
        raise ValueError("SVR coverage must be positive and dispersion non-negative")

    clipped_mean = np.clip(mean_methylation, 1e-5, 1.0 - 1e-5)
    predictors = np.column_stack(
        [
            np.log(clipped_mean / (1.0 - clipped_mean)),
            np.log1p(mean_coverage),
            np.clip(observed_fraction, 0.0, 1.0),
        ]
    )
    target = np.log1p(dispersion)
    predictor_scaler = StandardScaler().fit(predictors)
    scaled_predictors = predictor_scaler.transform(predictors)
    target_mean = float(target.mean())
    target_std = float(max(target.std(), 1e-8))
    scaled_target = (target - target_mean) / target_std

    n_features = target.size
    n_train = min(int(maximum_training_features), n_features)
    generator = np.random.default_rng(seed)
    if n_train < n_features:
        # Quantile coverage of the target plus a random component makes the fit
        # representative without selecting on cell-type labels.
        order = np.argsort(target, kind="mergesort")
        quantile_n = n_train // 2
        quantile_index = np.linspace(0, n_features - 1, quantile_n, dtype=int)
        quantile_features = order[quantile_index]
        remaining = np.setdiff1d(
            np.arange(n_features), quantile_features, assume_unique=False
        )
        random_features = generator.choice(
            remaining, size=n_train - quantile_features.size, replace=False
        )
        training_index = np.sort(
            np.concatenate([quantile_features, random_features])
        )
    else:
        training_index = np.arange(n_features)

    model = SVR(
        kernel="rbf",
        C=2.0,
        epsilon=0.05,
        gamma="scale",
        cache_size=2048,
        max_iter=100_000,
    )
    model.fit(scaled_predictors[training_index], scaled_target[training_index])
    predicted_scaled = model.predict(scaled_predictors)
    predicted_log = predicted_scaled * target_std + target_mean
    residual = target - predicted_log
    centered = target - target.mean()
    denominator = float(np.square(centered).sum())
    r2 = (
        1.0 - float(np.square(target - predicted_log).sum()) / denominator
        if denominator > 0
        else 0.0
    )
    return {
        "residual_score": residual.astype(np.float64),
        "predicted_dispersion": np.expm1(predicted_log).clip(min=0.0),
        "target_log_dispersion": target,
        "training_index": training_index.astype(np.int64),
        "trend_r2": np.asarray(r2, dtype=np.float64),
    }


def _methylation_overdispersion(
    mc: sp.csr_matrix, cov: sp.csr_matrix
) -> tuple[np.ndarray, np.ndarray]:
    # Region matrices selected for modeling are at most ~10k columns. Dense
    # conversion here is intentionally restricted to this reusable primitive;
    # the full H5AD scan invokes it on bounded column chunks.
    cov_dense = cov.toarray().astype(np.float64, copy=False)
    mc_dense = mc.toarray().astype(np.float64, copy=False)
    observed = cov_dense > 0
    ratio = np.divide(
        mc_dense,
        cov_dense,
        out=np.zeros_like(mc_dense),
        where=observed,
    )
    n_obs = observed.sum(axis=0)
    mean_ratio = np.divide(
        ratio.sum(axis=0),
        np.maximum(n_obs, 1),
    )
    centered = np.where(observed, ratio - mean_ratio, 0.0)
    variance = np.divide(
        np.square(centered).sum(axis=0),
        np.maximum(n_obs - 1, 1),
    )
    binomial_noise = np.divide(
        np.where(
            observed,
            mean_ratio * (1.0 - mean_ratio) / np.maximum(cov_dense, 1.0),
            0.0,
        ).sum(axis=0),
        np.maximum(n_obs, 1),
    )
    biological = np.maximum(variance - binomial_noise, 0.0)
    normalized = biological / np.maximum(
        mean_ratio * (1.0 - mean_ratio), 1e-6
    )
    reliability = np.log1p(n_obs)
    score = np.log1p(normalized) + 0.25 * reliability
    return score, mean_ratio


def _methylation_dispersion_statistics(
    mc: sp.csr_matrix, cov: sp.csr_matrix
) -> dict[str, np.ndarray]:
    cov_dense = cov.toarray().astype(np.float64, copy=False)
    mc_dense = mc.toarray().astype(np.float64, copy=False)
    observed = cov_dense > 0
    ratio = np.divide(
        mc_dense,
        cov_dense,
        out=np.zeros_like(mc_dense),
        where=observed,
    )
    n_obs = observed.sum(axis=0)
    mean_ratio = np.divide(ratio.sum(axis=0), np.maximum(n_obs, 1))
    centered = np.where(observed, ratio - mean_ratio, 0.0)
    variance = np.divide(
        np.square(centered).sum(axis=0),
        np.maximum(n_obs - 1, 1),
    )
    theoretical = np.maximum(mean_ratio * (1.0 - mean_ratio), 1e-6)
    normalized_dispersion = variance / theoretical
    binomial_noise = np.divide(
        np.where(
            observed,
            theoretical / np.maximum(cov_dense, 1.0),
            0.0,
        ).sum(axis=0),
        np.maximum(n_obs, 1),
    )
    biological_dispersion = np.maximum(variance - binomial_noise, 0.0) / theoretical
    return {
        "mean_methylation": mean_ratio,
        "variance": variance,
        "normalized_dispersion": normalized_dispersion,
        "biological_dispersion": biological_dispersion,
        "binomial_noise": binomial_noise,
    }


def _mean_bin_standardize(
    mean: np.ndarray, value: np.ndarray, n_bins: int = 20
) -> np.ndarray:
    if mean.size == 0:
        return value.copy()
    quantiles = np.unique(np.quantile(mean, np.linspace(0.0, 1.0, n_bins + 1)))
    if quantiles.size <= 2:
        std = value.std()
        return (value - value.mean()) / (std if std > 1e-8 else 1.0)
    bins = np.clip(np.digitize(mean, quantiles[1:-1], right=True), 0, n_bins - 1)
    score = np.zeros_like(value, dtype=np.float64)
    for bin_index in np.unique(bins):
        mask = bins == bin_index
        local = value[mask]
        std = local.std()
        score[mask] = (local - local.mean()) / (std if std > 1e-8 else 1.0)
    return score


def _as_nonnegative_csr(matrix: sp.spmatrix, name: str) -> sp.csr_matrix:
    if not sp.issparse(matrix):
        matrix = sp.csr_matrix(matrix)
    matrix = matrix.tocsr()
    if matrix.data.size and not np.isfinite(matrix.data).all():
        raise ValueError(f"{name} contain non-finite values")
    if matrix.data.size and matrix.data.min() < 0:
        raise ValueError(f"{name} contain negative values")
    return matrix


def prepare_dataset(
    config: dict[str, Any],
    *,
    output_directory: str | Path | None = None,
    row_chunk_size: int | None = None,
    feature_chunk_size: int | None = None,
    cell_indices: np.ndarray | None = None,
    observation_mask_fraction: float = 0.0,
    observation_mask_seed: int = 42,
) -> dict[str, Any]:
    """Prepare a paired H5AD without modifying the source file."""

    validate_config(config)
    if not 0.0 <= float(observation_mask_fraction) < 1.0:
        raise ValueError("training observation mask fraction must lie in [0,1)")
    source = Path(config["dataset"]["input_h5ad"])
    if not source.is_file():
        raise FileNotFoundError(f"Input H5AD not found: {source}")
    output = Path(
        output_directory or config["dataset"]["prepared_directory"]
    ).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Prepared directory is not empty; refusing to overwrite: {output}"
        )
    output.mkdir(parents=True, exist_ok=True)
    row_chunk_size = int(
        row_chunk_size or config["preprocessing"].get("row_chunk_size", 128)
    )
    feature_chunk_size = int(
        feature_chunk_size
        or config["preprocessing"].get("feature_chunk_size", 128)
    )
    selected_rows = None
    if cell_indices is not None:
        selected_rows = np.asarray(cell_indices, dtype=np.int64).ravel()
        if selected_rows.size == 0:
            raise ValueError("cell_indices must not be empty")
        if np.unique(selected_rows).size != selected_rows.size:
            raise ValueError("cell_indices contain duplicates")
        if np.any(np.diff(selected_rows) <= 0):
            raise ValueError("cell_indices must be strictly increasing")
    report: dict[str, Any] = {
        "protocol_version": config["protocol_version"],
        "dataset": config["dataset"]["name"],
        "source_h5ad": str(source.resolve()),
        "prepared_directory": str(output),
        "started_unix_seconds": time.time(),
        "checks": [],
        "views": {},
        "training_observation_mask": {
            "fraction": float(observation_mask_fraction),
            "seed": int(observation_mask_seed),
            "before_feature_selection": True,
            "policy": "source_coordinate_uniform_threshold_v1",
        },
    }
    _write_json(output / "config_snapshot.json", config)
    _write_state(output, config, status="running", phase="input_contract")

    backed = ad.read_h5ad(source, backed="r")
    try:
        if selected_rows is not None and (
            selected_rows[0] < 0 or selected_rows[-1] >= backed.n_obs
        ):
            raise IndexError("cell_indices lie outside the source H5AD")
        contract = inspect_h5ad_contract(backed, config)
        if selected_rows is not None:
            contract["source_n_cells"] = int(backed.n_obs)
            contract["n_cells"] = int(selected_rows.size)
            contract["cell_subset_applied"] = True
        else:
            contract["source_n_cells"] = int(backed.n_obs)
            contract["cell_subset_applied"] = False
        report["input_contract"] = contract
        report["checks"].append("input_contract")
        cell_ids = backed.obs_names.to_numpy(dtype=str)
        if selected_rows is not None:
            cell_ids = cell_ids[selected_rows]
        np.save(output / "cell_ids.npy", cell_ids)

        _write_state(output, config, status="running", phase="rna")
        rna_report = _prepare_rna(
            backed,
            contract,
            config["preprocessing"]["rna"],
            output,
            seed=int(config.get("seed", 0)),
            cell_indices=selected_rows,
        )
        report["rna"] = rna_report
        report["checks"].append("rna")

        pca_blocks: dict[str, np.ndarray] = {
            "rna": np.load(output / "rna_pca.npy")
        }
        methyl_cfg = config["preprocessing"]["methylation"]
        for view, n_select in methyl_cfg["selected_features"].items():
            _write_state(
                output,
                config,
                status="running",
                phase="methylation",
                view=view,
            )
            view_report = _prepare_methylation_view(
                backed,
                contract,
                view=view,
                n_select=int(n_select),
                settings=methyl_cfg,
                output=output,
                feature_chunk_size=feature_chunk_size,
                row_chunk_size=row_chunk_size,
                cell_indices=selected_rows,
                observation_mask_fraction=observation_mask_fraction,
                observation_mask_seed=observation_mask_seed,
            )
            report["views"][view] = view_report
            report["checks"].append(view)
            pca_blocks[view] = np.load(output / f"{view}_pca.npy")

        _write_state(output, config, status="running", phase="cell_graph")
        graph_report = _build_cell_graph(
            pca_blocks,
            config["preprocessing"]["cell_graph"],
            output,
        )
        report["cell_graph"] = graph_report
        report["checks"].append("cell_graph")

        _write_state(output, config, status="running", phase="feature_graph")
        feature_graph_report = _build_feature_graph(output, report["views"])
        report["feature_graph"] = feature_graph_report
        report["checks"].append("feature_graph")

        report["finished_unix_seconds"] = time.time()
        report["status"] = "complete"
        _write_json(output / "PREPROCESSING_REPORT.json", report)
        _write_markdown_report(output / "PREPROCESSING_REPORT.md", report)
        (output / "PREPROCESSING_COMPLETE").write_text(
            "scMeReg preprocessing complete\n", encoding="utf-8"
        )
        _write_state(output, config, status="complete", phase="complete")
        return report
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["finished_unix_seconds"] = time.time()
        _write_json(output / "PREPROCESSING_REPORT.json", report)
        _write_state(
            output,
            config,
            status="failed",
            phase="failed",
            error=report["error"],
        )
        raise
    finally:
        backed.file.close()


def inspect_h5ad_contract(
    backed: ad.AnnData, config: dict[str, Any]
) -> dict[str, Any]:
    if not backed.obs_names.is_unique:
        raise ValueError("Cell identifiers are not unique")
    if not backed.var_names.is_unique:
        raise ValueError("Feature identifiers are not unique")
    if "block_slices" not in backed.uns:
        raise ValueError("H5AD is missing uns['block_slices']")
    block_slices: dict[str, dict[str, int]] = {}
    for region, raw in dict(backed.uns["block_slices"]).items():
        start, end = int(raw["start"]), int(raw["end"])
        if not 0 <= start < end <= backed.n_vars:
            raise ValueError(f"Invalid block slice for {region}: {start}:{end}")
        block_slices[str(region)] = {
            "start": start,
            "end": end,
            "n": end - start,
        }
    for region in ("rna", "promoter", "gene_body", "enhancer"):
        if region not in block_slices:
            raise ValueError(f"Required feature block is missing: {region}")
    declared_views = config["preprocessing"]["methylation"]["selected_features"]
    available_layers = set(backed.layers.keys())
    for view in declared_views:
        for suffix in ("mc", "cov"):
            layer = f"{view}_{suffix}"
            if layer not in available_layers:
                raise ValueError(f"Required H5AD layer is missing: {layer}")
    if list(backed.obs_names) != list(pd.Index(backed.obs_names)):
        raise ValueError("Unexpected cell-index instability")
    return {
        "n_cells": int(backed.n_obs),
        "n_features": int(backed.n_vars),
        "cell_ids_unique": True,
        "feature_ids_unique": True,
        "block_slices": block_slices,
        "available_methylation_views": sorted(
            layer[: -len("_cov")]
            for layer in available_layers
            if layer.endswith("_cov")
        ),
    }


def _prepare_rna(
    backed: ad.AnnData,
    contract: dict[str, Any],
    settings: dict[str, Any],
    output: Path,
    *,
    seed: int,
    cell_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    block = contract["block_slices"]["rna"]
    rows = slice(None) if cell_indices is None else cell_indices
    counts = _slice_sparse(backed.X, rows, slice(block["start"], block["end"]))
    selection = select_rna_hvgs(
        counts,
        n_hvg=int(settings["n_hvg"]),
        minimum_detected_cells=int(settings["minimum_detected_cells"]),
        minimum_detected_fraction=float(settings["minimum_detected_fraction"]),
        minimum_total_counts=float(settings["minimum_total_counts"]),
        target_sum=float(settings["target_sum"]),
    )
    selected_local = selection["selected_local"]
    selected_counts = counts[:, selected_local].tocsr().astype(np.float32)
    library = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
    normalized = selected_counts.multiply(
        float(settings["target_sum"]) / np.maximum(library, 1.0)[:, None]
    ).toarray()
    normalized = np.log1p(normalized).astype(np.float32)
    mean = normalized.mean(axis=0, dtype=np.float64)
    std = normalized.std(axis=0, dtype=np.float64)
    model_input = np.clip(
        (normalized - mean) / np.maximum(std, 1e-3), -10.0, 10.0
    ).astype(np.float32)
    n_components = min(
        int(settings["pca_components"]),
        model_input.shape[0] - 1,
        model_input.shape[1],
    )
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    embedding = pca.fit_transform(model_input).astype(np.float32)

    global_indices = block["start"] + selected_local
    feature_ids = backed.var_names[global_indices].to_numpy(dtype=str)
    np.save(output / "rna_feature_ids.npy", feature_ids)
    np.save(output / "rna_library.npy", library)
    np.save(output / "rna_input.npy", model_input)
    np.save(output / "rna_pca.npy", embedding)
    sp.save_npz(output / "rna_counts.npz", selected_counts, compressed=True)
    np.savez_compressed(
        output / "rna_hvg_statistics.npz",
        **selection,
        normalization_mean=mean.astype(np.float32),
        normalization_std=std.astype(np.float32),
        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
    )
    _save_feature_annotations(
        backed.var.iloc[global_indices].copy(),
        output / "rna_feature_annotations.csv.gz",
    )
    required = int(selection["required_cells"])
    if int(selection["detected_cells"].min()) < required:
        raise AssertionError("RNA support filter was violated after selection")
    if not np.isfinite(model_input).all() or not np.isfinite(embedding).all():
        raise ValueError("RNA model input or PCA contains non-finite values")
    return {
        "selected_features": int(selected_local.size),
        "required_detected_cells": required,
        "detected_cells_min": int(selection["detected_cells"].min()),
        "detected_cells_median": float(np.median(selection["detected_cells"])),
        "total_counts_min": float(selection["total_counts"].min()),
        "pca_components": int(n_components),
        "pca_variance_explained": float(pca.explained_variance_ratio_.sum()),
        "matrix_shape": [int(value) for value in model_input.shape],
    }


def _prepare_methylation_view(
    backed: ad.AnnData,
    contract: dict[str, Any],
    *,
    view: str,
    n_select: int,
    settings: dict[str, Any],
    output: Path,
    feature_chunk_size: int,
    row_chunk_size: int,
    cell_indices: np.ndarray | None = None,
    observation_mask_fraction: float = 0.0,
    observation_mask_seed: int = 42,
) -> dict[str, Any]:
    region, _, context = view.rpartition("_")
    block = contract["block_slices"][region]
    n_features = block["n"]
    observed = np.zeros(n_features, dtype=np.int64)
    total_cov = np.zeros(n_features, dtype=np.float64)
    mean_methylation = np.zeros(n_features, dtype=np.float64)
    variance = np.zeros(n_features, dtype=np.float64)
    normalized_dispersion = np.zeros(n_features, dtype=np.float64)
    biological_dispersion = np.zeros(n_features, dtype=np.float64)
    binomial_noise = np.zeros(n_features, dtype=np.float64)
    mc_layer = backed.layers[f"{view}_mc"]
    cov_layer = backed.layers[f"{view}_cov"]
    rows = slice(None) if cell_indices is None else cell_indices
    n_cells = int(backed.n_obs if cell_indices is None else cell_indices.size)
    mask_original_entries = 0
    mask_visible_entries = 0

    def read_counts(columns: Any) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        mc_part = _slice_sparse(mc_layer, rows, columns)
        cov_part = _slice_sparse(cov_layer, rows, columns)
        if observation_mask_fraction > 0:
            from .cell_holdout import view_seed
            from .matched_masking import mask_observed_counts
            column_ids = (np.arange(columns.start, columns.stop)
                          if isinstance(columns, slice) else np.asarray(columns))
            row_ids = np.arange(n_cells) if cell_indices is None else cell_indices
            mc_part, cov_part, _ = mask_observed_counts(
                mc_part, cov_part, row_ids=row_ids, column_ids=column_ids,
                fraction=observation_mask_fraction,
                seed=view_seed(observation_mask_seed, view),
            )
        return mc_part, cov_part

    for local_start in range(0, n_features, feature_chunk_size):
        local_end = min(local_start + feature_chunk_size, n_features)
        global_slice = slice(block["start"] + local_start, block["start"] + local_end)
        if observation_mask_fraction > 0:
            mask_original_entries += int(_slice_sparse(cov_layer, rows, global_slice).nnz)
        mc_chunk, cov_chunk = read_counts(global_slice)
        mask_visible_entries += int(cov_chunk.nnz)
        if (mc_chunk > cov_chunk).nnz:
            raise ValueError(
                f"mC counts exceed coverage in {view} at columns "
                f"{local_start}:{local_end}"
            )
        local_observed = np.asarray(cov_chunk.getnnz(axis=0)).ravel()
        local_total_cov = np.asarray(cov_chunk.sum(axis=0)).ravel()
        local_stats = _methylation_dispersion_statistics(mc_chunk, cov_chunk)
        observed[local_start:local_end] = local_observed
        total_cov[local_start:local_end] = local_total_cov
        mean_methylation[local_start:local_end] = local_stats["mean_methylation"]
        variance[local_start:local_end] = local_stats["variance"]
        normalized_dispersion[local_start:local_end] = local_stats[
            "normalized_dispersion"
        ]
        biological_dispersion[local_start:local_end] = local_stats[
            "biological_dispersion"
        ]
        binomial_noise[local_start:local_end] = local_stats["binomial_noise"]

    required = minimum_required_cells(
        n_cells,
        int(settings["minimum_observed_cells"]),
        float(settings["minimum_observed_fraction"]),
    )
    eligible = (observed >= required) & (
        total_cov >= float(settings["minimum_total_coverage"])
    )
    eligible_local = np.flatnonzero(eligible)
    selection_method = str(settings.get("selection_method", "fixed_moment"))
    predicted_dispersion = np.full(n_features, np.nan, dtype=np.float64)
    trend_r2 = float("nan")
    if selection_method == "svr_residual":
        n_select = adaptive_feature_count(
            eligible_local.size,
            float(settings["selection_fraction"]),
            int(settings["minimum_selected_features"]),
            int(n_select),
        )
        mean_coverage = total_cov[eligible_local] / np.maximum(
            observed[eligible_local], 1
        )
        observed_fraction = observed[eligible_local] / float(n_cells)
        svr = svr_residual_scores(
            mean_methylation[eligible_local],
            mean_coverage,
            observed_fraction,
            normalized_dispersion[eligible_local],
            maximum_training_features=int(
                settings.get("svr_maximum_training_features", 12_000)
            ),
            seed=int(settings.get("svr_seed", 0)),
        )
        score = np.full(n_features, -np.inf, dtype=np.float64)
        score[eligible_local] = svr["residual_score"]
        predicted_dispersion[eligible_local] = svr["predicted_dispersion"]
        trend_r2 = float(svr["trend_r2"])
    elif selection_method == "fixed_moment":
        score = np.log1p(biological_dispersion) + 0.25 * np.log1p(observed)
    else:
        raise ValueError(f"Unsupported methylation selection_method: {selection_method}")

    if eligible_local.size < n_select:
        raise ValueError(
            f"{view}: only {eligible_local.size} regions pass the hard support "
            f"filter (required cells={required}); requested {n_select}"
        )
    eligible_order = np.lexsort((eligible_local, -score[eligible_local]))
    selected_ranked = eligible_local[eligible_order[:n_select]]
    selected_local = np.sort(selected_ranked)
    global_indices = block["start"] + selected_local
    mc, cov = read_counts(global_indices)
    mc, cov = mc.astype(np.float32), cov.astype(np.float32)
    if (mc > cov).nnz:
        raise AssertionError(f"{view}: selected mC exceeds coverage")
    selected_observed = observed[selected_local]
    if selected_observed.min() < required:
        raise AssertionError(f"{view}: selected region violates support filter")

    feature_ids = backed.var_names[global_indices].to_numpy(dtype=str)
    np.save(output / f"{view}_feature_ids.npy", feature_ids)
    sp.save_npz(output / f"{view}_mc.npz", mc, compressed=True)
    sp.save_npz(output / f"{view}_cov.npz", cov, compressed=True)
    np.savez_compressed(
        output / f"{view}_eligible_hvf_statistics.npz",
        eligible_local=eligible_local,
        score=score[eligible_local],
        observed_cells=observed[eligible_local],
        total_coverage=total_cov[eligible_local],
        mean_methylation=mean_methylation[eligible_local],
        variance=variance[eligible_local],
        normalized_dispersion=normalized_dispersion[eligible_local],
        biological_dispersion=biological_dispersion[eligible_local],
        binomial_noise=binomial_noise[eligible_local],
        predicted_dispersion=predicted_dispersion[eligible_local],
    )
    np.savez_compressed(
        output / f"{view}_hvf_statistics.npz",
        selected_local=selected_local,
        score=score[selected_local],
        observed_cells=selected_observed,
        total_coverage=total_cov[selected_local],
        mean_methylation=mean_methylation[selected_local],
        variance=variance[selected_local],
        normalized_dispersion=normalized_dispersion[selected_local],
        biological_dispersion=biological_dispersion[selected_local],
        binomial_noise=binomial_noise[selected_local],
        predicted_dispersion=predicted_dispersion[selected_local],
        required_cells=np.asarray(required, dtype=np.int64),
        eligible_features=np.asarray(eligible_local.size, dtype=np.int64),
        selection_method=np.asarray(selection_method),
        selection_fraction=np.asarray(
            float(settings.get("selection_fraction", np.nan)), dtype=np.float64
        ),
        trend_r2=np.asarray(trend_r2, dtype=np.float64),
    )
    _save_feature_annotations(
        backed.var.iloc[global_indices].copy(),
        output / f"{view}_feature_annotations.csv.gz",
    )

    pca, variance = _methylation_incremental_pca(
        mc,
        cov,
        prior_strength=float(settings["beta_prior_strength"]),
        n_components=int(settings["pca_components"]),
        row_chunk_size=row_chunk_size,
    )
    np.save(output / f"{view}_pca.npy", pca)
    np.savez_compressed(
        output / f"{view}_pca_statistics.npz",
        explained_variance_ratio=variance,
    )
    overall_fraction = float(cov.getnnz() / (cov.shape[0] * cov.shape[1]))
    return {
        "region_type": region,
        "context": context,
        "candidate_features": int(n_features),
        "eligible_features": int(eligible_local.size),
        "selected_features": int(selected_local.size),
        "selection_method": selection_method,
        "selection_fraction": (
            float(settings["selection_fraction"])
            if selection_method == "svr_residual"
            else None
        ),
        "selection_score_cutoff": float(score[selected_local].min()),
        "svr_trend_r2": trend_r2 if np.isfinite(trend_r2) else None,
        "required_observed_cells": int(required),
        "observed_cells_min": int(selected_observed.min()),
        "observed_cells_median": float(np.median(selected_observed)),
        "observed_cells_max": int(selected_observed.max()),
        "total_coverage_min": float(total_cov[selected_local].min()),
        "observed_entry_fraction": overall_fraction,
        "pca_components": int(pca.shape[1]),
        "pca_variance_explained": float(variance.sum()),
        "matrix_shape": [int(value) for value in cov.shape],
        "training_observation_mask": {
            "requested_fraction": float(observation_mask_fraction),
            "original_entries_before_feature_selection": int(mask_original_entries),
            "visible_entries_before_feature_selection": int(mask_visible_entries),
            "actual_fraction_before_feature_selection": (
                float(1 - mask_visible_entries / mask_original_entries)
                if mask_original_entries else 0.0
            ),
            "before_feature_selection": True,
        },
    }


def _methylation_incremental_pca(
    mc: sp.csr_matrix,
    cov: sp.csr_matrix,
    *,
    prior_strength: float,
    n_components: int,
    row_chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_cells, n_features = cov.shape
    n_components = min(n_components, n_cells - 1, n_features)
    if n_components <= 0:
        raise ValueError("Not enough cells/features for methylation PCA")
    total_mc = np.asarray(mc.sum(axis=0)).ravel().astype(np.float64)
    total_cov = np.asarray(cov.sum(axis=0)).ravel().astype(np.float64)
    global_mean = np.divide(
        total_mc,
        total_cov,
        out=np.full_like(total_mc, 0.5),
        where=total_cov > 0,
    )
    batches = _safe_row_batches(n_cells, max(row_chunk_size, n_components), n_components)
    ipca = IncrementalPCA(n_components=n_components)
    for start, end in batches:
        rate = _posterior_rate_batch(
            mc[start:end], cov[start:end], global_mean, prior_strength
        )
        ipca.partial_fit(rate)
    embedding = np.empty((n_cells, n_components), dtype=np.float32)
    for start, end in batches:
        rate = _posterior_rate_batch(
            mc[start:end], cov[start:end], global_mean, prior_strength
        )
        embedding[start:end] = ipca.transform(rate).astype(np.float32)
    if not np.isfinite(embedding).all():
        raise ValueError("Methylation PCA contains non-finite values")
    return embedding, ipca.explained_variance_ratio_.astype(np.float32)


def _posterior_rate_batch(
    mc: sp.spmatrix,
    cov: sp.spmatrix,
    global_mean: np.ndarray,
    prior_strength: float,
) -> np.ndarray:
    mc_dense = mc.toarray().astype(np.float32, copy=False)
    cov_dense = cov.toarray().astype(np.float32, copy=False)
    observed = cov_dense > 0
    prior = global_mean.astype(np.float32, copy=False)
    rate = np.broadcast_to(prior, cov_dense.shape).copy()
    posterior = (mc_dense + prior_strength * prior) / (
        cov_dense + prior_strength
    )
    rate[observed] = posterior[observed]
    return rate


def _safe_row_batches(
    n_rows: int, batch_size: int, minimum_last_batch: int
) -> list[tuple[int, int]]:
    starts = list(range(0, n_rows, batch_size))
    batches = [(start, min(start + batch_size, n_rows)) for start in starts]
    if len(batches) > 1 and batches[-1][1] - batches[-1][0] < minimum_last_batch:
        batches[-2] = (batches[-2][0], batches[-1][1])
        batches.pop()
    return batches


def _build_cell_graph(
    pca_blocks: dict[str, np.ndarray],
    settings: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    requested = list(settings["include_views"])
    missing = [view for view in requested if view not in pca_blocks]
    if missing:
        raise ValueError(f"Cell graph PCA blocks are missing: {missing}")
    standardized: list[np.ndarray] = []
    for view in requested:
        block = np.asarray(pca_blocks[view], dtype=np.float64)
        block = (block - block.mean(axis=0)) / np.maximum(block.std(axis=0), 1e-6)
        standardized.append(block / math.sqrt(len(requested)))
    joint = np.concatenate(standardized, axis=1).astype(np.float32)
    k = min(int(settings["neighbors"]), joint.shape[0] - 1)
    metric = str(settings.get("metric", "cosine"))
    if metric not in {"cosine", "euclidean"}:
        raise ValueError(f"Unsupported cell graph metric: {metric}")
    neighbors = NearestNeighbors(
        n_neighbors=k + 1, metric=metric, n_jobs=-1
    ).fit(joint)
    distances, indices = neighbors.kneighbors(joint)
    neighbor_sets = [set(row[1:].tolist()) for row in indices]
    edges: set[tuple[int, int]] = set()
    if bool(settings.get("mutual", True)):
        for source, targets in enumerate(indices[:, 1:]):
            for target in targets:
                target = int(target)
                if source in neighbor_sets[target]:
                    edges.add((min(source, target), max(source, target)))
    else:
        for source, targets in enumerate(indices[:, 1:]):
            for target in targets:
                target = int(target)
                edges.add((min(source, target), max(source, target)))
    # Mutual kNN can isolate outliers. Add one nearest edge only for isolated
    # cells; this preserves local mutual structure without silently dropping cells.
    degree = np.zeros(joint.shape[0], dtype=np.int64)
    for source, target in edges:
        degree[source] += 1
        degree[target] += 1
    isolated_before = np.flatnonzero(degree == 0)
    for source in isolated_before:
        target = int(indices[source, 1])
        edges.add((min(int(source), target), max(int(source), target)))
    undirected = np.asarray(sorted(edges), dtype=np.int64)
    if undirected.size == 0:
        raise ValueError("Cell graph contains no edges")
    edge_index = np.concatenate([undirected, undirected[:, ::-1]], axis=0).T
    degree = np.bincount(edge_index[0], minlength=joint.shape[0])
    if metric == "cosine":
        norm = np.linalg.norm(joint, axis=1, keepdims=True)
        unit = joint / np.maximum(norm, 1e-8)
        edge_distance = 1.0 - np.einsum(
            "ij,ij->i", unit[edge_index[0]], unit[edge_index[1]]
        )
        edge_distance = np.maximum(edge_distance, 0.0)
    else:
        difference = joint[edge_index[0]] - joint[edge_index[1]]
        edge_distance = np.square(difference).sum(axis=1)
    positive = edge_distance[edge_distance > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    edge_weight = np.exp(-edge_distance / max(scale, 1e-8)).astype(np.float32)
    maximum_degree_multiplier = settings.get("maximum_degree_multiplier")
    if maximum_degree_multiplier is not None:
        maximum_allowed = int(maximum_degree_multiplier) * k
        if int(degree.max()) > maximum_allowed:
            raise ValueError(
                "Cell graph hub check failed: maximum degree "
                f"{int(degree.max())} exceeds {maximum_allowed}"
            )
    adjacency = sp.csr_matrix(
        (
            np.ones(edge_index.shape[1], dtype=np.uint8),
            (edge_index[0], edge_index[1]),
        ),
        shape=(joint.shape[0], joint.shape[0]),
    )
    component_count, component_labels = sp.csgraph.connected_components(
        adjacency, directed=False
    )
    component_sizes = np.bincount(component_labels)
    np.save(output / "cell_graph_edge_index.npy", edge_index)
    np.save(output / "cell_graph_edge_weight.npy", edge_weight)
    np.save(output / "joint_mojito_pca.npy", joint)
    return {
        "views": requested,
        "neighbors": int(k),
        "directed_edges": int(edge_index.shape[1]),
        "mean_degree": float(degree.mean()),
        "minimum_degree": int(degree.min()),
        "median_degree": float(np.median(degree)),
        "degree_p99": float(np.percentile(degree, 99)),
        "maximum_degree": int(degree.max()),
        "isolated_before_rescue": int(isolated_before.size),
        "isolated_after_rescue": int((degree == 0).sum()),
        "connected_components": int(component_count),
        "largest_component_fraction": float(component_sizes.max() / joint.shape[0]),
        "construction": str(
            settings.get(
                "construction",
                "mutual_knn_with_isolate_rescue"
                if bool(settings.get("mutual", True))
                else "symmetric_knn_union",
            )
        ),
        "metric": metric,
        "joint_dimension": int(joint.shape[1]),
    }


def _build_feature_graph(
    output: Path, view_reports: dict[str, Any]
) -> dict[str, Any]:
    rna = pd.read_csv(output / "rna_feature_annotations.csv.gz")
    rna_gene = rna["gene_id"].fillna("").map(_canonical_gene_id)
    rna_lookup = {
        gene: index for index, gene in enumerate(rna_gene) if gene and gene not in {"nan"}
    }
    edge_rows: list[tuple[int, int, int]] = []
    view_names = sorted(view_reports)
    for view_index, view in enumerate(view_names):
        if view.startswith("enhancer_"):
            continue
        annotations = pd.read_csv(output / f"{view}_feature_annotations.csv.gz")
        genes = annotations["gene_id"].fillna("").map(_canonical_gene_id)
        for feature_index, gene in enumerate(genes):
            if gene in rna_lookup:
                edge_rows.append((rna_lookup[gene], view_index, feature_index))
    edges = (
        np.asarray(edge_rows, dtype=np.int64)
        if edge_rows
        else np.empty((0, 3), dtype=np.int64)
    )
    np.save(output / "feature_graph_gene_links.npy", edges)
    _write_json(output / "feature_graph_view_index.json", {
        str(index): view for index, view in enumerate(view_names)
    })
    return {
        "gene_links": int(edges.shape[0]),
        "view_index": {str(index): view for index, view in enumerate(view_names)},
        "enhancer_policy": "excluded_without_an_explicit_enhancer_target_map",
    }


def _canonical_gene_id(value: Any) -> str:
    match = re.match(r"^(ENSG\d+)", str(value))
    return match.group(1) if match else ""


def _slice_sparse(matrix: Any, rows: Any, columns: Any) -> sp.csr_matrix:
    # Normalize mismatched CSR/CSC index dtypes (e.g., int64 indptr with int32 indices
    # from streaming HDF5 writers) so SciPy fancy indexing does not raise ValueError.
    if sp.issparse(matrix) and hasattr(matrix, "indptr") and hasattr(matrix, "indices"):
        if matrix.indptr.dtype != matrix.indices.dtype:
            idx_dtype = np.int32 if int(matrix.indptr[-1]) < (2**31 - 1) else np.int64
            matrix.indptr = matrix.indptr.astype(idx_dtype, copy=False)
            matrix.indices = matrix.indices.astype(idx_dtype, copy=False)
    # SciPy interprets two integer arrays as paired coordinates rather than a
    # Cartesian row/column subset.  Cell-holdout preprocessing needs the
    # Cartesian form, so apply the two axes sequentially when both are arrays.
    if not isinstance(rows, slice) and not isinstance(columns, slice):
        sliced = matrix[rows, :][:, columns]
    else:
        sliced = matrix[rows, columns]
    if sp.issparse(sliced):
        return sliced.tocsr()
    return sp.csr_matrix(sliced)


def _save_feature_annotations(frame: pd.DataFrame, path: Path) -> None:
    wanted = [
        column
        for column in (
            "feature_id",
            "region_id",
            "gene_id",
            "gene_name",
            "feature_type",
            "region_type",
            "chrom",
            "start",
            "end",
            "strand",
            "enhancer_class",
            "annotation_source",
        )
        if column in frame.columns
    ]
    frame.loc[:, wanted].to_csv(path, index=False, compression="gzip")


def _write_state(
    output: Path,
    config: dict[str, Any],
    *,
    status: str,
    phase: str,
    **extra: Any,
) -> None:
    state = {
        "protocol_version": config["protocol_version"],
        "dataset": config["dataset"]["name"],
        "status": status,
        "phase": phase,
        "updated_unix_seconds": time.time(),
        **extra,
    }
    _write_json(output / "PREPARATION_STATE.json", state)


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    lines = [
        f"# {report['dataset']} scMeReg preprocessing report",
        "",
        f"- Status: `{report['status']}`",
        f"- Cells: {report['input_contract']['n_cells']:,}",
        f"- RNA features: {report['rna']['selected_features']:,}",
        f"- RNA minimum detected cells: {report['rna']['detected_cells_min']:,}",
        "",
        "## Methylation views",
        "",
        "| View | Eligible | Selected | Required cells | Selected minimum | Observed entries |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for view, values in report["views"].items():
        lines.append(
            f"| {view} | {values['eligible_features']:,} | "
            f"{values['selected_features']:,} | "
            f"{values['required_observed_cells']:,} | "
            f"{values['observed_cells_min']:,} | "
            f"{values['observed_entry_fraction']:.2%} |"
        )
    graph = report.get("cell_graph", {})
    if graph:
        lines.extend(
            [
                "",
                "## Cell graph",
                "",
                f"- Construction: `{graph['construction']}`",
                f"- Metric: `{graph['metric']}`",
                f"- Views: `{', '.join(graph['views'])}`",
                f"- Directed edges: {graph['directed_edges']:,}",
                f"- Degree (min / median / mean / p99 / max): "
                f"{graph['minimum_degree']} / {graph['median_degree']:.1f} / "
                f"{graph['mean_degree']:.2f} / {graph['degree_p99']:.1f} / "
                f"{graph['maximum_degree']}",
                f"- Connected components: {graph['connected_components']}",
                f"- Largest component fraction: "
                f"{graph['largest_component_fraction']:.2%}",
            ]
        )
    lines.extend(
        [
            "",
            "All selected methylation regions passed the hard `cov > 0` "
            "cell-support threshold before overdispersion ranking.",
            "",
            "Enhancers are not connected to genes unless an explicit target map "
            "is available; genomic proximity is not treated as causal evidence.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
