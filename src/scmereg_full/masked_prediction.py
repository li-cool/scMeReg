from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaln
from scipy.stats import betabinom, pearsonr, spearmanr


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


def select_stratified_observation_mask(
    cov: sp.spmatrix,
    *,
    fraction: float,
    seed: int,
    coverage_bins: int = 4,
    support_bins: int = 4,
) -> dict[str, np.ndarray]:
    """Select observed cell-region entries within coverage/support strata.

    Feature-support quantiles are computed across features, while coverage
    quantiles are computed across observed entries.  Selection never consults
    labels, donors, model outputs, or methylated counts.
    """

    coverage = _positive_csr(cov, "coverage")
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError("fraction must lie in (0, 1)")
    if coverage.nnz == 0:
        raise ValueError("coverage contains no observed entries")

    rows = np.repeat(
        np.arange(coverage.shape[0], dtype=np.int64),
        np.diff(coverage.indptr),
    )
    columns = coverage.indices.astype(np.int64, copy=False)
    values = coverage.data.astype(np.float64, copy=False)
    observed_fraction = (
        np.asarray(coverage.getnnz(axis=0)).ravel().astype(np.float64)
        / float(coverage.shape[0])
    )
    coverage_bin = _quantile_bins(values, int(coverage_bins))
    feature_support_bin = _quantile_bins(
        observed_fraction, int(support_bins)
    )
    actual_support_bins = int(feature_support_bin.max()) + 1
    stratum = (
        coverage_bin.astype(np.int32) * actual_support_bins
        + feature_support_bin[columns].astype(np.int32)
    )

    generator = np.random.default_rng(int(seed))
    selected_parts = []
    for value in np.unique(stratum):
        candidates = np.flatnonzero(stratum == value)
        requested = int(np.floor(candidates.size * float(fraction)))
        if requested == 0 and candidates.size >= int(np.ceil(1.0 / fraction)):
            requested = 1
        if requested:
            selected_parts.append(
                generator.choice(candidates, size=requested, replace=False)
            )
    if not selected_parts:
        raise ValueError("no entries were selected; increase matrix size or fraction")
    selected = np.sort(np.concatenate(selected_parts).astype(np.int64))
    return {
        "rows": rows[selected].copy(),
        "columns": columns[selected].copy(),
        "cov": values[selected].astype(np.float32),
        "coverage_bin": coverage_bin[selected].astype(np.int16),
        "support_bin": feature_support_bin[columns[selected]].astype(np.int16),
        "stratum": stratum[selected].astype(np.int32),
        "entry_index": selected,
        "observed_entries": np.asarray(coverage.nnz, dtype=np.int64),
        "requested_fraction": np.asarray(float(fraction), dtype=np.float64),
        "actual_fraction": np.asarray(
            selected.size / float(coverage.nnz), dtype=np.float64
        ),
    }


def apply_observation_mask(
    mc: sp.spmatrix,
    cov: sp.spmatrix,
    rows: np.ndarray,
    columns: np.ndarray,
) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, np.ndarray]]:
    methylated = _positive_csr(mc, "mC")
    coverage = _positive_csr(cov, "coverage")
    if methylated.shape != coverage.shape:
        raise ValueError("mC and coverage shapes differ")
    if (methylated > coverage).nnz:
        raise ValueError("mC exceeds coverage")
    rows = np.asarray(rows, dtype=np.int64).ravel()
    columns = np.asarray(columns, dtype=np.int64).ravel()
    if rows.size == 0 or rows.size != columns.size:
        raise ValueError("mask rows and columns must be non-empty and aligned")
    if (
        rows.min() < 0
        or rows.max() >= coverage.shape[0]
        or columns.min() < 0
        or columns.max() >= coverage.shape[1]
    ):
        raise IndexError("mask coordinates lie outside the matrices")
    pairs = np.column_stack([rows, columns])
    if np.unique(pairs, axis=0).shape[0] != pairs.shape[0]:
        raise ValueError("mask contains duplicate coordinates")

    heldout_cov = coverage[rows, columns].A1.astype(np.float32)
    heldout_mc = methylated[rows, columns].A1.astype(np.float32)
    if np.any(heldout_cov <= 0):
        raise ValueError("mask contains an unobserved entry")
    indicator = sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, columns)),
        shape=coverage.shape,
    )
    masked_cov = (coverage - coverage.multiply(indicator)).tocsr()
    masked_mc = (methylated - methylated.multiply(indicator)).tocsr()
    masked_cov.eliminate_zeros()
    masked_mc.eliminate_zeros()
    heldout = {
        "rows": rows,
        "columns": columns,
        "mc": heldout_mc,
        "cov": heldout_cov,
    }
    verify_observation_mask(
        methylated, coverage, masked_mc, masked_cov, heldout
    )
    return masked_mc, masked_cov, heldout


def verify_observation_mask(
    original_mc: sp.spmatrix,
    original_cov: sp.spmatrix,
    masked_mc: sp.spmatrix,
    masked_cov: sp.spmatrix,
    heldout: dict[str, np.ndarray],
) -> dict[str, Any]:
    original_mc = _positive_csr(original_mc, "original mC")
    original_cov = _positive_csr(original_cov, "original coverage")
    masked_mc = _positive_csr(masked_mc, "masked mC")
    masked_cov = _positive_csr(masked_cov, "masked coverage")
    if len({original_mc.shape, original_cov.shape, masked_mc.shape, masked_cov.shape}) != 1:
        raise AssertionError("masked and original matrix shapes differ")
    rows = np.asarray(heldout["rows"], dtype=np.int64)
    columns = np.asarray(heldout["columns"], dtype=np.int64)
    if np.any(masked_cov[rows, columns].A1 != 0):
        raise AssertionError("held-out coverage leaked into encoder/loss matrix")
    if np.any(masked_mc[rows, columns].A1 != 0):
        raise AssertionError("held-out mC leaked into encoder/loss matrix")
    restored_cov = masked_cov + sp.csr_matrix(
        (heldout["cov"], (rows, columns)), shape=original_cov.shape
    )
    restored_mc = masked_mc + sp.csr_matrix(
        (heldout["mc"], (rows, columns)), shape=original_mc.shape
    )
    if (restored_cov != original_cov).nnz:
        raise AssertionError("mask changed non-held-out coverage entries")
    if (restored_mc != original_mc).nnz:
        raise AssertionError("mask changed non-held-out mC entries")
    if (masked_mc > masked_cov).nnz:
        raise AssertionError("masked mC exceeds masked coverage")
    coordinate_bytes = np.column_stack([rows, columns]).astype(
        np.int64, copy=False
    ).tobytes()
    return {
        "status": "pass",
        "heldout_entries": int(rows.size),
        "coordinate_sha256": hashlib.sha256(coordinate_bytes).hexdigest(),
        "encoder_and_loss_leakage_entries": 0,
        "nonheldout_entries_changed": 0,
    }


def score_beta_binomial_predictions(
    mc: np.ndarray,
    cov: np.ndarray,
    probability: np.ndarray,
    concentration: np.ndarray,
) -> dict[str, float]:
    """Score held-out count observations under beta-binomial predictions."""

    components = beta_binomial_prediction_components(
        mc, cov, probability, concentration
    )
    return summarize_beta_binomial_components(components)


def beta_binomial_prediction_components(
    mc: np.ndarray,
    cov: np.ndarray,
    probability: np.ndarray,
    concentration: np.ndarray,
    *,
    calibration_selected: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-entry prediction statistics once for stratified summaries."""

    mc = np.asarray(mc, dtype=np.float64).ravel()
    cov = np.asarray(cov, dtype=np.float64).ravel()
    probability = np.asarray(probability, dtype=np.float64).ravel()
    concentration = np.asarray(concentration, dtype=np.float64).ravel()
    if len({mc.size, cov.size, probability.size, concentration.size}) != 1:
        raise ValueError("prediction vectors must have equal lengths")
    if mc.size == 0 or np.any(cov <= 0) or np.any(mc < 0) or np.any(mc > cov):
        raise ValueError("held-out counts are invalid")
    if not all(
        np.isfinite(value).all()
        for value in (mc, cov, probability, concentration)
    ):
        raise ValueError("prediction vectors contain non-finite values")
    probability = np.clip(probability, 1e-6, 1.0 - 1e-6)
    concentration = np.maximum(concentration, 1e-3)
    alpha = probability * concentration
    beta = (1.0 - probability) * concentration
    log_probability = (
        gammaln(cov + 1.0)
        - gammaln(mc + 1.0)
        - gammaln(cov - mc + 1.0)
        + gammaln(mc + alpha)
        + gammaln(cov - mc + beta)
        - gammaln(cov + alpha + beta)
        - gammaln(alpha)
        - gammaln(beta)
        + gammaln(alpha + beta)
    )
    rate = mc / cov
    absolute_error = np.abs(rate - probability)
    expected_mc = cov * probability
    expected_unmethylated = cov * (1.0 - probability)
    methylated_term = np.zeros_like(mc)
    positive_mc = mc > 0
    methylated_term[positive_mc] = mc[positive_mc] * np.log(
        mc[positive_mc] / np.maximum(expected_mc[positive_mc], 1e-12)
    )
    unmethylated = cov - mc
    unmethylated_term = np.zeros_like(unmethylated)
    positive_unmethylated = unmethylated > 0
    unmethylated_term[positive_unmethylated] = unmethylated[
        positive_unmethylated
    ] * np.log(
        unmethylated[positive_unmethylated]
        / np.maximum(expected_unmethylated[positive_unmethylated], 1e-12)
    )
    binomial_deviance = 2.0 * (methylated_term + unmethylated_term)
    integer_cov = np.rint(cov).astype(np.int64)
    if calibration_selected is None:
        calibration_selected = np.ones(mc.size, dtype=bool)
    calibration_selected = np.asarray(calibration_selected, dtype=bool).ravel()
    if calibration_selected.size != mc.size or not np.any(calibration_selected):
        raise ValueError("calibration selection is empty or misaligned")
    result = {
        "mc": mc,
        "cov": cov,
        "rate": rate,
        "probability": probability,
        "negative_log_probability": -log_probability,
        "absolute_error": absolute_error,
        "binomial_deviance": binomial_deviance,
    }
    for nominal in (0.50, 0.80, 0.90, 0.95):
        tail = (1.0 - nominal) / 2.0
        lower = betabinom.ppf(
            tail,
            integer_cov[calibration_selected],
            alpha[calibration_selected],
            beta[calibration_selected],
        )
        upper = betabinom.ppf(
            1.0 - tail,
            integer_cov[calibration_selected],
            alpha[calibration_selected],
            beta[calibration_selected],
        )
        covered = np.full(mc.size, np.nan, dtype=np.float32)
        covered[calibration_selected] = (
            (mc[calibration_selected] >= lower)
            & (mc[calibration_selected] <= upper)
        ).astype(np.float32)
        result[f"interval_{int(nominal * 100)}_covered"] = covered
    return result


def summarize_beta_binomial_components(
    components: dict[str, np.ndarray],
    selected: np.ndarray | None = None,
) -> dict[str, float]:
    n_total = int(components["mc"].size)
    if selected is None:
        selected = np.ones(n_total, dtype=bool)
    selected = np.asarray(selected, dtype=bool).ravel()
    if selected.size != n_total or not np.any(selected):
        raise ValueError("prediction summary selection is empty or misaligned")
    mc = components["mc"][selected]
    cov = components["cov"][selected]
    rate = components["rate"][selected]
    probability = components["probability"][selected]
    calibration_selected = selected & np.isfinite(
        components["interval_50_covered"]
    )
    if not np.any(calibration_selected):
        raise ValueError("prediction summary stratum has no calibration entries")
    interval_coverages = {
        nominal: float(
            np.mean(
                components[f"interval_{int(nominal * 100)}_covered"][
                    calibration_selected
                ]
            )
        )
        for nominal in (0.50, 0.80, 0.90, 0.95)
    }
    ece = float(
        np.mean(
            [
                abs(empirical - nominal)
                for nominal, empirical in interval_coverages.items()
            ]
        )
    )
    pearson = (
        float(pearsonr(rate, probability)[0])
        if np.std(rate) > 0 and np.std(probability) > 0
        else 0.0
    )
    spearman = (
        float(spearmanr(rate, probability).correlation)
        if np.unique(rate).size > 1 and np.unique(probability).size > 1
        else 0.0
    )
    return {
        "n_entries": int(mc.size),
        "n_calibration_entries": int(np.sum(calibration_selected)),
        "total_coverage": float(cov.sum()),
        "beta_binomial_nll": float(
            np.mean(components["negative_log_probability"][selected])
        ),
        "coverage_weighted_binomial_deviance": float(
            np.sum(components["binomial_deviance"][selected]) / np.sum(cov)
        ),
        "coverage_weighted_mae": float(
            np.sum(cov * components["absolute_error"][selected]) / np.sum(cov)
        ),
        "pearson_rate": pearson,
        "spearman_rate": spearman,
        "interval_50_coverage": interval_coverages[0.50],
        "interval_80_coverage": interval_coverages[0.80],
        "interval_90_coverage": interval_coverages[0.90],
        "interval_95_coverage": interval_coverages[0.95],
        "calibration_ece": ece,
    }
