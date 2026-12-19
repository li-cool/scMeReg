"""Statistics for post-hoc biological validation of methylation predictions.

These helpers never train or alter scMeReg.  They operate on frozen prediction
arrays and observed methylated/coverage counts.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.stats import pearsonr, spearmanr, t as student_t
from sklearn.metrics import average_precision_score


def _safe_corr(kind: str, x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    if kind == "pearson":
        return float(pearsonr(x, y)[0])
    return float(spearmanr(x, y).statistic)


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


def welch_test_from_summaries(
    n1: np.ndarray,
    mean1: np.ndarray,
    variance1: np.ndarray,
    n2: np.ndarray,
    mean2: np.ndarray,
    variance2: np.ndarray,
) -> np.ndarray:
    """Two-sided Welch p-values from per-feature sample summaries."""

    n1, mean1, variance1, n2, mean2, variance2 = [
        np.asarray(x, dtype=float) for x in (n1, mean1, variance1, n2, mean2, variance2)
    ]
    a = variance1 / np.maximum(n1, 1.0)
    b = variance2 / np.maximum(n2, 1.0)
    standard_error = np.sqrt(a + b)
    statistic = np.divide(
        mean1 - mean2,
        standard_error,
        out=np.zeros_like(standard_error),
        where=standard_error > 0,
    )
    denominator = np.divide(a * a, np.maximum(n1 - 1.0, 1.0)) + np.divide(
        b * b, np.maximum(n2 - 1.0, 1.0)
    )
    degrees = np.divide(
        (a + b) ** 2,
        denominator,
        out=np.full_like(denominator, np.inf),
        where=denominator > 0,
    )
    p = 2.0 * student_t.sf(np.abs(statistic), degrees)
    identical = (standard_error == 0) & np.isclose(mean1, mean2)
    p[identical] = 1.0
    # The zero-error limit of unequal constant groups is complete separation,
    # not a null statistic. Keep the insufficient-sample guard last.
    p[(standard_error == 0) & ~np.isclose(mean1, mean2)] = 0.0
    p[(n1 < 2) | (n2 < 2)] = 1.0
    return np.clip(np.nan_to_num(p, nan=1.0), 0.0, 1.0)


def dmr_recovery_metrics(
    observed_delta: np.ndarray,
    predicted_delta: np.ndarray,
    observed_q: np.ndarray,
    predicted_q: np.ndarray,
    *,
    minimum_effect: float = 0.05,
    fdr_threshold: float = 0.05,
) -> dict[str, float | int]:
    """Set, direction and effect-size recovery for symmetric DMR calls."""

    observed_delta = np.asarray(observed_delta, dtype=float)
    predicted_delta = np.asarray(predicted_delta, dtype=float)
    observed_q = np.asarray(observed_q, dtype=float)
    predicted_q = np.asarray(predicted_q, dtype=float)
    eligible = (
        np.isfinite(observed_delta)
        & np.isfinite(predicted_delta)
        & np.isfinite(observed_q)
        & np.isfinite(predicted_q)
    )
    observed = eligible & (observed_q < fdr_threshold) & (np.abs(observed_delta) >= minimum_effect)
    predicted = eligible & (predicted_q < fdr_threshold) & (np.abs(predicted_delta) >= minimum_effect)
    intersection = observed & predicted
    union = observed | predicted
    tp = int(intersection.sum())
    fp = int((predicted & ~observed).sum())
    fn = int((observed & ~predicted).sum())
    result: dict[str, float | int] = {
        "observed_dmr_count": int(observed.sum()),
        "predicted_dmr_count": int(predicted.sum()),
        "eligible_region_count": int(eligible.sum()),
        "intersection_count": tp,
        "jaccard": float(tp / union.sum()) if union.any() else 1.0,
        "precision": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "recall": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else float("nan"),
        "direction_concordance": float(
            np.mean(np.sign(observed_delta[intersection]) == np.sign(predicted_delta[intersection]))
        ) if intersection.any() else float("nan"),
        "effect_pearson_all": _safe_corr("pearson", observed_delta, predicted_delta),
        "effect_spearman_all": _safe_corr("spearman", observed_delta, predicted_delta),
        "effect_pearson_observed_dmr": _safe_corr(
            "pearson", observed_delta[observed], predicted_delta[observed]
        ),
        "effect_spearman_observed_dmr": _safe_corr(
            "spearman", observed_delta[observed], predicted_delta[observed]
        ),
    }
    if observed.any() and (eligible & ~observed).any():
        result["dmr_auprc_by_predicted_effect"] = float(
            average_precision_score(
                observed[eligible].astype(int), np.abs(predicted_delta[eligible])
            )
        )
    else:
        result["dmr_auprc_by_predicted_effect"] = float("nan")
    return result


def selective_risk_curve(
    observed: np.ndarray,
    predicted: np.ndarray,
    uncertainty: np.ndarray,
    *,
    retained_fractions: Iterable[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
) -> list[dict[str, float | int]]:
    """Error after retaining predictions from least to most uncertain."""

    observed = np.asarray(observed, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    uncertainty = np.asarray(uncertainty, dtype=float).ravel()
    if len({observed.size, predicted.size, uncertainty.size}) != 1 or observed.size == 0:
        raise ValueError("risk-curve arrays must have equal non-zero lengths")
    order = np.argsort(np.nan_to_num(uncertainty, nan=np.inf))
    rows: list[dict[str, float | int]] = []
    for fraction in retained_fractions:
        fraction = float(fraction)
        if not 0 < fraction <= 1:
            raise ValueError("retained fractions must lie in (0, 1]")
        n = max(1, int(np.ceil(fraction * observed.size)))
        idx = order[:n]
        error = observed[idx] - predicted[idx]
        rows.append(
            {
                "retained_fraction": fraction,
                "n_entries": int(n),
                "mean_uncertainty": float(np.mean(uncertainty[idx])),
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error * error))),
                "pearson": _safe_corr("pearson", observed[idx], predicted[idx]),
                "spearman": _safe_corr("spearman", observed[idx], predicted[idx]),
            }
        )
    return rows


def high_variability_recovery(
    observed_score: np.ndarray,
    predicted_score: np.ndarray,
    *,
    top_fraction: float = 0.10,
) -> dict[str, float | int]:
    """Recovery of the highest-variability features by rank."""

    observed_score = np.asarray(observed_score, dtype=float).ravel()
    predicted_score = np.asarray(predicted_score, dtype=float).ravel()
    keep = np.isfinite(observed_score) & np.isfinite(predicted_score)
    observed_score, predicted_score = observed_score[keep], predicted_score[keep]
    if observed_score.size == 0:
        raise ValueError("no finite variability scores")
    n_top = max(1, int(np.ceil(float(top_fraction) * observed_score.size)))
    observed_idx = set(np.argpartition(observed_score, -n_top)[-n_top:].tolist())
    predicted_idx = set(np.argpartition(predicted_score, -n_top)[-n_top:].tolist())
    intersection = observed_idx & predicted_idx
    union = observed_idx | predicted_idx
    return {
        "eligible_regions": int(observed_score.size),
        "top_fraction": float(top_fraction),
        "observed_hvf_count": len(observed_idx),
        "predicted_hvf_count": len(predicted_idx),
        "intersection_count": len(intersection),
        "jaccard": float(len(intersection) / len(union)),
        "precision_recall": float(len(intersection) / n_top),
        "variability_pearson": _safe_corr("pearson", observed_score, predicted_score),
        "variability_spearman": _safe_corr("spearman", observed_score, predicted_score),
    }


def mean_variance_residual(mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Residual log-variance after a cubic mean trend, a light scMET-style proxy."""

    mean = np.asarray(mean, dtype=float)
    variance = np.asarray(variance, dtype=float)
    keep = np.isfinite(mean) & np.isfinite(variance) & (variance >= 0)
    residual = np.full(mean.shape, np.nan, dtype=float)
    if keep.sum() < 10:
        return residual
    x = np.clip(mean[keep], 0.0, 1.0)
    y = np.log(variance[keep] + 1e-8)
    coefficients = np.polyfit(x, y, deg=min(3, int(keep.sum()) - 1))
    residual[keep] = y - np.polyval(coefficients, x)
    return residual


def centered_centroid_correspondence(
    observed_centroids: np.ndarray,
    predicted_centroids: np.ndarray,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Match observed and predicted cell-type profiles after feature centering.

    Rows are cell types and columns are regions.  Centering every region across
    cell types removes the global region methylation baseline, so correlations
    quantify cell-type-specific deviations rather than trivial overall levels.
    """

    observed = np.asarray(observed_centroids, dtype=float)
    predicted = np.asarray(predicted_centroids, dtype=float)
    if observed.shape != predicted.shape or observed.ndim != 2:
        raise ValueError("observed and predicted centroids must be same-shape matrices")
    observed = observed - np.nanmean(observed, axis=0, keepdims=True)
    predicted = predicted - np.nanmean(predicted, axis=0, keepdims=True)
    n_types = observed.shape[0]
    matrix = np.full((n_types, n_types), np.nan, dtype=float)
    for i in range(n_types):
        for j in range(n_types):
            matrix[i, j] = _safe_corr("pearson", observed[i], predicted[j])
    diagonal = np.diag(matrix)
    off_diagonal = matrix[~np.eye(n_types, dtype=bool)]
    valid_rows = np.isfinite(matrix).any(axis=1)
    top1 = np.nanargmax(np.where(np.isfinite(matrix), matrix, -np.inf), axis=1)
    return matrix, {
        "n_cell_types": int(n_types),
        "mean_diagonal_correlation": float(np.nanmean(diagonal)),
        "mean_offdiagonal_correlation": float(np.nanmean(off_diagonal)),
        "diagonal_margin": float(np.nanmean(diagonal) - np.nanmean(off_diagonal)),
        "top1_identity_accuracy": float(np.mean(top1[valid_rows] == np.arange(n_types)[valid_rows])),
    }
