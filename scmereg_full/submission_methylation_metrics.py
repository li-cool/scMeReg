"""Submission-facing metrics for strict methylation prediction.

These helpers complement the original masked-prediction evaluator with
agreement, skill-score and variability-stratification summaries.  They do not
change the model or the held-out targets.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def _as_aligned(*arrays: np.ndarray) -> list[np.ndarray]:
    result = [np.asarray(array, dtype=float).ravel() for array in arrays]
    if not result or result[0].size == 0 or len({array.size for array in result}) != 1:
        raise ValueError("metric arrays are empty or misaligned")
    if any(np.any(~np.isfinite(array)) for array in result):
        raise ValueError("metric arrays must be finite")
    return result


def concordance_correlation_coefficient(
    observed: np.ndarray, predicted: np.ndarray
) -> float:
    """Return Lin's concordance correlation coefficient.

    Unlike Pearson correlation, CCC penalizes both location and scale bias.
    Population moments are used because the metric describes the complete
    evaluation subset rather than estimating a sampling covariance.
    """

    observed, predicted = _as_aligned(observed, predicted)
    observed_mean = float(np.mean(observed))
    predicted_mean = float(np.mean(predicted))
    observed_variance = float(np.mean((observed - observed_mean) ** 2))
    predicted_variance = float(np.mean((predicted - predicted_mean) ** 2))
    covariance = float(
        np.mean((observed - observed_mean) * (predicted - predicted_mean))
    )
    denominator = (
        observed_variance
        + predicted_variance
        + (observed_mean - predicted_mean) ** 2
    )
    if denominator <= 0.0:
        return float("nan")
    return float(2.0 * covariance / denominator)


def continuous_agreement_metrics(
    observed: np.ndarray, predicted: np.ndarray
) -> dict[str, float | int]:
    """Continuous error, association, agreement and calibration summaries.

    The calibration line is ``observed = intercept + slope * predicted``;
    ideal calibration therefore has intercept zero and slope one.
    """

    observed, predicted = _as_aligned(observed, predicted)
    if observed.size < 2:
        raise ValueError("at least two entries are required")
    observed_sd = float(np.std(observed))
    predicted_sd = float(np.std(predicted))
    pearson = (
        float(pearsonr(observed, predicted)[0])
        if observed_sd > 0.0 and predicted_sd > 0.0
        else float("nan")
    )
    spearman = (
        float(spearmanr(observed, predicted).correlation)
        if observed_sd > 0.0 and predicted_sd > 0.0
        else float("nan")
    )
    if predicted_sd > 0.0:
        slope = float(
            np.mean((predicted - predicted.mean()) * (observed - observed.mean()))
            / np.mean((predicted - predicted.mean()) ** 2)
        )
        intercept = float(observed.mean() - slope * predicted.mean())
    else:
        slope = float("nan")
        intercept = float("nan")
    return {
        "n_entries": int(observed.size),
        "observed_mean": float(np.mean(observed)),
        "predicted_mean": float(np.mean(predicted)),
        "mae": float(np.mean(np.abs(observed - predicted))),
        "rmse": float(np.sqrt(mean_squared_error(observed, predicted))),
        "pearson": pearson,
        "spearman": spearman,
        "r2": float(r2_score(observed, predicted))
        if observed_sd > 0.0
        else float("nan"),
        "ccc": concordance_correlation_coefficient(observed, predicted),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def average_precision_skill(auprc: float, prevalence: float) -> float:
    """Normalize average precision relative to the prevalence baseline."""

    auprc = float(auprc)
    prevalence = float(prevalence)
    if not 0.0 <= auprc <= 1.0 or not 0.0 <= prevalence < 1.0:
        return float("nan")
    return float((auprc - prevalence) / (1.0 - prevalence))


def brier_skill_score(model_brier: float, reference_brier: float) -> float:
    """Return Brier skill relative to a named reference forecast."""

    model_brier = float(model_brier)
    reference_brier = float(reference_brier)
    if reference_brier <= 0.0 or not np.isfinite(reference_brier):
        return float("nan")
    return float(1.0 - model_brier / reference_brier)


def binary_state_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    decision_threshold: float = 0.5,
) -> dict[str, float | int]:
    """Return imbalance-aware binary-state metrics.

    Metrics that require both classes are returned as ``nan`` when a subset
    contains only one class.  This is important for cell-type stratification,
    where rare methylation states may be absent from a small group.
    """

    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if labels.size == 0 or labels.size != scores.size:
        raise ValueError("state arrays are empty or misaligned")
    if np.any(~np.isfinite(scores)) or np.any(~np.isin(labels, [0, 1])):
        raise ValueError("state labels or scores are invalid")
    labels = labels.astype(np.int8)
    scores = np.clip(scores, 0.0, 1.0)
    predictions = scores >= float(decision_threshold)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    true_positive = int(np.sum(predictions & (labels == 1)))
    true_negative = int(np.sum((~predictions) & (labels == 0)))
    auprc = (
        float(average_precision_score(labels, scores))
        if positives > 0
        else float("nan")
    )
    prevalence = float(np.mean(labels))
    return {
        "n_entries": int(labels.size),
        "n_positive": positives,
        "n_negative": negatives,
        "prevalence": prevalence,
        "auroc": (
            float(roc_auc_score(labels, scores))
            if positives > 0 and negatives > 0
            else float("nan")
        ),
        "auprc": auprc,
        "ap_skill_vs_prevalence": average_precision_skill(auprc, prevalence),
        "mcc": (
            float(matthews_corrcoef(labels, predictions))
            if positives > 0 and negatives > 0
            else float("nan")
        ),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "tpr": float(true_positive / positives) if positives > 0 else float("nan"),
        "tnr": float(true_negative / negatives) if negatives > 0 else float("nan"),
        "brier": float(np.mean((scores - labels) ** 2)),
    }


def beta_binomial_nll(
    mc: np.ndarray,
    coverage: np.ndarray,
    probability: np.ndarray,
    concentration: np.ndarray,
) -> float:
    """Mean negative log likelihood under a beta-binomial prediction."""

    mc, coverage, probability, concentration = _as_aligned(
        mc, coverage, probability, concentration
    )
    if np.any(coverage <= 0.0) or np.any(mc < 0.0) or np.any(mc > coverage):
        raise ValueError("invalid methylation counts")
    probability = np.clip(probability, 1e-7, 1.0 - 1e-7)
    concentration = np.maximum(concentration, 1e-6)
    alpha = probability * concentration
    beta = (1.0 - probability) * concentration
    log_combinations = (
        gammaln(coverage + 1.0)
        - gammaln(mc + 1.0)
        - gammaln(coverage - mc + 1.0)
    )
    log_probability = (
        log_combinations
        + betaln(mc + alpha, coverage - mc + beta)
        - betaln(alpha, beta)
    )
    return float(-np.mean(log_probability))


def variability_strata(
    variation: np.ndarray,
    *,
    minimum_support: np.ndarray,
    minimum_count: int = 20,
) -> np.ndarray:
    """Assign feature variability rank strata using training-visible values.

    Eligible features are ranked rather than split by tied quantile edges, so
    the intended 10/40/40/10 proportions remain stable in sparse data.
    """

    variation, minimum_support = _as_aligned(variation, minimum_support)
    labels = np.full(variation.size, "insufficient_support", dtype="<U24")
    eligible = (minimum_support >= int(minimum_count)) & np.isfinite(variation)
    indices = np.flatnonzero(eligible)
    if indices.size == 0:
        return labels
    order = indices[np.argsort(variation[indices], kind="mergesort")]
    percentiles = (np.arange(order.size, dtype=float) + 0.5) / float(order.size)
    ranked_labels = np.select(
        [percentiles < 0.1, percentiles < 0.5, percentiles < 0.9],
        ["bottom_10pct", "10_to_50pct", "50_to_90pct"],
        default="top_10pct",
    )
    labels[order] = ranked_labels
    return labels
