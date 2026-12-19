"""Supplementary held-out methylation prediction metrics.

The existing masked-prediction evaluator reports likelihood, continuous
rate error and interval calibration.  This module adds metrics commonly used
by single-cell methylome imputation papers without changing the model or the
held-out targets:

* binary methylation-state discrimination (ROC/PR AUC, F1, MCC, TPR/TNR,
  balanced accuracy and Brier score);
* continuous rate metrics (RMSE, R2 and positive-state-only metrics);
* Beta mean calibration and interval width;
* cell-wise and region-wise summaries, including robust medians and the
  fraction of regions with positive R2.

The primary binary state is methylation detection (held-out ``mC > 0``).
For Beta-binomial predictions, discrimination and calibration use the
conditional probability ``P(mC > 0 | held-out coverage)``.  Coverage is used
only by the external scoring rule and is never returned to the encoder.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betaln
from scipy.stats import beta as beta_distribution
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score, roc_auc_score


def _safe_float(value: float) -> float:
    value = float(value)
    return value if np.isfinite(value) else float("nan")


def _safe_corr(kind: str, observed: np.ndarray, predicted: np.ndarray) -> float:
    if observed.size < 2 or np.std(observed) == 0.0 or np.std(predicted) == 0.0:
        return float("nan")
    if kind == "pearson":
        return _safe_float(pearsonr(observed, predicted)[0])
    result = spearmanr(observed, predicted)
    return _safe_float(result.correlation)


def fixed_coverage_bin(coverage: np.ndarray) -> np.ndarray:
    """Return interpretable coverage strata without using target values."""

    coverage = np.asarray(coverage, dtype=float).ravel()
    if coverage.size == 0 or np.any(~np.isfinite(coverage)) or np.any(coverage <= 0):
        raise ValueError("coverage must contain finite positive values")
    return np.select(
        [coverage <= 1, coverage <= 3, coverage <= 5],
        ["1", "2-3", "4-5"],
        default="6+",
    ).astype(str)


def beta_state_probability(
    probability: np.ndarray,
    concentration: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """P(p >= threshold) from the model's predictive Beta mean/concentration."""

    probability = np.clip(np.asarray(probability, dtype=float).ravel(), 1e-6, 1 - 1e-6)
    concentration = np.maximum(np.asarray(concentration, dtype=float).ravel(), 1e-3)
    if probability.size != concentration.size:
        raise ValueError("probability and concentration have different lengths")
    alpha = probability * concentration
    beta = (1.0 - probability) * concentration
    result = beta_distribution.sf(float(threshold), alpha, beta)
    return np.clip(np.asarray(result, dtype=float), 1e-8, 1.0 - 1e-8)


def beta_binomial_positive_probability(
    probability: np.ndarray,
    concentration: np.ndarray,
    coverage: np.ndarray,
) -> np.ndarray:
    """P(mC > 0 | coverage) under the stored Beta-binomial prediction."""

    probability = np.clip(np.asarray(probability, dtype=float).ravel(), 1e-6, 1 - 1e-6)
    concentration = np.maximum(np.asarray(concentration, dtype=float).ravel(), 1e-3)
    coverage = np.asarray(coverage, dtype=float).ravel()
    if len({probability.size, concentration.size, coverage.size}) != 1:
        raise ValueError("positive-probability inputs have different lengths")
    if np.any(coverage <= 0):
        raise ValueError("positive-probability coverage must be positive")
    alpha = probability * concentration
    beta = (1.0 - probability) * concentration
    probability_zero = np.exp(betaln(alpha, beta + coverage) - betaln(alpha, beta))
    return np.clip(1.0 - probability_zero, 1e-8, 1.0 - 1e-8)


def binomial_positive_probability(
    predicted_rate: np.ndarray,
    coverage: np.ndarray,
) -> np.ndarray:
    """P(mC > 0 | coverage) for a point estimate under a Binomial model."""

    predicted_rate = np.clip(
        np.asarray(predicted_rate, dtype=float).ravel(), 1e-8, 1.0 - 1e-8
    )
    coverage = np.asarray(coverage, dtype=float).ravel()
    if predicted_rate.size != coverage.size:
        raise ValueError("point-probability inputs have different lengths")
    if np.any(coverage <= 0):
        raise ValueError("point-probability coverage must be positive")
    return np.clip(
        1.0 - np.power(1.0 - predicted_rate, coverage),
        1e-8,
        1.0 - 1e-8,
    )


def _ece(labels: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    total = float(labels.size)
    result = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        selected = (probabilities >= left) & (
            probabilities < right if right < 1.0 else probabilities <= right
        )
        if not np.any(selected):
            continue
        result += selected.sum() / total * abs(
            float(labels[selected].mean()) - float(probabilities[selected].mean())
        )
    return float(result)


def _classification_metrics(
    labels: np.ndarray,
    state_probability: np.ndarray,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int8).ravel()
    predictions = (state_probability >= 0.5).astype(np.int8)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    tp = int(np.sum((predictions == 1) & (labels == 1)))
    tn = int(np.sum((predictions == 0) & (labels == 0)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))
    return {
        "positive_prevalence": float(labels.mean()),
        "auroc": _safe_float(roc_auc_score(labels, state_probability))
        if positives and negatives
        else float("nan"),
        "auprc": _safe_float(average_precision_score(labels, state_probability))
        if positives
        else float("nan"),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "mcc": float(
            (float(tp) * float(tn) - float(fp) * float(fn))
            / np.sqrt(
                float(tp + fp)
                * float(tp + fn)
                * float(tn + fp)
                * float(tn + fn)
            )
        )
        if float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn) > 0
        else 0.0,
        "balanced_accuracy": float(
            0.5 * (tp / (tp + fn) + tn / (tn + fp))
        )
        if positives and negatives
        else float("nan"),
        "tpr": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "tnr": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "brier": float(np.mean((state_probability - labels) ** 2)),
        "binary_ece": _ece(labels, state_probability),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def biological_state_metrics(
    *,
    mc: np.ndarray,
    cov: np.ndarray,
    probability: np.ndarray,
    concentration: np.ndarray,
    methylation_threshold: float,
    minimum_coverage: int,
) -> tuple[dict[str, float | int], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a biologically thresholded methylation state.

    The observed state is ``mC / coverage >= methylation_threshold`` after
    requiring ``coverage >= minimum_coverage``.  The model score is the
    posterior Beta probability ``P(p >= methylation_threshold)``.  This is an
    external held-out evaluation: neither held-out coverage nor target counts
    are passed back into the encoder.

    Returns the metric dictionary, selected labels, selected scores and the
    Boolean selection mask relative to the original arrays.
    """

    mc = np.asarray(mc, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float).ravel()
    probability = np.asarray(probability, dtype=float).ravel()
    concentration = np.asarray(concentration, dtype=float).ravel()
    if len({mc.size, cov.size, probability.size, concentration.size}) != 1:
        raise ValueError("biological-state inputs have different lengths")
    if mc.size == 0:
        raise ValueError("biological-state inputs are empty")
    threshold = float(methylation_threshold)
    if not 0.0 < threshold < 1.0:
        raise ValueError("methylation_threshold must be strictly between 0 and 1")
    minimum_coverage = int(minimum_coverage)
    if minimum_coverage < 1:
        raise ValueError("minimum_coverage must be positive")
    if np.any(~np.isfinite(mc)) or np.any(~np.isfinite(cov)):
        raise ValueError("mC and coverage must be finite")
    if np.any(cov <= 0) or np.any(mc < 0) or np.any(mc > cov):
        raise ValueError("mC/coverage counts are invalid")

    selected = cov >= minimum_coverage
    if not np.any(selected):
        raise ValueError("no entries satisfy minimum_coverage")
    observed_rate = mc[selected] / cov[selected]
    labels = (observed_rate >= threshold).astype(np.int8)
    scores = beta_state_probability(
        probability[selected], concentration[selected], threshold
    )
    metrics: dict[str, float | int] = {
        "methylation_threshold": threshold,
        "minimum_coverage": minimum_coverage,
        "n_entries": int(selected.sum()),
        "mean_coverage": float(cov[selected].mean()),
    }
    metrics.update(_classification_metrics(labels, scores))
    return metrics, labels, scores, selected


def _continuous_metrics(observed_rate: np.ndarray, predicted_rate: np.ndarray) -> dict[str, float]:
    if observed_rate.size == 0:
        raise ValueError("empty metric subset")
    return {
        "mae": float(np.mean(np.abs(observed_rate - predicted_rate))),
        "rmse": float(np.sqrt(mean_squared_error(observed_rate, predicted_rate))),
        "pearson": _safe_corr("pearson", observed_rate, predicted_rate),
        "spearman": _safe_corr("spearman", observed_rate, predicted_rate),
        "r2": _safe_float(r2_score(observed_rate, predicted_rate))
        if np.std(observed_rate) > 0
        else float("nan"),
    }


def binary_calibration_curve(
    labels: np.ndarray,
    state_probability: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Return reliability-curve bins for a binary methylation-state target."""

    labels = np.asarray(labels, dtype=np.int8).ravel()
    state_probability = np.asarray(state_probability, dtype=float).ravel()
    if labels.size != state_probability.size or labels.size == 0:
        raise ValueError("calibration inputs are empty or misaligned")
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows: list[dict[str, float | int]] = []
    for index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        selected = (state_probability >= left) & (
            state_probability < right if right < 1.0 else state_probability <= right
        )
        if not np.any(selected):
            continue
        rows.append(
            {
                "calibration_bin": int(index),
                "lower": float(left),
                "upper": float(right),
                "n_entries": int(selected.sum()),
                "mean_predicted_probability": float(state_probability[selected].mean()),
                "observed_positive_fraction": float(labels[selected].mean()),
                "absolute_calibration_error": float(
                    abs(state_probability[selected].mean() - labels[selected].mean())
                ),
            }
        )
    return rows


def _summary_for_subset(
    *,
    observed_rate: np.ndarray,
    predicted_rate: np.ndarray,
    state_probability: np.ndarray,
    concentration: np.ndarray,
    cov: np.ndarray,
    subset_name: str,
    compute_interval_width: bool = True,
) -> dict[str, float | str]:
    result: dict[str, float | str] = {
        "stratum": subset_name,
        "n_entries": int(observed_rate.size),
        "mean_coverage": float(np.mean(cov)),
        "observed_zero_fraction": float(np.mean(observed_rate == 0.0)),
    }
    if compute_interval_width:
        alpha = np.clip(predicted_rate, 1e-6, 1 - 1e-6) * np.maximum(
            concentration, 1e-3
        )
        beta = (1.0 - np.clip(predicted_rate, 1e-6, 1 - 1e-6)) * np.maximum(
            concentration, 1e-3
        )
        result["mean_interval90_width"] = float(
            np.mean(
                beta_distribution.ppf(0.95, alpha, beta)
                - beta_distribution.ppf(0.05, alpha, beta)
            )
        )
    result.update(_continuous_metrics(observed_rate, predicted_rate))
    result.update(_classification_metrics(observed_rate > 0.0, state_probability))
    positive = observed_rate > 0.0
    if np.sum(positive) >= 2:
        result.update(
            {
                f"positive_only_{key}": value
                for key, value in _continuous_metrics(
                    observed_rate[positive], predicted_rate[positive]
                ).items()
            }
        )
    else:
        result.update(
            {f"positive_only_{key}": float("nan") for key in ("mae", "rmse", "pearson", "spearman", "r2")}
        )
    return result


def _group_metric_rows(
    *,
    rows: np.ndarray,
    columns: np.ndarray,
    observed_rate: np.ndarray,
    predicted_rate: np.ndarray,
    group_name: str,
) -> list[dict[str, float | str]]:
    """Vectorized continuous per-cell/per-region summaries.

    Region robustness needs median correlation/R2 and the fraction of regions
    with positive R2.  Binary metrics remain entry-level because calculating
    thousands of tiny region-specific confusion matrices is unstable and does
    not answer the requested robustness question.
    """

    values = rows if group_name == "cell" else columns
    unique_values, inverse = np.unique(values, return_inverse=True)
    n_groups = unique_values.size
    count = np.bincount(inverse, minlength=n_groups).astype(float)
    sum_observed = np.bincount(inverse, weights=observed_rate, minlength=n_groups)
    sum_predicted = np.bincount(inverse, weights=predicted_rate, minlength=n_groups)
    sum_observed_sq = np.bincount(
        inverse, weights=observed_rate**2, minlength=n_groups
    )
    sum_predicted_sq = np.bincount(
        inverse, weights=predicted_rate**2, minlength=n_groups
    )
    sum_cross = np.bincount(
        inverse, weights=observed_rate * predicted_rate, minlength=n_groups
    )
    sum_abs = np.bincount(
        inverse, weights=np.abs(observed_rate - predicted_rate), minlength=n_groups
    )
    sum_squared_error = np.bincount(
        inverse, weights=(observed_rate - predicted_rate) ** 2, minlength=n_groups
    )
    variance_observed = sum_observed_sq - sum_observed**2 / np.maximum(count, 1)
    variance_predicted = sum_predicted_sq - sum_predicted**2 / np.maximum(count, 1)
    covariance = sum_cross - sum_observed * sum_predicted / np.maximum(count, 1)
    denominator = np.sqrt(
        np.maximum(variance_observed, 0.0) * np.maximum(variance_predicted, 0.0)
    )
    pearson = np.divide(
        covariance,
        denominator,
        out=np.full(n_groups, np.nan),
        where=denominator > 0,
    )
    r2 = np.divide(
        sum_squared_error,
        variance_observed,
        out=np.full(n_groups, np.nan),
        where=variance_observed > 0,
    )
    r2 = 1.0 - r2
    mae = sum_abs / np.maximum(count, 1)
    rmse = np.sqrt(sum_squared_error / np.maximum(count, 1))
    per_group: list[dict[str, float | str]] = []
    for index, value in enumerate(unique_values):
        if count[index] < 2:
            continue
        per_group.append(
            {
                "group": group_name,
                "group_id": int(value),
                "stratum": str(int(value)),
                "n_entries": int(count[index]),
                "mae": float(mae[index]),
                "rmse": float(rmse[index]),
                "pearson": float(pearson[index]),
                "r2": float(r2[index]),
            }
        )
    if not per_group:
        return []
    numeric_keys = ["n_entries", "mae", "rmse", "pearson", "r2"]
    aggregate: dict[str, float | str] = {
        "group": group_name,
        "group_id": "macro",
        "stratum": "macro",
        "n_groups": len(per_group),
    }
    for key in numeric_keys:
        values = np.asarray([row[key] for row in per_group], dtype=float)
        finite = values[np.isfinite(values)]
        aggregate[f"{key}_mean"] = float(np.mean(finite)) if finite.size else float("nan")
        aggregate[f"{key}_median"] = float(np.median(finite)) if finite.size else float("nan")
    r2 = np.asarray([row.get("r2", np.nan) for row in per_group], dtype=float)
    pearson = np.asarray([row.get("pearson", np.nan) for row in per_group], dtype=float)
    aggregate["fraction_r2_positive"] = float(np.mean(r2[np.isfinite(r2)] > 0)) if np.isfinite(r2).any() else float("nan")
    aggregate["fraction_pearson_gt_03"] = float(np.mean(pearson[np.isfinite(pearson)] > 0.3)) if np.isfinite(pearson).any() else float("nan")
    aggregate["fraction_pearson_gt_05"] = float(np.mean(pearson[np.isfinite(pearson)] > 0.5)) if np.isfinite(pearson).any() else float("nan")
    return per_group + [aggregate]


def evaluate_prediction_arrays(
    *,
    rows: np.ndarray,
    columns: np.ndarray,
    mc: np.ndarray,
    cov: np.ndarray,
    probability: np.ndarray,
    concentration: np.ndarray,
    support_bin: np.ndarray | None = None,
) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
    """Return entry/stratum summaries and cell/region summaries.

    The first list contains overall and fixed-coverage strata.  The second
    contains cell-wise and region-wise metrics plus their macro summaries.
    """

    arrays = [np.asarray(value).ravel() for value in (rows, columns, mc, cov, probability, concentration)]
    if len({array.size for array in arrays}) != 1 or arrays[0].size == 0:
        raise ValueError("prediction arrays are empty or misaligned")
    rows, columns, mc, cov, probability, concentration = arrays
    if np.any(cov <= 0) or np.any(mc < 0) or np.any(mc > cov):
        raise ValueError("held-out counts are invalid")
    observed_rate = mc.astype(float) / cov.astype(float)
    predicted_rate = np.clip(probability.astype(float), 1e-6, 1.0 - 1e-6)
    state_probability = beta_binomial_positive_probability(
        predicted_rate, concentration, cov
    )
    strata = [("overall", np.ones(cov.size, dtype=bool))]
    coverage_labels = fixed_coverage_bin(cov)
    for label in ("1", "2-3", "4-5", "6+"):
        strata.append((f"coverage_{label}", coverage_labels == label))
    if support_bin is not None:
        support_bin = np.asarray(support_bin).ravel()
        if support_bin.size != cov.size:
            raise ValueError("support_bin is misaligned")
        for value in np.unique(support_bin):
            strata.append((f"support_q{int(value)}", support_bin == value))
    positive = observed_rate > 0.0
    strata.append(("observed_positive", positive))
    entry_rows: list[dict[str, float | str]] = []
    for name, selected in strata:
        if np.sum(selected) < 2:
            continue
        entry_rows.append(
            _summary_for_subset(
                observed_rate=observed_rate[selected],
                predicted_rate=predicted_rate[selected],
                state_probability=state_probability[selected],
                concentration=concentration[selected],
                cov=cov[selected],
                subset_name=name,
                compute_interval_width=name == "overall",
            )
        )
    grouped = _group_metric_rows(
        rows=rows.astype(np.int64),
        columns=columns.astype(np.int64),
        observed_rate=observed_rate,
        predicted_rate=predicted_rate,
        group_name="cell",
    ) + _group_metric_rows(
        rows=rows.astype(np.int64),
        columns=columns.astype(np.int64),
        observed_rate=observed_rate,
        predicted_rate=predicted_rate,
        group_name="region",
    )
    return entry_rows, grouped


def evaluate_point_prediction_arrays(
    *,
    rows: np.ndarray,
    columns: np.ndarray,
    mc: np.ndarray,
    cov: np.ndarray,
    predicted_rate: np.ndarray,
    support_bin: np.ndarray | None = None,
) -> tuple[
    list[dict[str, float | str]],
    list[dict[str, float | str]],
    list[dict[str, float | int]],
]:
    """Evaluate a point-regression baseline without inventing uncertainty.

    Continuous metrics use the supplied methylation-rate estimate.  The
    binary detection score is its Binomial ``P(mC>0 | coverage)``.  No
    interval-width or Beta-binomial calibration quantities are reported.
    """

    arrays = [
        np.asarray(value).ravel()
        for value in (rows, columns, mc, cov, predicted_rate)
    ]
    if len({array.size for array in arrays}) != 1 or arrays[0].size == 0:
        raise ValueError("point prediction arrays are empty or misaligned")
    rows, columns, mc, cov, predicted_rate = arrays
    if np.any(cov <= 0) or np.any(mc < 0) or np.any(mc > cov):
        raise ValueError("held-out counts are invalid")
    observed_rate = mc.astype(float) / cov.astype(float)
    predicted_rate = np.clip(predicted_rate.astype(float), 1e-8, 1.0 - 1e-8)
    state_probability = binomial_positive_probability(predicted_rate, cov)
    strata = [("overall", np.ones(cov.size, dtype=bool))]
    coverage_labels = fixed_coverage_bin(cov)
    for label in ("1", "2-3", "4-5", "6+"):
        strata.append((f"coverage_{label}", coverage_labels == label))
    if support_bin is not None:
        support_bin = np.asarray(support_bin).ravel()
        if support_bin.size != cov.size:
            raise ValueError("support_bin is misaligned")
        for value in np.unique(support_bin):
            strata.append((f"support_q{int(value)}", support_bin == value))
    strata.append(("observed_positive", observed_rate > 0.0))
    entry_rows: list[dict[str, float | str]] = []
    dummy_concentration = np.ones(cov.size, dtype=float)
    for name, selected in strata:
        if np.sum(selected) < 2:
            continue
        entry_rows.append(
            _summary_for_subset(
                observed_rate=observed_rate[selected],
                predicted_rate=predicted_rate[selected],
                state_probability=state_probability[selected],
                concentration=dummy_concentration[selected],
                cov=cov[selected],
                subset_name=name,
                compute_interval_width=False,
            )
        )
    grouped = _group_metric_rows(
        rows=rows.astype(np.int64),
        columns=columns.astype(np.int64),
        observed_rate=observed_rate,
        predicted_rate=predicted_rate,
        group_name="cell",
    ) + _group_metric_rows(
        rows=rows.astype(np.int64),
        columns=columns.astype(np.int64),
        observed_rate=observed_rate,
        predicted_rate=predicted_rate,
        group_name="region",
    )
    calibration = binary_calibration_curve(
        observed_rate > 0.0, state_probability
    )
    return entry_rows, grouped, calibration
