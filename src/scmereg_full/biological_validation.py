from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats


_GTF_ATTRIBUTE = re.compile(r'(\S+) "([^"]+)"')


def parse_gtf_gene_annotations(path: Path) -> pd.DataFrame:
    """Read exact gene identifiers and symbols from a GTF gene table."""

    source = Path(path)
    opener = gzip.open if source.suffix == ".gz" else open
    rows = []
    with opener(source, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attributes = dict(_GTF_ATTRIBUTE.findall(fields[8]))
            rows.append(
                {
                    "gene_id": attributes.get("gene_id"),
                    "gene_name": attributes.get("gene_name"),
                    "gene_type": attributes.get(
                        "gene_type", attributes.get("gene_biotype")
                    ),
                    "chrom": fields[0],
                    "start": int(fields[3]) - 1,
                    "end": int(fields[4]),
                    "strand": fields[6],
                }
            )
    genes = pd.DataFrame(rows)
    if genes.empty:
        raise ValueError("GTF contains no gene records")
    if genes["gene_id"].isna().any() or genes["gene_name"].isna().any():
        raise ValueError("GTF gene records require gene_id and gene_name")
    if genes["gene_id"].duplicated().any():
        raise ValueError("GTF gene_id values must be unique")
    return genes


def annotate_regulatory_links(
    links: pd.DataFrame,
    genes: pd.DataFrame,
) -> pd.DataFrame:
    """Fill gene symbols using complete, exact GTF gene-ID matching."""

    if "gene_id" not in links or "gene_name" not in links:
        raise ValueError("links require gene_id and gene_name columns")
    required_gene_columns = {
        "gene_id",
        "gene_name",
        "gene_type",
        "chrom",
        "start",
        "end",
        "strand",
    }
    missing = required_gene_columns.difference(genes.columns)
    if missing:
        raise ValueError(
            "gene annotation missing columns: {}".format(sorted(missing))
        )
    if genes["gene_id"].duplicated().any():
        raise ValueError("gene annotation IDs must be unique")

    result = links.copy()
    result.insert(
        result.columns.get_loc("gene_name") + 1,
        "gene_name_original",
        result["gene_name"],
    )
    result = result.drop(columns=["gene_name"]).merge(
        genes[list(required_gene_columns)],
        on="gene_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if result["gene_name"].isna().any():
        missing_count = int(result["gene_name"].isna().sum())
        raise ValueError(
            "complete exact GTF mapping failed for {} links".format(
                missing_count
            )
        )
    result["gene_annotation_status"] = "exact_gtf_gene_id"

    preferred = []
    for column in links.columns:
        if column == "gene_name":
            preferred.extend(["gene_name", "gene_name_original"])
        else:
            preferred.append(column)
    additions = [
        "gene_type",
        "chrom",
        "start",
        "end",
        "strand",
        "gene_annotation_status",
    ]
    return result[preferred + additions]


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment with missing-value preservation."""

    values = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    finite_values = values[finite]
    if len(finite_values) == 0:
        return adjusted
    if np.any((finite_values < 0) | (finite_values > 1)):
        raise ValueError("p-values must be between zero and one")
    order = np.argsort(finite_values)
    ranked = finite_values[order]
    n = len(ranked)
    corrected = ranked * n / np.arange(1, n + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    corrected = np.minimum(corrected, 1.0)
    restored = np.empty(n, dtype=np.float64)
    restored[order] = corrected
    adjusted[finite] = restored
    return adjusted


def beta_binomial_stratified_score(
    methylated: np.ndarray,
    coverage: np.ndarray,
    target: Sequence[bool],
    strata: Sequence[object],
    maximum_overdispersion: float = 0.99,
) -> dict[str, object]:
    """Coverage-aware beta-binomial quasi-score with fixed strata.

    The null methylation mean is estimated separately in every stratum. A
    method-of-moments beta-binomial overdispersion is then estimated per
    feature, and the target indicator is tested after its weighted stratum
    means have been removed. This is a scalable score test for many regional
    methylation features; it does not compare strata against one another.
    """

    mc = np.asarray(methylated, dtype=np.float64)
    cov = np.asarray(coverage, dtype=np.float64)
    if mc.ndim == 1:
        mc = mc[:, None]
    if cov.ndim == 1:
        cov = cov[:, None]
    if mc.ndim != 2 or cov.ndim != 2 or mc.shape != cov.shape:
        raise ValueError(
            "methylated and coverage must be aligned two-dimensional arrays"
        )
    target_mask = np.asarray(target, dtype=bool)
    stratum_values = np.asarray(strata).astype(str)
    if len(target_mask) != mc.shape[0] or len(stratum_values) != mc.shape[0]:
        raise ValueError("target and strata must align with matrix rows")
    if not np.isfinite(mc).all() or not np.isfinite(cov).all():
        raise ValueError("methylated and coverage values must be finite")
    if np.any(mc < 0) or np.any(cov < 0) or np.any(mc > cov):
        raise ValueError("methylated counts must satisfy 0 <= mC <= coverage")
    if not 0 <= maximum_overdispersion < 1:
        raise ValueError("maximum_overdispersion must be in [0, 1)")

    stratum_names = sorted(np.unique(stratum_values).tolist())
    if len(stratum_names) < 2:
        raise ValueError("at least two strata are required")
    n_features = mc.shape[1]
    null_mean = np.zeros_like(cov, dtype=np.float64)
    delta_by_stratum = np.full(
        (len(stratum_names), n_features),
        np.nan,
        dtype=np.float64,
    )
    target_covered_by_stratum = np.zeros(
        (len(stratum_names), n_features),
        dtype=np.int64,
    )
    reference_covered_by_stratum = np.zeros_like(
        target_covered_by_stratum
    )
    target_coverage_by_stratum = np.zeros(
        (len(stratum_names), n_features),
        dtype=np.float64,
    )
    reference_coverage_by_stratum = np.zeros_like(
        target_coverage_by_stratum
    )

    for index, stratum in enumerate(stratum_names):
        in_stratum = stratum_values == stratum
        stratum_mc = mc[in_stratum].sum(axis=0)
        stratum_cov = cov[in_stratum].sum(axis=0)
        probability = (stratum_mc + 0.5) / (stratum_cov + 1.0)
        null_mean[in_stratum] = probability

        stratum_target = in_stratum & target_mask
        stratum_reference = in_stratum & ~target_mask
        target_mc = mc[stratum_target].sum(axis=0)
        target_cov = cov[stratum_target].sum(axis=0)
        reference_mc = mc[stratum_reference].sum(axis=0)
        reference_cov = cov[stratum_reference].sum(axis=0)
        target_rate = np.divide(
            target_mc,
            target_cov,
            out=np.full(n_features, np.nan),
            where=target_cov > 0,
        )
        reference_rate = np.divide(
            reference_mc,
            reference_cov,
            out=np.full(n_features, np.nan),
            where=reference_cov > 0,
        )
        delta_by_stratum[index] = target_rate - reference_rate
        target_covered_by_stratum[index] = (
            cov[stratum_target] > 0
        ).sum(axis=0)
        reference_covered_by_stratum[index] = (
            cov[stratum_reference] > 0
        ).sum(axis=0)
        target_coverage_by_stratum[index] = target_cov
        reference_coverage_by_stratum[index] = reference_cov

    covered = cov > 0
    base_variance = cov * null_mean * (1.0 - null_mean)
    residual = mc - cov * null_mean
    pearson_terms = np.divide(
        residual**2,
        base_variance,
        out=np.zeros_like(residual),
        where=covered & (base_variance > 0),
    )
    pearson_sum = pearson_terms.sum(axis=0)
    n_observed = covered.sum(axis=0)
    overdispersion_denominator = np.maximum(cov - 1.0, 0.0).sum(axis=0)
    overdispersion = np.divide(
        pearson_sum - n_observed,
        overdispersion_denominator,
        out=np.zeros(n_features, dtype=np.float64),
        where=overdispersion_denominator > 0,
    )
    overdispersion = np.clip(
        overdispersion,
        0.0,
        maximum_overdispersion,
    )

    variance_inflation = 1.0 + np.maximum(cov - 1.0, 0.0) * overdispersion
    score_residual = np.divide(
        residual,
        variance_inflation,
        out=np.zeros_like(residual),
        where=covered,
    )
    information_weight = np.divide(
        base_variance,
        variance_inflation,
        out=np.zeros_like(base_variance),
        where=covered,
    )
    score = np.zeros(n_features, dtype=np.float64)
    information = np.zeros(n_features, dtype=np.float64)
    for stratum in stratum_names:
        in_stratum = stratum_values == stratum
        stratum_target = in_stratum & target_mask
        total_weight = information_weight[in_stratum].sum(axis=0)
        target_weight = information_weight[stratum_target].sum(axis=0)
        reference_weight = total_weight - target_weight
        target_fraction = np.divide(
            target_weight,
            total_weight,
            out=np.zeros(n_features, dtype=np.float64),
            where=total_weight > 0,
        )
        score += (
            score_residual[stratum_target].sum(axis=0)
            - target_fraction * score_residual[in_stratum].sum(axis=0)
        )
        information += np.divide(
            target_weight * reference_weight,
            total_weight,
            out=np.zeros(n_features, dtype=np.float64),
            where=total_weight > 0,
        )

    z_score = np.divide(
        score,
        np.sqrt(information),
        out=np.full(n_features, np.nan),
        where=information > 0,
    )
    p_value = np.full(n_features, np.nan, dtype=np.float64)
    finite_z = np.isfinite(z_score)
    p_value[finite_z] = 2.0 * stats.norm.sf(np.abs(z_score[finite_z]))
    finite_delta_count = np.isfinite(delta_by_stratum).sum(axis=0)
    balanced_delta = np.divide(
        np.nansum(delta_by_stratum, axis=0),
        finite_delta_count,
        out=np.full(n_features, np.nan),
        where=finite_delta_count > 0,
    )
    finite_deltas = np.isfinite(delta_by_stratum).all(axis=0)
    signs = np.sign(delta_by_stratum)
    donor_direction_concordant = finite_deltas & np.all(
        signs == signs[0],
        axis=0,
    )

    return {
        "strata": stratum_names,
        "z_score": z_score,
        "p_value": p_value,
        "overdispersion": overdispersion,
        "balanced_delta": balanced_delta,
        "delta_by_stratum": delta_by_stratum,
        "donor_direction_concordant": donor_direction_concordant,
        "target_covered_by_stratum": target_covered_by_stratum,
        "reference_covered_by_stratum": reference_covered_by_stratum,
        "target_coverage_by_stratum": target_coverage_by_stratum,
        "reference_coverage_by_stratum": reference_coverage_by_stratum,
    }


def beta_binomial_stratified_scores_by_group(
    methylated: np.ndarray,
    coverage: np.ndarray,
    groups: Sequence[object],
    strata: Sequence[object],
    maximum_overdispersion: float = 0.99,
) -> dict[str, object]:
    """Test every named group against the rest with one shared null fit.

    This is algebraically equivalent to repeated
    :func:`beta_binomial_stratified_score` calls, but group-level sufficient
    statistics are obtained by matrix multiplication. It is intended for
    genome-scale cell-type DMR screens in bounded feature batches.
    """

    mc = np.asarray(methylated, dtype=np.float64)
    cov = np.asarray(coverage, dtype=np.float64)
    if mc.ndim == 1:
        mc = mc[:, None]
    if cov.ndim == 1:
        cov = cov[:, None]
    if mc.ndim != 2 or cov.ndim != 2 or mc.shape != cov.shape:
        raise ValueError(
            "methylated and coverage must be aligned two-dimensional arrays"
        )
    group_values = np.asarray(groups).astype(str)
    stratum_values = np.asarray(strata).astype(str)
    if len(group_values) != mc.shape[0] or len(stratum_values) != mc.shape[0]:
        raise ValueError("groups and strata must align with matrix rows")
    if not np.isfinite(mc).all() or not np.isfinite(cov).all():
        raise ValueError("methylated and coverage values must be finite")
    if np.any(mc < 0) or np.any(cov < 0) or np.any(mc > cov):
        raise ValueError("methylated counts must satisfy 0 <= mC <= coverage")
    if not 0 <= maximum_overdispersion < 1:
        raise ValueError("maximum_overdispersion must be in [0, 1)")

    group_names = sorted(np.unique(group_values).tolist())
    stratum_names = sorted(np.unique(stratum_values).tolist())
    if len(group_names) < 2:
        raise ValueError("at least two groups are required")
    if len(stratum_names) < 2:
        raise ValueError("at least two strata are required")
    n_groups = len(group_names)
    n_strata = len(stratum_names)
    n_features = mc.shape[1]

    null_mean = np.zeros_like(cov, dtype=np.float64)
    for stratum in stratum_names:
        in_stratum = stratum_values == stratum
        probability = (
            mc[in_stratum].sum(axis=0) + 0.5
        ) / (cov[in_stratum].sum(axis=0) + 1.0)
        null_mean[in_stratum] = probability

    covered = cov > 0
    base_variance = cov * null_mean * (1.0 - null_mean)
    residual = mc - cov * null_mean
    pearson_terms = np.divide(
        residual**2,
        base_variance,
        out=np.zeros_like(residual),
        where=covered & (base_variance > 0),
    )
    overdispersion_denominator = np.maximum(cov - 1.0, 0.0).sum(axis=0)
    overdispersion = np.divide(
        pearson_terms.sum(axis=0) - covered.sum(axis=0),
        overdispersion_denominator,
        out=np.zeros(n_features, dtype=np.float64),
        where=overdispersion_denominator > 0,
    )
    overdispersion = np.clip(
        overdispersion,
        0.0,
        maximum_overdispersion,
    )
    variance_inflation = 1.0 + np.maximum(cov - 1.0, 0.0) * overdispersion
    score_residual = np.divide(
        residual,
        variance_inflation,
        out=np.zeros_like(residual),
        where=covered,
    )
    information_weight = np.divide(
        base_variance,
        variance_inflation,
        out=np.zeros_like(base_variance),
        where=covered,
    )

    score = np.zeros((n_groups, n_features), dtype=np.float64)
    information = np.zeros_like(score)
    delta_by_stratum = np.full(
        (n_strata, n_groups, n_features),
        np.nan,
        dtype=np.float64,
    )
    target_covered_by_stratum = np.zeros(
        (n_strata, n_groups, n_features),
        dtype=np.int64,
    )
    reference_covered_by_stratum = np.zeros_like(
        target_covered_by_stratum
    )
    target_coverage_by_stratum = np.zeros(
        (n_strata, n_groups, n_features),
        dtype=np.float64,
    )
    reference_coverage_by_stratum = np.zeros_like(
        target_coverage_by_stratum
    )
    target_cells_by_stratum = np.zeros(
        (n_strata, n_groups),
        dtype=np.int64,
    )
    reference_cells_by_stratum = np.zeros_like(target_cells_by_stratum)

    group_name_array = np.asarray(group_names)
    for stratum_index, stratum in enumerate(stratum_names):
        in_stratum = stratum_values == stratum
        stratum_groups = group_values[in_stratum]
        membership = (
            stratum_groups[:, None] == group_name_array[None, :]
        ).astype(np.float64)
        stratum_mc = mc[in_stratum]
        stratum_cov = cov[in_stratum]
        stratum_covered = covered[in_stratum].astype(np.float64)
        target_mc = membership.T @ stratum_mc
        target_cov = membership.T @ stratum_cov
        target_covered = membership.T @ stratum_covered
        total_mc = stratum_mc.sum(axis=0)
        total_cov = stratum_cov.sum(axis=0)
        total_covered = stratum_covered.sum(axis=0)
        reference_mc = total_mc[None, :] - target_mc
        reference_cov = total_cov[None, :] - target_cov
        reference_covered = total_covered[None, :] - target_covered
        target_rate = np.divide(
            target_mc,
            target_cov,
            out=np.full_like(target_mc, np.nan),
            where=target_cov > 0,
        )
        reference_rate = np.divide(
            reference_mc,
            reference_cov,
            out=np.full_like(reference_mc, np.nan),
            where=reference_cov > 0,
        )
        delta_by_stratum[stratum_index] = target_rate - reference_rate
        target_covered_by_stratum[stratum_index] = target_covered.astype(
            np.int64
        )
        reference_covered_by_stratum[stratum_index] = (
            reference_covered.astype(np.int64)
        )
        target_coverage_by_stratum[stratum_index] = target_cov
        reference_coverage_by_stratum[stratum_index] = reference_cov
        target_cells_by_stratum[stratum_index] = membership.sum(
            axis=0
        ).astype(np.int64)
        reference_cells_by_stratum[stratum_index] = (
            len(stratum_groups) - target_cells_by_stratum[stratum_index]
        )

        stratum_score = score_residual[in_stratum]
        stratum_information = information_weight[in_stratum]
        target_score = membership.T @ stratum_score
        total_score = stratum_score.sum(axis=0)
        target_weight = membership.T @ stratum_information
        total_weight = stratum_information.sum(axis=0)
        reference_weight = total_weight[None, :] - target_weight
        target_fraction = np.divide(
            target_weight,
            total_weight[None, :],
            out=np.zeros_like(target_weight),
            where=total_weight[None, :] > 0,
        )
        score += target_score - target_fraction * total_score[None, :]
        information += np.divide(
            target_weight * reference_weight,
            total_weight[None, :],
            out=np.zeros_like(target_weight),
            where=total_weight[None, :] > 0,
        )

    z_score = np.divide(
        score,
        np.sqrt(information),
        out=np.full_like(score, np.nan),
        where=information > 0,
    )
    p_value = np.full_like(z_score, np.nan)
    finite_z = np.isfinite(z_score)
    p_value[finite_z] = 2.0 * stats.norm.sf(np.abs(z_score[finite_z]))
    finite_delta_count = np.isfinite(delta_by_stratum).sum(axis=0)
    balanced_delta = np.divide(
        np.nansum(delta_by_stratum, axis=0),
        finite_delta_count,
        out=np.full((n_groups, n_features), np.nan),
        where=finite_delta_count > 0,
    )
    finite_deltas = np.isfinite(delta_by_stratum).all(axis=0)
    signs = np.sign(delta_by_stratum)
    donor_direction_concordant = finite_deltas & np.all(
        signs == signs[0],
        axis=0,
    )

    return {
        "groups": group_names,
        "strata": stratum_names,
        "z_score": z_score,
        "p_value": p_value,
        "overdispersion": overdispersion,
        "balanced_delta": balanced_delta,
        "delta_by_stratum": delta_by_stratum,
        "donor_direction_concordant": donor_direction_concordant,
        "target_covered_by_stratum": target_covered_by_stratum,
        "reference_covered_by_stratum": reference_covered_by_stratum,
        "target_coverage_by_stratum": target_coverage_by_stratum,
        "reference_coverage_by_stratum": reference_coverage_by_stratum,
        "target_cells_by_stratum": target_cells_by_stratum,
        "reference_cells_by_stratum": reference_cells_by_stratum,
    }


def classify_donor_consistent_markers(
    donor_table: pd.DataFrame,
    donors: Sequence[str],
    minimum_cells: int,
    minimum_log2_fold_change: float,
    minimum_detection_difference: float,
    maximum_fdr: float,
) -> pd.DataFrame:
    """Require every donor to independently support a cell-type marker."""

    required = {
        "gene_id",
        "major_label",
        "donor",
        "n_cells_in",
        "log2_fold_change",
        "detection_fraction_difference",
        "fdr_within_label_donor",
    }
    missing = required.difference(donor_table.columns)
    if missing:
        raise ValueError(
            "marker table missing columns: {}".format(sorted(missing))
        )
    donor_names = [str(value) for value in donors]
    if len(donor_names) < 2 or len(set(donor_names)) != len(donor_names):
        raise ValueError("donors must contain at least two unique values")
    key_columns = ["gene_id", "major_label", "donor"]
    if donor_table.duplicated(key_columns).any():
        raise ValueError("marker table keys must be unique")

    expected = set(donor_names)
    selected = donor_table[
        donor_table["donor"].astype(str).isin(expected)
    ].copy()
    selected["donor"] = selected["donor"].astype(str)
    selected["_supported_in_donor"] = (
        selected["n_cells_in"].ge(minimum_cells)
        & selected["log2_fold_change"].ge(minimum_log2_fold_change)
        & selected["detection_fraction_difference"].ge(
            minimum_detection_difference
        )
        & selected["fdr_within_label_donor"].le(maximum_fdr)
    )
    keys = ["gene_id", "major_label"]
    grouped = selected.groupby(keys, sort=False, observed=True)
    summary = grouped.agg(
        n_donors_observed=("donor", "nunique"),
        minimum_n_cells_in=("n_cells_in", "min"),
        minimum_log2_fold_change=("log2_fold_change", "min"),
        minimum_detection_fraction_difference=(
            "detection_fraction_difference",
            "min",
        ),
        maximum_fdr=("fdr_within_label_donor", "max"),
        all_observed_donors_supported=("_supported_in_donor", "all"),
    ).reset_index()
    summary["donor_consistent_marker"] = (
        summary["n_donors_observed"].eq(len(donor_names))
        & summary["all_observed_donors_supported"]
    )
    summary = summary.drop(columns=["all_observed_donors_supported"])

    metrics = [
        "n_cells_in",
        "log2_fold_change",
        "detection_fraction_difference",
        "fdr_within_label_donor",
    ]
    wide = selected.pivot(
        index=keys,
        columns="donor",
        values=metrics,
    )
    wide.columns = [
        "{}_{}".format(metric, donor)
        for metric, donor in wide.columns.to_flat_index()
    ]
    return summary.merge(
        wide.reset_index(),
        on=keys,
        how="left",
        validate="one_to_one",
    )


def prepare_mannwhitney_ranks(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute column-wise ranks and tie terms for repeated group tests."""

    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("values must be a two-dimensional matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("values must be finite")
    ranks = stats.rankdata(matrix, axis=0, method="average")
    tie_terms = np.empty(matrix.shape[1], dtype=np.float64)
    for column in range(matrix.shape[1]):
        _, counts = np.unique(matrix[:, column], return_counts=True)
        counts = counts.astype(np.float64)
        tie_terms[column] = np.sum(counts**3 - counts)
    return ranks, tie_terms


def mannwhitney_greater_from_ranks(
    values: np.ndarray,
    group: Sequence[bool],
    ranks: np.ndarray | None = None,
    tie_terms: np.ndarray | None = None,
) -> np.ndarray:
    """One-sided asymptotic Mann-Whitney p-values for all matrix columns."""

    matrix = np.asarray(values)
    if matrix.ndim != 2:
        raise ValueError("values must be a two-dimensional matrix")
    group_mask = np.asarray(group, dtype=bool)
    if len(group_mask) != matrix.shape[0]:
        raise ValueError("group mask must match matrix rows")
    n_in = int(group_mask.sum())
    n_out = int((~group_mask).sum())
    if n_in == 0 or n_out == 0:
        return np.full(matrix.shape[1], np.nan)
    if ranks is None or tie_terms is None:
        ranks, tie_terms = prepare_mannwhitney_ranks(matrix)
    ranks = np.asarray(ranks, dtype=np.float64)
    tie_terms = np.asarray(tie_terms, dtype=np.float64)
    if ranks.shape != matrix.shape or tie_terms.shape != (matrix.shape[1],):
        raise ValueError("precomputed ranks or tie terms have invalid shape")

    u_statistic = (
        ranks[group_mask].sum(axis=0) - n_in * (n_in + 1) / 2.0
    )
    mean = n_in * n_out / 2.0
    n_total = n_in + n_out
    variance = n_in * n_out / 12.0 * (
        (n_total + 1.0)
        - tie_terms / (n_total * (n_total - 1.0))
    )
    standard_deviation = np.sqrt(np.maximum(variance, 0.0))
    z_score = np.full(matrix.shape[1], np.nan)
    nonzero = standard_deviation > 0
    z_score[nonzero] = (
        u_statistic[nonzero] - mean - 0.5
    ) / standard_deviation[nonzero]
    return stats.norm.sf(z_score)


def mannwhitney_two_sided_from_ranks(
    values: np.ndarray,
    group: Sequence[bool],
    ranks: np.ndarray | None = None,
    tie_terms: np.ndarray | None = None,
) -> np.ndarray:
    """Two-sided asymptotic Mann-Whitney p-values for all matrix columns."""

    matrix = np.asarray(values)
    if matrix.ndim != 2:
        raise ValueError("values must be a two-dimensional matrix")
    group_mask = np.asarray(group, dtype=bool)
    if len(group_mask) != matrix.shape[0]:
        raise ValueError("group mask must match matrix rows")
    n_in = int(group_mask.sum())
    n_out = int((~group_mask).sum())
    if n_in == 0 or n_out == 0:
        return np.full(matrix.shape[1], np.nan)
    if ranks is None or tie_terms is None:
        ranks, tie_terms = prepare_mannwhitney_ranks(matrix)
    ranks = np.asarray(ranks, dtype=np.float64)
    tie_terms = np.asarray(tie_terms, dtype=np.float64)
    if ranks.shape != matrix.shape or tie_terms.shape != (matrix.shape[1],):
        raise ValueError("precomputed ranks or tie terms have invalid shape")

    u_statistic = (
        ranks[group_mask].sum(axis=0) - n_in * (n_in + 1) / 2.0
    )
    mean = n_in * n_out / 2.0
    n_total = n_in + n_out
    variance = n_in * n_out / 12.0 * (
        (n_total + 1.0)
        - tie_terms / (n_total * (n_total - 1.0))
    )
    standard_deviation = np.sqrt(np.maximum(variance, 0.0))
    z_score = np.full(matrix.shape[1], np.nan)
    nonzero = standard_deviation > 0
    z_score[nonzero] = (
        np.maximum(
            np.abs(u_statistic[nonzero] - mean) - 0.5,
            0.0,
        )
        / standard_deviation[nonzero]
    )
    p_value = np.full(matrix.shape[1], np.nan)
    p_value[nonzero] = np.minimum(
        2.0 * stats.norm.sf(z_score[nonzero]),
        1.0,
    )
    return p_value


def classify_regulatory_direction(
    delta_methylation: float,
    rna_log2_fold_change: float,
    correlation_rho: float,
    methylation_supported: bool,
    rna_supported: bool,
    correlation_supported: bool,
    methylation_eligible: bool,
    rna_eligible: bool,
) -> tuple[str, str]:
    """Classify methylation/RNA sign patterns without making causal claims."""

    if not methylation_eligible:
        return "not_evaluable", "coverage_limited"
    if not rna_eligible:
        return "not_evaluable", "rna_limited"

    pattern = "no_joint_change"
    if methylation_supported and rna_supported:
        if delta_methylation < 0 and rna_log2_fold_change > 0:
            pattern = "hypo_up"
        elif delta_methylation > 0 and rna_log2_fold_change < 0:
            pattern = "hyper_down"
        elif delta_methylation > 0 and rna_log2_fold_change > 0:
            pattern = "hyper_up"
        elif delta_methylation < 0 and rna_log2_fold_change < 0:
            pattern = "hypo_down"
        else:
            pattern = "zero_effect_boundary"

    if methylation_supported and rna_supported:
        if not correlation_supported:
            return pattern, "dm_de_no_correlation"
        inverse_change = delta_methylation * rna_log2_fold_change < 0
        concordant_change = delta_methylation * rna_log2_fold_change > 0
        if inverse_change and correlation_rho < 0:
            return pattern, "inverse_supported"
        if concordant_change and correlation_rho > 0:
            return pattern, "concordant_supported"
        return pattern, "direction_conflict"
    if methylation_supported:
        return "methylation_change_only", "dm_only"
    if rna_supported:
        return "rna_change_only", "de_only"
    if correlation_supported:
        return "correlation_without_group_change", "correlation_only"
    return "no_supported_change", "no_supported_evidence"


def stratified_motif_enrichment(
    target: Sequence[bool],
    motif_hits: np.ndarray,
    strata: Sequence[object],
) -> dict[str, np.ndarray]:
    """One-sided Mantel-Haenszel motif enrichment across matched strata."""

    target_mask = np.asarray(target, dtype=bool)
    hits = np.asarray(motif_hits, dtype=bool)
    stratum_values = np.asarray(strata).astype(str)
    if hits.ndim == 1:
        hits = hits[:, None]
    if hits.ndim != 2:
        raise ValueError("motif_hits must be a two-dimensional matrix")
    if len(target_mask) != hits.shape[0] or len(stratum_values) != hits.shape[0]:
        raise ValueError("target, motif_hits and strata must align")
    if target_mask.sum() == 0 or (~target_mask).sum() == 0:
        raise ValueError("target and background must both be non-empty")

    n_motifs = hits.shape[1]
    score = np.zeros(n_motifs, dtype=np.float64)
    variance = np.zeros(n_motifs, dtype=np.float64)
    odds_numerator = np.zeros(n_motifs, dtype=np.float64)
    odds_denominator = np.zeros(n_motifs, dtype=np.float64)
    informative_strata = np.zeros(n_motifs, dtype=np.int64)
    for stratum in sorted(np.unique(stratum_values).tolist()):
        in_stratum = stratum_values == stratum
        target_in_stratum = in_stratum & target_mask
        background_in_stratum = in_stratum & ~target_mask
        n_target = int(target_in_stratum.sum())
        n_background = int(background_in_stratum.sum())
        n_total = n_target + n_background
        if n_target == 0 or n_background == 0 or n_total <= 1:
            continue
        target_hits = hits[target_in_stratum].sum(axis=0).astype(np.float64)
        background_hits = hits[background_in_stratum].sum(
            axis=0
        ).astype(np.float64)
        total_hits = target_hits + background_hits
        expected = n_target * total_hits / n_total
        stratum_variance = (
            n_target
            * n_background
            * total_hits
            * (n_total - total_hits)
            / (n_total**2 * (n_total - 1.0))
        )
        score += target_hits - expected
        variance += stratum_variance
        target_non_hits = n_target - target_hits
        background_non_hits = n_background - background_hits
        odds_numerator += target_hits * background_non_hits / n_total
        odds_denominator += target_non_hits * background_hits / n_total
        informative_strata += stratum_variance > 0

    z_score = np.divide(
        score,
        np.sqrt(variance),
        out=np.full(n_motifs, np.nan),
        where=variance > 0,
    )
    p_value = np.full(n_motifs, np.nan)
    finite = np.isfinite(z_score)
    p_value[finite] = stats.norm.sf(z_score[finite])
    odds_ratio = np.divide(
        odds_numerator,
        odds_denominator,
        out=np.full(n_motifs, np.nan),
        where=odds_denominator > 0,
    )
    odds_ratio[(odds_denominator == 0) & (odds_numerator > 0)] = np.inf
    return {
        "mantel_haenszel_odds_ratio": odds_ratio,
        "z_score": z_score,
        "enrichment_p_value": p_value,
        "n_informative_strata": informative_strata,
    }


def partial_spearman(
    x: Sequence[float],
    y: Sequence[float],
    groups: Sequence[object],
) -> tuple[float, float, int]:
    """Spearman correlation after residualizing ranks on group indicators."""

    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    group_values = np.asarray(groups).astype(str)
    if not (len(x_values) == len(y_values) == len(group_values)):
        raise ValueError("x, y and groups must align")
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[valid]
    y_values = y_values[valid]
    group_values = group_values[valid]
    n = len(x_values)
    unique_groups = sorted(np.unique(group_values))
    if n < 5 or len(unique_groups) < 2:
        return np.nan, np.nan, n
    x_rank = stats.rankdata(x_values)
    y_rank = stats.rankdata(y_values)
    design_columns = [np.ones(n, dtype=np.float64)]
    for group in unique_groups[1:]:
        design_columns.append((group_values == group).astype(np.float64))
    design = np.column_stack(design_columns)
    x_residual = x_rank - design @ np.linalg.lstsq(
        design, x_rank, rcond=None
    )[0]
    y_residual = y_rank - design @ np.linalg.lstsq(
        design, y_rank, rcond=None
    )[0]
    if np.ptp(x_residual) == 0 or np.ptp(y_residual) == 0:
        return np.nan, np.nan, n
    rho = float(np.corrcoef(x_residual, y_residual)[0, 1])
    nuisance_parameters = design.shape[1] - 1
    degrees_of_freedom = n - nuisance_parameters - 2
    if degrees_of_freedom <= 0:
        return rho, np.nan, n
    if abs(rho) >= 1.0:
        return float(np.sign(rho)), 0.0, n
    statistic = rho * np.sqrt(
        degrees_of_freedom / max(1.0 - rho * rho, np.finfo(float).eps)
    )
    p_value = float(
        2.0 * stats.t.sf(abs(statistic), df=degrees_of_freedom)
    )
    return rho, p_value, n
