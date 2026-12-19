#!/usr/bin/env python3
"""Render two Nature Methods-grade visual upgrades for Fig. 3 (GSE140493 unseen-cell prediction):
  1) Fig3a_GSE140493_7methods_all_regions:
     Minimalist editorial 5-fold point-range + individual fold dot plot (directly matching
     Fig6a's ablation visual language), eliminating heavy truncated-axis filled bars.
  2) Fig3_Delta_mCG_collapse_scatter:
     Observed vs Predicted Enhancer Delta-mCG diagonal scatter across all 20 cortical cell types
     (n = 13,782 eligible one-vs-rest enhancer tests; 5,327 measured DMRs) comparing
     scMeReg-Full, MLP, scVAEIT, and scBOND — visually proving why high Pearson r masks
     severe mean-collapse (slope beta = 0.223 / 0.055 -> 0.0% DMR recall) in Gaussian/MSE baselines.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("SCMEREG_ROOT", str(Path(__file__).resolve().parents[3])))
PUB_DIR = ROOT / "figures_publication_v20261214"
PKG_FIG3 = ROOT / "paper_package/02_Fig3_unseen_cell_prediction"

sys.path.insert(0, str(PUB_DIR / "code"))
sys.path.insert(0, str(ROOT / "prediction_baselines"))
sys.path.insert(0, str(ROOT / "unseeded_cell_predict/oof_cell_type_recovery/code"))
sys.path.insert(0, str(ROOT / "unseeded_cell_predict/code"))

from pub_style import (
    AXIS, BRICK, CONTEXT, GRID, INK, MUTED, NAVY, OCHRE, PLUM,
    PREDICTION_METHOD_STYLE, SAGE, SOFT_BG, STEEL, TEAL_SOFT,
    add_footnote, add_header, add_panel_label, apply_pub_rcparams,
    save_pub_fig, style_axes,
)
from eval_baselines_dmr_and_coverage import moments_for_method
from inputs import common_panel
from dmr import contrast
from analyze_cell_type_dmr import load_dmr_cohort, pair_moments

apply_pub_rcparams()


# ═══════════════════════════════════════════════════════════════════════════
# 1. LOAD EXACT 5-FOLD PER-FOLD DATA FOR ALL 7 METHODS ON GSE140493
# ═══════════════════════════════════════════════════════════════════════════

def load_gse_5fold_all7() -> pd.DataFrame:
    orig = pd.read_csv(ROOT / "unseeded_cell_predict/data/formal/COMPARISON_BY_CONDITION.csv")
    orig = orig[(orig["dataset"] == "GSE140493") & (orig["subset"] == "coverage_ge5")].copy()
    orig["fold"] = orig["fold"].astype(int) + 1  # align 0..4 -> 1..5
    orig["method"] = orig["method"].replace({"Region-mean": "Region mean"})

    rm = pd.read_csv(ROOT / "prediction_baselines/fig4_unseen_cell/FIG4_RIDGE_MLP_BY_FOLD.csv")
    rm = rm[rm["dataset"] == "GSE140493"].copy()

    sb = pd.read_csv(ROOT / "prediction_baselines/scbond/FIG4_SCBOND_BY_FOLD.csv")
    sb = sb[sb["dataset"] == "GSE140493"].copy()

    sv = pd.read_csv(ROOT / "prediction_baselines/scvaeit/fig4_unseen_cell/FIG4_SCVAEIT_BY_FOLD.csv")
    sv = sv[sv["dataset"] == "GSE140493"].copy()

    cols = ["fold", "scope", "method", "mae", "rmse", "pearson"]
    df = pd.concat([orig[cols], rm[cols], sb[cols], sv[cols]], ignore_index=True)
    df["fold"] = df["fold"].astype(int)
    return df


def render_fig3a_point_range(df_folds: pd.DataFrame):
    methods = ["scMeReg-Full", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Region mean"]
    short_labels = ["scMeReg", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Mean"]
    scopes = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"]
    scope_titles = ["Promoter mCG", "Gene body mCG", "Enhancer mCG"]
    panel_letters = ["a", "b", "c"]

    # Deterministic micro-offsets for the 5 individual fold dots (zero overlap, matching Fig6a)
    fold_offsets = np.array([-0.15, -0.075, 0.0, 0.075, 0.15])

    # Verify paired 5-fold wins on enhancer MAE
    enh = df_folds[df_folds["scope"] == "enhancer_mCG"].pivot(index="fold", columns="method", values="mae")
    print("\n=== GSE140493 5-fold Enhancer mCG MAE check ===")
    for m in methods:
        vals = enh[m].to_numpy()
        wins = int((enh["scMeReg-Full"] < enh[m]).sum()) if m != "scMeReg-Full" else 5
        p_one = wilcoxon(enh[m] - enh["scMeReg-Full"], alternative="greater").pvalue if m != "scMeReg-Full" else np.nan
        print(f"  {m:14s}: {vals.mean():.4f} ± {vals.std(ddof=1):.4f} | scMeReg wins {wins}/5 folds (1-sided Wilcoxon p={p_one:.4f})")

    fig, axes = plt.subplots(2, 3, figsize=(10.35, 5.45), sharex=True)
    fig.subplots_adjust(left=0.078, right=0.985, top=0.79, bottom=0.17, wspace=0.25, hspace=0.22)

    add_header(
        fig,
        "GSE140493 · Unseen-cell regional mCG prediction across 7 unified methods",
        "Human frontal cortex (4,357 nuclei)  ·  8,000 RNA HVGs  ·  5-fold CV (coverage ≥ 5)  ·  Squares: mean ± 1 SD; dots: individual folds",
        left=0.078, top=0.968, title_size=11.8, sub_size=8.0,
    )

    x = np.arange(len(methods))
    colors = [PREDICTION_METHOD_STYLE[m][0] for m in methods]

    for c_idx, (sc, stitle, plet) in enumerate(zip(scopes, scope_titles, panel_letters)):
        sub = df_folds[df_folds["scope"] == sc]

        for r_idx, (metric, ylabel, lower_is_better) in enumerate([
            ("mae", "MAE ↓", True),
            ("pearson", "Pearson r ↑", False),
        ]):
            ax = axes[r_idx, c_idx]
            style_axes(ax, grid_axis="y")

            # Subtle highlight column behind scMeReg-Full
            ax.axvspan(-0.46, 0.46, color=BRICK, alpha=0.055, zorder=0, lw=0)

            means, sds, all_vals = [], [], []
            for m_idx, m in enumerate(methods):
                fvals = sub[sub["method"] == m].sort_values("fold")[metric].to_numpy(float)
                mu = float(np.mean(fvals))
                sd = float(np.std(fvals, ddof=1))
                means.append(mu)
                sds.append(sd)
                all_vals.extend(fvals.tolist())

                col = colors[m_idx]
                # Individual 5-fold translucent dots (exact Fig6a DNA)
                ax.scatter(
                    m_idx + fold_offsets[:len(fvals)],
                    fvals,
                    s=20 if m_idx > 0 else 23,
                    color=col,
                    alpha=0.42,
                    edgecolors="none",
                    zorder=2,
                )
                # Crisp vertical ±1 SD whisker (no heavy caps, matching Fig6a)
                ax.plot(
                    [m_idx, m_idx],
                    [mu - sd, mu + sd],
                    color=INK,
                    linewidth=1.35 if m_idx == 0 else 1.15,
                    solid_capstyle="round",
                    zorder=3,
                )
                # Crisp square mean marker
                ax.scatter(
                    [m_idx], [mu],
                    marker="s",
                    s=54 if m_idx == 0 else 42,
                    facecolor=col,
                    edgecolor=INK,
                    linewidth=1.05 if m_idx == 0 else 0.80,
                    zorder=4,
                )

            # Subtle dashed horizontal reference line at scMeReg-Full mean
            ref_mu = means[0]
            ax.axhline(ref_mu, color=BRICK, linestyle="--", linewidth=0.80, alpha=0.40, zorder=1)

            # Smart tight y-limits with comfortable headroom for annotations
            vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
            span = max(vmax - vmin, 0.02)
            ylo = vmin - (0.24 * span if (c_idx == 2 and r_idx == 0) else 0.16 * span)
            yhi = vmax + (0.34 * span if (c_idx == 2 and r_idx == 0) else 0.22 * span)
            ax.set_ylim(ylo, yhi)
            ax.set_xlim(-0.58, len(methods) - 0.42)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.tick_params(axis="y", labelsize=7.7)

            # Direct annotation for scMeReg-Full mean
            sd0 = sds[0]
            if lower_is_better:
                # Place below if near bottom, or above if plenty of room
                if ref_mu - ylo > 0.13 * (yhi - ylo) and c_idx == 2:
                    ax.text(0, ref_mu - sd0 - 0.045 * (yhi - ylo), f"{ref_mu:.3f}",
                            ha="center", va="top", fontsize=7.8, fontweight="bold", color=BRICK)
                else:
                    ax.text(0, ref_mu + sd0 + 0.042 * (yhi - ylo), f"{ref_mu:.3f}",
                            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BRICK)
            else:
                ax.text(0, ref_mu + sd0 + 0.042 * (yhi - ylo), f"{ref_mu:.3f}",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BRICK)

            # On Enhancer mCG MAE (headline contrast), annotate the dramatic gap vs generative baselines
            if c_idx == 2 and r_idx == 0:
                for idx_b in (1, 2):  # scVAEIT, scBOND
                    ax.text(idx_b, means[idx_b] + sds[idx_b] + 0.032 * (yhi - ylo),
                            f"{means[idx_b]:.3f}", ha="center", va="bottom",
                            fontsize=7.2, color=MUTED)
                # Subtle callout centered cleanly in upper region of Panel c
                ax.text(
                    0.52, 0.96,
                    "scMeReg < scVAEIT & scBOND · 5/5 folds (P = 0.031)",
                    transform=ax.transAxes,
                    ha="center", va="top", fontsize=6.7, color=BRICK,
                    bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#E6C5C4", lw=0.65, alpha=0.94),
                )
            elif c_idx == 2 and r_idx == 1:
                for idx_b in (1, 2, 3):  # scVAEIT, scBOND, MLP
                    y_off = means[idx_b] + sds[idx_b] + 0.032 * (yhi - ylo)
                    ax.text(idx_b, y_off, f"{means[idx_b]:.3f}", ha="center", va="bottom",
                            fontsize=7.2, color=MUTED)

            if r_idx == 0:
                add_panel_label(ax, plet, stitle, pad=7, fontsize=9.3)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8.6, fontweight="bold")
            if r_idx == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(short_labels, fontsize=7.3, rotation=24, ha="right", rotation_mode="anchor")
                for t_idx, tick in enumerate(ax.get_xticklabels()):
                    if t_idx == 0:
                        tick.set_color(BRICK)
                        tick.set_fontweight("bold")
            else:
                ax.tick_params(axis="x", length=0)

    # Clean bottom centered square-swatch legend (matching Fig6a)
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=c,
               markeredgecolor=INK, markeredgewidth=0.75, markersize=6.5, label=m)
        for m, c in zip(methods, colors)
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.048),
        ncol=7, frameon=False, fontsize=7.6, handletextpad=0.35, columnspacing=1.0,
    )

    add_footnote(
        fig,
        "Each square shows 5-fold mean ± 1 SD with individual held-out fold scores overlaid (n = 5); dashed terracotta line marks scMeReg-Full mean. One-sided paired Wilcoxon test across 5 folds.",
        left=0.078, y=0.012, fontsize=7.3,
    )

    save_pub_fig(fig, PUB_DIR / "Fig3_Prediction_and_Imputation/Fig3_a_GSE140493_7methods_all_regions")
    # Also save directly into paper_package
    for ext in (".pdf", ".svg", ".png"):
        src = (PUB_DIR / f"Fig3_Prediction_and_Imputation/Fig3_a_GSE140493_7methods_all_regions{ext}")
        dst = (PKG_FIG3 / f"figures/main/Fig3a_GSE140493_7methods_all_regions{ext}")
        dst.write_bytes(src.read_bytes())
    print("[synced] Fig3a -> paper_package/02_Fig3_unseen_cell_prediction/figures/main/")


# ═══════════════════════════════════════════════════════════════════════════
# 2. ICONIC OBSERVED VS PREDICTED ENHANCER DELTA-mCG DIAGONAL SCATTER
# ═══════════════════════════════════════════════════════════════════════════

def compute_enhancer_delta_scatter(use_cache: bool = True) -> pd.DataFrame:
    cache_path = PKG_FIG3 / "tables/GSE140493_ENHANCER_DMR_DELTA_SCATTER.csv.gz"
    if use_cache and cache_path.is_file():
        print(f"[cache] loaded {cache_path}")
        return pd.read_csv(cache_path)
    labels, used, donors, cell_types, contexts, _, _ = load_dmr_cohort("GSE140493")
    view = "enhancer_mCG"
    ctx = "mCG"
    features, positions, annot = common_panel("GSE140493", view)

    methods = ["scMeReg-Full", "MLP", "scVAEIT", "scBOND"]
    all_frames = []
    for method in methods:
        counts, cov, sums, squares = moments_for_method(
            method, view, positions, len(features), labels, donors, cell_types, dataset="GSE140493"
        )
        rows = []
        for target_idx, label in enumerate(cell_types):
            paired = (
                pair_moments(counts, target_idx, 2),
                pair_moments(cov, target_idx, 2),
                pair_moments(sums, target_idx, 3),
                pair_moments(squares, target_idx, 3),
            )
            res = contrast(
                annot[["feature_id", "chrom", "start", "end", "gene_name"]],
                view, ctx, "One versus other types", label, donors, *paired, fold=None,
            )
            tested = res.loc[
                res.eligible,
                ["feature_id", "gene_name", "target_label", "measured_effect", "predicted_effect", "measured_call", "predicted_call"],
            ].copy()
            tested["method"] = method
            rows.append(tested)
        all_frames.append(pd.concat(rows, ignore_index=True))

    df = pd.concat(all_frames, ignore_index=True)
    df.to_csv(cache_path, index=False, compression="gzip")
    print(f"[saved] {cache_path} ({len(df)} rows)")
    return df


def render_delta_mcg_scatter(df: pd.DataFrame):
    methods = [
        ("scMeReg-Full", "a", "scMeReg-Full (Beta–Binomial)"),
        ("MLP",          "b", "MLP (supervised baseline)"),
        ("scVAEIT",      "c", "scVAEIT (generative baseline)"),
        ("scBOND",       "d", "scBOND (generative baseline)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11.2, 4.30), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.062, right=0.985, top=0.685, bottom=0.185, wspace=0.14)

    add_header(
        fig,
        "Enhancer ΔmCG effect-size preservation breaks the mean-collapse trap",
        "GSE140493 · 20 cortical cell types · 13,782 eligible one-vs-rest enhancer tests (5,327 measured DMRs, |ΔmCG| ≥ 0.20, FDR ≤ 0.05)",
        left=0.062, top=0.968, title_size=11.6, sub_size=8.0,
    )

    lim = 0.82
    xs_line = np.linspace(-0.76, 0.76, 200)

    for idx, (m, plet, title) in enumerate(methods):
        ax = axes[idx]
        sub = df[df["method"] == m]
        bg = sub[sub["measured_call"] == 0]
        hypo = sub[sub["measured_call"] == -1]
        hyper = sub[sub["measured_call"] == 1]
        dmr = sub[sub["measured_call"] != 0]

        # Subtle horizontal shaded DMR dead-zone (|predicted Delta-mCG| < 0.20)
        ax.axhspan(-0.20, 0.20, color="#ECEFF3", alpha=0.58, zorder=0, lw=0)
        ax.axhline(0.20, color="#8D99A6", linestyle=":", linewidth=0.75, zorder=1)
        ax.axhline(-0.20, color="#8D99A6", linestyle=":", linewidth=0.75, zorder=1)
        ax.axhline(0.0, color=AXIS, linestyle="-", linewidth=0.50, alpha=0.65, zorder=1)
        ax.axvline(0.0, color=AXIS, linestyle="-", linewidth=0.50, alpha=0.65, zorder=1)

        # Ideal y = x identity line
        ax.plot([-lim, lim], [-lim, lim], color=NAVY, linestyle="--", linewidth=0.85, alpha=0.55, zorder=2)

        # Background non-DMR tests (rasterized for clean lightweight vector export)
        ax.scatter(
            bg["measured_effect"], bg["predicted_effect"],
            s=3.5, color="#C9D1D9", alpha=0.28, edgecolors="none", rasterized=True, zorder=2,
        )
        # Measured Hypo-DMRs (steel blue) and Hyper-DMRs (terracotta)
        ax.scatter(
            hypo["measured_effect"], hypo["predicted_effect"],
            s=5.5, color=STEEL, alpha=0.38, edgecolors="none", rasterized=True, zorder=3,
        )
        ax.scatter(
            hyper["measured_effect"], hyper["predicted_effect"],
            s=5.5, color=BRICK, alpha=0.38, edgecolors="none", rasterized=True, zorder=3,
        )

        # OLS regression line on measured DMRs
        xd = dmr["measured_effect"].to_numpy(float)
        yd = dmr["predicted_effect"].to_numpy(float)
        slope, intercept = np.polyfit(xd, yd, 1)
        r_dmr = float(np.corrcoef(xd, yd)[0, 1])
        same = int(((dmr["measured_call"] == dmr["predicted_call"]) & (dmr["measured_call"] != 0)).sum())
        recall = 100.0 * same / len(dmr)

        line_col = BRICK if m == "scMeReg-Full" else INK
        ax.plot(xs_line, slope * xs_line + intercept, color=line_col, linewidth=1.45, zorder=4)

        # Crisp top-left summary badge
        stats_txt = f"Slope β = {slope:.3f}\nPearson r = {r_dmr:.3f}\nDMR recall = {recall:.1f}%"
        ax.text(
            0.045, 0.955, stats_txt,
            transform=ax.transAxes, ha="left", va="top",
            fontsize=7.3,
            fontweight="bold" if m == "scMeReg-Full" else "normal",
            color=BRICK if m == "scMeReg-Full" else NAVY,
            linespacing=1.32,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="white",
                edgecolor="#D8A7A5" if m == "scMeReg-Full" else "#D5DCE4",
                linewidth=0.75,
                alpha=0.92,
            ),
            zorder=5,
        )

        # Subtle dead-zone callout on Panel d (scBOND) right beneath the -0.20 threshold line
        if idx == 3:
            ax.annotate(
                "DMR dead-zone\n(|ΔmCG| < 0.20)",
                xy=(0.45, -0.20),
                xytext=(0.76, -0.56),
                ha="right", va="center",
                fontsize=6.7, color=MUTED, style="italic",
                arrowprops=dict(arrowstyle="->", color="#8D99A6", lw=0.75, shrinkA=2, shrinkB=2),
            )

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        ax.set_yticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        ax.tick_params(labelsize=7.5)
        style_axes(ax, grid_axis="none")
        # Emphasize scMeReg-Full title subtly
        ax.set_title(
            f"{plet}  {title}",
            loc="left",
            fontsize=8.5,
            fontweight="bold",
            color=BRICK if m == "scMeReg-Full" else NAVY,
            pad=7,
        )
        ax.set_xlabel("Observed enhancer ΔmCG", fontsize=8.1)
        if idx == 0:
            ax.set_ylabel("Predicted enhancer ΔmCG", fontsize=8.3, fontweight="bold")

    # Shared compact 2-row legend with generous breathing room above panel titles
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BRICK, markeredgecolor="none", markersize=6.0, alpha=0.85, label="Measured hyper-DMR (ΔmCG ≥ +0.20)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=STEEL, markeredgecolor="none", markersize=6.0, alpha=0.85, label="Measured hypo-DMR (ΔmCG ≤ −0.20)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#B9C3CE", markeredgecolor="none", markersize=5.5, alpha=0.80, label="Non-DMR enhancer test (n = 8,455)"),
        Line2D([0], [0], color=NAVY, linestyle="--", lw=0.95, alpha=0.65, label="Identity (y = x)"),
        Line2D([0], [0], color=INK, linestyle="-", lw=1.45, label="DMR OLS fit (slope β)"),
        Patch(facecolor="#ECEFF3", edgecolor="#8D99A6", linestyle=":", lw=0.75, label="|ΔmCG| < 0.20 calling dead-zone"),
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.058, 0.858),
        ncol=3, frameon=False, fontsize=7.3, handletextpad=0.45, columnspacing=1.25, labelspacing=0.38,
    )

    add_footnote(
        fig,
        "Despite high correlation (r = 0.91–0.96), scVAEIT (β = 0.223) and scBOND (β = 0.055) collapse ΔmCG into the |ΔmCG| < 0.20 dead-zone (0.0% DMR recall); scMeReg-Full preserves true effect amplitude (β = 0.973, 94.0% recall).",
        left=0.062, y=0.015, fontsize=7.3,
    )

    save_pub_fig(fig, PUB_DIR / "Fig3_Prediction_and_Imputation/Fig3_Delta_mCG_collapse_scatter")
    for ext in (".pdf", ".svg", ".png"):
        src = (PUB_DIR / f"Fig3_Prediction_and_Imputation/Fig3_Delta_mCG_collapse_scatter{ext}")
        dst = (PKG_FIG3 / f"figures/main/Fig3_Delta_mCG_collapse_scatter{ext}")
        dst.write_bytes(src.read_bytes())
    print("[synced] Fig3_Delta_mCG_collapse_scatter -> paper_package/02_Fig3_unseen_cell_prediction/figures/main/")


def main():
    print("=== Rendering Upgrade 1: Minimalist 5-Fold Point-Range Fig3a ===", flush=True)
    df_folds = load_gse_5fold_all7()
    render_fig3a_point_range(df_folds)

    print("\n=== Rendering Upgrade 2: Enhancer Delta-mCG Collapse Scatter ===", flush=True)
    df_delta = compute_enhancer_delta_scatter()
    render_delta_mcg_scatter(df_delta)
    print("\n[DONE] Both Fig. 3 visual upgrades rendered and synced.")


if __name__ == "__main__":
    main()
