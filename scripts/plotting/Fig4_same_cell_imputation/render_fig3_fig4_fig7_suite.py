#!/usr/bin/env python3
"""Render the unified 7-Main-Figure publication upgrade suite (strict pub_style.py aesthetic):
  Main figures:
    1) Fig3c_GSE140493_Delta_mCG_collapse_scatter (fixed exact |Delta-mCG| < 0.25 dead-zone)
    2) Fig3b_GSE140493_coverage_and_OOF_clustering (clean 6-method coverage MAE + Fig2A-style 4-metric 5-fold clustering)
    3) Fig3d_GSE140493_20type_DMR_heatmap (6 standard methods + crisp colorbar)
    4) Fig4a_MouseEmbryo_7methods_prediction_and_DMR (minimalist point-range + colorbar heatmap)
    5) Fig4b_GSE140493_6methods_masking_imputation (streamlined 2-metric MAE + Pearson r)
    6) Fig7c_gating_and_concentration_mechanism (polished coverage-gating + Beta-Binomial kappa)
  Supplement figures:
    7) FigS4a_GSE140493_mCH_7methods_all_regions (5-fold point-range across 3 mCH views)
    8) FigS4b_GSE140493_mCH_OOF_clustering (7-control 4-metric 5-fold mCH clustering)
    9) FigS4c_GSE140493_rawMC_fair_audit (dedicated fair raw-rate input audit)
   10) FigS5a_PBMC_7methods_all_regions (minimalist point-range across 3 PBMC views)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path("/data2/lqh/ScMeReg1")
PUB_DIR = ROOT / "figures_publication_v20261214"
sys.path.insert(0, str(PUB_DIR / "code"))

from pub_style import (
    AXIS, BRICK, CONTEXT, FRAME, GRID, INK, LAVENDER, MUTED, MUTED_SLATE,
    NAVY, OCHRE, PLUM, PREDICTION_METHOD_STYLE, SAGE, SOFT_BG, STEEL,
    TAUPE, TEAL_SOFT, WINE,
    add_footnote, add_header, add_panel_label, apply_pub_rcparams,
    luminance_text_color, save_pub_fig, style_axes,
)

apply_pub_rcparams()

MONOCHROME_BLUE = LinearSegmentedColormap.from_list(
    "scib_mono_blue",
    ["#F7FAFD", "#DDEBF7", "#A9CDE8", "#5B9BD5", "#246BAE", "#0D407A"],
)

OUT_SUITE = PUB_DIR / "suite_7figs_v20261214"
OUT_SUITE.mkdir(parents=True, exist_ok=True)


# ───────────────────────────────────────────────────────────────────────────
# Shared helper: Fig2A-style translucent IQR boxplot + 5-fold white-ringed dots
# ───────────────────────────────────────────────────────────────────────────
def draw_fig2a_boxplots(ax, df_fold: pd.DataFrame, methods: list[str],
                        metrics=("ARI", "NMI", "AMI", "FMI"),
                        color_map=None, ylim=(0.15, 0.78)):
    n_m = len(methods)
    width = 0.72 / n_m
    offsets = np.linspace(-(n_m - 1) / 2.0, (n_m - 1) / 2.0, n_m) * (width * 1.12)
    rng = np.random.default_rng(42)

    style_axes(ax, grid_axis="y")
    for gi, met in enumerate(metrics):
        for mi, meth in enumerate(methods):
            vals = df_fold[df_fold["method"] == meth][met].to_numpy(float)
            if len(vals) == 0:
                continue
            pos = gi + offsets[mi]
            col = color_map[meth]
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
            is_ours = meth == "scMeReg-Full"

            # Translucent IQR box (exact Fig2A DNA)
            rect = plt.Rectangle(
                (pos - width * 0.44, q25),
                width * 0.88,
                max(q75 - q25, 0.004),
                facecolor=col,
                edgecolor=col,
                alpha=0.28 if not is_ours else 0.36,
                linewidth=0.75,
                zorder=2,
            )
            ax.add_patch(rect)
            # Whiskers (min to max across 5 folds)
            ax.plot([pos, pos], [vmin, q25], color=col, lw=0.85, zorder=2)
            ax.plot([pos, pos], [q75, vmax], color=col, lw=0.85, zorder=2)
            # Crisp median bar
            ax.plot(
                [pos - width * 0.44, pos + width * 0.44],
                [med, med],
                color=col,
                lw=2.0 if is_ours else 1.55,
                zorder=3,
            )
            # 5 individual fold dots with delicate white halo
            jitter = rng.uniform(-width * 0.20, width * 0.20, size=len(vals))
            ax.scatter(
                pos + jitter, vals,
                s=18 if is_ours else 13,
                facecolor=col,
                edgecolor="white",
                linewidth=0.55,
                alpha=0.95 if is_ours else 0.82,
                zorder=4,
            )

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(metrics, fontsize=8.4, fontweight="bold")
    ax.set_xlim(-0.52, len(metrics) - 0.48)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis="y", labelsize=7.7)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Fig3c: FIXED |Delta-mCG| < 0.25 Enhancer Collapse Scatter
# ═══════════════════════════════════════════════════════════════════════════
def render_fig3c_delta_scatter():
    cache_path = ROOT / "paper_package_v20261214/02_Fig3_unseen_cell_prediction/tables/GSE140493_ENHANCER_DMR_DELTA_SCATTER.csv.gz"
    df = pd.read_csv(cache_path)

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
        "GSE140493 · 20 cortical cell types · 13,782 eligible one-vs-rest enhancer tests (5,327 measured DMRs, |ΔmCG| ≥ 0.25, BH q ≤ 0.05)",
        left=0.062, top=0.968, title_size=11.6, sub_size=8.0,
    )

    lim = 0.82
    thresh = 0.25
    xs_line = np.linspace(-0.76, 0.76, 200)

    for idx, (m, plet, title) in enumerate(methods):
        ax = axes[idx]
        sub = df[df["method"] == m]
        bg = sub[sub["measured_call"] == 0]
        hypo = sub[sub["measured_call"] == -1]
        hyper = sub[sub["measured_call"] == 1]
        dmr = sub[sub["measured_call"] != 0]

        # Exact |predicted Delta-mCG| < 0.25 DMR calling dead-zone
        ax.axhspan(-thresh, thresh, color="#ECEFF3", alpha=0.58, zorder=0, lw=0)
        ax.axhline(thresh, color="#8D99A6", linestyle=":", linewidth=0.80, zorder=1)
        ax.axhline(-thresh, color="#8D99A6", linestyle=":", linewidth=0.80, zorder=1)
        ax.axhline(0.0, color=AXIS, linestyle="-", linewidth=0.50, alpha=0.65, zorder=1)
        ax.axvline(0.0, color=AXIS, linestyle="-", linewidth=0.50, alpha=0.65, zorder=1)

        ax.plot([-lim, lim], [-lim, lim], color=NAVY, linestyle="--", linewidth=0.85, alpha=0.55, zorder=2)

        ax.scatter(
            bg["measured_effect"], bg["predicted_effect"],
            s=3.5, color="#C9D1D9", alpha=0.28, edgecolors="none", rasterized=True, zorder=2,
        )
        ax.scatter(
            hypo["measured_effect"], hypo["predicted_effect"],
            s=5.5, color=STEEL, alpha=0.38, edgecolors="none", rasterized=True, zorder=3,
        )
        ax.scatter(
            hyper["measured_effect"], hyper["predicted_effect"],
            s=5.5, color=BRICK, alpha=0.38, edgecolors="none", rasterized=True, zorder=3,
        )

        xd = dmr["measured_effect"].to_numpy(float)
        yd = dmr["predicted_effect"].to_numpy(float)
        slope, intercept = np.polyfit(xd, yd, 1)
        r_dmr = float(np.corrcoef(xd, yd)[0, 1])
        same = int(((dmr["measured_call"] == dmr["predicted_call"]) & (dmr["measured_call"] != 0)).sum())
        recall = 100.0 * same / len(dmr)

        line_col = BRICK if m == "scMeReg-Full" else INK
        ax.plot(xs_line, slope * xs_line + intercept, color=line_col, linewidth=1.45, zorder=4)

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

        if idx == 3:
            ax.annotate(
                "DMR dead-zone\n(|ΔmCG| < 0.25)",
                xy=(0.45, -thresh),
                xytext=(0.76, -0.58),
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
        ax.set_title(
            f"{plet}  {title}",
            loc="left", fontsize=8.5, fontweight="bold",
            color=BRICK if m == "scMeReg-Full" else NAVY, pad=7,
        )
        ax.set_xlabel("Observed enhancer ΔmCG", fontsize=8.1)
        if idx == 0:
            ax.set_ylabel("Predicted enhancer ΔmCG", fontsize=8.3, fontweight="bold")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BRICK, markeredgecolor="none", markersize=6.0, alpha=0.85, label="Measured hyper-DMR (ΔmCG ≥ +0.25)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=STEEL, markeredgecolor="none", markersize=6.0, alpha=0.85, label="Measured hypo-DMR (ΔmCG ≤ −0.25)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#B9C3CE", markeredgecolor="none", markersize=5.5, alpha=0.80, label="Non-DMR enhancer test (n = 8,455)"),
        Line2D([0], [0], color=NAVY, linestyle="--", lw=0.95, alpha=0.65, label="Identity (y = x)"),
        Line2D([0], [0], color=INK, linestyle="-", lw=1.45, label="DMR OLS fit (slope β)"),
        Patch(facecolor="#ECEFF3", edgecolor="#8D99A6", linestyle=":", lw=0.75, label="|ΔmCG| < 0.25 calling dead-zone"),
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.058, 0.858),
        ncol=3, frameon=False, fontsize=7.3, handletextpad=0.45, columnspacing=1.25, labelspacing=0.38,
    )

    add_footnote(
        fig,
        "Despite high correlation (r = 0.91–0.96), scVAEIT (β = 0.223) and scBOND (β = 0.055) collapse ΔmCG inside the |ΔmCG| < 0.25 dead-zone (0.0% DMR recall); scMeReg-Full preserves effect amplitude (β = 0.973, 94.0% recall).",
        left=0.062, y=0.015, fontsize=7.3,
    )
    save_pub_fig(fig, OUT_SUITE / "Fig3c_GSE140493_Delta_mCG_collapse_scatter")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Fig3b: Clean 6-Method Coverage MAE + Fig2A-Style 7-Control 4-Metric OOF Clustering
# ═══════════════════════════════════════════════════════════════════════════
def render_fig3b_coverage_and_clustering():
    cov_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_coverage_bins_baseline_comparison.csv")
    cl_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_OOF_TRANSLATED_CLUSTERING_BY_FOLD.csv")
    cl_mcg = cl_df[(cl_df["context"] == "mCG") & (cl_df["mode"] == "coverage_matched")].copy()
    cl_mcg["method"] = cl_mcg["method"].replace({"Measured_sparse": "Measured (sparse)"})

    cov_methods = ["scMeReg-Full", "MLP", "scVAEIT", "scBOND", "Ridge", "RNA-kNN"]
    cl_methods = ["scMeReg-Full", "scBOND", "scVAEIT", "Ridge", "MLP", "Measured (sparse)", "RNA-kNN"]
    bins = ["1-2", "3-4", "5-9", "10-19", ">=20"]
    bin_labels = ["1–2", "3–4", "5–9", "10–19", "≥20"]

    color_map = {
        "scMeReg-Full": BRICK,
        "scBOND": OCHRE,
        "scVAEIT": SAGE,
        "Ridge": TEAL_SOFT,
        "MLP": PLUM,
        "Measured (sparse)": MUTED_SLATE,
        "RNA-kNN": STEEL,
    }

    fig = plt.figure(figsize=(11.2, 4.55))
    gs = fig.add_gridspec(1, 2, width_ratios=(0.92, 1.28), left=0.065, right=0.985, top=0.72, bottom=0.175, wspace=0.25)

    add_header(
        fig,
        "Coverage robustness and translated methylome cell-identity preservation",
        "GSE140493 · 5-fold unseen-cell mCG translation · Clean 6-method standard benchmark (rawMC fairness audit in Fig. S4c)",
        left=0.065, top=0.965, title_size=11.6, sub_size=8.0,
    )

    # Panel a: Coverage-stratified MAE (6 standard methods, bold primary vs muted baselines + right direct labels)
    ax1 = fig.add_subplot(gs[0, 0])
    style_axes(ax1, grid_axis="y")
    x = np.arange(len(bins))

    # Subtle shaded low-coverage region (C = 1–9) where scMeReg shines
    ax1.axvspan(-0.25, 2.35, color=BRICK, alpha=0.045, zorder=0, lw=0)
    ax1.text(1.05, 0.244, "Sparse regime (C = 1–9)", ha="center", va="top",
             fontsize=6.9, color=BRICK, style="italic", alpha=0.85)

    end_ys = {}
    for m in cov_methods:
        sub = cov_df[cov_df["method"] == m].set_index("coverage_bin").reindex(bins)
        y = sub["mae_mean"].to_numpy(float)
        col, mk, ls = PREDICTION_METHOD_STYLE[m]
        is_ours = m == "scMeReg-Full"
        ax1.plot(
            x, y,
            color=col,
            linestyle="-" if is_ours else ls,
            linewidth=2.35 if is_ours else 1.25,
            marker=mk,
            markersize=5.6 if is_ours else 4.0,
            markeredgecolor="white" if is_ours else col,
            markeredgewidth=0.7 if is_ours else 0.0,
            alpha=1.0 if is_ours else 0.78,
            zorder=5 if is_ours else 3,
        )
        end_ys[m] = float(y[-1])

    # Clean non-overlapping right-edge direct labels with delicate horizontal ticks
    # Anchor scMeReg exactly at its true y (0.150), stack bottom cluster gently downward
    label_targets = {
        "RNA-kNN":      0.1745,
        "MLP":          0.1650,
        "scMeReg-Full": 0.1500,
        "Ridge":        0.1422,
        "scVAEIT":      0.1365,
        "scBOND":       0.1308,
    }
    for m in cov_methods:
        ytrue = end_ys[m]
        ty = label_targets[m]
        ax1.plot([4.04, 4.14], [ytrue, ty], color=color_map[m], lw=0.65, alpha=0.65, clip_on=False)
        lbl = "scMeReg" if m == "scMeReg-Full" else m
        ax1.text(
            4.18, ty, lbl,
            va="center", ha="left",
            fontsize=7.0,
            fontweight="bold" if m == "scMeReg-Full" else "normal",
            color=color_map[m],
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(bin_labels, fontsize=8.0)
    ax1.set_xlim(-0.22, 5.12)
    ax1.set_ylim(0.126, 0.249)
    ax1.set_xlabel("Observed CpG coverage per region", fontsize=8.3)
    ax1.set_ylabel("mCG MAE ↓", fontsize=8.5, fontweight="bold")
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    add_panel_label(ax1, "a", "MAE across observed CpG coverage bins ↓", pad=8, fontsize=9.1)

    # Panel b: Fig2A-style translucent IQR boxplots + 5-fold dots across ALL 4 metrics
    ax2 = fig.add_subplot(gs[0, 1])
    draw_fig2a_boxplots(ax2, cl_mcg, cl_methods, metrics=("ARI", "NMI", "AMI", "FMI"),
                        color_map=color_map, ylim=(0.14, 0.74))
    ax2.set_ylabel("Agreement with 20 cortical types ↑", fontsize=8.5, fontweight="bold")
    add_panel_label(ax2, "b", "OOF translated methylome clustering (5 folds) ↑", pad=8, fontsize=9.1)

    # Annotate scMeReg-Full #1 mean above each metric cluster
    for gi, met in enumerate(("ARI", "NMI", "AMI", "FMI")):
        mu = cl_mcg[cl_mcg["method"] == "scMeReg-Full"][met].mean()
        vmax = cl_mcg[cl_mcg["method"] == "scMeReg-Full"][met].max()
        ax2.text(gi - 0.34, vmax + 0.018, f"{mu:.3f}", ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color=BRICK)

    # Unified shared legend cleanly placed under subtitle
    handles = [
        Patch(facecolor=color_map[m], edgecolor=color_map[m], alpha=0.85, label=m)
        for m in cl_methods
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.062, 0.865),
        ncol=7, frameon=False, fontsize=7.4, handlelength=1.05, handletextpad=0.38, columnspacing=1.0,
    )

    add_footnote(
        fig,
        "a, scMeReg-Full ranks #1 across low-to-moderate coverage (C = 1–19). b, Coverage-matched OOF clustering (5 folds, IQR box + median + individual folds); scMeReg-Full ranks #1 on all 4 metrics (ARI 0.509, NMI 0.678, AMI 0.650, FMI 0.554).",
        left=0.065, y=0.018, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "Fig3b_GSE140493_coverage_and_OOF_clustering")


# ═══════════════════════════════════════════════════════════════════════════
# 3. Fig3d: Clean 6-Standard-Method 20-Type DMR Monochrome Blue Heatmap + Colorbar
# ═══════════════════════════════════════════════════════════════════════════
def render_fig3d_dmr_heatmap():
    df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_20type_DMR_baseline_comparison.csv")
    methods = ["scMeReg-Full", "MLP", "RNA-kNN", "scBOND", "scVAEIT", "Ridge"]
    scopes = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG", "mCG", "mCH"]
    col_labels = ["Promoter\nmCG", "Gene body\nmCG", "Enhancer\nmCG", "All\nmCG", "All\nmCH"]

    rec_mat = np.zeros((len(methods), len(scopes)))
    f1_mat = np.zeros((len(methods), len(scopes)))
    for i, m in enumerate(methods):
        for j, s in enumerate(scopes):
            row = df[(df["method"] == m) & (df["scope"] == s)]
            rec_mat[i, j] = float(row["recall"].iloc[0]) if len(row) else np.nan
            f1_mat[i, j] = float(row["f1"].iloc[0]) if len(row) else np.nan

    fig = plt.figure(figsize=(10.2, 4.10))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.045), left=0.145, right=0.935, top=0.74, bottom=0.19, wspace=0.07)

    add_header(
        fig,
        "20-cell-type DMR recovery across genomic regions and methylation contexts",
        "GSE140493 · 5-fold out-of-fold predictions · 6 standard methods (|ΔmCG| ≥ 0.25, |ΔmCH| ≥ 0.10, BH q ≤ 0.05)",
        left=0.045, top=0.96, title_size=11.5, sub_size=8.0,
    )

    im = None
    for panel_idx, (mat, heading, fmt_fn) in enumerate([
        (rec_mat, "Same-direction DMR Recall (%)", lambda v: f"{v*100:.1f}%"),
        (f1_mat,  "DMR F1 Score",                  lambda v: f"{v:.2f}"),
    ]):
        ax = fig.add_subplot(gs[0, panel_idx])
        im = ax.imshow(mat, cmap=MONOCHROME_BLUE, vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(methods)):
            for j in range(len(scopes)):
                v = mat[i, j]
                rgba = MONOCHROME_BLUE(v)
                tc = luminance_text_color(rgba)
                ax.text(
                    j, i, fmt_fn(v),
                    ha="center", va="center",
                    fontsize=8.2,
                    fontweight="bold" if i == 0 else "normal",
                    color=tc,
                )
        ax.set_xticks(np.arange(len(scopes)))
        ax.set_xticklabels(col_labels, fontsize=7.9)
        ax.set_yticks(np.arange(len(methods)))
        if panel_idx == 0:
            ax.set_yticklabels(methods, fontsize=8.4)
            for t_idx, tick in enumerate(ax.get_yticklabels()):
                if t_idx == 0:
                    tick.set_color(BRICK)
                    tick.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0, pad=5)
        ax.set_title(heading, fontsize=9.0, fontweight="bold", color=NAVY, pad=9)
        # Crisp thin white grid between cells
        ax.set_xticks(np.arange(-0.5, len(scopes), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="minor", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)

    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cb.ax.tick_params(labelsize=7.4, length=2.5)
    cb.outline.set_edgecolor(AXIS)
    cb.outline.set_linewidth(0.6)
    cb.set_label("Recall / F1", fontsize=7.8, color=NAVY, labelpad=4)

    add_footnote(
        fig,
        "scMeReg-Full leads every genomic region and context (81.6% promoter, 88.3% gene body, 94.0% enhancer mCG, 80.3% mCH), whereas scVAEIT/scBOND collapse to 0.0% on enhancers. rawMC fair-input audit shown in Fig. S4c.",
        left=0.045, y=0.025, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "Fig3d_GSE140493_20type_DMR_heatmap")


# ═══════════════════════════════════════════════════════════════════════════
# 4. Fig4a: MouseEmbryo Minimalist Point-Range + Colorbar 7-Lineage DMR Heatmap
# ═══════════════════════════════════════════════════════════════════════════
def render_fig4a_mouse_embryo():
    df_p = pd.read_csv(ROOT / "paper_package_v20261214/02_Fig3_unseen_cell_prediction/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_7METHODS.csv")
    df_d = pd.read_csv(ROOT / "paper_package_v20261214/02_Fig3_unseen_cell_prediction/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_DMR_7METHODS.csv")
    df_p["method"] = df_p["method"].replace({"Region-mean": "Region mean"})

    methods_7 = ["scMeReg-Full", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Region mean"]
    short_7 = ["scMeReg", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Mean"]
    views = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"]
    vtitles = ["Promoter mCG (MAE ↓)", "Gene body mCG (MAE ↓)", "Enhancer mCG (MAE ↓)"]

    fig = plt.figure(figsize=(10.6, 6.45))
    gs_top = fig.add_gridspec(1, 3, left=0.075, right=0.94, top=0.81, bottom=0.55, wspace=0.26)
    gs_bot = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.042), left=0.145, right=0.94, top=0.41, bottom=0.115, wspace=0.07)

    add_header(
        fig,
        "MouseEmbryo · Unseen-cell regional prediction and 7-lineage DMR recovery",
        "scNMT-seq mouse gastrulation (690 paired cells) · 5-fold CV · 7 unified methods (mean ± 1 SD)",
        left=0.075, top=0.968, title_size=11.6, sub_size=8.0,
    )

    x = np.arange(len(methods_7))
    colors = [PREDICTION_METHOD_STYLE[m][0] for m in methods_7]

    for c_idx, (vw, vt, plet) in enumerate(zip(views, vtitles, ("a", "b", "c"))):
        ax = fig.add_subplot(gs_top[0, c_idx])
        style_axes(ax, grid_axis="y")
        ax.axvspan(-0.46, 0.46, color=BRICK, alpha=0.055, zorder=0, lw=0)

        sub = df_p[df_p["view"] == vw].set_index("method").reindex(methods_7)
        mus = sub["mae_mean"].to_numpy(float)
        sds = sub["mae_sd"].to_numpy(float)

        ax.axhline(mus[0], color=BRICK, linestyle="--", linewidth=0.80, alpha=0.40, zorder=1)
        for mi in range(len(methods_7)):
            ax.plot([mi, mi], [mus[mi] - sds[mi], mus[mi] + sds[mi]],
                    color=INK, lw=1.35 if mi == 0 else 1.15, solid_capstyle="round", zorder=3)
            ax.scatter([mi], [mus[mi]], marker="s",
                       s=54 if mi == 0 else 42,
                       facecolor=colors[mi], edgecolor=INK,
                       lw=1.05 if mi == 0 else 0.80, zorder=4)

        vmin = float(np.nanmin(mus - sds))
        vmax = float(np.nanmax(mus + sds))
        span = max(vmax - vmin, 0.03)
        ax.set_ylim(max(0.0, vmin - 0.18 * span), vmax + 0.28 * span)
        ax.set_xlim(-0.58, len(methods_7) - 0.42)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="y", labelsize=7.6)

        ax.text(0, mus[0] + sds[0] + 0.05 * span, f"{mus[0]:.3f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BRICK)
        if c_idx == 2:
            ax.text(2, mus[2] + sds[2] + 0.05 * span, f"{mus[2]:.3f}",
                    ha="center", va="bottom", fontsize=7.2, color=MUTED)

        ax.set_xticks(x)
        ax.set_xticklabels(short_7, fontsize=7.2, rotation=25, ha="right", rotation_mode="anchor")
        ax.get_xticklabels()[0].set_color(BRICK)
        ax.get_xticklabels()[0].set_fontweight("bold")
        if c_idx == 0:
            ax.set_ylabel("MAE ↓", fontsize=8.4, fontweight="bold")
        add_panel_label(ax, plet, vt, pad=6, fontsize=8.9)

    # Bottom panel d: 7-lineage DMR Recall & F1 monochrome blue heatmap + colorbar
    dmr_methods = ["scMeReg-Full", "RNA-kNN", "MLP", "Ridge", "scBOND", "scVAEIT"]
    rec_m = np.zeros((len(dmr_methods), 3))
    f1_m = np.zeros((len(dmr_methods), 3))
    for i, m in enumerate(dmr_methods):
        for j, vw in enumerate(views):
            r = df_d[(df_d["method"] == m) & (df_d["view"] == vw)]
            rec_m[i, j] = float(r["recall"].iloc[0]) if len(r) else np.nan
            f1_m[i, j] = float(r["f1"].iloc[0]) if len(r) else np.nan

    im = None
    for pidx, (mat, subh, fmt_fn, xlbls) in enumerate([
        (rec_m, "Same-direction DMR Recall (%)", lambda v: f"{v*100:.1f}%", ["Promoter\nRecall", "Gene body\nRecall", "Enhancer\nRecall"]),
        (f1_m,  "DMR F1 Score",                  lambda v: f"{v:.2f}",      ["Promoter\nF1", "Gene body\nF1", "Enhancer\nF1"]),
    ]):
        ax = fig.add_subplot(gs_bot[0, pidx])
        im = ax.imshow(mat, cmap=MONOCHROME_BLUE, vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(dmr_methods)):
            for j in range(3):
                v = mat[i, j]
                tc = luminance_text_color(MONOCHROME_BLUE(v))
                ax.text(j, i, fmt_fn(v), ha="center", va="center", fontsize=8.1,
                        fontweight="bold" if i == 0 else "normal", color=tc)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(xlbls, fontsize=7.8)
        ax.set_yticks(np.arange(len(dmr_methods)))
        if pidx == 0:
            ax.set_yticklabels(dmr_methods, fontsize=8.3)
            ax.get_yticklabels()[0].set_color(BRICK)
            ax.get_yticklabels()[0].set_fontweight("bold")
            add_panel_label(ax, "d", "7-lineage DMR recovery (1,113 promoter · 5,090 gene body · 1,052 enhancer)", pad=8, fontsize=8.9)
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0, pad=5)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(dmr_methods), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="minor", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)

    cax = fig.add_subplot(gs_bot[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cb.ax.tick_params(labelsize=7.3, length=2.5)
    cb.outline.set_edgecolor(AXIS)
    cb.outline.set_linewidth(0.6)

    # Compact legend under subtitle
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=c,
               markeredgecolor=INK, markeredgewidth=0.75, markersize=6.2, label=m)
        for m, c in zip(methods_7, colors)
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.072, 0.892),
        ncol=7, frameon=False, fontsize=7.4, handletextpad=0.35, columnspacing=0.95,
    )

    add_footnote(
        fig,
        "Region mean predicts constant per-region averages (0 DMRs). scMeReg-Full achieves #1 parametric enhancer MAE (0.059) and 93.3% / 83.9% / 96.7% DMR recall, while scBOND (3.6%) and scVAEIT (1.4%) collapse.",
        left=0.075, y=0.015, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "Fig4a_MouseEmbryo_7methods_prediction_and_DMR")


# ═══════════════════════════════════════════════════════════════════════════
# 5. Fig4b: Streamlined 2-Metric (MAE + Pearson r) Same-Cell Masking Imputation
# ═══════════════════════════════════════════════════════════════════════════
def render_fig4b_masking_2metrics():
    orig = pd.read_csv(ROOT / "paper_package_v20261214/03_Fig3_same_cell_imputation/tables/Fig5abc_GSE_mCG_overall.csv")
    mmlp = pd.read_csv(ROOT / "paper_package_v20261214/03_Fig3_same_cell_imputation/tables/FIG5_MASKED_MLP_SUMMARY.csv")
    sv = pd.read_csv(ROOT / "paper_package_v20261214/03_Fig3_same_cell_imputation/tables/FIG5_SCVAEIT_SUMMARY.csv")

    mmlp = mmlp[(mmlp["dataset"] == "GSE140493") & (mmlp["scope"] == "mCG")].copy()
    sv = sv[(sv["dataset"] == "GSE140493") & (sv["scope"] == "mCG")].copy()
    orig["method"] = orig["method"].replace({"Region-mean": "Region mean"})

    df = pd.concat([
        orig[["mask_pct", "method", "mae", "pearson"]],
        mmlp[["mask_pct", "method", "mae", "pearson"]],
        sv[["mask_pct", "method", "mae", "pearson"]],
    ], ignore_index=True)

    methods = ["scMeReg-Full", "scVAEIT", "Masked-MLP", "RNA-kNN", "KNNImputer", "Region mean"]
    fracs = [10, 30, 50, 70, 90]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.05))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.72, bottom=0.18, wspace=0.26)

    add_header(
        fig,
        "Same-cell regional mCG imputation across 10%–90% masking",
        "GSE140493 (4,357 nuclei) · 6 unified methods · Held-out masked entries (coverage ≥ 5)",
        left=0.08, top=0.962, title_size=11.6, sub_size=8.0,
    )

    for idx, (met, plet, title, ylabel) in enumerate([
        ("mae",     "a", "MAE ↓",       "Masked mCG MAE ↓"),
        ("pearson", "b", "Pearson r ↑", "Masked mCG Pearson r ↑"),
    ]):
        ax = axes[idx]
        style_axes(ax, grid_axis="y")
        # Subtle shading over realistic 10–70% masking regime
        ax.axvspan(8, 72, color=BRICK, alpha=0.04, zorder=0, lw=0)

        for m in methods:
            sub = df[df["method"] == m].set_index("mask_pct").reindex(fracs)
            y = sub[met].to_numpy(float)
            col, mk, ls = PREDICTION_METHOD_STYLE[m]
            is_ours = m == "scMeReg-Full"
            ax.plot(
                fracs, y,
                color=col,
                linestyle="-" if is_ours else ls,
                linewidth=2.35 if is_ours else 1.35,
                marker=mk,
                markersize=5.6 if is_ours else 4.3,
                markeredgecolor="white" if is_ours else col,
                markeredgewidth=0.7 if is_ours else 0.0,
                alpha=1.0 if is_ours else 0.85,
                zorder=5 if is_ours else 3,
                label=m,
            )

        ax.set_xticks(fracs)
        ax.set_xticklabels([f"{f}%" for f in fracs], fontsize=8.0)
        ax.set_xlim(5, 95)
        ax.set_xlabel("Masked methylation region fraction", fontsize=8.3)
        ax.set_ylabel(ylabel, fontsize=8.4, fontweight="bold")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        add_panel_label(ax, plet, title, pad=7, fontsize=9.1)

    handles = [
        Line2D([0], [0], color=PREDICTION_METHOD_STYLE[m][0],
               linestyle="-" if m == "scMeReg-Full" else PREDICTION_METHOD_STYLE[m][2],
               linewidth=2.2 if m == "scMeReg-Full" else 1.4,
               marker=PREDICTION_METHOD_STYLE[m][1], markersize=5.2, label=m)
        for m in methods
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.076, 0.86),
        ncol=6, frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=1.0,
    )
    add_footnote(
        fig,
        "scMeReg-Full achieves the lowest overall mCG MAE at 10%–30% masking (0.153–0.155), matches scVAEIT at 50% (0.160 vs 0.159), and outperforms RNA-kNN/KNNImputer/Region mean through 70% masking (shaded band). Full curves in Fig. S7–S8.",
        left=0.08, y=0.02, fontsize=7.1,
    )
    save_pub_fig(fig, OUT_SUITE / "Fig4b_GSE140493_6methods_masking_imputation")


# ═══════════════════════════════════════════════════════════════════════════
# 6. Fig7c: Polished Coverage-Gating Weight & Beta-Binomial Kappa Mechanism
# ═══════════════════════════════════════════════════════════════════════════
def render_fig7c_gating_and_kappa():
    cells = pd.read_csv(ROOT / "mechanism_audit/data/gating_per_cell_table.csv.gz")
    corr = pd.read_csv(ROOT / "mechanism_audit/data/gating_vs_coverage_correlations.csv")
    kappa = pd.read_csv(ROOT / "mechanism_audit/data/concentration_kappa_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.85))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.76, bottom=0.19, wspace=0.28)

    add_header(
        fig,
        "Learned coverage-gating fusion weights and regional Beta–Binomial overdispersion",
        r"Direct internal parameter audit of locked scMeReg-Full models · Monotonic coverage-adaptive weighting & view-specific $\kappa_r$",
        left=0.068, top=0.965, title_size=11.4, sub_size=8.0,
    )

    for idx, (ds, plet, title, col_pt) in enumerate([
        ("GSE140493", "a", "GSE140493 · Gate weight vs coverage", STEEL),
        ("PBMC",      "b", "PBMC · Gate weight vs coverage",      PLUM),
    ]):
        ax = axes[idx]
        style_axes(ax, grid_axis="y")
        sub = cells[cells["dataset"] == ds].copy()
        rho_row = corr[(corr["dataset"] == ds) & (corr["gate_view"] == "methyl_gate_sum") & (corr["x_feature"] == "total_methyl_cov")]
        rho = float(rho_row["spearman_rho"].iloc[0])

        ax.scatter(
            sub["log10_total_methyl_cov"], sub["methyl_gate_sum"],
            s=6, color=col_pt, alpha=0.22, edgecolors="none", rasterized=True, zorder=2,
        )
        # Coverage decile mean ± 1 SD trendline
        dec = sub.groupby("cov_decile").agg(
            x=("log10_total_methyl_cov", "mean"),
            y=("methyl_gate_sum", "mean"),
            ysd=("methyl_gate_sum", "std"),
        ).reset_index()
        ax.errorbar(
            dec["x"], dec["y"], yerr=dec["ysd"],
            color=BRICK, lw=1.75, marker="o", markersize=4.2,
            markerfacecolor=BRICK, markeredgecolor="white", markeredgewidth=0.6,
            capsize=2.0, elinewidth=1.0, zorder=4,
        )
        ax.text(
            0.05, 0.94, f"Spearman ρ = {rho:.3f}\nP < 10⁻³⁰⁰",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=7.4, fontweight="bold", color=BRICK,
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#D8A7A5", lw=0.7, alpha=0.92),
        )
        ax.set_xlabel(r"$\log_{10}(1 + \mathrm{total\ cellular\ methylation\ coverage})$", fontsize=7.8)
        if idx == 0:
            ax.set_ylabel(r"Total methylation gate weight ($1 - \alpha_{\mathrm{RNA}}$)", fontsize=8.0, fontweight="bold")
        add_panel_label(ax, plet, title, pad=7, fontsize=8.8)

    # Panel c: Learned Beta-Binomial concentration kappa_r (median + IQR + Q10–Q90 whiskers, minimalist point-range!)
    ax3 = axes[2]
    style_axes(ax3, grid_axis="y")
    kg = kappa[kappa["dataset"] == "GSE140493"].copy()
    order = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG", "promoter_mCH", "gene_body_mCH", "enhancer_mCH"]
    xlbls = ["Prom.\nmCG", "Body\nmCG", "Enh.\nmCG", "Prom.\nmCH", "Body\nmCH", "Enh.\nmCH"]
    kg = kg.set_index("view").reindex(order)

    xs = np.arange(len(order))
    for i, vw in enumerate(order):
        r = kg.loc[vw]
        col = STEEL if "mCG" in vw else OCHRE
        # Q10-Q90 thin whisker
        ax3.plot([i, i], [r["kappa_q10"], r["kappa_q90"]], color=AXIS, lw=1.0, zorder=2)
        # IQR thick segment
        ax3.plot([i, i], [r["kappa_q25"], r["kappa_q75"]], color=col, lw=4.2, solid_capstyle="round", alpha=0.65, zorder=3)
        # Median square marker
        ax3.scatter([i], [r["kappa_median"]], marker="s", s=46, facecolor=col, edgecolor=INK, lw=0.85, zorder=4)

    ax3.axvline(2.5, color=GRID, linestyle="--", lw=0.9)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(xlbls, fontsize=7.4)
    ax3.set_xlim(-0.6, 5.6)
    ax3.set_ylim(5.2, 13.8)
    ax3.set_ylabel(r"Learned $\kappa_r$ (median, IQR, Q10–Q90)", fontsize=8.0, fontweight="bold")
    add_panel_label(ax3, "c", r"GSE140493 · Overdispersion $\kappa_r$", pad=7, fontsize=8.8)

    # Tiny legend inside panel c
    ax3.legend(
        handles=[
            Patch(facecolor=STEEL, edgecolor=INK, lw=0.6, label="mCG views"),
            Patch(facecolor=OCHRE, edgecolor=INK, lw=0.6, label="mCH views"),
        ],
        loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.0,
    )

    add_footnote(
        fig,
        "a–b, Methylation fusion weight rises strictly monotonically with per-cell CpG coverage (decile mean ± 1 SD). c, Higher κ_r indicates tighter dispersion around region-level Beta–Binomial means.",
        left=0.068, y=0.018, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "Fig7c_gating_and_concentration_mechanism")


# ═══════════════════════════════════════════════════════════════════════════
# 7. FigS4a: Missing GSE140493 mCH 7-Method 5-Fold Point-Range (3 Regions)
# ═══════════════════════════════════════════════════════════════════════════
def render_figS4a_gse_mch_point_range():
    orig = pd.read_csv(ROOT / "unseeded_cell_predict/data/formal/COMPARISON_BY_CONDITION.csv")
    orig = orig[(orig["dataset"] == "GSE140493") & (orig["subset"] == "coverage_ge5")].copy()
    orig["fold"] = orig["fold"].astype(int) + 1
    orig["method"] = orig["method"].replace({"Region-mean": "Region mean"})

    rm = pd.read_csv(ROOT / "prediction_baselines/fig4_unseen_cell/FIG4_RIDGE_MLP_BY_FOLD.csv")
    sb = pd.read_csv(ROOT / "prediction_baselines/scbond/FIG4_SCBOND_BY_FOLD.csv")
    sv = pd.read_csv(ROOT / "prediction_baselines/scvaeit/fig4_unseen_cell/FIG4_SCVAEIT_BY_FOLD.csv")
    cols = ["fold", "scope", "method", "mae", "pearson"]
    df = pd.concat([
        orig[cols],
        rm[rm["dataset"] == "GSE140493"][cols],
        sb[sb["dataset"] == "GSE140493"][cols],
        sv[sv["dataset"] == "GSE140493"][cols],
    ], ignore_index=True)

    methods = ["scMeReg-Full", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Region mean"]
    short_labels = ["scMeReg", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Mean"]
    scopes = ["promoter_mCH", "gene_body_mCH", "enhancer_mCH"]
    scope_titles = ["Promoter mCH", "Gene body mCH", "Enhancer mCH"]
    fold_offsets = np.array([-0.15, -0.075, 0.0, 0.075, 0.15])

    fig, axes = plt.subplots(2, 3, figsize=(10.35, 5.45), sharex=True)
    fig.subplots_adjust(left=0.078, right=0.985, top=0.79, bottom=0.17, wspace=0.25, hspace=0.22)

    add_header(
        fig,
        "GSE140493 · Unseen-cell regional non-CG (mCH) prediction across 7 unified methods",
        "Human frontal cortex (4,357 nuclei)  ·  8,000 RNA HVGs  ·  5-fold CV (coverage ≥ 5)  ·  Squares: mean ± 1 SD; dots: folds",
        left=0.078, top=0.968, title_size=11.6, sub_size=8.0,
    )

    x = np.arange(len(methods))
    colors = [PREDICTION_METHOD_STYLE[m][0] for m in methods]

    for c_idx, (sc, stitle, plet) in enumerate(zip(scopes, scope_titles, ("a", "b", "c"))):
        sub = df[df["scope"] == sc]
        for r_idx, (metric, ylabel) in enumerate([("mae", "MAE ↓"), ("pearson", "Pearson r ↑")]):
            ax = axes[r_idx, c_idx]
            style_axes(ax, grid_axis="y")
            ax.axvspan(-0.46, 0.46, color=BRICK, alpha=0.055, zorder=0, lw=0)

            means, sds, all_vals = [], [], []
            for m_idx, m in enumerate(methods):
                fvals = sub[sub["method"] == m].sort_values("fold")[metric].to_numpy(float)
                mu, sd = float(np.mean(fvals)), float(np.std(fvals, ddof=1))
                means.append(mu); sds.append(sd); all_vals.extend(fvals.tolist())
                col = colors[m_idx]
                ax.scatter(m_idx + fold_offsets[:len(fvals)], fvals, s=20, color=col, alpha=0.42, edgecolors="none", zorder=2)
                ax.plot([m_idx, m_idx], [mu - sd, mu + sd], color=INK, lw=1.3 if m_idx == 0 else 1.1, zorder=3)
                ax.scatter([m_idx], [mu], marker="s", s=52 if m_idx == 0 else 40, facecolor=col, edgecolor=INK, lw=1.0 if m_idx == 0 else 0.8, zorder=4)

            ax.axhline(means[0], color=BRICK, linestyle="--", lw=0.80, alpha=0.40, zorder=1)
            vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
            span = max(vmax - vmin, 0.005)
            ax.set_ylim(vmin - 0.18 * span, vmax + 0.25 * span)
            ax.set_xlim(-0.58, len(methods) - 0.42)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.tick_params(axis="y", labelsize=7.6)
            ax.text(0, means[0] + sds[0] + 0.045 * span, f"{means[0]:.3f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BRICK)
            if r_idx == 0:
                add_panel_label(ax, plet, stitle, pad=7, fontsize=9.1)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold")
            if r_idx == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(short_labels, fontsize=7.3, rotation=24, ha="right", rotation_mode="anchor")
                ax.get_xticklabels()[0].set_color(BRICK)
                ax.get_xticklabels()[0].set_fontweight("bold")
            else:
                ax.tick_params(axis="x", length=0)

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=c,
               markeredgecolor=INK, markeredgewidth=0.75, markersize=6.4, label=m)
        for m, c in zip(methods, colors)
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.048),
               ncol=7, frameon=False, fontsize=7.5, handletextpad=0.35, columnspacing=1.0)
    add_footnote(
        fig,
        "Non-CG (mCH) methylation is low-magnitude (~0.01–0.05) and neuron-specific; while MSE/Gaussian baselines shrink toward zero MAE, scMeReg-Full preserves 80.3% of all mCH DMRs vs 0.3%–0.9% for scBOND/scVAEIT (Fig. 3d).",
        left=0.078, y=0.012, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "FigS4a_GSE140493_mCH_7methods_all_regions")


# ═══════════════════════════════════════════════════════════════════════════
# 8. FigS4b: Missing GSE140493 mCH 7-Control 4-Metric 5-Fold OOF Clustering
# ═══════════════════════════════════════════════════════════════════════════
def render_figS4b_gse_mch_clustering():
    cl_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_OOF_TRANSLATED_CLUSTERING_BY_FOLD.csv")
    mch = cl_df[cl_df["context"] == "mCH"].copy()
    mch["method"] = mch["method"].replace({"Measured_sparse": "Measured (sparse)"})

    cl_methods_cm = ["scMeReg-Full", "scBOND", "scVAEIT", "MLP", "Ridge", "Measured (sparse)", "RNA-kNN"]
    cl_methods_fd = ["scMeReg-Full", "scBOND", "scVAEIT", "Ridge", "MLP", "RNA-kNN"]
    color_map = {
        "scMeReg-Full": BRICK,
        "scBOND": OCHRE,
        "scVAEIT": SAGE,
        "Ridge": TEAL_SOFT,
        "MLP": PLUM,
        "Measured (sparse)": MUTED_SLATE,
        "RNA-kNN": STEEL,
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.45), sharey=True)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.72, bottom=0.16, wspace=0.14)

    add_header(
        fig,
        "GSE140493 · Out-of-fold translated non-CG (mCH) methylome clustering",
        "5-fold unseen-cell mCH translation · 20 cortical cell types · Translucent IQR box + median + individual folds",
        left=0.068, top=0.965, title_size=11.5, sub_size=8.0,
    )

    sub_cm = mch[mch["mode"] == "coverage_matched"]
    draw_fig2a_boxplots(axes[0], sub_cm, cl_methods_cm, color_map=color_map, ylim=(0.15, 0.78))
    axes[0].set_ylabel("Agreement with 20 cortical types ↑", fontsize=8.4, fontweight="bold")
    add_panel_label(axes[0], "a", "Coverage-matched mCH clustering ↑", pad=8, fontsize=9.1)

    sub_fd = mch[mch["mode"] == "full_translated_dense"]
    draw_fig2a_boxplots(axes[1], sub_fd, cl_methods_fd, color_map=color_map, ylim=(0.15, 0.78))
    add_panel_label(axes[1], "b", "Full translated dense mCH clustering ↑", pad=8, fontsize=9.1)

    for ax_i, sub_df in ((axes[0], sub_cm), (axes[1], sub_fd)):
        for gi, met in enumerate(("ARI", "NMI", "AMI", "FMI")):
            mu = sub_df[sub_df["method"] == "scMeReg-Full"][met].mean()
            vmax = sub_df[sub_df["method"] == "scMeReg-Full"][met].max()
            ax_i.text(gi - 0.34, vmax + 0.015, f"{mu:.3f}", ha="center", va="bottom",
                      fontsize=7.0, fontweight="bold", color=BRICK)

    handles = [Patch(facecolor=color_map[m], edgecolor=color_map[m], alpha=0.85, label=m) for m in cl_methods_cm]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.064, 0.865),
               ncol=7, frameon=False, fontsize=7.4, handlelength=1.05, columnspacing=1.0)
    add_footnote(
        fig,
        "scMeReg-Full leads ARI/FMI on coverage-matched mCH (0.528/0.573) and ranks #1 among all standard methods on all 4 full-translated dense mCH metrics (0.506/0.701/0.673/0.556).",
        left=0.068, y=0.02, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "FigS4b_GSE140493_mCH_OOF_clustering")


# ═══════════════════════════════════════════════════════════════════════════
# 9. FigS4c: Dedicated rawMC Fair-Input Audit Panel
# ═══════════════════════════════════════════════════════════════════════════
def render_figS4c_rawmc_audit():
    cov_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_coverage_bins_baseline_comparison.csv")
    dmr_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_20type_DMR_baseline_comparison.csv")
    cl_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_OOF_TRANSLATED_CLUSTERING_SUMMARY.csv")
    cl_cm = cl_df[(cl_df["context"] == "mCG") & (cl_df["mode"] == "coverage_matched")].set_index("method")

    audit_methods = ["scMeReg-Full", "scBOND", "scBOND_rawMC", "Ridge", "Ridge_rawMC"]
    bins = ["1-2", "3-4", "5-9", "10-19", ">=20"]
    bin_labels = ["1–2", "3–4", "5–9", "10–19", "≥20"]

    fig = plt.figure(figsize=(11.2, 4.10))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.05, 1.15, 0.90), left=0.062, right=0.985, top=0.72, bottom=0.18, wspace=0.28)

    add_header(
        fig,
        "Fair raw-rate input audit (rawMC vs default preprocessing)",
        "GSE140493 · Direct comparison of scBOND & Ridge trained on raw mC/cov methylation ratios against scMeReg-Full",
        left=0.062, top=0.965, title_size=11.5, sub_size=8.0,
    )

    # Panel a: Coverage-stratified MAE
    ax1 = fig.add_subplot(gs[0, 0])
    style_axes(ax1, grid_axis="y")
    x = np.arange(len(bins))
    for m in audit_methods:
        sub = cov_df[cov_df["method"] == m].set_index("coverage_bin").reindex(bins)
        col, mk, ls = PREDICTION_METHOD_STYLE[m]
        is_ours = m == "scMeReg-Full"
        ax1.plot(x, sub["mae_mean"], color=col, linestyle="-" if is_ours else ls,
                 lw=2.2 if is_ours else 1.35, marker=mk, markersize=5.2 if is_ours else 4.2, label=m)
    ax1.set_xticks(x); ax1.set_xticklabels(bin_labels, fontsize=7.8)
    ax1.set_xlabel("Observed CpG coverage", fontsize=8.1)
    ax1.set_ylabel("mCG MAE ↓", fontsize=8.3, fontweight="bold")
    add_panel_label(ax1, "a", "Coverage-stratified MAE ↓", pad=7, fontsize=8.9)

    # Panel b: 20-type DMR Recall monochrome heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    scopes = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG", "mCG", "mCH"]
    slbls = ["Prom.\nmCG", "Body\nmCG", "Enh.\nmCG", "All\nmCG", "All\nmCH"]
    mat = np.zeros((len(audit_methods), len(scopes)))
    for i, m in enumerate(audit_methods):
        for j, s in enumerate(scopes):
            r = dmr_df[(dmr_df["method"] == m) & (dmr_df["scope"] == s)]
            mat[i, j] = float(r["recall"].iloc[0]) if len(r) else 0.0
    ax2.imshow(mat, cmap=MONOCHROME_BLUE, vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(len(audit_methods)):
        for j in range(len(scopes)):
            v = mat[i, j]
            ax2.text(j, i, f"{v*100:.1f}%", ha="center", va="center", fontsize=7.6,
                     fontweight="bold" if i == 0 else "normal", color=luminance_text_color(MONOCHROME_BLUE(v)))
    ax2.set_xticks(np.arange(len(scopes))); ax2.set_xticklabels(slbls, fontsize=7.4)
    ax2.set_yticks(np.arange(len(audit_methods))); ax2.set_yticklabels(audit_methods, fontsize=7.8)
    ax2.get_yticklabels()[0].set_color(BRICK); ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.tick_params(length=0, pad=4)
    ax2.set_xticks(np.arange(-0.5, len(scopes), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(audit_methods), 1), minor=True)
    ax2.grid(which="minor", color="white", lw=1.2); ax2.tick_params(which="minor", length=0)
    for sp in ax2.spines.values(): sp.set_visible(False)
    add_panel_label(ax2, "b", "20-type DMR Recall (%) ↑", pad=7, fontsize=8.9)

    # Panel c: Coverage-matched OOF clustering (minimalist horizontal dumbbell ARI -> NMI)
    ax3 = fig.add_subplot(gs[0, 2])
    style_axes(ax3, grid_axis="x")
    ys = np.arange(len(audit_methods))[::-1]
    for yi, m in zip(ys, audit_methods):
        ari, ari_sd = float(cl_cm.loc[m, "ARI_mean"]), float(cl_cm.loc[m, "ARI_std"])
        nmi, nmi_sd = float(cl_cm.loc[m, "NMI_mean"]), float(cl_cm.loc[m, "NMI_std"])
        col = BRICK if m == "scMeReg-Full" else STEEL
        ax3.plot([ari, nmi], [yi, yi], color=AXIS, lw=1.2, zorder=2)
        ax3.errorbar([ari], [yi], xerr=[ari_sd], fmt="o", color=col, markersize=5.8,
                     markeredgecolor=INK, markeredgewidth=0.7, elinewidth=1.0, capsize=2, zorder=4)
        ax3.errorbar([nmi], [yi], xerr=[nmi_sd], fmt="D", color=OCHRE if m == "scMeReg-Full" else "#8FB4D4",
                     markersize=5.4, markeredgecolor=INK, markeredgewidth=0.7, elinewidth=1.0, capsize=2, zorder=4)
    ax3.set_yticks(ys); ax3.set_yticklabels([])
    ax3.tick_params(axis="y", length=0)
    ax3.set_ylim(-0.5, len(audit_methods) - 0.5)
    ax3.set_xlim(0.25, 0.74)
    ax3.set_xlabel("OOF clustering (● ARI · ◆ NMI) ↑", fontsize=7.9)
    add_panel_label(ax3, "c", "OOF clustering (mCG) ↑", pad=7, fontsize=8.9)

    handles = [
        Line2D([0], [0], color=PREDICTION_METHOD_STYLE[m][0],
               linestyle="-" if m == "scMeReg-Full" else PREDICTION_METHOD_STYLE[m][2],
               lw=2.1 if m == "scMeReg-Full" else 1.35,
               marker=PREDICTION_METHOD_STYLE[m][1], markersize=5.0, label=m)
        for m in audit_methods
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.058, 0.865),
               ncol=5, frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=1.15)
    add_footnote(
        fig,
        "Even when given identical raw mC/cov methylation ratios (log1p RNA input), scBOND_rawMC (0.3% enhancer DMR recall) and Ridge_rawMC (0.0%) remain far behind scMeReg-Full (94.0%) and lose on all 5/5 coverage bins (Wilcoxon P = 0.031).",
        left=0.062, y=0.02, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "FigS4c_GSE140493_rawMC_fair_audit")


# ═══════════════════════════════════════════════════════════════════════════
# 10. FigS5a: PBMC Minimalist Point-Range (3 Regions × MAE & Pearson r)
# ═══════════════════════════════════════════════════════════════════════════
def render_figS5a_pbmc_point_range():
    df = pd.read_csv(ROOT / "paper_package_v20261214/02_Fig3_unseen_cell_prediction/tables/UNIFIED_UNSEEN_PBMC_7METHODS.csv")
    df["method"] = df["method"].replace({"Region-mean": "Region mean"})
    # Merge RNA-kNN and Region mean from COMPARISON_BY_CONDITION.csv (PBMC coverage_ge5)
    orig = pd.read_csv(ROOT / "unseeded_cell_predict/data/formal/COMPARISON_BY_CONDITION.csv")
    orig = orig[(orig["dataset"] == "PBMC") & (orig["subset"] == "coverage_ge5")].copy()
    orig["method"] = orig["method"].replace({"Region-mean": "Region mean"})
    orig_agg = orig.groupby(["scope", "method"]).agg(
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
    ).reset_index()
    orig_extra = orig_agg[orig_agg["method"].isin(["RNA-kNN", "Region mean"])]
    df = pd.concat([df[["scope", "method", "mae_mean", "mae_sd", "pearson_mean", "pearson_sd"]], orig_extra], ignore_index=True)

    methods = ["scMeReg-Full", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Region mean"]
    short_7 = ["scMeReg", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Mean"]
    scopes = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"]
    stitles = ["Promoter mCG", "Gene body mCG", "Enhancer mCG"]

    fig, axes = plt.subplots(2, 3, figsize=(10.35, 5.25), sharex=True)
    fig.subplots_adjust(left=0.078, right=0.985, top=0.79, bottom=0.17, wspace=0.25, hspace=0.22)

    add_header(
        fig,
        "PBMC · Unseen-cell regional mCG prediction across 7 unified methods",
        "SeekGene WTJW969 (2,196 cells)  ·  7,000 RNA HVGs  ·  5-fold CV (coverage ≥ 5)  ·  Mean ± 1 SD",
        left=0.078, top=0.968, title_size=11.6, sub_size=8.0,
    )

    x = np.arange(len(methods))
    colors = [PREDICTION_METHOD_STYLE[m][0] for m in methods]

    for c_idx, (sc, stitle, plet) in enumerate(zip(scopes, stitles, ("a", "b", "c"))):
        sub = df[df["scope"] == sc].set_index("method").reindex(methods)
        for r_idx, (mcol, scol, ylabel) in enumerate([
            ("mae_mean",     "mae_sd",     "MAE ↓"),
            ("pearson_mean", "pearson_sd", "Pearson r ↑"),
        ]):
            ax = axes[r_idx, c_idx]
            style_axes(ax, grid_axis="y")
            ax.axvspan(-0.46, 0.46, color=BRICK, alpha=0.055, zorder=0, lw=0)

            mus = sub[mcol].to_numpy(float)
            sds = sub[scol].fillna(0.0).to_numpy(float)
            ax.axhline(mus[0], color=BRICK, linestyle="--", lw=0.80, alpha=0.40, zorder=1)
            for mi in range(len(methods)):
                if np.isnan(mus[mi]):
                    continue
                ax.plot([mi, mi], [mus[mi] - sds[mi], mus[mi] + sds[mi]],
                        color=INK, lw=1.3 if mi == 0 else 1.1, solid_capstyle="round", zorder=3)
                ax.scatter([mi], [mus[mi]], marker="s", s=52 if mi == 0 else 40,
                           facecolor=colors[mi], edgecolor=INK, lw=1.0 if mi == 0 else 0.8, zorder=4)

            vmin = float(np.nanmin(mus - sds))
            vmax = float(np.nanmax(mus + sds))
            span = max(vmax - vmin, 0.01)
            ax.set_ylim(vmin - 0.22 * span, vmax + 0.26 * span)
            ax.set_xlim(-0.58, len(methods) - 0.42)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.tick_params(axis="y", labelsize=7.6)
            if r_idx == 0 and c_idx == 2:
                ax.text(0, mus[0] - sds[0] - 0.05 * span, f"{mus[0]:.3f}",
                        ha="center", va="top", fontsize=7.6, fontweight="bold", color=BRICK)
            else:
                ax.text(0, mus[0] + sds[0] + 0.05 * span, f"{mus[0]:.3f}",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BRICK)
            if r_idx == 0:
                add_panel_label(ax, plet, stitle, pad=7, fontsize=9.1)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold")
            if r_idx == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(short_7, fontsize=7.3, rotation=24, ha="right", rotation_mode="anchor")
                ax.get_xticklabels()[0].set_color(BRICK)
                ax.get_xticklabels()[0].set_fontweight("bold")
            else:
                ax.tick_params(axis="x", length=0)

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=c,
               markeredgecolor=INK, markeredgewidth=0.75, markersize=6.4, label=m)
        for m, c in zip(methods, colors)
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.048),
               ncol=7, frameon=False, fontsize=7.5, handletextpad=0.35, columnspacing=1.0)
    add_footnote(
        fig,
        "PBMC exhibits extreme baseline sparsity (~1.6–2.0x lower cell-type methylation variance than brain); scMeReg-Full achieves #1 enhancer MAE (0.0510) across all 7 unified methods.",
        left=0.078, y=0.012, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "FigS5a_PBMC_7methods_all_regions")


def main():
    render_fig3c_delta_scatter()
    render_fig3b_coverage_and_clustering()
    render_fig3d_dmr_heatmap()
    render_fig4a_mouse_embryo()
    render_fig4b_masking_2metrics()
    render_fig7c_gating_and_kappa()
    render_figS4a_gse_mch_point_range()
    render_figS4b_gse_mch_clustering()
    render_figS4c_rawmc_audit()
    render_figS5a_pbmc_point_range()
    print("\n[ALL 10 PANELS RENDERED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
