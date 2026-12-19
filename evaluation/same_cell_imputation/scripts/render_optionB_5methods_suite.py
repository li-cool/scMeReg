#!/usr/bin/env python3
"""Sync newly retrained MouseEmbryo (bs=16) 5-fold results into canonical tables
AND render the unified Option-B (5 core methods, no MLP/Ridge/Masked-MLP) publication suite:
  Main:
    - Fig3a_GSE140493_5methods_all_regions (5-fold point-range + dots)
    - Fig3b_GSE140493_coverage_and_OOF_clustering (4 standard methods cov + 5 controls 4-metric Fig2A boxplot)
    - Fig3c_GSE140493_Delta_mCG_collapse_scatter (3-panel triptych: scMeReg-Full | scVAEIT | scBOND, |Delta-mCG|<0.25)
    - Fig3d_GSE140493_20type_DMR_PR_quadrant (4-panel PR quadrant with iso-F1, 4 non-constant methods)
    - Fig4a_GSE140493_5methods_masking_imputation (2-metric MAE + Pearson r, 5 core methods)
  Supplement:
    - FigS4a_GSE140493_mCH_5methods_all_regions
    - FigS4b_GSE140493_mCH_OOF_clustering
    - FigS4c_GSE140493_rawMC_fair_audit (scMeReg-Full vs scBOND vs scBOND_rawMC)
    - FigS5a_MouseEmbryo_5methods_prediction_and_DMR (NEW bs=16 5-fold results!)
    - FigS5b_PBMC_5methods_all_regions
    - FigS7_MouseEmbryo_and_PBMC_masking (5 core methods, no Masked-MLP)
    - FigS8d_GSE140493_5methods_masking_4metrics
"""

from __future__ import annotations

import shutil
import sys
import os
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

ROOT = Path(os.environ.get("SCMEREG_ROOT", str(Path(__file__).resolve().parents[3])))
PUB_DIR = ROOT / "figures_publication_v20261214"
OUT_B = PUB_DIR / "suite_optionB_5methods_v20261214"
OUT_B.mkdir(parents=True, exist_ok=True)
PKG = ROOT / "paper_package"

sys.path.insert(0, str(PUB_DIR / "code"))
from pub_style import (
    AXIS, BRICK, GRID, INK, MUTED, MUTED_SLATE, NAVY, OCHRE, PLUM,
    PREDICTION_METHOD_STYLE, SAGE, STEEL, WINE,
    add_footnote, add_header, add_panel_label, apply_pub_rcparams,
    luminance_text_color, save_pub_fig, style_axes,
)
from render_fig3_fig4_fig7_suite import draw_fig2a_boxplots
from render_pr_quadrant_upgrades import plot_pr_panel

apply_pub_rcparams()

MONOCHROME_BLUE = LinearSegmentedColormap.from_list(
    "scib_mono_blue",
    ["#F7FAFD", "#DDEBF7", "#A9CDE8", "#5B9BD5", "#246BAE", "#0D407A"],
)


def copy_trio(src_stem: Path, dst_stem: Path):
    dst_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".svg", ".png"):
        s = src_stem.with_suffix(ext)
        if s.is_file():
            shutil.copy2(s, dst_stem.with_suffix(ext))


# ═══════════════════════════════════════════════════════════════════════════
# 0. SYNC NEW MOUSE_EMBRYO (bs=16) CANONICAL TABLES
# ═══════════════════════════════════════════════════════════════════════════
def sync_mouse_embryo_bs16_tables():
    bs16 = ROOT / "mouse_embryo_benchmark/fig4_unseen_cell_bs16"
    new_pf = pd.read_csv(bs16 / "SCMEREG_BS16_PER_FOLD.csv")
    new_dmr = pd.read_csv(bs16 / "SCMEREG_BS16_DMR.csv")
    new_cov = pd.read_csv(bs16 / "SCMEREG_BS16_COVERAGE_BINS.csv")

    agg = new_pf.groupby(["view", "method"]).agg(
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
        r_within_mean=("r_within", "mean"), r_within_sd=("r_within", "std"),
    ).reset_index()

    # Update UNIFIED_UNSEEN_MOUSE_EMBRYO_7METHODS.csv & DMR in both alignment_suite & paper_package
    for target in [
        ROOT / "alignment_suite/unified_tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_7METHODS.csv",
        PKG / "02_Fig3_unseen_cell_prediction/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_7METHODS.csv",
        PKG / "03_Fig4_same_cell_imputation/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_7METHODS.csv",
    ]:
        if target.is_file():
            df = pd.read_csv(target)
            df = df[df["method"] != "scMeReg-Full"]
            df = pd.concat([df, agg[df.columns]], ignore_index=True)
            df = df.sort_values(["view", "mae_mean"]).reset_index(drop=True)
            df.to_csv(target, index=False)

    for target in [
        ROOT / "alignment_suite/unified_tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_DMR_7METHODS.csv",
        PKG / "02_Fig3_unseen_cell_prediction/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_DMR_7METHODS.csv",
        PKG / "03_Fig4_same_cell_imputation/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_DMR_7METHODS.csv",
    ]:
        if target.is_file():
            df = pd.read_csv(target)
            df = df[df["method"] != "scMeReg-Full"]
            df = pd.concat([new_dmr[df.columns], df], ignore_index=True)
            df.to_csv(target, index=False)

    # Also store per-fold & coverage bins in 02_Fig3 tables
    new_pf.to_csv(PKG / "02_Fig3_unseen_cell_prediction/tables/MOUSE_EMBRYO_SCMEREG_BS16_PER_FOLD.csv", index=False)
    new_cov.to_csv(PKG / "02_Fig3_unseen_cell_prediction/tables/MOUSE_EMBRYO_SCMEREG_BS16_COVERAGE_BINS.csv", index=False)
    print("[synced] MouseEmbryo bs=16 canonical tables updated.")


# ═══════════════════════════════════════════════════════════════════════════
# 1. Fig3a & FigS4a: GSE140493 5-Core-Method 5-Fold Point-Range (mCG & mCH)
# ═══════════════════════════════════════════════════════════════════════════
def render_gse_5method_point_range(context: str):
    orig = pd.read_csv(ROOT / "unseeded_cell_predict/data/formal/COMPARISON_BY_CONDITION.csv")
    orig = orig[(orig["dataset"] == "GSE140493") & (orig["subset"] == "coverage_ge5")].copy()
    orig["fold"] = orig["fold"].astype(int) + 1
    orig["method"] = orig["method"].replace({"Region-mean": "Region mean"})

    sb = pd.read_csv(ROOT / "prediction_baselines/scbond/FIG4_SCBOND_BY_FOLD.csv")
    sv = pd.read_csv(ROOT / "prediction_baselines/scvaeit/fig4_unseen_cell/FIG4_SCVAEIT_BY_FOLD.csv")
    cols = ["fold", "scope", "method", "mae", "pearson"]
    df = pd.concat([
        orig[cols],
        sb[sb["dataset"] == "GSE140493"][cols],
        sv[sv["dataset"] == "GSE140493"][cols],
    ], ignore_index=True)

    methods = ["scMeReg-Full", "scVAEIT", "scBOND", "RNA-kNN", "Region mean"]
    short_5 = ["scMeReg", "scVAEIT", "scBOND", "RNA-kNN", "Mean"]
    scopes = [f"promoter_{context}", f"gene_body_{context}", f"enhancer_{context}"]
    stitles = [f"Promoter {context}", f"Gene body {context}", f"Enhancer {context}"]
    fold_offsets = np.array([-0.14, -0.07, 0.0, 0.07, 0.14])

    fig, axes = plt.subplots(2, 3, figsize=(9.9, 5.30), sharex=True)
    fig.subplots_adjust(left=0.082, right=0.985, top=0.79, bottom=0.17, wspace=0.26, hspace=0.22)

    ctx_desc = "mCG" if context == "mCG" else "non-CG (mCH)"
    add_header(
        fig,
        f"GSE140493 · Unseen-cell regional {ctx_desc} prediction across 5 core methods",
        "Human frontal cortex (4,357 nuclei)  ·  8,000 RNA HVGs  ·  5-fold CV (coverage ≥ 5)  ·  Squares: mean ± 1 SD; dots: folds",
        left=0.082, top=0.968, title_size=11.6, sub_size=8.0,
    )

    x = np.arange(len(methods))
    colors = [PREDICTION_METHOD_STYLE[m][0] for m in methods]

    for c_idx, (sc, stitle, plet) in enumerate(zip(scopes, stitles, ("a", "b", "c"))):
        sub = df[df["scope"] == sc]
        for r_idx, (metric, ylabel) in enumerate([("mae", "MAE ↓"), ("pearson", "Pearson r ↑")]):
            ax = axes[r_idx, c_idx]
            style_axes(ax, grid_axis="y")
            ax.axvspan(-0.44, 0.44, color=BRICK, alpha=0.055, zorder=0, lw=0)

            means, sds, all_vals = [], [], []
            for m_idx, m in enumerate(methods):
                fvals = sub[sub["method"] == m].sort_values("fold")[metric].to_numpy(float)
                mu, sd = float(np.mean(fvals)), float(np.std(fvals, ddof=1))
                means.append(mu); sds.append(sd); all_vals.extend(fvals.tolist())
                col = colors[m_idx]
                ax.scatter(m_idx + fold_offsets[:len(fvals)], fvals, s=22, color=col, alpha=0.44, edgecolors="none", zorder=2)
                ax.plot([m_idx, m_idx], [mu - sd, mu + sd], color=INK, lw=1.35 if m_idx == 0 else 1.15, zorder=3)
                ax.scatter([m_idx], [mu], marker="s", s=56 if m_idx == 0 else 44, facecolor=col, edgecolor=INK, lw=1.05 if m_idx == 0 else 0.80, zorder=4)

            ax.axhline(means[0], color=BRICK, linestyle="--", lw=0.80, alpha=0.40, zorder=1)
            vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
            span = max(vmax - vmin, 0.005)
            ylo = vmin - (0.24 * span if (context == "mCG" and c_idx == 2 and r_idx == 0) else 0.16 * span)
            yhi = vmax + (0.34 * span if (context == "mCG" and c_idx == 2 and r_idx == 0) else 0.24 * span)
            ax.set_ylim(ylo, yhi)
            ax.set_xlim(-0.56, len(methods) - 0.44)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.tick_params(axis="y", labelsize=7.7)

            if context == "mCG" and c_idx == 2 and r_idx == 0:
                ax.text(0, means[0] - sds[0] - 0.045 * (yhi - ylo), f"{means[0]:.3f}",
                        ha="center", va="top", fontsize=7.8, fontweight="bold", color=BRICK)
                for ib in (1, 2):
                    ax.text(ib, means[ib] + sds[ib] + 0.03 * (yhi - ylo), f"{means[ib]:.3f}",
                            ha="center", va="bottom", fontsize=7.2, color=MUTED)
                ax.text(0.50, 0.96, "scMeReg #1 · beats all 4 baselines\n5/5 folds (Wilcoxon P = 0.031)",
                        transform=ax.transAxes, ha="center", va="top", fontsize=6.7, color=BRICK,
                        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#E6C5C4", lw=0.65, alpha=0.94))
            else:
                ax.text(0, means[0] + sds[0] + 0.045 * (yhi - ylo), f"{means[0]:.3f}",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BRICK)
                if context == "mCG" and c_idx == 2 and r_idx == 1:
                    for ib in (1, 2):
                        ax.text(ib, means[ib] + sds[ib] + 0.035 * (yhi - ylo), f"{means[ib]:.3f}",
                                ha="center", va="bottom", fontsize=7.2, color=MUTED)

            if r_idx == 0:
                add_panel_label(ax, plet, stitle, pad=7, fontsize=9.2)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold")
            if r_idx == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(short_5, fontsize=7.6, rotation=22, ha="right", rotation_mode="anchor")
                ax.get_xticklabels()[0].set_color(BRICK); ax.get_xticklabels()[0].set_fontweight("bold")
            else:
                ax.tick_params(axis="x", length=0)

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=c,
               markeredgecolor=INK, markeredgewidth=0.75, markersize=6.6, label=m)
        for m, c in zip(methods, colors)
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.048),
               ncol=5, frameon=False, fontsize=7.8, handletextpad=0.40, columnspacing=1.25)

    foot = (
        "scMeReg-Full ranks #1 on both enhancer MAE (0.129) and enhancer Pearson r (0.858) across all 5 core methods (5/5 folds, one-sided paired Wilcoxon P = 0.031)."
        if context == "mCG"
        else "Non-CG (mCH) methylation is low-magnitude (~0.01–0.05) and neuron-specific; while Gaussian/MSE models shrink toward zero, scMeReg-Full recovers 80.3% of mCH DMRs vs 0.3%–0.9% for scBOND/scVAEIT."
    )
    add_footnote(fig, foot, left=0.082, y=0.012, fontsize=7.2)

    stem = "Fig3a_GSE140493_5methods_all_regions" if context == "mCG" else "FigS4a_GSE140493_mCH_5methods_all_regions"
    save_pub_fig(fig, OUT_B / stem)


# ═══════════════════════════════════════════════════════════════════════════
# 2. Fig3b: Clean 4-Method Coverage MAE + 5-Control 4-Metric OOF Clustering
# ═══════════════════════════════════════════════════════════════════════════
def render_fig3b_5methods():
    cov_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_coverage_bins_baseline_comparison.csv")
    cl_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_OOF_TRANSLATED_CLUSTERING_BY_FOLD.csv")
    cl_mcg = cl_df[(cl_df["context"] == "mCG") & (cl_df["mode"] == "coverage_matched")].copy()
    cl_mcg["method"] = cl_mcg["method"].replace({"Measured_sparse": "Measured (sparse)"})

    cov_methods = ["scMeReg-Full", "scVAEIT", "scBOND", "RNA-kNN"]
    cl_methods = ["scMeReg-Full", "scBOND", "scVAEIT", "Measured (sparse)", "RNA-kNN"]
    bins = ["1-2", "3-4", "5-9", "10-19", ">=20"]
    bin_labels = ["1–2", "3–4", "5–9", "10–19", "≥20"]
    color_map = {
        "scMeReg-Full": BRICK,
        "scBOND": OCHRE,
        "scVAEIT": SAGE,
        "Measured (sparse)": MUTED_SLATE,
        "RNA-kNN": STEEL,
    }

    fig = plt.figure(figsize=(10.8, 4.45))
    gs = fig.add_gridspec(1, 2, width_ratios=(0.95, 1.25), left=0.068, right=0.985, top=0.72, bottom=0.175, wspace=0.25)

    add_header(
        fig,
        "Coverage robustness and translated methylome cell-identity preservation",
        "GSE140493 · 5-fold unseen-cell mCG translation · Core multimodal models & non-parametric baselines",
        left=0.068, top=0.965, title_size=11.6, sub_size=8.0,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    style_axes(ax1, grid_axis="y")
    x = np.arange(len(bins))
    ax1.axvspan(-0.25, 2.35, color=BRICK, alpha=0.045, zorder=0, lw=0)
    ax1.text(1.05, 0.244, "Sparse regime (C = 1–9)", ha="center", va="top",
             fontsize=6.9, color=BRICK, style="italic", alpha=0.85)

    end_ys = {}
    for m in cov_methods:
        sub = cov_df[cov_df["method"] == m].set_index("coverage_bin").reindex(bins)
        y = sub["mae_mean"].to_numpy(float)
        col, mk, ls = PREDICTION_METHOD_STYLE[m]
        is_ours = m == "scMeReg-Full"
        ax1.plot(x, y, color=col, linestyle="-" if is_ours else ls,
                 lw=2.4 if is_ours else 1.35, marker=mk, markersize=5.8 if is_ours else 4.3,
                 markeredgecolor="white" if is_ours else col, markeredgewidth=0.75 if is_ours else 0.0,
                 alpha=1.0 if is_ours else 0.85, zorder=5 if is_ours else 3)
        end_ys[m] = float(y[-1])

    label_targets = {"RNA-kNN": 0.1715, "scMeReg-Full": 0.1500, "scVAEIT": 0.1412, "scBOND": 0.1338}
    for m in cov_methods:
        ty = label_targets[m]
        ax1.plot([4.04, 4.14], [end_ys[m], ty], color=color_map[m], lw=0.65, alpha=0.65)
        ax1.text(4.18, ty, "scMeReg" if m == "scMeReg-Full" else m, va="center", ha="left",
                 fontsize=7.3, fontweight="bold" if m == "scMeReg-Full" else "normal", color=color_map[m])

    ax1.set_xticks(x); ax1.set_xticklabels(bin_labels, fontsize=8.0)
    ax1.set_xlim(-0.22, 5.10); ax1.set_ylim(0.128, 0.249)
    ax1.set_xlabel("Observed CpG coverage per region", fontsize=8.3)
    ax1.set_ylabel("mCG MAE ↓", fontsize=8.5, fontweight="bold")
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    add_panel_label(ax1, "a", "MAE across observed CpG coverage bins ↓", pad=8, fontsize=9.1)

    ax2 = fig.add_subplot(gs[0, 1])
    draw_fig2a_boxplots(ax2, cl_mcg, cl_methods, metrics=("ARI", "NMI", "AMI", "FMI"),
                        color_map=color_map, ylim=(0.15, 0.74))
    ax2.set_ylabel("Agreement with 20 cortical types ↑", fontsize=8.5, fontweight="bold")
    add_panel_label(ax2, "b", "OOF translated methylome clustering (5 folds) ↑", pad=8, fontsize=9.1)
    for gi, met in enumerate(("ARI", "NMI", "AMI", "FMI")):
        mu = cl_mcg[cl_mcg["method"] == "scMeReg-Full"][met].mean()
        vmax = cl_mcg[cl_mcg["method"] == "scMeReg-Full"][met].max()
        ax2.text(gi - 0.30, vmax + 0.018, f"{mu:.3f}", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=BRICK)

    handles = [Patch(facecolor=color_map[m], edgecolor=color_map[m], alpha=0.85, label=m) for m in cl_methods]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.064, 0.865),
               ncol=5, frameon=False, fontsize=7.7, handlelength=1.1, columnspacing=1.2)
    add_footnote(
        fig,
        "a, scMeReg-Full ranks #1 across low-to-moderate coverage (C = 1–19). b, Coverage-matched OOF clustering (5 folds, IQR box + median + folds); scMeReg-Full ranks #1 on all 4 metrics (ARI 0.509, NMI 0.678, AMI 0.650, FMI 0.554).",
        left=0.068, y=0.018, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_B / "Fig3b_GSE140493_coverage_and_OOF_clustering")


# ═══════════════════════════════════════════════════════════════════════════
# 3. Fig3c: Ultra-Clean 3-Panel Enhancer Delta-mCG Triptych (scMeReg | scVAEIT | scBOND)
# ═══════════════════════════════════════════════════════════════════════════
def render_fig3c_3panel_triptych():
    df = pd.read_csv(PKG / "02_Fig3_unseen_cell_prediction/tables/GSE140493_ENHANCER_DMR_DELTA_SCATTER.csv.gz")
    methods = [
        ("scMeReg-Full", "a", "scMeReg-Full (Beta–Binomial)"),
        ("scVAEIT",      "b", "scVAEIT (generative baseline)"),
        ("scBOND",       "c", "scBOND (generative baseline)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.695, bottom=0.18, wspace=0.14)

    add_header(
        fig,
        "Enhancer ΔmCG effect-size preservation breaks the mean-collapse trap",
        "GSE140493 · 20 cortical cell types · 13,782 eligible one-vs-rest enhancer tests (5,327 measured DMRs, |ΔmCG| ≥ 0.25, BH q ≤ 0.05)",
        left=0.072, top=0.968, title_size=11.6, sub_size=8.0,
    )

    lim, thresh = 0.82, 0.25
    xs_line = np.linspace(-0.76, 0.76, 200)

    for idx, (m, plet, title) in enumerate(methods):
        ax = axes[idx]
        sub = df[df["method"] == m]
        bg = sub[sub["measured_call"] == 0]
        hypo = sub[sub["measured_call"] == -1]
        hyper = sub[sub["measured_call"] == 1]
        dmr = sub[sub["measured_call"] != 0]

        ax.axhspan(-thresh, thresh, color="#ECEFF3", alpha=0.58, zorder=0, lw=0)
        ax.axhline(thresh, color="#8D99A6", linestyle=":", lw=0.80, zorder=1)
        ax.axhline(-thresh, color="#8D99A6", linestyle=":", lw=0.80, zorder=1)
        ax.axhline(0.0, color=AXIS, lw=0.50, alpha=0.65, zorder=1)
        ax.axvline(0.0, color=AXIS, lw=0.50, alpha=0.65, zorder=1)
        ax.plot([-lim, lim], [-lim, lim], color=NAVY, linestyle="--", lw=0.85, alpha=0.55, zorder=2)

        ax.scatter(bg["measured_effect"], bg["predicted_effect"], s=4.0, color="#C9D1D9", alpha=0.28, edgecolors="none", rasterized=True, zorder=2)
        ax.scatter(hypo["measured_effect"], hypo["predicted_effect"], s=6.0, color=STEEL, alpha=0.38, edgecolors="none", rasterized=True, zorder=3)
        ax.scatter(hyper["measured_effect"], hyper["predicted_effect"], s=6.0, color=BRICK, alpha=0.38, edgecolors="none", rasterized=True, zorder=3)

        xd, yd = dmr["measured_effect"].to_numpy(float), dmr["predicted_effect"].to_numpy(float)
        slope, intercept = np.polyfit(xd, yd, 1)
        r_dmr = float(np.corrcoef(xd, yd)[0, 1])
        same = int(((dmr["measured_call"] == dmr["predicted_call"]) & (dmr["measured_call"] != 0)).sum())
        recall = 100.0 * same / len(dmr)

        ax.plot(xs_line, slope * xs_line + intercept, color=BRICK if m == "scMeReg-Full" else INK, lw=1.55, zorder=4)
        ax.text(
            0.045, 0.955, f"Slope β = {slope:.3f}\nPearson r = {r_dmr:.3f}\nDMR recall = {recall:.1f}%",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=7.6, fontweight="bold" if m == "scMeReg-Full" else "normal",
            color=BRICK if m == "scMeReg-Full" else NAVY, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white",
                      edgecolor="#D8A7A5" if m == "scMeReg-Full" else "#D5DCE4", lw=0.75, alpha=0.93),
            zorder=5,
        )
        if idx == 2:
            ax.annotate("DMR dead-zone\n(|ΔmCG| < 0.25)", xy=(0.45, -thresh), xytext=(0.76, -0.58),
                        ha="right", va="center", fontsize=7.0, color=MUTED, style="italic",
                        arrowprops=dict(arrowstyle="->", color="#8D99A6", lw=0.75, shrinkA=2, shrinkB=2))

        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6]); ax.set_yticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        ax.tick_params(labelsize=7.7)
        style_axes(ax, grid_axis="none")
        ax.set_title(f"{plet}  {title}", loc="left", fontsize=8.8, fontweight="bold",
                     color=BRICK if m == "scMeReg-Full" else NAVY, pad=7)
        ax.set_xlabel("Observed enhancer ΔmCG", fontsize=8.3)
        if idx == 0:
            ax.set_ylabel("Predicted enhancer ΔmCG", fontsize=8.5, fontweight="bold")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BRICK, markeredgecolor="none", markersize=6.2, alpha=0.85, label="Measured hyper-DMR (ΔmCG ≥ +0.25)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=STEEL, markeredgecolor="none", markersize=6.2, alpha=0.85, label="Measured hypo-DMR (ΔmCG ≤ −0.25)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#B9C3CE", markeredgecolor="none", markersize=5.6, alpha=0.80, label="Non-DMR enhancer test (n = 8,455)"),
        Line2D([0], [0], color=NAVY, linestyle="--", lw=0.95, alpha=0.65, label="Identity (y = x)"),
        Line2D([0], [0], color=INK, linestyle="-", lw=1.5, label="DMR OLS fit (slope β)"),
        Patch(facecolor="#ECEFF3", edgecolor="#8D99A6", linestyle=":", lw=0.75, label="|ΔmCG| < 0.25 calling dead-zone"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.068, 0.862),
               ncol=3, frameon=False, fontsize=7.4, handletextpad=0.45, columnspacing=1.2, labelspacing=0.38)
    add_footnote(
        fig,
        "Despite high correlation (r = 0.91–0.96), scVAEIT (β = 0.223) and scBOND (β = 0.055) collapse ΔmCG inside the |ΔmCG| < 0.25 dead-zone (0.0% DMR recall); scMeReg-Full preserves true amplitude (β = 0.973, 94.0% recall).",
        left=0.072, y=0.015, fontsize=7.3,
    )
    save_pub_fig(fig, OUT_B / "Fig3c_GSE140493_Delta_mCG_collapse_scatter")


# ═══════════════════════════════════════════════════════════════════════════
# 4. Fig3d: GSE140493 20-Type DMR PR Quadrant (4 Non-Constant Core Methods)
# ═══════════════════════════════════════════════════════════════════════════
def render_fig3d_4methods_pr():
    df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_20type_DMR_baseline_comparison.csv")
    methods = ["scMeReg-Full", "RNA-kNN", "scBOND", "scVAEIT"]

    panels = [
        ("promoter_mCG",  "a", "Promoter mCG",  {
            "scMeReg-Full": (-0.06, -0.14, "center", "top"),
            "RNA-kNN":      ( 0.02, -0.11, "center", "top"),
        }),
        ("gene_body_mCG", "b", "Gene body mCG", {
            "scMeReg-Full": (-0.08, -0.14, "center", "top"),
            "RNA-kNN":      ( 0.02, -0.11, "left",   "top"),
            "scBOND":       ( 0.14, -0.02, "left",   "center"),
            "scVAEIT":      ( 0.14, -0.14, "left",   "center"),
        }),
        ("enhancer_mCG",  "c", "Enhancer mCG",  {
            "scMeReg-Full": (-0.08, -0.14, "center", "top"),
            "RNA-kNN":      ( 0.00, -0.12, "center", "top"),
        }),
        ("mCH",           "d", "All non-CG (mCH)", {
            "scMeReg-Full": (-0.16, -0.14, "center", "top"),
            "RNA-kNN":      ( 0.08,  0.02, "left",   "center"),
            "scVAEIT":      ( 0.15, -0.02, "left",   "center"),
            "scBOND":       ( 0.15, -0.14, "left",   "center"),
        }),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11.4, 4.30))
    fig.subplots_adjust(left=0.062, right=0.985, top=0.68, bottom=0.185, wspace=0.13)

    add_header(
        fig,
        "20-cell-type DMR Precision–Recall balance across regions and contexts",
        "GSE140493 · 5-fold out-of-fold predictions · Core multimodal models & RNA-kNN · Dashed contours denote iso-F1 (|ΔmCG| ≥ 0.25, |ΔmCH| ≥ 0.10)",
        left=0.062, top=0.968, title_size=11.5, sub_size=8.0,
    )

    for idx, (sc, plet, title, offsets) in enumerate(panels):
        sub = df[(df["scope"] == sc) & (df["method"].isin(methods))]
        n_dmrs = int(sub["measured_dmrs"].iloc[0])
        plot_pr_panel(axes[idx], sub, methods, plet, title, n_dmrs, offsets, show_ylabel=(idx == 0))

    handles = [
        Line2D([0], [0], marker="o" if m == "scMeReg-Full" else PREDICTION_METHOD_STYLE[m][1],
               color="none", markerfacecolor=PREDICTION_METHOD_STYLE[m][0],
               markeredgecolor=INK, markeredgewidth=0.8, markersize=6.8 if m == "scMeReg-Full" else 6.0, label=m)
        for m in methods
    ] + [Patch(facecolor="#ECEFF3", edgecolor="#9DA7B6", linestyle=":", lw=0.75, label="Collapse zone (Recall < 10%)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.058, 0.858),
               ncol=5, frameon=False, fontsize=7.5, handletextpad=0.40, columnspacing=1.15)
    add_footnote(
        fig,
        "Region mean predicts constant averages (0 DMRs). scMeReg-Full dominates every genomic region and context (F1 = 0.79 / 0.80 / 0.92 mCG; 0.59 mCH), whereas scBOND and scVAEIT collapse into the Recall < 10% zone.",
        left=0.062, y=0.018, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_B / "Fig3d_GSE140493_20type_DMR_PR_quadrant")


# ═══════════════════════════════════════════════════════════════════════════
# 5. Fig4a & FigS8d: GSE140493 5-Core-Method Masking (No Masked-MLP)
# ═══════════════════════════════════════════════════════════════════════════
def render_fig4a_5method_masking():
    orig = pd.read_csv(PKG / "03_Fig4_same_cell_imputation/tables/Fig5abc_GSE_mCG_overall.csv")
    sv = pd.read_csv(PKG / "03_Fig4_same_cell_imputation/tables/FIG5_SCVAEIT_SUMMARY.csv")
    sv = sv[(sv["dataset"] == "GSE140493") & (sv["scope"] == "mCG")].copy()
    orig["method"] = orig["method"].replace({"Region-mean": "Region mean"})

    df = pd.concat([
        orig[["mask_pct", "method", "mae", "rmse", "pearson", "spearman"]],
        sv[["mask_pct", "method", "mae", "rmse", "pearson", "spearman"]],
    ], ignore_index=True)

    methods = ["scMeReg-Full", "scVAEIT", "RNA-kNN", "KNNImputer", "Region mean"]
    fracs = [10, 30, 50, 70, 90]

    # 2-metric main figure (Fig4a)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.05))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.72, bottom=0.18, wspace=0.26)
    add_header(
        fig,
        "Same-cell regional mCG imputation across 10%–90% masking",
        "GSE140493 (4,357 nuclei) · 5 core methods · Held-out masked entries (coverage ≥ 5)",
        left=0.08, top=0.962, title_size=11.6, sub_size=8.0,
    )
    for idx, (met, plet, title, ylabel) in enumerate([("mae", "a", "MAE ↓", "Masked mCG MAE ↓"), ("pearson", "b", "Pearson r ↑", "Masked mCG Pearson r ↑")]):
        ax = axes[idx]
        style_axes(ax, grid_axis="y")
        ax.axvspan(8, 72, color=BRICK, alpha=0.04, zorder=0, lw=0)
        for m in methods:
            sub = df[df["method"] == m].set_index("mask_pct").reindex(fracs)
            col, mk, ls = PREDICTION_METHOD_STYLE[m]
            is_ours = m == "scMeReg-Full"
            ax.plot(fracs, sub[met], color=col, linestyle="-" if is_ours else ls,
                    lw=2.4 if is_ours else 1.4, marker=mk, markersize=5.8 if is_ours else 4.4,
                    markeredgecolor="white" if is_ours else col, markeredgewidth=0.7 if is_ours else 0.0,
                    alpha=1.0 if is_ours else 0.85, zorder=5 if is_ours else 3)
        ax.set_xticks(fracs); ax.set_xticklabels([f"{f}%" for f in fracs], fontsize=8.0)
        ax.set_xlim(5, 95); ax.set_xlabel("Masked methylation region fraction", fontsize=8.3)
        ax.set_ylabel(ylabel, fontsize=8.4, fontweight="bold")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        add_panel_label(ax, plet, title, pad=7, fontsize=9.1)
    handles = [
        Line2D([0], [0], color=PREDICTION_METHOD_STYLE[m][0],
               linestyle="-" if m == "scMeReg-Full" else PREDICTION_METHOD_STYLE[m][2],
               lw=2.2 if m == "scMeReg-Full" else 1.4, marker=PREDICTION_METHOD_STYLE[m][1], markersize=5.3, label=m)
        for m in methods
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.076, 0.86),
               ncol=5, frameon=False, fontsize=7.6, handlelength=1.8, columnspacing=1.2)
    add_footnote(
        fig,
        "scMeReg-Full achieves the lowest overall mCG MAE at 10%–30% masking (0.153–0.155), matches scVAEIT at 50% (0.160 vs 0.159), and outperforms RNA-kNN/KNNImputer/Region mean through 70% masking (shaded band).",
        left=0.08, y=0.02, fontsize=7.1,
    )
    save_pub_fig(fig, OUT_B / "Fig4a_GSE140493_5methods_masking_imputation")

    # 4-metric supplement (FigS8d)
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.65))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.70, bottom=0.19, wspace=0.30)
    add_header(fig, "GSE140493 · Full 4-metric same-cell mCG imputation across 5 core methods",
               "Held-out masked entries (coverage ≥ 5) · MAE, RMSE, Pearson r, Spearman ρ",
               left=0.06, top=0.96, title_size=11.3, sub_size=7.9)
    for idx, (met, plet, title) in enumerate([("mae", "a", "MAE ↓"), ("rmse", "b", "RMSE ↓"), ("pearson", "c", "Pearson r ↑"), ("spearman", "d", "Spearman ρ ↑")]):
        ax = axes[idx]; style_axes(ax, grid_axis="y")
        for m in methods:
            sub = df[df["method"] == m].set_index("mask_pct").reindex(fracs)
            col, mk, ls = PREDICTION_METHOD_STYLE[m]
            is_ours = m == "scMeReg-Full"
            ax.plot(fracs, sub[met], color=col, linestyle="-" if is_ours else ls,
                    lw=2.2 if is_ours else 1.25, marker=mk, markersize=5.0 if is_ours else 3.8, zorder=5 if is_ours else 3)
        ax.set_xticks(fracs); ax.set_xticklabels([f"{f}%" for f in fracs], fontsize=7.4)
        ax.set_xlabel("Masked fraction", fontsize=7.9); add_panel_label(ax, plet, title, pad=6, fontsize=8.8)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.056, 0.855),
               ncol=5, frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=1.2)
    save_pub_fig(fig, OUT_B / "FigS8d_GSE140493_5methods_masking_4metrics")


# ═══════════════════════════════════════════════════════════════════════════
# 6. FigS4b: GSE140493 mCH OOF Clustering (5 Controls, No MLP/Ridge)
# ═══════════════════════════════════════════════════════════════════════════
def render_figS4b_mch_clustering_5():
    cl_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_OOF_TRANSLATED_CLUSTERING_BY_FOLD.csv")
    mch = cl_df[cl_df["context"] == "mCH"].copy()
    mch["method"] = mch["method"].replace({"Measured_sparse": "Measured (sparse)"})

    cm_methods = ["scMeReg-Full", "scBOND", "scVAEIT", "Measured (sparse)", "RNA-kNN"]
    fd_methods = ["scMeReg-Full", "scBOND", "scVAEIT", "RNA-kNN"]
    color_map = {"scMeReg-Full": BRICK, "scBOND": OCHRE, "scVAEIT": SAGE, "Measured (sparse)": MUTED_SLATE, "RNA-kNN": STEEL}

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.40), sharey=True)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.72, bottom=0.16, wspace=0.14)
    add_header(fig, "GSE140493 · Out-of-fold translated non-CG (mCH) methylome clustering",
               "5-fold unseen-cell mCH translation · 20 cortical cell types · Translucent IQR box + median + folds",
               left=0.068, top=0.965, title_size=11.5, sub_size=8.0)

    sub_cm = mch[mch["mode"] == "coverage_matched"]
    draw_fig2a_boxplots(axes[0], sub_cm, cm_methods, color_map=color_map, ylim=(0.15, 0.78))
    axes[0].set_ylabel("Agreement with 20 cortical types ↑", fontsize=8.4, fontweight="bold")
    add_panel_label(axes[0], "a", "Coverage-matched mCH clustering ↑", pad=8, fontsize=9.1)

    sub_fd = mch[mch["mode"] == "full_translated_dense"]
    draw_fig2a_boxplots(axes[1], sub_fd, fd_methods, color_map=color_map, ylim=(0.15, 0.78))
    add_panel_label(axes[1], "b", "Full translated dense mCH clustering ↑", pad=8, fontsize=9.1)

    for ax_i, sub_df in ((axes[0], sub_cm), (axes[1], sub_fd)):
        for gi, met in enumerate(("ARI", "NMI", "AMI", "FMI")):
            mu = sub_df[sub_df["method"] == "scMeReg-Full"][met].mean()
            vmax = sub_df[sub_df["method"] == "scMeReg-Full"][met].max()
            ax_i.text(gi - 0.30, vmax + 0.015, f"{mu:.3f}", ha="center", va="bottom",
                      fontsize=7.1, fontweight="bold", color=BRICK)

    handles = [Patch(facecolor=color_map[m], edgecolor=color_map[m], alpha=0.85, label=m) for m in cm_methods]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.064, 0.865),
               ncol=5, frameon=False, fontsize=7.6, handlelength=1.1, columnspacing=1.2)
    add_footnote(fig, "scMeReg-Full leads ARI/FMI on coverage-matched mCH (0.528/0.573) and ranks #1 across all 4 full-translated dense mCH metrics (0.506/0.701/0.673/0.556).",
                 left=0.068, y=0.02, fontsize=7.2)
    save_pub_fig(fig, OUT_B / "FigS4b_GSE140493_mCH_OOF_clustering")


# ═══════════════════════════════════════════════════════════════════════════
# 7. FigS4c: Clean rawMC Fair Audit (scMeReg-Full vs scBOND vs scBOND_rawMC)
# ═══════════════════════════════════════════════════════════════════════════
def render_figS4c_rawmc_3():
    cov_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_coverage_bins_baseline_comparison.csv")
    dmr_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_20type_DMR_baseline_comparison.csv")
    cl_df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_OOF_TRANSLATED_CLUSTERING_SUMMARY.csv")
    cl_cm = cl_df[(cl_df["context"] == "mCG") & (cl_df["mode"] == "coverage_matched")].set_index("method")

    audit_methods = ["scMeReg-Full", "scBOND", "scBOND_rawMC"]
    bins = ["1-2", "3-4", "5-9", "10-19", ">=20"]
    bin_labels = ["1–2", "3–4", "5–9", "10–19", "≥20"]

    fig = plt.figure(figsize=(11.0, 3.85))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.05, 1.15, 0.90), left=0.062, right=0.985, top=0.70, bottom=0.19, wspace=0.28)
    add_header(fig, "Fair raw-rate input audit (scBOND rawMC vs default preprocessing)",
               "GSE140493 · Direct comparison of scBOND trained on raw mC/cov methylation ratios (log1p RNA) against scMeReg-Full",
               left=0.062, top=0.965, title_size=11.4, sub_size=8.0)

    ax1 = fig.add_subplot(gs[0, 0]); style_axes(ax1, grid_axis="y")
    x = np.arange(len(bins))
    for m in audit_methods:
        sub = cov_df[cov_df["method"] == m].set_index("coverage_bin").reindex(bins)
        col, mk, ls = PREDICTION_METHOD_STYLE[m]
        is_ours = m == "scMeReg-Full"
        ax1.plot(x, sub["mae_mean"], color=col, linestyle="-" if is_ours else ls,
                 lw=2.3 if is_ours else 1.45, marker=mk, markersize=5.4 if is_ours else 4.4)
    ax1.set_xticks(x); ax1.set_xticklabels(bin_labels, fontsize=7.8)
    ax1.set_xlabel("Observed CpG coverage", fontsize=8.1); ax1.set_ylabel("mCG MAE ↓", fontsize=8.3, fontweight="bold")
    add_panel_label(ax1, "a", "Coverage-stratified MAE ↓", pad=7, fontsize=8.9)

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
            ax2.text(j, i, f"{v*100:.1f}%", ha="center", va="center", fontsize=8.0,
                     fontweight="bold" if i == 0 else "normal", color=luminance_text_color(MONOCHROME_BLUE(v)))
    ax2.set_xticks(np.arange(len(scopes))); ax2.set_xticklabels(slbls, fontsize=7.5)
    ax2.set_yticks(np.arange(len(audit_methods))); ax2.set_yticklabels(audit_methods, fontsize=8.0)
    ax2.get_yticklabels()[0].set_color(BRICK); ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.tick_params(length=0, pad=5)
    ax2.set_xticks(np.arange(-0.5, len(scopes), 1), minor=True); ax2.set_yticks(np.arange(-0.5, len(audit_methods), 1), minor=True)
    ax2.grid(which="minor", color="white", lw=1.4); ax2.tick_params(which="minor", length=0)
    for sp in ax2.spines.values(): sp.set_visible(False)
    add_panel_label(ax2, "b", "20-type DMR Recall (%) ↑", pad=7, fontsize=8.9)

    ax3 = fig.add_subplot(gs[0, 2]); style_axes(ax3, grid_axis="x")
    ys = np.arange(len(audit_methods))[::-1]
    for yi, m in zip(ys, audit_methods):
        ari, ari_sd = float(cl_cm.loc[m, "ARI_mean"]), float(cl_cm.loc[m, "ARI_std"])
        nmi, nmi_sd = float(cl_cm.loc[m, "NMI_mean"]), float(cl_cm.loc[m, "NMI_std"])
        ax3.plot([ari, nmi], [yi, yi], color=AXIS, lw=1.3, zorder=2)
        ax3.errorbar([ari], [yi], xerr=[ari_sd], fmt="o", color=BRICK if m == "scMeReg-Full" else STEEL,
                     markersize=6.2, markeredgecolor=INK, markeredgewidth=0.75, elinewidth=1.0, capsize=2, zorder=4)
        ax3.errorbar([nmi], [yi], xerr=[nmi_sd], fmt="D", color=OCHRE if m == "scMeReg-Full" else "#8FB4D4",
                     markersize=5.6, markeredgecolor=INK, markeredgewidth=0.75, elinewidth=1.0, capsize=2, zorder=4)
    ax3.set_yticks(ys); ax3.set_yticklabels([]); ax3.tick_params(axis="y", length=0)
    ax3.set_ylim(-0.5, len(audit_methods) - 0.5); ax3.set_xlim(0.32, 0.74)
    ax3.set_xlabel("OOF clustering (● ARI · ◆ NMI) ↑", fontsize=8.0)
    add_panel_label(ax3, "c", "OOF clustering (mCG) ↑", pad=7, fontsize=8.9)

    handles = [
        Line2D([0], [0], color=PREDICTION_METHOD_STYLE[m][0],
               linestyle="-" if m == "scMeReg-Full" else PREDICTION_METHOD_STYLE[m][2],
               lw=2.2 if m == "scMeReg-Full" else 1.4, marker=PREDICTION_METHOD_STYLE[m][1], markersize=5.2, label=m)
        for m in audit_methods
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.058, 0.855),
               ncol=3, frameon=False, fontsize=7.8, handlelength=1.8, columnspacing=1.3)
    add_footnote(fig, "Even with identical raw mC/cov methylation ratios and official log1p RNA inputs, scBOND_rawMC collapses to 0.3% enhancer DMR recall vs 94.0% for scMeReg-Full and loses on 5/5 coverage bins (Wilcoxon P = 0.031).",
                 left=0.062, y=0.02, fontsize=7.2)
    save_pub_fig(fig, OUT_B / "FigS4c_GSE140493_rawMC_fair_audit")


# ═══════════════════════════════════════════════════════════════════════════
# 8. FigS5a: UPDATED MouseEmbryo (bs=16!) 5-Core-Method Point-Range + PR Quadrant
# ═══════════════════════════════════════════════════════════════════════════
def render_figS5a_mouse_embryo_5():
    df_p = pd.read_csv(PKG / "02_Fig3_unseen_cell_prediction/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_7METHODS.csv")
    df_d = pd.read_csv(PKG / "02_Fig3_unseen_cell_prediction/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_DMR_7METHODS.csv")
    df_p["method"] = df_p["method"].replace({"Region-mean": "Region mean"})

    methods_5 = ["scMeReg-Full", "scVAEIT", "scBOND", "RNA-kNN", "Region mean"]
    short_5 = ["scMeReg", "scVAEIT", "scBOND", "RNA-kNN", "Mean"]
    methods_4 = ["scMeReg-Full", "RNA-kNN", "scBOND", "scVAEIT"]
    views = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"]
    vtitles = ["Promoter mCG", "Gene body mCG", "Enhancer mCG"]

    fig = plt.figure(figsize=(10.4, 7.15))
    gs_top = fig.add_gridspec(1, 3, left=0.075, right=0.98, top=0.825, bottom=0.58, wspace=0.25)
    gs_bot = fig.add_gridspec(1, 3, left=0.075, right=0.98, top=0.455, bottom=0.105, wspace=0.16)

    add_header(
        fig,
        "MouseEmbryo · Cross-species unseen-cell prediction and 7-lineage DMR recovery",
        "scNMT-seq mouse gastrulation (690 paired cells; small-N batch_size=16) · 5 core methods · Top: MAE ↓ (mean ± 1 SD); Bottom: DMR Precision–Recall",
        left=0.075, top=0.972, title_size=11.3, sub_size=7.9,
    )

    x = np.arange(len(methods_5))
    colors = [PREDICTION_METHOD_STYLE[m][0] for m in methods_5]

    for c_idx, (vw, vt, plet) in enumerate(zip(views, vtitles, ("a", "b", "c"))):
        ax = fig.add_subplot(gs_top[0, c_idx])
        style_axes(ax, grid_axis="y")
        ax.axvspan(-0.44, 0.44, color=BRICK, alpha=0.055, zorder=0, lw=0)

        sub = df_p[df_p["view"] == vw].set_index("method").reindex(methods_5)
        mus, sds = sub["mae_mean"].to_numpy(float), sub["mae_sd"].to_numpy(float)

        ax.axhline(mus[0], color=BRICK, linestyle="--", lw=0.80, alpha=0.40, zorder=1)
        for mi in range(len(methods_5)):
            ax.plot([mi, mi], [mus[mi] - sds[mi], mus[mi] + sds[mi]],
                    color=INK, lw=1.35 if mi == 0 else 1.15, solid_capstyle="round", zorder=3)
            ax.scatter([mi], [mus[mi]], marker="s", s=56 if mi == 0 else 44,
                       facecolor=colors[mi], edgecolor=INK, lw=1.05 if mi == 0 else 0.80, zorder=4)

        vmin, vmax = float(np.nanmin(mus - sds)), float(np.nanmax(mus + sds))
        span = max(vmax - vmin, 0.03)
        ax.set_ylim(max(0.0, vmin - 0.18 * span), vmax + 0.28 * span)
        ax.set_xlim(-0.56, len(methods_5) - 0.44)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="y", labelsize=7.6)
        ax.text(0, mus[0] + sds[0] + 0.05 * span, f"{mus[0]:.3f}",
                ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=BRICK)
        if c_idx == 2:
            ax.text(2, mus[2] + sds[2] + 0.05 * span, f"{mus[2]:.3f}",
                    ha="center", va="bottom", fontsize=7.2, color=MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels(short_5, fontsize=7.5, rotation=22, ha="right", rotation_mode="anchor")
        ax.get_xticklabels()[0].set_color(BRICK); ax.get_xticklabels()[0].set_fontweight("bold")
        if c_idx == 0:
            ax.set_ylabel("MAE ↓", fontsize=8.4, fontweight="bold")
        add_panel_label(ax, plet, f"{vt} (MAE ↓)", pad=6, fontsize=8.9)

    pr_offsets = [
        {  # promoter_mCG
            "scMeReg-Full": (-0.08, -0.15, "center", "top"),
            "RNA-kNN":      (-0.14,  0.07, "right",  "bottom"),
            "scBOND":       ( 0.12, -0.08, "left",   "center"),
            "scVAEIT":      ( 0.12, -0.22, "left",   "center"),
        },
        {  # gene_body_mCG
            "scMeReg-Full": (-0.12, -0.15, "right",  "top"),
            "RNA-kNN":      (-0.10,  0.06, "right",  "bottom"),
            "scBOND":       (-0.08, -0.12, "right",  "top"),
            "scVAEIT":      (-0.02, -0.15, "center", "top"),
        },
        {  # enhancer_mCG
            "scMeReg-Full": (-0.08, -0.15, "center", "top"),
            "RNA-kNN":      (-0.14,  0.06, "right",  "bottom"),
            "scBOND":       ( 0.14, -0.08, "left",   "center"),
            "scVAEIT":      ( 0.14, -0.22, "left",   "center"),
        },
    ]

    for idx, (vw, vt, plet) in enumerate(zip(views, vtitles, ("d", "e", "f"))):
        ax = fig.add_subplot(gs_bot[0, idx])
        sub = df_d[(df_d["view"] == vw) & (df_d["method"].isin(methods_4))]
        n_dmrs = int(sub["measured_dmrs"].iloc[0])
        plot_pr_panel(ax, sub, methods_4, plet, f"{vt} DMR", n_dmrs, pr_offsets[idx], show_ylabel=(idx == 0))

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=c,
               markeredgecolor=INK, markeredgewidth=0.75, markersize=6.4, label=m)
        for m, c in zip(methods_5, colors)
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.072, 0.902),
               ncol=5, frameon=False, fontsize=7.7, handletextpad=0.38, columnspacing=1.2)
    add_footnote(
        fig,
        "Across all deep multimodal generative models, scMeReg-Full ranks #1 on gene body (0.146) and enhancer MAE (0.059) and is the only generative model preserving lineage DMRs (94.1%/88.3%/96.1% recall; F1 0.82/0.89/0.84 vs scBOND 0.30/0.73/0.07 and scVAEIT 0.02/0.44/0.03).",
        left=0.075, y=0.015, fontsize=7.1,
    )
    save_pub_fig(fig, OUT_B / "FigS5a_MouseEmbryo_5methods_prediction_and_DMR")


# ═══════════════════════════════════════════════════════════════════════════
# 9. FigS5b: PBMC 5-Core-Method Point-Range
# ═══════════════════════════════════════════════════════════════════════════
def render_figS5b_pbmc_5():
    df = pd.read_csv(PKG / "02_Fig3_unseen_cell_prediction/tables/UNIFIED_UNSEEN_PBMC_7METHODS.csv")
    df["method"] = df["method"].replace({"Region-mean": "Region mean"})
    orig = pd.read_csv(ROOT / "unseeded_cell_predict/data/formal/COMPARISON_BY_CONDITION.csv")
    orig = orig[(orig["dataset"] == "PBMC") & (orig["subset"] == "coverage_ge5")].copy()
    orig["method"] = orig["method"].replace({"Region-mean": "Region mean"})
    orig_agg = orig.groupby(["scope", "method"]).agg(
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
    ).reset_index()
    df = pd.concat([df[["scope", "method", "mae_mean", "mae_sd", "pearson_mean", "pearson_sd"]],
                    orig_agg[orig_agg["method"].isin(["RNA-kNN", "Region mean"])]], ignore_index=True)

    methods = ["scMeReg-Full", "scVAEIT", "scBOND", "RNA-kNN", "Region mean"]
    short_5 = ["scMeReg", "scVAEIT", "scBOND", "RNA-kNN", "Mean"]
    scopes = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"]
    stitles = ["Promoter mCG", "Gene body mCG", "Enhancer mCG"]

    fig, axes = plt.subplots(2, 3, figsize=(9.9, 5.20), sharex=True)
    fig.subplots_adjust(left=0.082, right=0.985, top=0.79, bottom=0.17, wspace=0.26, hspace=0.22)
    add_header(fig, "PBMC · Unseen-cell regional mCG prediction across 5 core methods",
               "SeekGene WTJW969 (2,196 cells)  ·  7,000 RNA HVGs  ·  5-fold CV (coverage ≥ 5)  ·  Mean ± 1 SD",
               left=0.082, top=0.968, title_size=11.6, sub_size=8.0)

    x = np.arange(len(methods))
    colors = [PREDICTION_METHOD_STYLE[m][0] for m in methods]
    for c_idx, (sc, stitle, plet) in enumerate(zip(scopes, stitles, ("a", "b", "c"))):
        sub = df[df["scope"] == sc].set_index("method").reindex(methods)
        for r_idx, (mcol, scol, ylabel) in enumerate([("mae_mean", "mae_sd", "MAE ↓"), ("pearson_mean", "pearson_sd", "Pearson r ↑")]):
            ax = axes[r_idx, c_idx]; style_axes(ax, grid_axis="y")
            ax.axvspan(-0.44, 0.44, color=BRICK, alpha=0.055, zorder=0, lw=0)
            mus, sds = sub[mcol].to_numpy(float), sub[scol].fillna(0.0).to_numpy(float)
            ax.axhline(mus[0], color=BRICK, linestyle="--", lw=0.80, alpha=0.40, zorder=1)
            for mi in range(len(methods)):
                ax.plot([mi, mi], [mus[mi] - sds[mi], mus[mi] + sds[mi]], color=INK, lw=1.35 if mi == 0 else 1.15, zorder=3)
                ax.scatter([mi], [mus[mi]], marker="s", s=56 if mi == 0 else 44, facecolor=colors[mi], edgecolor=INK, lw=1.05 if mi == 0 else 0.80, zorder=4)
            vmin, vmax = float(np.nanmin(mus - sds)), float(np.nanmax(mus + sds))
            span = max(vmax - vmin, 0.01)
            ax.set_ylim(vmin - 0.22 * span, vmax + 0.26 * span); ax.set_xlim(-0.56, len(methods) - 0.44)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.tick_params(axis="y", labelsize=7.7)
            if r_idx == 0 and c_idx == 2:
                ax.text(0, mus[0] - sds[0] - 0.05 * span, f"{mus[0]:.3f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color=BRICK)
            else:
                ax.text(0, mus[0] + sds[0] + 0.05 * span, f"{mus[0]:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BRICK)
            if r_idx == 0: add_panel_label(ax, plet, stitle, pad=7, fontsize=9.2)
            if c_idx == 0: ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold")
            if r_idx == 1:
                ax.set_xticks(x); ax.set_xticklabels(short_5, fontsize=7.6, rotation=22, ha="right", rotation_mode="anchor")
                ax.get_xticklabels()[0].set_color(BRICK); ax.get_xticklabels()[0].set_fontweight("bold")
            else:
                ax.tick_params(axis="x", length=0)

    handles = [Line2D([0], [0], marker="s", color="none", markerfacecolor=c, markeredgecolor=INK, markeredgewidth=0.75, markersize=6.6, label=m) for m, c in zip(methods, colors)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.048), ncol=5, frameon=False, fontsize=7.8, handletextpad=0.40, columnspacing=1.25)
    add_footnote(fig, "PBMC exhibits extreme baseline sparsity (~1.6–2.0x lower cell-type variance than cortex); scMeReg-Full achieves #1 enhancer MAE (0.0510) across all 5 core methods.",
                 left=0.082, y=0.012, fontsize=7.2)
    save_pub_fig(fig, OUT_B / "FigS5b_PBMC_5methods_all_regions")


# ═══════════════════════════════════════════════════════════════════════════
# 10. FigS7: MouseEmbryo & PBMC Masking (No Masked-MLP)
# ═══════════════════════════════════════════════════════════════════════════
def render_figS7_cross_cohort_masking_clean():
    me_df = pd.read_csv(PKG / "03_Fig4_same_cell_imputation/tables/UNIFIED_MASKING_MOUSE_EMBRYO_6METHODS.csv")
    pb_df = pd.read_csv(PKG / "03_Fig4_same_cell_imputation/tables/UNIFIED_MASKING_PBMC_6METHODS.csv")
    me_df["method"] = me_df["method"].replace({"Region-mean": "Region mean"})
    pb_df["method"] = pb_df["method"].replace({"Region-mean": "Region mean"})

    me_methods = ["scMeReg-Full", "scVAEIT", "RNA-kNN", "KNNImputer", "Region mean"]
    pb_methods = ["scMeReg-Full", "scVAEIT"]
    fracs = [10, 30, 50, 70, 90]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.95))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.71, bottom=0.185, wspace=0.26)
    add_header(fig, "Cross-cohort same-cell methylation masking imputation",
               "MouseEmbryo (690 cells; 5 core methods) & PBMC (2,196 cells; deep multimodal models) · 10%–90% masking",
               left=0.068, top=0.962, title_size=11.4, sub_size=8.0)

    specs = [
        (axes[0], me_df[me_df["scope"] == "mCG"],          me_methods, "a", "MouseEmbryo · Overall mCG (MAE ↓)"),
        (axes[1], me_df[me_df["scope"] == "enhancer_mCG"], me_methods, "b", "MouseEmbryo · Enhancer mCG (MAE ↓)"),
        (axes[2], pb_df[pb_df["scope"] == "enhancer_mCG"], pb_methods, "c", "PBMC · Enhancer mCG (MAE ↓)"),
    ]
    for idx, (ax, sub_df, mlist, plet, title) in enumerate(specs):
        style_axes(ax, grid_axis="y")
        for m in mlist:
            s = sub_df[sub_df["method"] == m].set_index("mask_pct").reindex(fracs)
            if s["mae"].isna().all():
                continue
            col, mk, ls = PREDICTION_METHOD_STYLE[m]
            is_ours = m == "scMeReg-Full"
            ax.plot(fracs, s["mae"], color=col, linestyle="-" if is_ours else ls,
                    lw=2.3 if is_ours else 1.35, marker=mk, markersize=5.4 if is_ours else 4.2,
                    markeredgecolor="white" if is_ours else col, markeredgewidth=0.7 if is_ours else 0.0,
                    zorder=5 if is_ours else 3)
        ax.set_xticks(fracs); ax.set_xticklabels([f"{f}%" for f in fracs], fontsize=7.7)
        ax.set_xlim(5, 95); ax.set_xlabel("Masked region fraction", fontsize=8.0)
        if idx == 0: ax.set_ylabel("Masked mCG MAE ↓", fontsize=8.3, fontweight="bold")
        add_panel_label(ax, plet, title, pad=7, fontsize=8.8)

    handles = [
        Line2D([0], [0], color=PREDICTION_METHOD_STYLE[m][0],
               linestyle="-" if m == "scMeReg-Full" else PREDICTION_METHOD_STYLE[m][2],
               lw=2.2 if m == "scMeReg-Full" else 1.4, marker=PREDICTION_METHOD_STYLE[m][1], markersize=5.2, label=m)
        for m in me_methods
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.064, 0.855),
               ncol=5, frameon=False, fontsize=7.6, handlelength=1.8, columnspacing=1.2)
    add_footnote(fig, "scMeReg-Full outperforms scVAEIT across all 10%–90% masking levels on PBMC enhancers and matches/leads baselines at low-to-moderate masking on MouseEmbryo.",
                 left=0.068, y=0.02, fontsize=7.2)
    save_pub_fig(fig, OUT_B / "FigS7_MouseEmbryo_and_PBMC_masking")


def sync_all_optionB_into_package():
    m3_main = PKG / "02_Fig3_unseen_cell_prediction/figures/main"
    m3_supp = PKG / "02_Fig3_unseen_cell_prediction/figures/supplement"
    m4_main = PKG / "03_Fig4_same_cell_imputation/figures/main"
    m4_supp = PKG / "03_Fig4_same_cell_imputation/figures/supplement"

    for pat in ("Fig3a_*", "Fig3b_*", "Fig3c_*", "Fig3d_*"):
        for f in m3_main.glob(pat): f.unlink()
    copy_trio(OUT_B / "Fig3a_GSE140493_5methods_all_regions",          m3_main / "Fig3a_GSE140493_5methods_all_regions")
    copy_trio(OUT_B / "Fig3b_GSE140493_coverage_and_OOF_clustering",   m3_main / "Fig3b_GSE140493_coverage_and_OOF_clustering")
    copy_trio(OUT_B / "Fig3c_GSE140493_Delta_mCG_collapse_scatter",    m3_main / "Fig3c_GSE140493_Delta_mCG_collapse_scatter")
    copy_trio(OUT_B / "Fig3d_GSE140493_20type_DMR_PR_quadrant",        m3_main / "Fig3d_GSE140493_20type_DMR_PR_quadrant")

    for pat in ("FigS4a_*", "FigS4b_*", "FigS4c_*", "FigS5a_*", "FigS5b_*"):
        for f in m3_supp.glob(pat): f.unlink()
    copy_trio(OUT_B / "FigS4a_GSE140493_mCH_5methods_all_regions",     m3_supp / "FigS4a_GSE140493_mCH_5methods_all_regions")
    copy_trio(OUT_B / "FigS4b_GSE140493_mCH_OOF_clustering",           m3_supp / "FigS4b_GSE140493_mCH_OOF_clustering")
    copy_trio(OUT_B / "FigS4c_GSE140493_rawMC_fair_audit",             m3_supp / "FigS4c_GSE140493_rawMC_fair_audit")
    copy_trio(OUT_B / "FigS5a_MouseEmbryo_5methods_prediction_and_DMR", m3_supp / "FigS5a_MouseEmbryo_5methods_prediction_and_DMR")
    copy_trio(OUT_B / "FigS5b_PBMC_5methods_all_regions",              m3_supp / "FigS5b_PBMC_5methods_all_regions")

    for f in m4_main.glob("Fig4a_*"): f.unlink()
    copy_trio(OUT_B / "Fig4a_GSE140493_5methods_masking_imputation",   m4_main / "Fig4a_GSE140493_5methods_masking_imputation")
    for pat in ("FigS7_*", "FigS8d_*"):
        for f in m4_supp.glob(pat): f.unlink()
    copy_trio(OUT_B / "FigS7_MouseEmbryo_and_PBMC_masking",            m4_supp / "FigS7_MouseEmbryo_and_PBMC_masking")
    copy_trio(OUT_B / "FigS8d_GSE140493_5methods_masking_4metrics",    m4_supp / "FigS8d_GSE140493_5methods_masking_4metrics")

    shutil.copy2(Path(__file__), PKG / "02_Fig3_unseen_cell_prediction/code/plotting/render_optionB_5methods_suite.py")
    shutil.copy2(Path(__file__), PKG / "03_Fig4_same_cell_imputation/code/plotting/render_optionB_5methods_suite.py")
    print("[synced] All 12 Option-B 5-core-method figures synced into paper_package/.")


def main():
    sync_mouse_embryo_bs16_tables()
    render_gse_5method_point_range("mCG")
    render_gse_5method_point_range("mCH")
    render_fig3b_5methods()
    render_fig3c_3panel_triptych()
    render_fig3d_4methods_pr()
    render_fig4a_5method_masking()
    render_figS4b_mch_clustering_5()
    render_figS4c_rawmc_3()
    render_figS5a_mouse_embryo_5()
    render_figS5b_pbmc_5()
    render_figS7_cross_cohort_masking_clean()
    sync_all_optionB_into_package()
    print("\n[ALL DONE]")


if __name__ == "__main__":
    main()
