#!/usr/bin/env python3
"""Render Nature Methods-grade Precision–Recall Quadrant plots with iso-F1 contours,
replacing table-like DMR heatmaps in:
  1) Fig3d_GSE140493_20type_DMR_recovery (4 panels: Promoter mCG, Gene body mCG, Enhancer mCG, All mCH)
  2) FigS5a_MouseEmbryo_7methods_prediction_and_DMR (top: 3-region MAE point-range; bottom: 3 PR-quadrant panels)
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

ROOT = Path(os.environ.get("SCMEREG_ROOT", str(Path(__file__).resolve().parents[3])))
PUB_DIR = ROOT / "figures_publication_v20261214"
OUT_SUITE = PUB_DIR / "suite_7figs_v20261214"
sys.path.insert(0, str(PUB_DIR / "code"))

from pub_style import (
    AXIS, BRICK, GRID, INK, MUTED, NAVY, OCHRE, PLUM,
    PREDICTION_METHOD_STYLE, SAGE, STEEL, TEAL_SOFT,
    add_footnote, add_header, add_panel_label, apply_pub_rcparams,
    save_pub_fig, style_axes,
)

apply_pub_rcparams()


def draw_iso_f1(ax, f1_levels=(0.2, 0.4, 0.6, 0.8)):
    """Draw delicate dashed iso-F1 contours on a [0, 1] x [0, 1] Recall-Precision plane."""
    r = np.linspace(0.01, 1.0, 400)
    for f1 in f1_levels:
        p = (f1 * r) / np.maximum(2 * r - f1, 1e-6)
        valid = (2 * r > f1) & (p <= 1.03) & (p >= 0.0)
        ax.plot(r[valid], p[valid], color="#CFD7E0", linestyle="--", linewidth=0.75, zorder=1)
        # Clean small label near right border (r = 0.98)
        p_end = (f1 * 0.98) / (2 * 0.98 - f1)
        if 0.05 < p_end < 0.96:
            ax.text(0.99, p_end + 0.012, f"F1={f1:.1f}", ha="right", va="bottom",
                    fontsize=6.1, color="#8D99A6", zorder=1)


def plot_pr_panel(ax, sub_df: pd.DataFrame, methods: list[str], plet: str, title: str,
                  n_dmrs: int, manual_offsets: dict[str, tuple[float, float, str, str]],
                  show_ylabel: bool = False):
    style_axes(ax, grid_axis="none")
    # Subtle collapse dead-zone along left wall (Recall < 10%)
    ax.axvspan(-0.04, 0.10, color="#ECEFF3", alpha=0.60, zorder=0, lw=0)
    ax.axvline(0.10, color="#9DA7B6", linestyle=":", linewidth=0.75, zorder=1)
    draw_iso_f1(ax)

    zero_methods = []
    for m in methods:
        row = sub_df[sub_df["method"] == m]
        if row.empty:
            continue
        rec = float(row["recall"].iloc[0])
        prec = float(row["precision"].iloc[0]) if pd.notna(row["precision"].iloc[0]) else np.nan
        f1 = float(row["f1"].iloc[0])
        pred_n = int(row["predicted_dmrs"].iloc[0])

        if pred_n == 0 or np.isnan(prec):
            zero_methods.append(m)
            continue

        col, mk, _ = PREDICTION_METHOD_STYLE[m]
        is_ours = m == "scMeReg-Full"
        ax.scatter(
            [rec], [prec],
            marker="o" if is_ours else mk,
            s=95 if is_ours else 54,
            facecolor=col,
            edgecolor=INK,
            linewidth=1.15 if is_ours else 0.75,
            zorder=5 if is_ours else 4,
        )
        dx, dy, ha, va = manual_offsets.get(m, (0.03, -0.04, "left", "top"))
        lbl = f"scMeReg\n(F1={f1:.2f})" if is_ours else m
        ax.annotate(
            lbl,
            xy=(rec, prec),
            xytext=(rec + dx, prec + dy),
            ha=ha, va=va,
            fontsize=7.2 if is_ours else 6.6,
            fontweight="bold" if is_ours else "normal",
            color=BRICK if is_ours else NAVY,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86) if is_ours else None,
            arrowprops=dict(arrowstyle="-", color=col if is_ours else "#9DA7B6", lw=0.65, shrinkA=1, shrinkB=4)
            if (abs(dx) > 0.08 or abs(dy) > 0.08) else None,
            zorder=6,
        )

    # Cleanly mark zero-DMR collapsed methods at bottom-left origin
    if zero_methods:
        ax.scatter([0.0], [0.0], marker="X", s=58, facecolor="#9DA7B6", edgecolor=INK, lw=0.75, zorder=4)
        ax.text(
            0.04, 0.035,
            "0 DMRs called:\n" + " · ".join(zero_methods),
            ha="left", va="bottom", fontsize=6.4, color=MUTED, style="italic",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D5DCE4", lw=0.6, alpha=0.92),
            zorder=5,
        )

    ax.set_xlim(-0.045, 1.045)
    ax.set_ylim(-0.045, 1.06)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.4)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.4)
    ax.set_xlabel("Same-direction DMR Recall ↑", fontsize=8.0)
    if show_ylabel:
        ax.set_ylabel("DMR Precision ↑", fontsize=8.2, fontweight="bold")
    else:
        ax.set_yticklabels([])
    ax.set_title(f"{plet}  {title}", loc="left", fontsize=8.7, fontweight="bold", color=NAVY, pad=13)
    ax.text(0.0, 1.015, f"{n_dmrs:,} measured DMRs", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=6.9, color=MUTED)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Fig3d: GSE140493 20-Type DMR Precision–Recall Quadrant (4 Panels)
# ═══════════════════════════════════════════════════════════════════════════
def render_fig3d_pr_quadrant():
    df = pd.read_csv(ROOT / "prediction_baselines/comparison/GSE140493_20type_DMR_baseline_comparison.csv")
    methods = ["scMeReg-Full", "MLP", "RNA-kNN", "scBOND", "scVAEIT", "Ridge"]

    panels = [
        ("promoter_mCG",  "a", "Promoter mCG",  {
            "scMeReg-Full": (-0.03, -0.14, "center", "top"),
            "MLP":          (-0.02,  0.07, "center", "bottom"),
            "RNA-kNN":      ( 0.00, -0.11, "center", "top"),
        }),
        ("gene_body_mCG", "b", "Gene body mCG", {
            "scMeReg-Full": (-0.06, -0.14, "center", "top"),
            "MLP":          ( 0.00,  0.07, "center", "bottom"),
            "RNA-kNN":      ( 0.02, -0.11, "left",   "top"),
            "scBOND":       ( 0.14, -0.02, "left",   "center"),
            "scVAEIT":      ( 0.14, -0.14, "left",   "center"),
            "Ridge":        ( 0.14, -0.26, "left",   "center"),
        }),
        ("enhancer_mCG",  "c", "Enhancer mCG",  {
            "scMeReg-Full": (-0.06, -0.14, "center", "top"),
            "MLP":          (-0.16,  0.05, "right",  "bottom"),
            "RNA-kNN":      ( 0.00, -0.12, "center", "top"),
        }),
        ("mCH",           "d", "All non-CG (mCH)", {
            "scMeReg-Full": (-0.16, -0.14, "center", "top"),
            "MLP":          ( 0.06,  0.04, "left",   "bottom"),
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
        "GSE140493 · 5-fold out-of-fold predictions · 6 standard methods · Dashed contours denote iso-F1 levels (|ΔmCG| ≥ 0.25, |ΔmCH| ≥ 0.10)",
        left=0.062, top=0.968, title_size=11.5, sub_size=8.0,
    )

    for idx, (sc, plet, title, offsets) in enumerate(panels):
        sub = df[(df["scope"] == sc) & (df["method"].isin(methods))]
        n_dmrs = int(sub["measured_dmrs"].iloc[0])
        plot_pr_panel(axes[idx], sub, methods, plet, title, n_dmrs, offsets, show_ylabel=(idx == 0))

    # Clean 1-row legend under subtitle
    handles = [
        Line2D([0], [0], marker="o" if m == "scMeReg-Full" else PREDICTION_METHOD_STYLE[m][1],
               color="none", markerfacecolor=PREDICTION_METHOD_STYLE[m][0],
               markeredgecolor=INK, markeredgewidth=0.8, markersize=6.6 if m == "scMeReg-Full" else 5.8, label=m)
        for m in methods
    ] + [
        Patch(facecolor="#ECEFF3", edgecolor="#9DA7B6", linestyle=":", lw=0.75, label="Collapse zone (Recall < 10%)"),
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.058, 0.858),
        ncol=7, frameon=False, fontsize=7.3, handletextpad=0.35, columnspacing=0.95,
    )

    add_footnote(
        fig,
        "scMeReg-Full achieves the highest F1 in every genomic region and context (0.79 / 0.80 / 0.92 mCG; 0.59 mCH), whereas scBOND, scVAEIT, and Ridge collapse into the Recall < 10% zone (0 DMRs called on promoters & enhancers).",
        left=0.062, y=0.018, fontsize=7.2,
    )
    save_pub_fig(fig, OUT_SUITE / "Fig3d_GSE140493_20type_DMR_PR_quadrant")


# ═══════════════════════════════════════════════════════════════════════════
# 2. FigS5a: MouseEmbryo Unseen-Cell Prediction (3-Region MAE Point-Range + 3 PR Quadrants)
# ═══════════════════════════════════════════════════════════════════════════
def render_figS5a_mouse_embryo_pr():
    df_p = pd.read_csv(ROOT / "paper_package/03_Fig4_cross_cohort_and_imputation/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_7METHODS.csv")
    df_d = pd.read_csv(ROOT / "paper_package/03_Fig4_cross_cohort_and_imputation/tables/UNIFIED_UNSEEN_MOUSE_EMBRYO_DMR_7METHODS.csv")
    df_p["method"] = df_p["method"].replace({"Region-mean": "Region mean"})

    methods_7 = ["scMeReg-Full", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Region mean"]
    short_7 = ["scMeReg", "scVAEIT", "scBOND", "MLP", "Ridge", "RNA-kNN", "Mean"]
    methods_6 = ["scMeReg-Full", "MLP", "RNA-kNN", "scBOND", "scVAEIT", "Ridge"]
    views = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG"]
    vtitles = ["Promoter mCG", "Gene body mCG", "Enhancer mCG"]

    fig = plt.figure(figsize=(10.6, 7.15))
    gs_top = fig.add_gridspec(1, 3, left=0.075, right=0.98, top=0.825, bottom=0.58, wspace=0.25)
    gs_bot = fig.add_gridspec(1, 3, left=0.075, right=0.98, top=0.455, bottom=0.105, wspace=0.16)

    add_header(
        fig,
        "MouseEmbryo · Cross-species unseen-cell prediction and 7-lineage DMR recovery",
        "scNMT-seq mouse gastrulation (690 paired cells; 552 train/fold) · 5-fold CV · Top: MAE ↓ (mean ± 1 SD); Bottom: DMR Precision–Recall with iso-F1",
        left=0.075, top=0.972, title_size=11.4, sub_size=7.9,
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

        ax.axhline(mus[0], color=BRICK, linestyle="--", lw=0.80, alpha=0.40, zorder=1)
        for mi in range(len(methods_7)):
            ax.plot([mi, mi], [mus[mi] - sds[mi], mus[mi] + sds[mi]],
                    color=INK, lw=1.3 if mi == 0 else 1.1, solid_capstyle="round", zorder=3)
            ax.scatter([mi], [mus[mi]], marker="s", s=52 if mi == 0 else 40,
                       facecolor=colors[mi], edgecolor=INK, lw=1.0 if mi == 0 else 0.8, zorder=4)

        vmin, vmax = float(np.nanmin(mus - sds)), float(np.nanmax(mus + sds))
        span = max(vmax - vmin, 0.03)
        ax.set_ylim(max(0.0, vmin - 0.18 * span), vmax + 0.28 * span)
        ax.set_xlim(-0.58, len(methods_7) - 0.42)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="y", labelsize=7.5)
        ax.text(0, mus[0] + sds[0] + 0.05 * span, f"{mus[0]:.3f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=BRICK)
        if c_idx == 2:
            ax.text(2, mus[2] + sds[2] + 0.05 * span, f"{mus[2]:.3f}",
                    ha="center", va="bottom", fontsize=7.1, color=MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels(short_7, fontsize=7.1, rotation=24, ha="right", rotation_mode="anchor")
        ax.get_xticklabels()[0].set_color(BRICK); ax.get_xticklabels()[0].set_fontweight("bold")
        if c_idx == 0:
            ax.set_ylabel("MAE ↓", fontsize=8.3, fontweight="bold")
        add_panel_label(ax, plet, f"{vt} (MAE ↓)", pad=6, fontsize=8.8)

    # Bottom row: 3 PR-quadrant panels (d, e, f)
    pr_offsets = [
        {  # promoter_mCG
            "scMeReg-Full": (-0.06, -0.14, "center", "top"),
            "RNA-kNN":      (-0.14,  0.07, "right",  "bottom"),
            "MLP":          (-0.14, -0.09, "right",  "top"),
            "Ridge":        ( 0.12, -0.02, "left",   "center"),
            "scBOND":       ( 0.12, -0.14, "left",   "center"),
            "scVAEIT":      ( 0.10, -0.27, "left",   "center"),
        },
        {  # gene_body_mCG
            "scMeReg-Full": (-0.14, -0.14, "right",  "top"),
            "RNA-kNN":      (-0.10,  0.06, "right",  "bottom"),
            "MLP":          (-0.15,  0.00, "right",  "center"),
            "scBOND":       (-0.07, -0.11, "right",  "top"),
            "Ridge":        (-0.07, -0.24, "right",  "top"),
            "scVAEIT":      (-0.09, -0.16, "center", "top"),
        },
        {  # enhancer_mCG
            "scMeReg-Full": (-0.06, -0.14, "center", "top"),
            "RNA-kNN":      (-0.12,  0.06, "right",  "bottom"),
            "MLP":          (-0.14, -0.09, "right",  "top"),
            "Ridge":        ( 0.14, -0.02, "left",   "center"),
            "scBOND":       ( 0.14, -0.14, "left",   "center"),
            "scVAEIT":      ( 0.14, -0.26, "left",   "center"),
        },
    ]

    for idx, (vw, vt, plet) in enumerate(zip(views, vtitles, ("d", "e", "f"))):
        ax = fig.add_subplot(gs_bot[0, idx])
        sub = df_d[(df_d["view"] == vw) & (df_d["method"].isin(methods_6))]
        n_dmrs = int(sub["measured_dmrs"].iloc[0])
        plot_pr_panel(ax, sub, methods_6, plet, f"{vt} DMR", n_dmrs, pr_offsets[idx], show_ylabel=(idx == 0))

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=c,
               markeredgecolor=INK, markeredgewidth=0.75, markersize=6.2, label=m)
        for m, c in zip(methods_7, colors)
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.072, 0.902),
               ncol=7, frameon=False, fontsize=7.4, handletextpad=0.35, columnspacing=0.95)
    add_footnote(
        fig,
        "In this small-N regime (552 train cells/fold), local RNA-kNN has low point variance, yet among all deep multimodal generative models scMeReg-Full alone preserves enhancer MAE (0.059) and high DMR recall (93.3%/83.9%/96.7% vs scBOND 3.6% and scVAEIT 1.4%).",
        left=0.075, y=0.015, fontsize=7.1,
    )
    save_pub_fig(fig, OUT_SUITE / "FigS5a_MouseEmbryo_7methods_prediction_and_DMR")


def main():
    render_fig3d_pr_quadrant()
    render_figS5a_mouse_embryo_pr()
    print("[DONE] PR-quadrant Fig3d and FigS5a rendered.")


if __name__ == "__main__":
    main()
