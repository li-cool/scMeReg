"""Render ultra-clean 3-panel (1x3) 100% label-free PBMC (WTJW969) integration figure:
  - Panel a: Dual-modality manifold preservation Pareto trade-off across ALL 11 methods
             (RNA Trustworthiness vs DNAm Trustworthiness + harmonic contours)
  - Panel b: scMeReg-Full unsupervised Leiden clustering UMAP (res = 0.7, zero external labels)
  - Panel c: Canonical immune RNA marker dotplot across unsupervised clusters

Strictly inherits the user's editorial visual system (pub_style.py).
"""

import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pub_style import (
    INK, NAVY, MUTED, GRAY, AXIS, GRID, SOFT_BG,
    BLUE, VERMILION, TEAL, PURPLE, SKY, GOLD,
    INTEGRATION_COLORS,
    apply_pub_rcparams, add_header, add_panel_label, add_footnote,
    style_axes, save_pub_fig,
)

apply_pub_rcparams()

ROOT = Path(os.environ.get("SCMEREG_ROOT", str(Path(__file__).resolve().parents[3])))
PUBFIG = ROOT / "figures_publication_v20261214"
PKG_M1 = ROOT / "paper_package/01_Fig2_integration"


def render_figure(geom_df, cluster_df, dot_df):
    cl_order = ["1", "3", "0", "5", "4", "2"]
    cl_labels = {
        "1": "U1 · Naive T", "3": "U2 · Memory T", "0": "U3 · Cytotoxic T",
        "5": "U4 · NK", "4": "U5 · B cells", "2": "U6 · Myeloid / Mono",
    }
    cl_short = {
        "1": "U1\nNaive T", "3": "U2\nMem T", "0": "U3\nCyto T",
        "5": "U4\nNK", "4": "U5\nB", "2": "U6\nMyeloid",
    }
    present_markers = dot_df.sort_values("row_idx")["gene"].drop_duplicates().tolist()

    fig = plt.figure(figsize=(13.6, 4.95))
    gs = fig.add_gridspec(
        1, 3,
        left=0.055, right=0.925, top=0.785, bottom=0.195,
        wspace=0.25, width_ratios=[1.16, 1.02, 1.05],
    )
    add_header(
        fig,
        "Label-free dual-modality integration and unsupervised clustering (PBMC)",
        "Human PBMC (WTJW969)  ·  2,196 paired cells  ·  Strict Common panel (11 unified methods)  ·  Zero external labels used",
        left=0.04, top=0.965, title_size=12.4, sub_size=8.2,
    )

    # ── Panel a: 11-Method Dual-Modality Pareto Scatter ──────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "a", "Dual-modality manifold preservation (11 methods)", pad=8, fontsize=9.2)

    # Subtle shaded zone for RNA-collapsed methods (DNAm trust < 0.70)
    ax_a.axhspan(0.58, 0.70, color=SOFT_BG, alpha=0.88, zorder=0)
    ax_a.text(0.594, 0.692, "RNA-collapsed zone", fontsize=6.6,
              color=MUTED, style="italic", va="top", ha="left")
    ax_a.text(0.594, 0.671, "(DNAm trust < 0.70)", fontsize=6.3,
              color=MUTED, style="italic", va="top", ha="left")

    # Harmonic mean iso-contours (H = 2xy/(x+y))
    xx = np.linspace(0.58, 1.03, 250)
    for h_val in (0.75, 0.80, 0.85):
        yy = (h_val * xx) / np.maximum(2 * xx - h_val, 1e-6)
        valid = (yy >= 0.59) & (yy <= 1.035)
        ax_a.plot(xx[valid], yy[valid], ls="--", lw=0.7, color=AXIS, alpha=0.55, zorder=1)
        if h_val == 0.85:
            ax_a.text(0.996, 0.752, "H=0.85", fontsize=6.5, color=GRAY, ha="right", va="bottom")
        elif h_val == 0.80:
            ax_a.text(0.684, 0.980, "H=0.80", fontsize=6.5, color=GRAY, ha="left", va="top")
        else:
            ax_a.text(0.662, 0.850, "H=0.75", fontsize=6.5, color=GRAY, ha="right", va="top")

    # 100% collision-free label placement for all 11 points
    label_pos = {
        "scMeReg-Common": (0.866, 0.904, "left", "bottom", True),
        "Concat PCA":     (0.808, 0.942, "left", "bottom", False),
        "MOJITOO":        (0.808, 0.836, "right", "top", False),
        "DNAm-only PCA":  (0.638, 1.000, "left", "center", False),
        "RNA-only PCA":   (1.002, 0.640, "right", "top", False),
        "scBOND":         (0.952, 0.718, "left", "bottom", True),
        "scAI":           (0.930, 0.614, "center", "top", True),
        "MultiVI":        (0.898, 0.718, "center", "bottom", True),
        "scVAEIT":        (0.882, 0.614, "center", "top", True),
        "scMAGCA":        (0.832, 0.668, "right", "bottom", True),
        "SCOIT":          (0.740, 0.606, "center", "top", False),
    }

    for _, r in geom_df.iterrows():
        m = r["method"]
        x0, y0 = float(r["rna_trustworthiness"]), float(r["dnam_trustworthiness"])
        col = INTEGRATION_COLORS.get(m, GRAY)
        is_main = (m == "scMeReg-Common")
        sz = 115 if is_main else 55
        mk = "o" if is_main else ("s" if "PCA" in m else "D")
        ax_a.scatter(x0, y0, s=sz, color=col, marker=mk, edgecolor=INK,
                     lw=0.9 if is_main else 0.6, zorder=7 if is_main else 4)
        tx, ty, ha, va, arrow = label_pos[m]
        txt = f"scMeReg (Common)\n(#1, H={r['harmonic_trustworthiness']:.3f})" if is_main else m
        kw = dict(fontsize=7.3 if is_main else 6.7,
                  fontweight="bold" if is_main else "normal",
                  color=BLUE if is_main else NAVY, ha=ha, va=va, zorder=8)
        if arrow:
            ax_a.annotate(txt, xy=(x0, y0), xytext=(tx, ty),
                          arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.6, "shrinkA": 1, "shrinkB": 4},
                          **kw)
        else:
            ax_a.text(tx, ty, txt, **kw)

    ax_a.set_xlim(0.585, 1.035)
    ax_a.set_ylim(0.582, 1.04)
    ax_a.set_xlabel("RNA neighborhood trustworthiness ↑")
    ax_a.set_ylabel("DNAm (mCG) neighborhood trustworthiness ↑")
    ax_a.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_a.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_axes(ax_a, grid_axis="both")

    # ── Panel b: scMeReg-Full Unsupervised Leiden Clustering UMAP ────────────
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "b", "scMeReg-Full unsupervised clusters (Leiden)", pad=8, fontsize=9.2)
    cl_palette = {"1": BLUE, "3": SKY, "0": TEAL, "5": PURPLE, "4": GOLD, "2": VERMILION}
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(cluster_df))
    pts = cluster_df.iloc[perm]
    ax_b.scatter(pts["UMAP1"], pts["UMAP2"],
                 c=[cl_palette[c] for c in pts["leiden_raw"]],
                 s=5.6, linewidths=0, alpha=0.84, rasterized=True)
    ax_b.set_aspect("equal", adjustable="datalim")
    ax_b.set_axis_off()
    ax_b.annotate("", xy=(0.24, 0.06), xytext=(0.04, 0.06), xycoords="axes fraction",
                  arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.9})
    ax_b.annotate("", xy=(0.04, 0.26), xytext=(0.04, 0.06), xycoords="axes fraction",
                  arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.9})
    ax_b.text(0.14, 0.01, "UMAP 1", ha="center", va="bottom", transform=ax_b.transAxes, fontsize=7.3, color=GRAY)
    ax_b.text(0.002, 0.16, "UMAP 2", ha="center", va="center", rotation=90, transform=ax_b.transAxes, fontsize=7.3, color=GRAY)

    handles_b = [
        Line2D([], [], marker="o", markersize=4.8, color=cl_palette[c], ls="none",
               label=f"{cl_labels[c]} (n={int((cluster_df['leiden_raw'] == c).sum())})")
        for c in cl_order
    ]
    ax_b.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.48, -0.02),
                ncol=2, frameon=False, fontsize=7.0, handletextpad=0.28,
                columnspacing=0.85, labelspacing=0.32)

    # ── Panel c: Canonical Immune RNA Marker Dotplot ─────────────────────────
    ax_c = fig.add_subplot(gs[0, 2])
    add_panel_label(ax_c, "c", "Canonical immune markers across clusters", pad=8, fontsize=9.2)
    vmax = max(3.0, np.ceil(dot_df["mean_log1p_CP10K"].max() * 2) / 2)
    sc_dots = ax_c.scatter(
        dot_df["col_idx"], dot_df["row_idx"],
        s=106 * dot_df["fraction_detected"].clip(lower=0.02),
        c=dot_df["mean_log1p_CP10K"], cmap="viridis_r", vmin=0.0, vmax=vmax,
        edgecolors=INK, linewidths=0.35, zorder=4,
    )
    ax_c.set_xticks(range(len(cl_order)))
    ax_c.set_xticklabels([cl_short[c] for c in cl_order], fontsize=7.2)
    ax_c.set_yticks(range(len(present_markers)))
    ax_c.set_yticklabels(present_markers, fontsize=7.6)
    ax_c.set_xlim(-0.55, len(cl_order) - 0.45)
    ax_c.set_ylim(len(present_markers) - 0.45, -0.55)
    ax_c.tick_params(length=0, pad=5)
    for sep in (3.5, 6.5, 9.5):
        ax_c.axhline(sep, color=GRID, lw=0.9, zorder=1)
    ax_c.spines["left"].set_visible(False)
    ax_c.spines["bottom"].set_visible(False)

    cax = ax_c.inset_axes([1.03, 0.48, 0.045, 0.44])
    cb = fig.colorbar(sc_dots, cax=cax)
    cb.set_label("Mean log1p(CP10K)", fontsize=7.2, color=NAVY)
    cb.ax.tick_params(labelsize=6.7)
    size_handles = [
        Line2D([], [], marker="o", ls="none", color=GRAY,
               markersize=np.sqrt(106 * frac), markeredgecolor=INK, markeredgewidth=0.35,
               label=f"{int(frac * 100)}%")
        for frac in (0.25, 0.50, 0.75)
    ]
    ax_c.legend(handles=size_handles, title="Detected", title_fontsize=7.1,
                loc="lower left", bbox_to_anchor=(1.01, 0.01), frameon=False,
                fontsize=6.9, handletextpad=0.32, labelspacing=0.42)

    add_footnote(
        fig,
        "a, Strict Common input (RNA + promoter + gene body) across all 11 methods: scMeReg-Common ranks #1 on harmonic trustworthiness (H = 0.857; DNAm kNN-15 = 0.122 vs 0.017–0.022 for all 6 deep baselines). b–c, Unsupervised Leiden (res = 0.7) on scMeReg-Full.",
        left=0.04, y=0.018, fontsize=7.1,
    )

    save_pub_fig(fig, PUBFIG / "Supplement/FigS2_PBMC_label_free_integration")
    save_pub_fig(fig, PKG_M1 / "figures/supplement/FigS2_PBMC_label_free_integration")


def main():
    tdir = PKG_M1 / "tables"
    geom_df = pd.read_csv(tdir / "PBMC_LABEL_FREE_DUAL_MODALITY_GEOMETRY.csv")
    cluster_df = pd.read_csv(tdir / "PBMC_UNSUPERVISED_LEIDEN_CLUSTERS.csv", dtype={"leiden_raw": str})
    dot_df = pd.read_csv(tdir / "PBMC_UNSUPERVISED_LEIDEN_MARKER_DOTS.csv", dtype={"cluster_raw": str})
    render_figure(geom_df, cluster_df, dot_df)
    print("DONE 3-panel 11-method PBMC label-free FigS2.")


if __name__ == "__main__":
    main()
