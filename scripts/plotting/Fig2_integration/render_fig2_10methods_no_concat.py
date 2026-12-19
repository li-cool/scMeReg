#!/usr/bin/env python3
"""Re-render ALL 7 integration figures (Fig2a, Fig2b, Fig2c, Fig2d, FigS1a, FigS_MouseEmbryo_a, FigS2)
removing Concat PCA -> clean 10 unified methods (8 multimodal models + RNA-only PCA + DNAm-only PCA).
Syncs directly into paper_package/01_Fig2_integration/.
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
PKG_M1 = ROOT / "paper_package/01_Fig2_integration"
OUT10 = PUB_DIR / "fig2_10methods_no_concat"
OUT10.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PUB_DIR / "code"))
from pub_style import (
    AXIS, BLUE, FRAME, GOLD, GRAY, GRID, INK, INTEGRATION_COLORS, MUTED,
    NAVY, PURPLE, SKY, SOFT_BG, TEAL, VERMILION,
    add_footnote, add_header, add_panel_label, apply_pub_rcparams,
    luminance_text_color, save_pub_fig, style_axes,
)
from render_fig2_and_fig3 import SCORE_CMAP, load_gse_scib_11methods, render_fig2_clustering_bars

apply_pub_rcparams()


def copy_trio(src_stem: Path, dst_stem: Path):
    dst_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".svg", ".png"):
        s = src_stem.with_suffix(ext)
        if s.is_file():
            shutil.copy2(s, dst_stem.with_suffix(ext))


def drop_concat(df: pd.DataFrame, col: str = "method") -> pd.DataFrame:
    return df[~df[col].str.contains("Concat", case=False, na=False)].copy()


# ── 1. Fig2a: GSE140493 10-Method Joint UMAP (crisp 2×5 grid, zero empty hole!) ──
def render_fig2a_10():
    import umap
    DATA = ROOT / "integration/data/figures"
    TABLES = ROOT / "integration/data/tables"
    ADDED = ROOT / "alignment_suite/gpu/integration_gse140493"

    meta = pd.read_csv(TABLES / "GSE_cell_metadata.tsv.gz", sep="\t").set_index("cell_id")
    palette = pd.read_csv(DATA / "GSE_major_palette.csv").set_index("label")
    colors = palette["color_hex"].to_dict()
    orig_coords = pd.read_csv(DATA / "Fig2a_GSE_UMAP_coordinates.csv.gz")

    coords_by_method = {}
    for m in orig_coords["method"].unique():
        tab = orig_coords.loc[orig_coords.method.eq(m)].set_index("cell_id").reindex(meta.index)
        coords_by_method[m] = (tab["UMAP1"].to_numpy(float), tab["UMAP2"].to_numpy(float))

    for m, npy_path in {
        "RNA-only PCA": ADDED / "RNA-only_PCA.npy",
        "DNAm-only PCA": ADDED / "DNAm-only_PCA.npy",
        "scBOND (log1p)": ADDED / "scbond_work/scbond_seed42_embedding.npy",
    }.items():
        emb = np.load(npy_path).astype(np.float32)
        xy = umap.UMAP(n_neighbors=15, min_dist=0.3, metric="euclidean", random_state=42).fit_transform(emb)
        coords_by_method[m] = (xy[:, 0], xy[:, 1])

    order = [
        ("scMeReg-common", "scMeReg (Common)"),
        ("MOJITOO", "MOJITOO"),
        ("scVAEIT", "scVAEIT"),
        ("RNA-only PCA", "RNA-only PCA"),
        ("scAI", "scAI"),
        ("DNAm-only PCA", "DNAm-only PCA"),
        ("scBOND (log1p)", "scBOND"),
        ("MultiVI", "MultiVI"),
        ("SCOIT", "SCOIT"),
        ("scMAGCA", "scMAGCA"),
    ]

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(meta))
    pt_colors = [colors[l] for l in meta["major_label"].to_numpy()[perm]]

    fig = plt.figure(figsize=(12.2, 6.25))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.35, 0.72], left=0.035, right=0.985,
                             top=0.865, bottom=0.065, hspace=0.14)
    grid = outer[0].subgridspec(2, 5, wspace=0.10, hspace=0.22)

    add_header(
        fig,
        "GSE140493 · Joint RNA and DNA methylation embeddings (10 unified methods)",
        "Human frontal cortex  ·  4,357 nuclei  ·  4,000 RNA HVGs  ·  Strict Common panel  ·  Ordered by scIB Total",
        left=0.035, top=0.972, title_size=12.6, sub_size=8.4,
    )

    for idx, (key, title) in enumerate(order):
        ax = fig.add_subplot(grid[idx // 5, idx % 5])
        u1, u2 = coords_by_method[key]
        ax.scatter(u1[perm], u2[perm], c=pt_colors, s=2.2, linewidths=0, alpha=0.80, rasterized=True)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(title, color=BLUE if idx == 0 else NAVY, fontsize=9.0, fontweight="bold", pad=3)
        ax.set_axis_off()
        if idx == 5:  # small UMAP compass in bottom-left panel corner
            ax.annotate("", xy=(0.24, 0.05), xytext=(0.03, 0.05), xycoords="axes fraction",
                        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.85})
            ax.annotate("", xy=(0.03, 0.28), xytext=(0.03, 0.05), xycoords="axes fraction",
                        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.85})
            ax.text(0.14, -0.02, "UMAP1", ha="center", va="top", transform=ax.transAxes, fontsize=6.4, color=GRAY)
            ax.text(-0.02, 0.17, "UMAP2", ha="right", va="center", rotation=90, transform=ax.transAxes, fontsize=6.4, color=GRAY)

    leg_ax = fig.add_subplot(outer[1]); leg_ax.set_axis_off()
    handles = [Line2D([], [], marker="o", markersize=4.6, color=col, ls="none", label=lbl.replace("_", " "))
               for lbl, col in colors.items()]
    leg_ax.legend(handles=handles, title="21 major cortical cell types", title_fontsize=8.2,
                  loc="center", ncol=7, frameon=False, fontsize=7.0,
                  handletextpad=0.25, handlelength=0.9, columnspacing=0.95, labelspacing=0.40)
    add_footnote(fig, "Original 7 embeddings preserve exact coordinates from Fig2a_GSE_UMAP_coordinates.csv.gz; 3 added methods projected with matched UMAP (n_neighbors=15, seed=42).",
                 left=0.035, y=0.014, fontsize=7.4)
    save_pub_fig(fig, OUT10 / "Fig2a_GSE140493_10methods_UMAP")


# ── 2. Fig2b, Fig2c, FigS1a: GSE140493 10-Method Clustering + scIB Heatmaps ──
def render_scib_10(level: str, out_stem: Path):
    df = drop_concat(load_gse_scib_11methods(level))
    score_cols = [
        "NMI", "label_asw", "cLISI", "batch_asw", "iLISI",
        "graph_connectivity", "bio_conservation", "batch_correction", "scIB_total",
    ]
    col_labels = [
        "NMI", "Label ASW", "cLISI", "Batch ASW", "iLISI",
        "Connectivity", "Bio.", "Batch", "Total",
    ]
    display_names = {"scMeReg-Common": "scMeReg (Common)", "scBOND": "scBOND"}

    fig, ax = plt.subplots(figsize=(8.6, 4.65))
    fig.subplots_adjust(left=0.22, right=0.975, top=0.80, bottom=0.145)
    title = ("Major cell-type conservation and sequencing-plate mixing"
             if level == "major"
             else "Cell-subtype conservation and sequencing-plate mixing")
    sub = ("GSE140493  ·  4,357 nuclei  ·  10 unified methods  ·  Plate-pair scIB scores (0–1)"
           if level == "major"
           else "GSE140493  ·  64 reference subtypes  ·  10 unified methods  ·  Plate-pair scIB scores (0–1)")
    add_header(fig, title, sub, left=0.055, top=0.965, title_size=12.0, sub_size=8.2)

    vals = df[score_cols].to_numpy(float)
    ax.imshow(vals, cmap=SCORE_CMAP, vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    for (r, c), v in np.ndenumerate(vals):
        rgba = SCORE_CMAP(np.clip(v, 0.0, 1.0))
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.0,
                color=luminance_text_color(rgba),
                fontweight="bold" if (c == 8 or r == 0) else "normal")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([display_names.get(m, m) for m in df["method"]], fontsize=8.3)
    for tick, m in zip(ax.get_yticklabels(), df["method"]):
        if m == "scMeReg-Common":
            tick.set_color(BLUE); tick.set_fontweight("bold")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8.2)
    ax.tick_params(length=0, pad=6)
    for sp in ax.spines.values(): sp.set_visible(False)
    for x in (2.5, 5.5, 7.5): ax.axvline(x, color="white", lw=2.2)
    for y in np.arange(0.5, len(df), 1.0): ax.axhline(y, color="white", lw=0.75, alpha=0.8)
    for xmid, grp in [(1.0, "Biological conservation"), (4.0, "Batch mixing"), (7.0, "Summary")]:
        ax.text(xmid, -0.78, grp, ha="center", va="bottom", fontsize=7.8, color=MUTED, fontweight="bold")
    add_footnote(fig, "Rows sorted by scIB Total (0.5 × Bio. + 0.5 × Batch). Bold column highlights overall scIB Total.",
                 left=0.055, y=0.025)
    save_pub_fig(fig, out_stem)


def render_gse_bars_and_scib_10():
    df_all = pd.read_csv(ROOT / "alignment_suite/unified_tables/UNIFIED_INTEGRATION_GSE140493_11METHODS.csv")
    df_maj = drop_concat(df_all[df_all["label_level"] == "major"].copy())
    df_maj["method"] = df_maj["method"].replace({"scBOND (log1p)": "scBOND"})

    render_fig2_clustering_bars(
        df_maj,
        title="GSE140493 · Clustering agreement across 10 unified methods",
        subtitle="Human frontal cortex (4,357 nuclei)  ·  21 major cortical cell types  ·  Strict Common panel",
        footnote="Methods ordered by NMI ↓. scMeReg-Common ranks #1 across all 4 clustering metrics (ARI 0.571, NMI 0.799, AMI 0.796, FMI 0.620).",
        out_stem=OUT10 / "Fig2b_GSE140493_10methods_clustering",
    )
    render_scib_10("major",   OUT10 / "Fig2c_GSE140493_10methods_scib_heatmap")
    render_scib_10("subtype", OUT10 / "FigS1a_GSE140493_10methods_subtype_scib_heatmap")


# ── 3. Fig2d & FigS_MouseEmbryo_a: MouseEmbryo 10-Method Clustering & 2×5 UMAP ──
def render_mouse_embryo_10():
    df_me = drop_concat(pd.read_csv(PKG_M1 / "tables/MOUSE_EMBRYO_11METHODS_STAGE_4METRICS.csv"))
    order_10 = df_me.sort_values("ARI", ascending=False)["method"].tolist()

    render_fig2_clustering_bars(
        df_me,
        title="MouseEmbryo · Developmental-stage clustering (10 unified methods)",
        subtitle="scNMT-seq mouse gastrulation (690 paired cells)  ·  Strict Common panel  ·  Experimental stage E4.5–E7.5",
        footnote="Evaluated strictly on external experimental stage labels (E4.5–E7.5). scMeReg-Common ranks #1 across all 4 metrics (ARI 0.865, NMI 0.831, AMI 0.829, FMI 0.902).",
        out_stem=OUT10 / "Fig2d_MouseEmbryo_10methods_clustering",
        method_order=order_10,
    )

    coords = pd.read_csv(PKG_M1 / "tables/MOUSE_EMBRYO_11METHODS_COMMON_UMAP_COORDS.csv.gz")
    stage_order = ["E4.5", "E5.5", "E6.5", "E7.5"]
    stage_colors = {"E4.5": SKY, "E5.5": TEAL, "E6.5": GOLD, "E7.5": VERMILION}

    fig = plt.figure(figsize=(12.0, 5.95))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.45, 0.42], left=0.035, right=0.985,
                             top=0.865, bottom=0.07, hspace=0.12)
    grid = outer[0].subgridspec(2, 5, wspace=0.11, hspace=0.22)
    add_header(
        fig,
        "MouseEmbryo · Joint RNA and DNA methylation embeddings (10 unified methods)",
        "scNMT-seq mouse gastrulation  ·  690 paired cells  ·  Strict Common panel  ·  Colored by experimental stage (E4.5–E7.5)",
        left=0.035, top=0.972, title_size=12.4, sub_size=8.3,
    )
    rng = np.random.default_rng(42)
    for idx, m in enumerate(order_10):
        ax = fig.add_subplot(grid[idx // 5, idx % 5])
        sub = coords[coords["method"] == m].sort_values("cell_idx")
        perm = rng.permutation(len(sub))
        ax.scatter(sub["UMAP1"].to_numpy()[perm], sub["UMAP2"].to_numpy()[perm],
                   c=[stage_colors[s] for s in sub["stage"].to_numpy()[perm]],
                   s=7.2, linewidths=0, alpha=0.84, rasterized=True)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title("scMeReg (Common)" if m == "scMeReg-Common" else m,
                     color=BLUE if m == "scMeReg-Common" else NAVY, fontsize=9.1, fontweight="bold", pad=3)
        ax.set_axis_off()
        if idx == 5:
            ax.annotate("", xy=(0.24, 0.05), xytext=(0.03, 0.05), xycoords="axes fraction",
                        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.85})
            ax.annotate("", xy=(0.03, 0.28), xytext=(0.03, 0.05), xycoords="axes fraction",
                        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.85})
            ax.text(0.14, -0.02, "UMAP1", ha="center", va="top", transform=ax.transAxes, fontsize=6.4, color=GRAY)
            ax.text(-0.02, 0.17, "UMAP2", ha="right", va="center", rotation=90, transform=ax.transAxes, fontsize=6.4, color=GRAY)

    leg_ax = fig.add_subplot(outer[1]); leg_ax.set_axis_off()
    handles = [Line2D([], [], marker="o", markersize=5.8, color=stage_colors[s], ls="none", label=s) for s in stage_order]
    leg_ax.legend(handles=handles, title="Experimental developmental stage", title_fontsize=8.2,
                  loc="center", ncol=4, frameon=False, fontsize=8.0, handletextpad=0.35, columnspacing=1.5)
    add_footnote(fig, "Methods ordered by stage ARI descending. scMeReg-Common cleanly resolves the E4.5 → E5.5 → E6.5 → E7.5 developmental trajectory without enhancer leakage.",
                 left=0.035, y=0.015, fontsize=7.4)
    save_pub_fig(fig, OUT10 / "FigS_MouseEmbryo_a_10methods_UMAP")


# ── 4. FigS2: PBMC 10-Method Label-Free Integration (Drop Concat PCA!) ──
def render_figs2_pbmc_10():
    sys.path.insert(0, str(PKG_M1 / "code/plotting"))
    geom_df = drop_concat(pd.read_csv(PKG_M1 / "tables/PBMC_LABEL_FREE_DUAL_MODALITY_GEOMETRY.csv"))
    cluster_df = pd.read_csv(PKG_M1 / "tables/PBMC_UNSUPERVISED_LEIDEN_CLUSTERS.csv")
    cluster_df["leiden_raw"] = cluster_df["leiden_raw"].astype(str)
    dot_df = pd.read_csv(PKG_M1 / "tables/PBMC_UNSUPERVISED_LEIDEN_MARKER_DOTS.csv")
    if "leiden_raw" in dot_df.columns:
        dot_df["leiden_raw"] = dot_df["leiden_raw"].astype(str)
    if "cluster" in dot_df.columns:
        dot_df["cluster"] = dot_df["cluster"].astype(str)

    # Patch title strings inside render_figs2_pbmc_label_free cleanly
    import render_figs2_pbmc_label_free as pbmc_mod
    # Temporarily wrap add_header / add_panel_label to show 10 methods cleanly
    orig_hdr = pbmc_mod.add_header
    orig_pl = pbmc_mod.add_panel_label
    pbmc_mod.add_header = lambda fig, t, s, **kw: orig_hdr(fig, t, s.replace("11 unified methods", "10 unified methods"), **kw)
    pbmc_mod.add_panel_label = lambda ax, l, txt, **kw: orig_pl(ax, l, txt.replace("11 methods", "10 methods"), **kw)
    pbmc_mod.render_figure(geom_df, cluster_df, dot_df)
    pbmc_mod.add_header = orig_hdr
    pbmc_mod.add_panel_label = orig_pl
    copy_trio(PKG_M1 / "figures/supplement/FigS2_PBMC_label_free_integration",
              OUT10 / "FigS2_PBMC_label_free_integration")


def sync_all_into_m1():
    m1_main = PKG_M1 / "figures/main"
    m1_supp = PKG_M1 / "figures/supplement"
    for pat in ("Fig2a_*", "Fig2b_*", "Fig2c_*", "Fig2d_*"):
        for f in m1_main.glob(pat): f.unlink()
    copy_trio(OUT10 / "Fig2a_GSE140493_10methods_UMAP",         m1_main / "Fig2a_GSE140493_10methods_UMAP")
    copy_trio(OUT10 / "Fig2b_GSE140493_10methods_clustering",   m1_main / "Fig2b_GSE140493_10methods_clustering")
    copy_trio(OUT10 / "Fig2c_GSE140493_10methods_scib_heatmap", m1_main / "Fig2c_GSE140493_10methods_scib_heatmap")
    copy_trio(OUT10 / "Fig2d_MouseEmbryo_10methods_clustering", m1_main / "Fig2d_MouseEmbryo_10methods_clustering")

    for pat in ("FigS1a_*", "FigS_MouseEmbryo_a_*"):
        for f in m1_supp.glob(pat): f.unlink()
    copy_trio(OUT10 / "FigS1a_GSE140493_10methods_subtype_scib_heatmap", m1_supp / "FigS1a_GSE140493_10methods_subtype_scib_heatmap")
    copy_trio(OUT10 / "FigS_MouseEmbryo_a_10methods_UMAP",               m1_supp / "FigS_MouseEmbryo_a_10methods_UMAP")
    shutil.copy2(Path(__file__), PKG_M1 / "code/plotting/render_fig2_10methods_no_concat.py")
    print("[synced] All 7 integration figures updated cleanly to 10 methods (no Concat PCA).")


def main():
    if not (OUT10 / "Fig2a_GSE140493_10methods_UMAP.png").is_file():
        render_fig2a_10()
    render_gse_bars_and_scib_10()
    render_mouse_embryo_10()
    render_figs2_pbmc_10()
    sync_all_into_m1()


if __name__ == "__main__":
    main()
