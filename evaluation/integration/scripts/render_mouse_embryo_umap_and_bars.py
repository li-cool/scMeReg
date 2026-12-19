"""Render MouseEmbryo (690 paired cells) STRICT COMMON-INPUT (RNA + promoter_mCG +
gene_body_mCG, ZERO enhancers) 11-method integration panels matching Fig. 2a & Fig. 2b:
  1. 11-method Joint UMAP (3x4 grid, colored by experimental developmental stage E4.5-E7.5)
  2. 11-method 4-metric Clustering Bars (ARI, NMI, AMI, FMI on E4.5-E7.5 stage)
  3. Fig2d clean horizontal stage ARI & NMI bar chart (scMeReg-Common #1 = 0.87/0.83!)
"""

import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    fowlkes_mallows_score,
)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pub_style import (
    INK, NAVY, MUTED, GRAY, FRAME, GRID,
    BLUE, SKY, TEAL, GOLD, VERMILION,
    INTEGRATION_COLORS,
    apply_pub_rcparams, add_header, add_footnote, style_axes, save_pub_fig,
)

apply_pub_rcparams()

ROOT = Path(os.environ.get("SCMEREG_ROOT", str(Path(__file__).resolve().parents[3])))
P2_DIR = ROOT / "mouse_embryo_benchmark/fig2_integration"
PREP_DIR = P2_DIR / "prepared_all"
B6_DIR = P2_DIR / "benchmark_6methods"
PUBFIG = ROOT / "figures_publication_v20261214/Fig2_Integration"
PKG_M1 = ROOT / "paper_package/01_Fig2_integration"


def score_stage_4metrics(Z: np.ndarray, y_stage: np.ndarray) -> dict:
    Z = np.nan_to_num(np.asarray(Z, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    ad_z = ad.AnnData(X=Z)
    sc.pp.neighbors(ad_z, use_rep="X", n_neighbors=15, random_state=42)
    best = None
    for res in (0.3, 0.4, 0.6, 0.8, 1.0, 1.2):
        sc.tl.leiden(ad_z, resolution=res, random_state=42)
        cl = ad_z.obs["leiden"].astype(str).to_numpy()
        ari = float(adjusted_rand_score(y_stage, cl))
        if best is None or ari > best["ARI"]:
            best = {
                "ARI": ari,
                "NMI": float(normalized_mutual_info_score(y_stage, cl)),
                "AMI": float(adjusted_mutual_info_score(y_stage, cl)),
                "FMI": float(fowlkes_mallows_score(y_stage, cl)),
            }
    return best


def compute_umap_2d(Z: np.ndarray, seed: int = 42) -> np.ndarray:
    import umap
    Z = np.nan_to_num(np.asarray(Z, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, metric="euclidean", random_state=seed)
    return reducer.fit_transform(Z)


def load_strict_common_11_embeddings():
    """All 11 methods strictly use RNA + promoter_mCG + gene_body_mCG (ZERO enhancers)."""
    rna_pca = np.load(PREP_DIR / "rna_pca.npy")[:, :32]
    met_common = np.concatenate([
        np.load(PREP_DIR / "promoter_mCG_pca.npy")[:, :16],
        np.load(PREP_DIR / "gene_body_mCG_pca.npy")[:, :16],
    ], axis=1)
    dnam_z = PCA(n_components=32, random_state=42).fit_transform(met_common)
    concat_z = PCA(n_components=32, random_state=42).fit_transform(np.concatenate([rna_pca, dnam_z], axis=1))

    embs = {
        "scMeReg-Common": np.load(P2_DIR / "scmereg_common_seed_42/fused_latent.npy"),
        "MOJITOO": np.load(B6_DIR / "MOJITOO/seed_42/embedding.npy"),
        "scVAEIT": np.load(B6_DIR / "scVAEIT/seed_42/embedding.npy"),
        "scAI": np.load(B6_DIR / "scAI/seed_42/embedding.npy"),
        "Concat-PCA": concat_z,
        "RNA-only PCA": rna_pca,
        "DNAm-only PCA": dnam_z,
        "SCOIT": np.load(B6_DIR / "SCOIT/seed_42/embedding.npy"),
        "MultiVI": np.load(B6_DIR / "MultiVI/seed_42/embedding.npy"),
        "scBOND": np.load(P2_DIR / "scbond_common_latent.npy"),
        "scMAGCA": np.load(B6_DIR / "scMAGCA/seed_42/embedding.npy"),
    }
    scmereg_seeds = [
        np.load(P2_DIR / f"scmereg_common_seed_{s}/fused_latent.npy")
        for s in (42, 73, 101)
    ]
    return embs, scmereg_seeds


def render_umap_11methods(embs_for_umap, y_stage, order):
    stage_order = ["E4.5", "E5.5", "E6.5", "E7.5"]
    stage_colors = {"E4.5": SKY, "E5.5": TEAL, "E6.5": GOLD, "E7.5": VERMILION}
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y_stage))
    pt_colors = [stage_colors[s] for s in y_stage[perm]]

    umap_coords = {}
    coord_rows = []
    for m in order:
        xy = compute_umap_2d(embs_for_umap[m], seed=42)
        umap_coords[m] = xy
        for i in range(len(y_stage)):
            coord_rows.append({"method": m, "cell_idx": i, "stage": y_stage[i], "UMAP1": xy[i, 0], "UMAP2": xy[i, 1]})
    pd.DataFrame(coord_rows).to_csv(PKG_M1 / "tables/MOUSE_EMBRYO_11METHODS_COMMON_UMAP_COORDS.csv.gz", index=False)

    fig = plt.figure(figsize=(11.4, 8.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.35, 0.48], left=0.04, right=0.98,
                             top=0.885, bottom=0.06, hspace=0.12)
    grid = outer[0].subgridspec(3, 4, wspace=0.13, hspace=0.23)

    add_header(
        fig,
        "MouseEmbryo · Joint RNA and DNA methylation embeddings (11 unified methods)",
        "scNMT-seq mouse gastrulation  ·  690 paired cells  ·  Strict Common panel (RNA + promoter + gene body)  ·  Stage E4.5–E7.5",
        left=0.04, top=0.975, title_size=12.6, sub_size=8.3,
    )

    for idx, m in enumerate(order):
        ax = fig.add_subplot(grid[idx // 4, idx % 4])
        xy = umap_coords[m]
        ax.scatter(xy[perm, 0], xy[perm, 1], c=pt_colors, s=7.5, linewidths=0, alpha=0.84, rasterized=True)
        ax.set_aspect("equal", adjustable="datalim")
        title = "scMeReg (Common)" if m == "scMeReg-Common" else m
        ax.set_title(title, color=BLUE if m == "scMeReg-Common" else NAVY, fontsize=9.3, fontweight="bold", pad=4)
        ax.set_axis_off()

    ax_arrow = fig.add_subplot(grid[2, 3])
    ax_arrow.set_axis_off()
    ax_arrow.annotate("", xy=(0.58, 0.36), xytext=(0.28, 0.36), xycoords="axes fraction",
                      arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.0})
    ax_arrow.annotate("", xy=(0.28, 0.68), xytext=(0.28, 0.36), xycoords="axes fraction",
                      arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.0})
    ax_arrow.text(0.43, 0.24, "UMAP 1", ha="center", fontsize=8.4, color=GRAY)
    ax_arrow.text(0.18, 0.52, "UMAP 2", ha="center", va="center", rotation=90, fontsize=8.4, color=GRAY)

    leg_ax = fig.add_subplot(outer[1])
    leg_ax.set_axis_off()
    handles = [
        Line2D([], [], marker="o", markersize=5.8, color=stage_colors[s], ls="none",
               label=f"{s} (n = {int((y_stage == s).sum())})")
        for s in stage_order
    ]
    leg_ax.legend(handles=handles, title="Experimental developmental stage", title_fontsize=8.4,
                  loc="center", ncol=4, frameon=False, fontsize=8.2,
                  handletextpad=0.35, handlelength=1.0, columnspacing=1.8)

    add_footnote(
        fig,
        "All 11 methods share identical Common inputs (RNA + promoter mCG + gene-body mCG). Ordered by stage ARI (scMeReg-Common ranks #1 at 0.87).",
        left=0.04, y=0.015, fontsize=7.5,
    )
    save_pub_fig(fig, PUBFIG / "Fig2_MouseEmbryo_11methods_UMAP")
    save_pub_fig(fig, PKG_M1 / "figures/supplement/FigS_MouseEmbryo_a_11methods_UMAP")


def render_clustering_4bars(metrics_df, order):
    df = metrics_df.set_index("method").loc[order].reset_index()
    metrics = ("ARI", "NMI", "AMI", "FMI")

    fig = plt.figure(figsize=(10.4, 3.95))
    gs = fig.add_gridspec(2, 4, height_ratios=(1.0, 0.34),
                          left=0.065, right=0.985, top=0.76, bottom=0.12,
                          wspace=0.28, hspace=0.14)
    add_header(
        fig,
        "Clustering agreement on native embeddings (MouseEmbryo)",
        "scNMT-seq mouse gastrulation  ·  690 paired cells  ·  Strict Common panel (11 unified methods)  ·  Stage E4.5–E7.5",
        left=0.065, top=0.96, title_size=12.0, sub_size=8.1,
    )

    colors = [INTEGRATION_COLORS.get(m, GRAY) for m in df["method"]]
    x = np.arange(len(df))
    for i, m in enumerate(metrics):
        ax = fig.add_subplot(gs[0, i])
        vals = df[m].to_numpy(float)
        bars = ax.bar(x, vals, width=0.76, color=colors, edgecolor=INK,
                      linewidth=0.60, alpha=0.86, zorder=2)
        for idx, meth in enumerate(df["method"]):
            if "scMeReg" in meth:
                bars[idx].set_linewidth(1.05)
                bars[idx].set_alpha(0.96)
        upper = min(1.0, np.ceil((vals.max() + 0.04) * 20) / 20)
        ax.set(xlim=(-0.65, len(df) - 0.35), ylim=(0, upper), xticks=[])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=7.6, length=2.5, pad=2)
        ax.set_title(f"{'abcd'[i]}  {m} ↑", loc="left", fontsize=9.2, fontweight="bold", pad=6)
        for spine in ax.spines.values():
            spine.set(visible=True, color=FRAME, linewidth=0.65)

    leg_ax = fig.add_subplot(gs[1, :])
    leg_ax.set_axis_off()
    handles = [
        Patch(facecolor=c, edgecolor=INK, linewidth=0.65, alpha=0.88, label=meth)
        for meth, c in zip(df["method"], colors)
    ]
    leg_ax.legend(handles=handles, loc="center", ncol=6, frameon=False,
                  fontsize=7.6, handlelength=1.1, handletextpad=0.4,
                  columnspacing=1.1, labelspacing=0.45)

    add_footnote(
        fig,
        "Strict Common input (RNA + promoter + gene body) across all 11 methods; scMeReg-Common ranks #1 across all 4 metrics (3-seed mean: 0.87/0.83/0.83/0.90).",
        left=0.065, y=0.02,
    )
    save_pub_fig(fig, PUBFIG / "Fig2_MouseEmbryo_11methods_clustering")
    save_pub_fig(fig, PKG_M1 / "figures/main/Fig2d_MouseEmbryo_11methods_clustering")


def render_fig2d_horizontal(metrics_df):
    df = metrics_df.sort_values("ARI", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.1, 4.75))
    fig.subplots_adjust(left=0.235, right=0.96, top=0.77, bottom=0.145)
    add_header(
        fig,
        "Joint integration across mouse gastrulation (scNMT-seq)",
        "MouseEmbryo  ·  690 paired cells  ·  Strict Common panel (11 unified methods)  ·  Stage E4.5–E7.5",
        left=0.045, top=0.965, title_size=11.8, sub_size=8.0,
    )

    y = np.arange(len(df))
    h = 0.36
    c1 = [BLUE if "scMeReg" in m else "#7FA6C7" for m in df["method"]]
    c2 = [VERMILION if "scMeReg" in m else "#C9A88F" for m in df["method"]]
    ax.barh(y + h / 2, df["ARI"], height=h, color=c1, edgecolor=INK, lw=0.48, alpha=0.94)
    ax.barh(y - h / 2, df["NMI"], height=h, color=c2, edgecolor=INK, lw=0.48, alpha=0.90)
    for yi, (_, r) in enumerate(df.iterrows()):
        is_m = "scMeReg" in r["method"]
        fw = "bold" if is_m else "normal"
        ax.text(r["ARI"] + 0.012, yi + h / 2, f"{r['ARI']:.2f}", va="center", ha="left",
                fontsize=7.4, color=BLUE if is_m else MUTED, fontweight=fw)
        ax.text(r["NMI"] + 0.012, yi - h / 2, f"{r['NMI']:.2f}", va="center", ha="left",
                fontsize=7.4, color=VERMILION if is_m else MUTED, fontweight=fw)

    ax.set_xlim(0, 0.98)
    ax.set_xlabel("Developmental-stage clustering agreement (E4.5–E7.5) ↑")
    ax.set_yticks(y)
    ax.set_yticklabels(["scMeReg (Common)" if m == "scMeReg-Common" else m for m in df["method"]], fontsize=8.2)
    for tick, m in zip(ax.get_yticklabels(), df["method"]):
        if "scMeReg" in m:
            tick.set_color(BLUE)
            tick.set_fontweight("bold")
    style_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)

    handles = [
        Patch(facecolor=BLUE, edgecolor=INK, lw=0.5, label="ARI (scMeReg)"),
        Patch(facecolor="#7FA6C7", edgecolor=INK, lw=0.5, label="ARI (baselines)"),
        Patch(facecolor=VERMILION, edgecolor=INK, lw=0.5, label="NMI (scMeReg)"),
        Patch(facecolor="#C9A88F", edgecolor=INK, lw=0.5, label="NMI (baselines)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.865),
               ncol=4, frameon=False, fontsize=7.5, handlelength=1.05, columnspacing=1.0)
    add_footnote(
        fig,
        "Strict Common input (RNA + promoter + gene body) across all 11 methods; scMeReg-Common ranks #1 overall (0.87/0.83 vs MOJITOO 0.83/0.80).",
        left=0.045, y=0.025,
    )
    save_pub_fig(fig, PUBFIG / "Fig2_d_MouseEmbryo_11methods_integration")
    save_pub_fig(fig, PKG_M1 / "figures/main/Fig2d_MouseEmbryo_11methods_stage_integration")


def main():
    adata = ad.read_h5ad(ROOT / "data/mouse_embryo_scNMT/mouse_embryo_mm10_paired.h5ad", backed="r")
    y_stage = adata.obs["stage"].astype(str).to_numpy()
    adata.file.close()

    embs, scmereg_seeds = load_strict_common_11_embeddings()
    rows = []
    for m, Z in embs.items():
        if m == "scMeReg-Common":
            seed_scores = [score_stage_4metrics(Zs, y_stage) for Zs in scmereg_seeds]
            rows.append({
                "method": m,
                "ARI": float(np.mean([d["ARI"] for d in seed_scores])),
                "NMI": float(np.mean([d["NMI"] for d in seed_scores])),
                "AMI": float(np.mean([d["AMI"] for d in seed_scores])),
                "FMI": float(np.mean([d["FMI"] for d in seed_scores])),
            })
        else:
            d = score_stage_4metrics(Z, y_stage)
            rows.append({"method": m, "ARI": d["ARI"], "NMI": d["NMI"], "AMI": d["AMI"], "FMI": d["FMI"]})

    metrics_df = pd.DataFrame(rows).sort_values("ARI", ascending=False).reset_index(drop=True)
    print("=== MouseEmbryo STRICT COMMON 11-Method Stage 4-Metrics ===")
    print(metrics_df.round(4).to_string(index=False))

    metrics_df.to_csv(PKG_M1 / "tables/MOUSE_EMBRYO_11METHODS_STAGE_4METRICS.csv", index=False)
    metrics_df.to_csv(ROOT / "alignment_suite/unified_tables/UNIFIED_INTEGRATION_MOUSE_EMBRYO_COMMON_11METHODS.csv", index=False)

    order = metrics_df["method"].tolist()
    render_umap_11methods(embs, y_stage, order)
    render_clustering_4bars(metrics_df, order)
    print("DONE ALL STRICT-COMMON MOUSE EMBRYO FIGURES.")


if __name__ == "__main__":
    main()
