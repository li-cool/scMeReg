"""Render consolidated Nature Methods Fig. 7 Supplementary Figures (2 pages: FigS9 & FigS10)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import matplotlib.gridspec as gridspec

ROOT = Path(os.environ.get("SCMEREG_ROOT", str(Path(__file__).resolve().parents[3])))
PKG = ROOT / "paper_package/06_Fig7_ablation_mechanism_uncertainty"
TABLES = PKG / "tables"
OUT_SUP = PKG / "figures/supplement"
OUT_SUP.mkdir(parents=True, exist_ok=True)

# Unified Nature Methods / NPG palette matching Main Fig. 7
INK = "#1E293B"
MUTED = "#475569"
AXIS = "#64748B"
GRID = "#E6ECF1"
BRICK = "#C84B4B"     # Full (scMeReg-Full) hero
ABL_GATE = "#7C9EB8"  # w/o gate / ablated
ABL_MSE = "#D89A52"   # MSE loss / RNA-kNN
ABL_COV = "#A794BD"   # w/o cov.
STEEL = "#3B7EA1"     # GPU baselines
SLATE = "#94A3B8"     # CPU baselines / Region mean

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.72,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "xtick.major.width": 0.68,
    "ytick.major.width": 0.68,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def p_to_stars(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def add_sig_bracket(ax, x1, x2, y, h, text, fontsize=6.8):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=INK, lw=0.72, clip_on=False, zorder=6)
    ax.text((x1 + x2) * 0.5, y + h * 1.05, text, ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", color=BRICK if "*" in text else MUTED, clip_on=False)


def save_all(fig, stem: Path):
    for ext in (".png", ".pdf", ".svg"):
        fig.savefig(str(stem) + ext, dpi=320 if ext == ".png" else 300, facecolor="white", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {stem.name}.{{png,pdf,svg}}")


# ─────────────────────────────────────────────────────────────────────────────
# FigS9: Extended causal ablations (2 rows, 4 all-significant panels a-d)
#   a: 6-view macro coverage-gating (RMSE, Pearson r, Spearman rho; all **/***)
#   b: 20-type DMR F1 (Full Beta-Binomial vs MSE loss; 5/5 wins, -357 FPs)
#   c: GCCA + cell-graph regularization (3 paired seeds: ARI, NMI, cLISI)
#   d: Paired InfoNCE contrastive ablation (Top-1 retrieval & mCH DMR recall)
# ─────────────────────────────────────────────────────────────────────────────
def render_figS9():
    df_fold = pd.read_csv(ROOT / "ablation/results/RNA_ONLY_BY_FOLD.csv")
    by_fold = pd.read_csv(ROOT / "ablation_extended/EXTENDED_ABLATION_BY_FOLD.csv")
    dmr = pd.read_csv(TABLES / "EXTENDED_ABLATION_20TYPE_DMR.csv")
    int_seed = pd.read_csv(ROOT / "ablation/results/INTEGRATION_BY_SEED.csv")
    ret = pd.read_csv(ROOT / "ablation/results/INTEGRATION_PAIRED_RETRIEVAL.csv")

    views6 = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG", "promoter_mCH", "gene_body_mCH", "enhancer_mCH"]
    mse_6 = (
        by_fold[(by_fold["subset"] == "cov_ge5") & (by_fold["variant"] == "mse_rate_likelihood") & (by_fold["scope"].isin(views6))]
        .groupby("fold")[["mae", "rmse", "pearson", "spearman"]]
        .mean()
        .reset_index()
        .sort_values("fold")
    )

    fig = plt.figure(figsize=(10.8, 7.15))
    fig.text(0.055, 0.978, "Extended causal ablations: 6-view macro average, Beta–Binomial DMR F1, GCCA/cell-graph, and InfoNCE",
             fontsize=10.6, fontweight="bold", va="top")
    fig.text(0.055, 0.942, "Human frontal cortex (GSE140493) · Boxes = IQR/median + individual folds/seeds (a, c); zero-baseline bars (b, d) (* P < 0.05, ** P < 0.01, *** P < 0.001 vs. Full)",
             fontsize=7.3, color=MUTED, va="top")

    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.0], hspace=0.46,
                              left=0.062, right=0.985, top=0.835, bottom=0.075)

    # Row 1: a (left 3 sub-axes, all 4 variants matching Main Fig. 7a) + b (right 1 wide axis)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.65, 1.0], wspace=0.22)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_top[0], wspace=0.35)
    ax_a = [fig.add_subplot(gs_a[0, j]) for j in range(3)]
    ax_b = fig.add_subplot(gs_top[1])

    sub_m = df_fold[(df_fold["dataset"] == "GSE140493") & (df_fold["scope"] == "macro_views") & (df_fold["coverage_min"] == 5)]
    box_cols = [BRICK, ABL_GATE, ABL_MSE, ABL_COV]
    dot_cols = ["#8B2626", "#3E627F", "#945D1E", "#655080"]
    jit5 = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])

    for ax, (col, ttl) in zip(ax_a, [("rmse", "RMSE ↓"), ("pearson", "Pearson r ↑"), ("spearman", "Spearman ρ ↑")]):
        style_ax(ax, "y")
        vf = sub_m[sub_m["variant"] == "full"].sort_values("condition")[col].to_numpy(float)
        vg = sub_m[sub_m["variant"] == "no_gate"].sort_values("condition")[col].to_numpy(float)
        vm = mse_6[col].to_numpy(float)
        vc = sub_m[sub_m["variant"] == "no_explicit_coverage_uniform"].sort_values("condition")[col].to_numpy(float)
        mat = np.column_stack([vf, vg, vm, vc])
        means = mat.mean(axis=0)
        vmin, vmax = mat.min(), mat.max()
        span = max(vmax - vmin, 1e-4)
        y_lo = max(0.0, vmin - 0.36 * span)
        y_hi = vmax + 0.30 * span

        for i in range(4):
            ax.boxplot(
                [mat[:, i]], positions=[i], widths=0.48, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor=box_cols[i], edgecolor=dot_cols[i], lw=0.82, alpha=0.42),
                medianprops=dict(color=dot_cols[i], lw=1.3),
                whiskerprops=dict(color=dot_cols[i], lw=0.82),
                capprops=dict(color=dot_cols[i], lw=0.82),
                zorder=2,
            )
            ax.scatter(i + jit5, mat[:, i], s=13, facecolor=dot_cols[i], edgecolor="white", lw=0.42, alpha=0.95, zorder=5)
            ax.text(i, y_lo + 0.045 * (y_hi - y_lo), f"{means[i]:.3f}", ha="center", va="bottom",
                    fontsize=5.2, fontweight="bold", color=BRICK if i == 0 else MUTED)
            if i > 0:
                p_val = float(ttest_rel(vf, mat[:, i]).pvalue)
                ax.text(i, mat[:, i].max() + 0.045 * span, p_to_stars(p_val),
                        ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=BRICK)

        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["Full", "w/o\ngate", "MSE\nloss", "w/o\ncov."], fontsize=6.1, fontweight="bold")
        ax.set_xlim(-0.55, 3.55)
        ax.set_title(ttl, fontsize=7.9, fontweight="bold", pad=4)
        ax.tick_params(axis="y", labelsize=6.3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    # Panel b: 20-type DMR F1 (Beta-Binomial vs MSE loss)
    style_ax(ax_b, "y")
    scopes_d = ["promoter_mCG", "gene_body_mCG", "enhancer_mCG", "mCG", "mCH"]
    xlabs_d = ["Prom.\nmCG", "Body\nmCG", "Enh.\nmCG", "All\nmCG", "All\nmCH"]
    xd = np.arange(len(scopes_d))
    w = 0.36
    for si, sc in enumerate(scopes_d):
        vf = float(dmr[(dmr["variant"] == "full_reference") & (dmr["scope"] == sc)]["f1"].iloc[0])
        vm = float(dmr[(dmr["variant"] == "mse_rate_likelihood") & (dmr["scope"] == sc)]["f1"].iloc[0])
        ax_b.bar(si - 0.5 * w, vf, width=w * 0.88, color=BRICK, edgecolor="none", alpha=0.88, zorder=2)
        ax_b.bar(si + 0.5 * w, vm, width=w * 0.88, color=ABL_MSE, edgecolor="none", alpha=0.86, zorder=2)
        diff_pp = (vf - vm) * 100.0
        ax_b.text(si, max(vf, vm) + 0.022, f"+{diff_pp:.1f}", ha="center", va="bottom",
                  fontsize=6.1, fontweight="bold", color=BRICK)
    ax_b.axvline(2.5, color="#CBD5E1", ls="--", lw=0.85)
    ax_b.set_xticks(xd)
    ax_b.set_xticklabels(xlabs_d, fontsize=6.5, fontweight="bold")
    ax_b.set_ylim(0.0, 1.09)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_xlim(-0.55, len(scopes_d) - 0.45)
    ax_b.set_ylabel("20-type DMR F1 score", fontsize=7.2, fontweight="bold")
    ax_b.set_title("Beta–Binomial vs. MSE (Δ pp; −357 mCG FPs)", fontsize=7.9, fontweight="bold", pad=4)
    ax_b.tick_params(axis="y", labelsize=6.4)
    ax_b.legend(
        handles=[
            Patch(facecolor=BRICK, edgecolor="none", label="Full (BB)"),
            Patch(facecolor=ABL_MSE, edgecolor="none", label="MSE loss"),
        ],
        loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.9, framealpha=0.95,
    )

    pos_a = ax_a[0].get_position()
    pos_b = ax_b.get_position()
    fig.text(0.018, pos_a.y1 + 0.040, "a", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(0.042, pos_a.y1 + 0.040, "Core component ablation across all 6 views (macro mean, C ≥ 5)", fontsize=8.4, fontweight="bold", va="bottom")
    fig.text(pos_b.x0 - 0.042, pos_b.y1 + 0.040, "b", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(pos_b.x0 - 0.018, pos_b.y1 + 0.040, "Likelihood ablation: 20-type DMR F1 (5/5 wins)", fontsize=8.4, fontweight="bold", va="bottom")

    # Row 2: c (left 3 sub-axes) + d (right 2 sub-axes)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.65, 1.0], wspace=0.22)
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_bot[0], wspace=0.38)
    ax_c = [fig.add_subplot(gs_c[0, j]) for j in range(3)]
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[1], wspace=0.34)
    ax_d = [fig.add_subplot(gs_d[0, j]) for j in range(2)]

    sub_i = int_seed[(int_seed["dataset"] == "GSE140493") & (int_seed["label_level"] == "major21")]
    jit3 = np.array([-0.06, 0.0, 0.06])
    for ax, (col, ttl) in zip(ax_c, [("ARI", "ARI ↑"), ("NMI", "NMI ↑"), ("clisi", "cLISI ↑")]):
        style_ax(ax, "y")
        vf = sub_i[sub_i["variant"] == "full"].sort_values("model_seed")[col].to_numpy(float)
        va = sub_i[sub_i["variant"] == "no_cell_structure"].sort_values("model_seed")[col].to_numpy(float)
        mat = np.column_stack([vf, va])
        means = mat.mean(axis=0)
        vmin, vmax = mat.min(), mat.max()
        span = max(vmax - vmin, 1e-4)
        y_lo = max(0.0, vmin - 0.40 * span)
        y_hi = vmax + 0.38 * span

        for i, (bc, dc) in enumerate([(BRICK, "#8B2626"), (ABL_GATE, "#3E627F")]):
            ax.boxplot(
                [mat[:, i]], positions=[i], widths=0.42, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor=bc, edgecolor=dc, lw=0.82, alpha=0.42),
                medianprops=dict(color=dc, lw=1.3),
                whiskerprops=dict(color=dc, lw=0.82),
                capprops=dict(color=dc, lw=0.82),
                zorder=2,
            )
            ax.scatter(i + jit3, mat[:, i], s=16, facecolor=dc, edgecolor="white", lw=0.44, alpha=0.95, zorder=5)
            ax.text(i, y_lo + 0.05 * (y_hi - y_lo), f"{means[i]:.3f}", ha="center", va="bottom",
                    fontsize=5.8, fontweight="bold", color=BRICK if i == 0 else MUTED)

        p_val = float(ttest_rel(vf, va).pvalue)
        add_sig_bracket(ax, 0, 1, vmax + 0.08 * span, 0.06 * span, p_to_stars(p_val), fontsize=6.6)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Full", "w/o GCCA\n+ graph"], fontsize=6.4, fontweight="bold")
        ax.set_xlim(-0.55, 1.55)
        ax.set_title(ttl, fontsize=7.9, fontweight="bold", pad=4)
        ax.tick_params(axis="y", labelsize=6.4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    # Panel d1: Top-1 retrieval (zero-baseline bar + 3 seed dots)
    ax_d1, ax_d2 = ax_d
    style_ax(ax_d1, "y")
    rf = ret[ret["variant"] == "full"].sort_values("model_seed")["Top-1 retrieval"].to_numpy(float)
    ra = ret[ret["variant"] == "no_contrastive"].sort_values("model_seed")["Top-1 retrieval"].to_numpy(float)
    ax_d1.bar([0, 1], [rf.mean(), ra.mean()], width=0.52, color=[BRICK, ABL_GATE], alpha=0.84, zorder=2)
    ax_d1.scatter(0 + jit3, rf, s=16, facecolor="#8B2626", edgecolor="white", lw=0.45, zorder=5)
    ax_d1.scatter(1 + jit3, ra, s=16, facecolor="#3E627F", edgecolor="white", lw=0.45, zorder=5)
    ax_d1.text(0, 0.06, f"{rf.mean():.3f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="white", zorder=6)
    ax_d1.text(1, 0.06, f"{ra.mean():.3f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=INK, zorder=6)
    p_ret = float(ttest_rel(rf, ra).pvalue)
    add_sig_bracket(ax_d1, 0, 1, 1.05, 0.035, p_to_stars(p_ret), fontsize=6.8)
    ax_d1.set_ylim(0.0, 1.18)
    ax_d1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_d1.set_xticks([0, 1])
    ax_d1.set_xticklabels(["Full", "w/o\nInfoNCE"], fontsize=6.5, fontweight="bold")
    ax_d1.set_xlim(-0.55, 1.55)
    ax_d1.set_title("Top-1 retrieval ↑", fontsize=7.9, fontweight="bold", pad=4)
    ax_d1.tick_params(axis="y", labelsize=6.4)

    # Panel d2: mCH DMR recall (zero-baseline bar)
    style_ax(ax_d2, "y")
    rec_f = 100.0 * float(dmr[(dmr["variant"] == "full_reference") & (dmr["scope"] == "mCH")]["recall"].iloc[0])
    rec_n = 100.0 * float(dmr[(dmr["variant"] == "no_contrastive") & (dmr["scope"] == "mCH")]["recall"].iloc[0])
    ax_d2.bar([0, 1], [rec_f, rec_n], width=0.52, color=[BRICK, ABL_GATE], alpha=0.84, zorder=2)
    ax_d2.text(0, rec_f + 2.2, f"{rec_f:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=BRICK)
    ax_d2.text(1, rec_n + 2.2, f"{rec_n:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
    ax_d2.set_ylim(0, 100)
    ax_d2.set_yticks([0, 25, 50, 75, 100])
    ax_d2.set_xticks([0, 1])
    ax_d2.set_xticklabels(["Full", "w/o\nInfoNCE"], fontsize=6.5, fontweight="bold")
    ax_d2.set_xlim(-0.55, 1.55)
    ax_d2.set_title("mCH DMR recall ↑ (%)", fontsize=7.9, fontweight="bold", pad=4)
    ax_d2.tick_params(axis="y", labelsize=6.4)

    pos_c = ax_c[0].get_position()
    pos_d = ax_d1.get_position()
    fig.text(0.018, pos_c.y1 + 0.040, "c", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(0.042, pos_c.y1 + 0.040, "GCCA + cell-graph ablation (3 paired seeds, 21 cortical classes)", fontsize=8.4, fontweight="bold", va="bottom")
    fig.text(pos_d.x0 - 0.042, pos_d.y1 + 0.040, "d", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(pos_d.x0 - 0.018, pos_d.y1 + 0.040, "Paired InfoNCE contrastive ablation", fontsize=8.4, fontweight="bold", va="bottom")

    save_all(fig, OUT_SUP / "FigS9_extended_ablations")


# ─────────────────────────────────────────────────────────────────────────────
# FigS10: Clean 2-row Nature Methods layout
#   Row 1 (a): RNA HVG sensitivity on GSE140493 (scMeReg-Full only: MAE, RMSE, Pearson r)
#   Row 2 (b, c): Strictly same-task (Unseen-cell prediction) runtime scaling & accuracy-runtime trade-off
# ─────────────────────────────────────────────────────────────────────────────
def render_figS10():
    hvg = pd.read_csv(ROOT / "unseeded_cell_predict/data/source_data/FigS11_HVG_sensitivity.csv")
    rt = pd.read_csv(TABLES / "RUNTIME_AND_MEMORY_BENCHMARK_FINAL.csv")

    fig = plt.figure(figsize=(10.2, 6.85))
    fig.text(0.055, 0.978, "RNA HVG sensitivity and unseen-cell prediction runtime benchmark",
             fontsize=11.0, fontweight="bold", va="top")
    fig.text(0.055, 0.941, "a, 5-fold unseen-cell mCG accuracy across 500–8,000 RNA HVGs (GSE140493, C ≥ 5); b, same-task unseen-cell wall-clock runtime across all 3 cohorts (mean ± SD, 5 folds)",
             fontsize=7.2, color=MUTED, va="top")

    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 0.98], hspace=0.50,
                              left=0.068, right=0.985, top=0.830, bottom=0.088)

    # Row 1: a (GSE140493 scMeReg-Full RNA HVG sensitivity across MAE, RMSE, Pearson r — no baselines)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.30)
    ax_a = [fig.add_subplot(gs_a[0, j]) for j in range(3)]

    hvgs = [500, 1000, 2000, 4000, 6000, 8000]
    hvg_lbls = ["500", "1,000", "2,000", "4,000", "6,000", "8,000"]
    sub_sc = hvg[hvg["method"] == "scMeReg-Full"].set_index("rna_n_hvg").reindex(hvgs)
    jit5 = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])
    dot_c = "#8B2626"

    for ax, (mkey, ttl) in zip(ax_a, [("mae", "MAE ↓"), ("rmse", "RMSE ↓"), ("pearson", "Pearson r ↑")]):
        style_ax(ax, "y")
        fold_cols = [f"{mkey}_fold_{k}" for k in range(1, 6)]
        mat = sub_sc[fold_cols].to_numpy(float)
        means_m = mat.mean(axis=1)
        vmin, vmax = mat.min(), mat.max()
        span = max(vmax - vmin, 1e-4)
        y_lo = vmin - 0.34 * span
        y_hi = vmax + 0.18 * span

        xs = np.arange(len(hvgs))
        ax.plot(xs, means_m, color=BRICK, lw=1.35, ls="-", alpha=0.72, zorder=2)
        for xi in xs:
            vals = mat[xi]
            ax.boxplot(
                [vals], positions=[xi], widths=0.46, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor=BRICK, edgecolor=dot_c, lw=0.82, alpha=0.38),
                medianprops=dict(color=dot_c, lw=1.3),
                whiskerprops=dict(color=dot_c, lw=0.80),
                capprops=dict(color=dot_c, lw=0.80),
                zorder=3,
            )
            ax.scatter(xi + jit5, vals, s=13.5, facecolor=dot_c, edgecolor="white", lw=0.42, alpha=0.95, zorder=5)
            ax.text(
                xi, y_lo + 0.045 * (y_hi - y_lo), f"{means_m[xi]:.3f}",
                ha="center", va="bottom", fontsize=5.5,
                fontweight="bold" if xi == len(hvgs) - 1 else "normal",
                color=BRICK if xi == len(hvgs) - 1 else MUTED, zorder=6,
            )

        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(xs)
        ax.set_xticklabels(hvg_lbls, fontsize=6.4)
        ax.set_xlabel("Number of RNA HVGs", fontsize=7.0)
        ax.set_xlim(-0.55, len(hvgs) - 0.45)
        ax.set_title(ttl, fontsize=8.0, fontweight="bold", pad=4)
        ax.tick_params(axis="y", labelsize=6.4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    pos_a = ax_a[0].get_position()
    fig.text(0.018, pos_a.y1 + 0.036, "a", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(0.042, pos_a.y1 + 0.036, "Human brain (GSE140493) scMeReg-Full RNA HVG sensitivity (500–8,000 HVGs)", fontsize=8.4, fontweight="bold", va="bottom")

    # Row 2: b (Clean full-width grouped bar chart across all 3 cohorts x 3 deep generative models, Unseen-cell ONLY)
    ax_b = fig.add_subplot(outer[1])
    style_ax(ax_b, "y")

    cohorts = ["MouseEmbryo", "PBMC", "GSE140493"]
    cohort_lbls = ["Mouse embryo\n(690 cells · 3 views)", "PBMC WTJW969\n(2,196 cells · 3 views)", "Human brain GSE140493\n(4,357 nuclei · 6 views)"]
    bar_specs = [
        ("scMeReg-Full",       BRICK, "scMeReg-Full (1× A100, 1.1 GB VRAM)", -0.25),
        ("scBOND (official)",  STEEL, "scBOND (1× A100, 1.3 GB VRAM)",        0.00),
        ("scVAEIT (official)", SLATE, "scVAEIT (CPU, 16 threads)",           +0.25),
    ]
    xb = np.arange(len(cohorts))
    bw = 0.22

    for meth, col, lbl, off in bar_specs:
        ys, es = [], []
        for ds in cohorts:
            row = rt[(rt["task"] == "Fig4_unseen_cell") & (rt["method"] == meth) & (rt["dataset"] == ds)]
            ys.append(float(row["mean_min"].iloc[0]))
            es.append(float(row["std_sec"].iloc[0]) / 60.0)
        ys, es = np.array(ys), np.array(es)
        ax_b.bar(
            xb + off, ys, yerr=es, width=bw, color=col, edgecolor=INK, lw=0.5, alpha=0.88,
            capsize=2.6, error_kw=dict(ecolor=INK, lw=0.85), label=lbl, zorder=3,
        )
        for xi, yv, ev in zip(xb + off, ys, es):
            ax_b.text(
                xi, yv + ev + 0.9, f"{yv:.1f} min", ha="center", va="bottom",
                fontsize=6.5, fontweight="bold" if col == BRICK else "normal",
                color=BRICK if col == BRICK else MUTED,
            )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cohort_lbls, fontsize=7.0, fontweight="bold")
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(0, 44.5)
    ax_b.set_yticks([0, 10, 20, 30, 40])
    ax_b.set_ylabel("Wall-clock runtime per fold (min)", fontsize=7.3, fontweight="bold")
    ax_b.tick_params(axis="y", labelsize=6.6)
    ax_b.legend(
        loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=6.6,
        framealpha=0.95, handlelength=1.4, labelspacing=0.30, borderpad=0.38,
    )

    pos_b = ax_b.get_position()
    fig.text(0.018, pos_b.y1 + 0.036, "b", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(0.042, pos_b.y1 + 0.036, "Unseen-cell prediction wall-clock runtime and peak GPU VRAM across all 3 cohorts", fontsize=8.4, fontweight="bold", va="bottom")

    save_all(fig, OUT_SUP / "FigS10_sensitivity_and_runtime")


if __name__ == "__main__":
    render_figS9()
    render_figS10()
    print("CONSOLIDATED FIG 7 SUPPLEMENTS (FigS9 & FigS10) RENDERED SUCCESSFULLY.")
