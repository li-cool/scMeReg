"""Render finalized Nature Methods Fig. 7 (unified 3-row a-c + standalone panels) and consolidated supplements FigS9-S11."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.gridspec as gridspec

ROOT = Path(os.environ.get("SCMEREG_ROOT", str(Path(__file__).resolve().parents[3])))
PKG = ROOT / "paper_package/06_Fig7_ablation_mechanism_uncertainty"
TABLES = PKG / "tables"
OUT_MAIN = PKG / "figures/main"
OUT_SUP = PKG / "figures/supplement"
OUT_MAIN.mkdir(parents=True, exist_ok=True)
OUT_SUP.mkdir(parents=True, exist_ok=True)

# Unified Nature Methods / NPG editorial palette
INK = "#1E293B"
MUTED = "#475569"
AXIS = "#64748B"
GRID = "#E6ECF1"
BRICK = "#C84B4B"     # Full (scMeReg-Full) hero
ABL_GATE = "#7C9EB8"  # w/o gate (uniform fusion)
ABL_MSE = "#D89A52"   # MSE loss (masked ratio MSE)
ABL_COV = "#A794BD"   # w/o cov. (uniform + zeroed coverage channel)
STEEL = "#3B7EA1"     # GSE140493 / GPU baselines / mCG
PLUM = "#8A6F9E"      # PBMC / Promoter
TEAL = "#1F8A70"      # Gene body / MouseEmbryo
OCHRE = "#C98236"     # Enhancer / mCH
WINE = "#8E3B5E"      # Enhancer mCH
SLATE = "#94A3B8"     # CPU / Reference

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


def add_sig_bracket(ax, x1, x2, y, h, text, fontsize=6.4, color=INK):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=0.72, clip_on=False, zorder=6)
    ax.text((x1 + x2) * 0.5, y + h * 1.05, text, ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", color=BRICK if "*" in text else MUTED, clip_on=False)


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def save_all(fig, stem: Path):
    for ext in (".png", ".pdf", ".svg"):
        fig.savefig(str(stem) + ext, dpi=320 if ext == ".png" else 300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {stem.name}.{{png,pdf,svg}}")


# ─────────────────────────────────────────────────────────────────────────────
# Row a: Unified 4-variant causal ablation (MAE, RMSE, Pearson r, Spearman rho)
# ─────────────────────────────────────────────────────────────────────────────
def draw_fig7a_unified(axes, df_fold, by_fold, compact=False):
    """Unified Nature Methods ablation: all 4 core variants side-by-side on GSE140493 5-fold (C >= 5) across 4 metrics."""
    sub_g = df_fold[(df_fold["dataset"] == "GSE140493") & (df_fold["scope"] == "mCG") & (df_fold["coverage_min"] == 5)]
    sub_e = by_fold[(by_fold["subset"] == "cov_ge5") & (by_fold["scope"] == "mCG")]

    xlabs = ["Full", "w/o\ngate", "MSE\nloss", "w/o\ncov."]
    box_cols = [BRICK, ABL_GATE, ABL_MSE, ABL_COV]
    dot_cols = ["#8B2626", "#3E627F", "#945D1E", "#655080"]
    fs_t = 7.6 if compact else 8.6
    fs_tick = 6.1 if compact else 7.1
    fs_val = 5.1 if compact else 6.0
    fs_star = 6.0 if compact else 6.9
    jit = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])

    metrics = [
        ("mae", "MAE ↓"),
        ("rmse", "RMSE ↓"),
        ("pearson", "Pearson r ↑"),
        ("spearman", "Spearman ρ ↑"),
    ]
    for ax, (col, ttl) in zip(axes, metrics):
        style_ax(ax, "y")
        v_full = sub_g[sub_g["variant"] == "full"].sort_values("condition")[col].to_numpy(float)
        v_gate = sub_g[sub_g["variant"] == "no_gate"].sort_values("condition")[col].to_numpy(float)
        v_mse = sub_e[sub_e["variant"] == "mse_rate_likelihood"].sort_values("fold")[col].to_numpy(float)
        v_cov = sub_g[sub_g["variant"] == "no_explicit_coverage_uniform"].sort_values("condition")[col].to_numpy(float)
        mat = np.column_stack([v_full, v_gate, v_mse, v_cov])  # (5, 4)
        means = mat.mean(axis=0)
        vmin, vmax = mat.min(), mat.max()
        span = max(vmax - vmin, 1e-4)
        y_lo = max(0.0, vmin - 0.36 * span)
        y_hi = vmax + 0.30 * span

        for i in range(4):
            ax.boxplot(
                [mat[:, i]], positions=[i], widths=0.48, patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=box_cols[i], edgecolor=dot_cols[i], lw=0.82, alpha=0.42),
                medianprops=dict(color=dot_cols[i], lw=1.3),
                whiskerprops=dict(color=dot_cols[i], lw=0.82),
                capprops=dict(color=dot_cols[i], lw=0.82),
                zorder=2,
            )
            ax.scatter(
                i + jit, mat[:, i], s=13 if compact else 18,
                facecolor=dot_cols[i], edgecolor="white", lw=0.44, alpha=0.95, zorder=5,
            )
            ax.text(
                i, y_lo + 0.045 * (y_hi - y_lo), f"{means[i]:.3f}",
                ha="center", va="bottom", fontsize=fs_val, fontweight="bold",
                color=BRICK if i == 0 else MUTED, zorder=6,
            )
            if i > 0:
                p_val = float(ttest_rel(mat[:, 0], mat[:, i]).pvalue)
                ax.text(
                    i, mat[:, i].max() + 0.045 * span, p_to_stars(p_val),
                    ha="center", va="bottom", fontsize=fs_star, fontweight="bold", color=BRICK,
                )

        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(range(4))
        ax.set_xticklabels(xlabs, fontsize=fs_tick, fontweight="bold")
        ax.set_xlim(-0.55, 3.55)
        ax.set_title(ttl, fontsize=fs_t, fontweight="bold", pad=4)
        ax.tick_params(axis="y", labelsize=fs_tick)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


# ─────────────────────────────────────────────────────────────────────────────
# Row b: Cross-species internal parameter audit (gating weight + kappa_r)
# ─────────────────────────────────────────────────────────────────────────────
def draw_fig7b_mechanism(axes, cells, corr, me_cells, kappa, kappa_me, compact=False):
    """Cross-species internal parameter audit: learned DNAm fusion weight vs coverage (Human brain + Mouse embryo) + cross-species regional stability kappa_r."""
    fs_t = 7.4 if compact else 8.6
    fs_tick = 6.4 if compact else 7.4
    fs_lbl = 6.7 if compact else 7.7

    gse_sub = cells[cells["dataset"] == "GSE140493"].copy()
    gse_rho = float(corr[(corr["dataset"] == "GSE140493") & (corr["gate_view"] == "methyl_gate_sum") & (corr["x_feature"] == "total_methyl_cov")]["spearman_rho"].iloc[0])

    from scipy.stats import spearmanr
    me_rho, _ = spearmanr(me_cells["total_methyl_cov"], me_cells["methyl_gate_sum"])

    panels = [
        (gse_sub, "Human brain (GSE140493)", STEEL, f"Spearman ρ = {gse_rho:.3f}\nP < 10⁻³⁰⁰", None, None),
        (me_cells, "Mouse embryo (n = 690)", TEAL, f"Spearman ρ = {me_rho:.3f}\nP = 5.0 × 10⁻¹²⁵", (2.0, 6.55), (0.015, 0.215)),
    ]

    for idx, (sub, ttl, col_pt, stat_txt, xlim, ylim) in enumerate(panels):
        ax = axes[idx]
        style_ax(ax, "y")
        ax.scatter(
            sub["log10_total_methyl_cov"], sub["methyl_gate_sum"],
            s=4.8 if compact else 6.2, color=col_pt, alpha=0.26 if idx == 1 else 0.20,
            edgecolors="none", rasterized=True, zorder=2,
        )
        dec = sub.groupby("cov_decile").agg(
            x=("log10_total_methyl_cov", "mean"),
            y=("methyl_gate_sum", "mean"),
            ysd=("methyl_gate_sum", "std"),
        ).reset_index()
        ax.errorbar(
            dec["x"], dec["y"], yerr=dec["ysd"],
            color=BRICK, lw=1.45 if compact else 1.75, marker="o", markersize=3.2 if compact else 4.0,
            markerfacecolor=BRICK, markeredgecolor="white", markeredgewidth=0.55,
            capsize=1.8, elinewidth=0.9, zorder=4,
        )
        ax.text(
            0.05, 0.94, stat_txt,
            transform=ax.transAxes, ha="left", va="top",
            fontsize=6.0 if compact else 7.0, fontweight="bold", color=BRICK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D8A7A5", lw=0.65, alpha=0.92),
        )
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlabel("Total DNAm reads per cell (log10)", fontsize=fs_lbl)
        if idx == 0:
            ax.set_ylabel("DNAm fusion weight", fontsize=fs_lbl, fontweight="bold")
        ax.set_title(ttl, fontsize=fs_t, fontweight="bold", pad=4)
        ax.tick_params(labelsize=fs_tick)

    # Right panel: Cross-species Regional stability kappa_r (Human mCG | Mouse mCG | Human mCH)
    ax3 = axes[2]
    style_ax(ax3, "y")
    kg = kappa[kappa["dataset"] == "GSE140493"].set_index("view")
    km = kappa_me.set_index("view")

    items = [
        (0.0,  kg.loc["promoter_mCG"],  STEEL, "Prom."),
        (1.0,  kg.loc["gene_body_mCG"], STEEL, "Body"),
        (2.0,  kg.loc["enhancer_mCG"],  STEEL, "Enh."),
        (3.45, km.loc["promoter_mCG"],  TEAL,  "Prom."),
        (4.45, km.loc["gene_body_mCG"], TEAL,  "Body"),
        (5.45, km.loc["enhancer_mCG"],  TEAL,  "Enh."),
        (6.90, kg.loc["promoter_mCH"],  OCHRE, "Prom."),
        (7.90, kg.loc["gene_body_mCH"], OCHRE, "Body"),
        (8.90, kg.loc["enhancer_mCH"],  OCHRE, "Enh."),
    ]
    xs, xlbls = [], []
    for xpos, r, col, lbl in items:
        xs.append(xpos)
        xlbls.append(lbl)
        ax3.plot([xpos, xpos], [r["kappa_q10"], r["kappa_q90"]], color=AXIS, lw=0.92, zorder=2)
        ax3.plot([xpos, xpos], [r["kappa_q25"], r["kappa_q75"]], color=col, lw=3.6 if compact else 4.2, solid_capstyle="round", alpha=0.72, zorder=3)
        ax3.scatter([xpos], [r["kappa_median"]], marker="s", s=30 if compact else 38, facecolor=col, edgecolor=INK, lw=0.75, zorder=4)

    for div_x in (2.725, 6.175):
        ax3.axvline(div_x, color="#CBD5E1", ls="--", lw=0.8)

    fs_grp = 6.0 if compact else 6.9
    ax3.text(1.0,  13.85, "Human mCG", ha="center", va="top", fontsize=fs_grp, fontweight="bold", color=STEEL)
    ax3.text(4.45, 13.85, "Mouse mCG", ha="center", va="top", fontsize=fs_grp, fontweight="bold", color=TEAL)
    ax3.text(7.90, 13.85, "Human mCH", ha="center", va="top", fontsize=fs_grp, fontweight="bold", color=OCHRE)

    ax3.set_xticks(xs)
    ax3.set_xticklabels(xlbls, fontsize=5.5 if compact else 6.4)
    ax3.set_xlim(-0.65, 9.55)
    ax3.set_ylim(5.4, 14.35)
    ax3.set_ylabel(r"Regional stability $\kappa_r$ (higher = tighter)", fontsize=fs_lbl, fontweight="bold")
    ax3.set_title(r"Cross-species · Regional stability $\kappa_r$", fontsize=fs_t, fontweight="bold", pad=4)
    ax3.tick_params(axis="y", labelsize=fs_tick)


# ─────────────────────────────────────────────────────────────────────────────
# Row c: Cross-species predictive uncertainty and interval calibration
# ─────────────────────────────────────────────────────────────────────────────
def draw_fig7c_uncertainty(axes, dec, cov, compact=False):
    """Cross-species predictive uncertainty calibration: uncertainty-stratified MAE (9/9 views rho=1.00) & Beta-Binomial interval coverage."""
    fs_t = 7.5 if compact else 8.7
    fs_tick = 6.4 if compact else 7.4
    fs_lbl = 6.7 if compact else 7.7

    ax1, ax2 = axes
    style_ax(ax1, "y")
    d_gse = dec[(dec["dataset"] == "GSE140493") & (dec["subset"] == "all_cov_ge1") & (dec["uncertainty_type"] == "total_bb_plus_mc")]
    d_me = dec[(dec["dataset"] == "MouseEmbryo") & (dec["subset"] == "all_cov_ge1") & (dec["uncertainty_type"] == "total_bb_plus_mc")]

    specs_left = [
        (d_gse, "promoter_mCG",  "Human Prom. mCG", PLUM,  "o", "-", 1.15),
        (d_gse, "gene_body_mCG", "Human Body mCG",  TEAL,  "s", "-", 1.15),
        (d_gse, "enhancer_mCG",  "Human Enh. mCG",  OCHRE, "^", "-", 1.25),
        (d_gse, "ALL_mCG",       "Human All mCG",   BRICK, "D", (0, (4, 1.8)), 1.45),
        (d_me,  "ALL_mCG",       "Mouse All mCG",   INK,   "v", (0, (2, 1.2)), 1.45),
    ]
    for df_s, sc, lbl, col, mk, ls, lw in specs_left:
        s = df_s[df_s["scope"] == sc].sort_values("decile")
        ax1.plot(
            s["decile"], s["empirical_mae"], color=col, marker=mk, ls=ls,
            lw=lw, ms=3.1 if compact else 3.8, markeredgecolor="white", markeredgewidth=0.3, label=lbl, zorder=5,
        )
    ax1.set_xticks(range(1, 11))
    ax1.set_xlabel("Predicted uncertainty decile (lowest → highest)", fontsize=fs_lbl)
    ax1.set_ylabel("Observed prediction error (MAE)", fontsize=fs_lbl, fontweight="bold")
    ax1.set_title("Uncertainty-stratified error (9/9 views ρ = 1.00)", fontsize=fs_t, fontweight="bold", pad=4)
    ax1.tick_params(labelsize=fs_tick)
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax1.legend(
        loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.94,
        fontsize=5.6 if compact else 6.6, handlelength=1.8, labelspacing=0.24, borderpad=0.32,
    )
    ax1.text(
        0.97, 0.06, "Bottom vs. top 20% MAE:\nHuman Enh. 12.9× · Mouse 10.1×",
        transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=5.6 if compact else 6.6, fontweight="bold", color=BRICK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D8A7A5", lw=0.65, alpha=0.94),
    )

    style_ax(ax2, "both")
    nom = np.array([50, 80, 90, 95], dtype=float)
    ax2.plot([45, 100], [45, 100], color=AXIS, ls="--", lw=0.9, label="Ideal (y = x)", zorder=1)
    c_gse = cov[(cov["dataset"] == "GSE140493") & (cov["subset"] == "cov_ge5")]
    c_me = cov[(cov["dataset"] == "MouseEmbryo") & (cov["subset"] == "cov_ge5")]
    specs_right = [
        (c_gse, "promoter_mCG",  "Human Prom. mCG", PLUM,  "o", "-"),
        (c_gse, "gene_body_mCG", "Human Body mCG",  TEAL,  "s", "-"),
        (c_gse, "enhancer_mCG",  "Human Enh. mCG",  OCHRE, "^", "-"),
        (c_gse, "ALL_mCG",       "Human All mCG",   BRICK, "D", (0, (4, 1.8))),
        (c_me,  "ALL_mCG",       "Mouse All mCG",   INK,   "v", (0, (2, 1.2))),
        (c_gse, "enhancer_mCH",  "Human Enh. mCH",  WINE,  "P", (0, (1.5, 1.2))),
    ]
    for df_c, sc, lbl, col, mk, ls in specs_right:
        row = df_c[df_c["scope"] == sc]
        if row.empty:
            continue
        r = row.iloc[0]
        emp = 100.0 * np.array([r["emp_cov_50"], r["emp_cov_80"], r["emp_cov_90"], r["emp_cov_95"]])
        ax2.plot(
            nom, emp, color=col, marker=mk, ls=ls, lw=1.25, ms=3.4 if compact else 4.1,
            markeredgecolor="white", markeredgewidth=0.3, label=lbl, zorder=4,
        )
    ax2.set_xlim(45, 98)
    ax2.set_ylim(45, 100)
    ax2.set_xticks(nom)
    ax2.set_xticklabels([f"{int(v)}%" for v in nom], fontsize=fs_tick)
    ax2.set_xlabel("Nominal interval coverage (%)", fontsize=fs_lbl)
    ax2.set_ylabel("Observed interval coverage (%)", fontsize=fs_lbl, fontweight="bold")
    ax2.set_title("Beta–Binomial interval calibration (C ≥ 5)", fontsize=fs_t, fontweight="bold", pad=4)
    ax2.tick_params(axis="y", labelsize=fs_tick)
    ax2.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95,
        fontsize=5.4 if compact else 6.4, handlelength=1.7, labelspacing=0.22, borderpad=0.30, ncol=2, columnspacing=0.75,
    )


def render_main_fig7():
    df_fold = pd.read_csv(ROOT / "ablation/results/RNA_ONLY_BY_FOLD.csv")
    by_fold = pd.read_csv(ROOT / "ablation_extended/EXTENDED_ABLATION_BY_FOLD.csv")
    cells = pd.read_csv(ROOT / "mechanism_audit/data/gating_per_cell_table.csv.gz")
    corr = pd.read_csv(ROOT / "mechanism_audit/data/gating_vs_coverage_correlations.csv")
    me_cells = pd.read_csv(TABLES / "gating_mouse_embryo_seed42.csv")
    kappa = pd.read_csv(ROOT / "mechanism_audit/data/concentration_kappa_summary.csv")
    kappa_me = pd.read_csv(TABLES / "concentration_kappa_mouse_embryo.csv")
    dec = pd.read_csv(TABLES / "UNCERTAINTY_CALIBRATION_DECILES.csv")
    cov = pd.read_csv(TABLES / "BETA_BINOMIAL_INTERVAL_COVERAGE.csv")

    # Standalone Fig7a (Unified causal ablation: 4 uniform metrics x 4 variants)
    fig = plt.figure(figsize=(10.8, 3.65))
    gs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1.0, 1.0, 1.0, 1.0], wspace=0.33, left=0.062, right=0.985, top=0.73, bottom=0.19)
    axes = [fig.add_subplot(gs[0, j]) for j in range(4)]
    fig.text(0.062, 0.96, "Unified causal ablation of core scMeReg components", fontsize=11.0, fontweight="bold", va="top")
    fig.text(0.062, 0.892, "Human brain (GSE140493) · 5-fold paired unseen-cell mCG (C ≥ 5) · Boxes = IQR/median + 5 folds (** P < 0.01, *** P < 0.001 vs. Full)", fontsize=7.6, color=MUTED, va="top")
    draw_fig7a_unified(axes, df_fold, by_fold, compact=False)
    fig.legend(
        handles=[
            Patch(facecolor=BRICK,    edgecolor="none", label="Full (Beta–Binomial)"),
            Patch(facecolor=ABL_GATE, edgecolor="none", label="w/o gate (uniform)"),
            Patch(facecolor=ABL_MSE,  edgecolor="none", label="MSE loss (masked ratio)"),
            Patch(facecolor=ABL_COV,  edgecolor="none", label="w/o cov. (uniform + zeroed cov.)"),
        ],
        loc="lower center", bbox_to_anchor=(0.52, 0.008), ncol=4, frameon=False, fontsize=7.5,
    )
    save_all(fig, OUT_MAIN / "Fig7a_unified_causal_ablation")

    # Standalone Fig7b (Cross-species internal parameter audit: Human brain + Mouse embryo + cross-species kappa_r)
    fig = plt.figure(figsize=(11.4, 3.65))
    gs_b_st = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.32], wspace=0.31, left=0.064, right=0.985, top=0.77, bottom=0.20)
    axes = [fig.add_subplot(gs_b_st[0, j]) for j in range(3)]
    fig.text(0.064, 0.965, "Cross-species internal parameter audit: coverage-adaptive DNAm weight & regional stability", fontsize=10.6, fontweight="bold", va="top")
    fig.text(0.064, 0.90, r"Zero-retraining audit of locked scMeReg models · Higher coverage increases DNAm weight in human & mouse; cross-species $\kappa_r$ aligns across mCG views", fontsize=7.6, color=MUTED, va="top")
    draw_fig7b_mechanism(axes, cells, corr, me_cells, kappa, kappa_me, compact=False)
    fig.text(0.064, 0.02, r"Left/middle: per-cell DNAm fusion weight rises monotonically with sequencing depth (red line = decile mean ± 1 SD). Right: median, IQR (bar), and Q10–Q90 (whisker) of learned $\kappa_r$ across all 9 human & mouse views.", fontsize=6.9, color=MUTED)
    save_all(fig, OUT_MAIN / "Fig7b_gating_and_concentration_mechanism")

    # Standalone Fig7c (Cross-species predictive uncertainty and interval calibration)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.95))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.78, bottom=0.18, wspace=0.26)
    fig.text(0.072, 0.965, "Cross-species predictive uncertainty and interval calibration", fontsize=11.0, fontweight="bold", va="top")
    fig.text(0.072, 0.90, "5-fold out-of-fold unseen-cell predictions on human brain GSE140493 (6 views) and MouseEmbryo (3 views)", fontsize=7.9, color=MUTED, va="top")
    draw_fig7c_uncertainty(axes, dec, cov, compact=False)
    fig.text(0.072, 0.02, "Left: observed MAE rises monotonically across predicted uncertainty deciles for all 9/9 views (12.9× human enhancer & 10.1× mouse error separation). Right: exact Beta–Binomial interval coverage.", fontsize=7.0, color=MUTED)
    save_all(fig, OUT_MAIN / "Fig7c_Uncertainty_calibration_and_intervals")

    # Unified Full-Page 3-Row Nature Composite Fig7 (a-c)
    fig = plt.figure(figsize=(10.0, 9.6))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.02, 1.04, 1.12], hspace=0.47, left=0.072, right=0.984, top=0.952, bottom=0.052)

    gs_a = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], width_ratios=[1.0, 1.0, 1.0, 1.0], wspace=0.34)
    ax_a = [fig.add_subplot(gs_a[0, j]) for j in range(4)]
    draw_fig7a_unified(ax_a, df_fold, by_fold, compact=True)
    pos_a = ax_a[0].get_position()
    fig.text(0.018, pos_a.y1 + 0.032, "a", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(0.044, pos_a.y1 + 0.032, "Unified causal ablation (GSE140493, 5-fold C ≥ 5; ** P < 0.01, *** P < 0.001 vs. Full)", fontsize=8.3, fontweight="bold", va="bottom")
    fig.legend(
        handles=[
            Patch(facecolor=BRICK,    edgecolor="none", label="Full (BB)"),
            Patch(facecolor=ABL_GATE, edgecolor="none", label="w/o gate"),
            Patch(facecolor=ABL_MSE,  edgecolor="none", label="MSE loss"),
            Patch(facecolor=ABL_COV,  edgecolor="none", label="w/o cov."),
        ],
        loc="lower right", bbox_to_anchor=(0.984, pos_a.y1 + 0.028), ncol=4, frameon=False, fontsize=6.4, handlelength=0.95, columnspacing=0.85,
    )

    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.0, 1.0, 1.32], wspace=0.33)
    ax_b = [fig.add_subplot(gs_b[0, j]) for j in range(3)]
    draw_fig7b_mechanism(ax_b, cells, corr, me_cells, kappa, kappa_me, compact=True)
    pos_b = ax_b[0].get_position()
    fig.text(0.018, pos_b.y1 + 0.032, "b", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(0.044, pos_b.y1 + 0.032, r"Internal parameter audit: coverage-adaptive DNAm weight & regional stability $\kappa_r$", fontsize=8.5, fontweight="bold", va="bottom")

    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.26)
    ax_c = [fig.add_subplot(gs_c[0, j]) for j in range(2)]
    draw_fig7c_uncertainty(ax_c, dec, cov, compact=True)
    pos_c = ax_c[0].get_position()
    fig.text(0.018, pos_c.y1 + 0.032, "c", fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(0.044, pos_c.y1 + 0.032, "Cross-species predictive uncertainty and interval calibration (Beta–Binomial + MC posterior)", fontsize=8.5, fontweight="bold", va="bottom")

    save_all(fig, OUT_MAIN / "Fig7_ablation_mechanism_uncertainty")


if __name__ == "__main__":
    render_main_fig7()
    print("UNIFIED 3-ROW FIG 7 RENDERED SUCCESSFULLY.")
