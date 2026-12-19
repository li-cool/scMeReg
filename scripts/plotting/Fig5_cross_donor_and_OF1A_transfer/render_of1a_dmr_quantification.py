"""Summarize and plot the cell-class contrasts underlying Fig. 5c."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from scipy.stats import linregress

from prepare_fig5_mcg_data import ALL_CONTRAST_FILE, CLASSES, DMR_DELTA, MODULE, VIEWS
from pub_style import apply_pub_rcparams, luminance_text_color, save_pub_fig


REGIONS = ("Promoter", "Gene body", "Enhancer")
STEM = "OF1A_mCG_DMR_contrast_agreement"
SUMMARY_FILE = "OF1A_MCG_DMR_CONTRAST_SUMMARY.csv"
SCATTER_SUMMARY_FILE = "OF1A_MCG_DMR_SCATTER_SUMMARY.csv"
INK = "#121b2c"
NEGATIVE = "#214b85"
POSITIVE = "#c83c3b"
BACKGROUND = "#b4becb"


def summarize(contrasts):
    rows = []
    for view in VIEWS:
        for cell_class in CLASSES:
            block = contrasts.loc[(contrasts.view == view) & (contrasts.cell_class == cell_class)]
            rows.append({"view": view, "cell_class": cell_class, **recovery_metrics(block)})
    rows.append({"view": "all_regions", "cell_class": "all_classes", **recovery_metrics(contrasts)})
    return pd.DataFrame(rows)


def recovery_metrics(block):
    measured_count = int(block.measured_dmr.sum())
    predicted_count = int(block.predicted_dmr.sum())
    overlap = int(block.concordant_dmr.sum())
    return {
        "n_evaluable_contrasts": len(block),
        "measured_dmr_count": measured_count,
        "predicted_dmr_count": predicted_count,
        "concordant_dmr_count": overlap,
        "recall": overlap / measured_count if measured_count else np.nan,
        "precision": overlap / predicted_count if predicted_count else np.nan,
        "f1": 2 * overlap / (measured_count + predicted_count) if measured_count + predicted_count else np.nan,
    }


def summarize_scatter(contrasts):
    rows = []
    for view in VIEWS:
        block = contrasts.loc[contrasts.view.eq(view)]
        called = block.loc[block.measured_dmr]
        observed = called.measured_delta_mcg
        predicted = called.predicted_delta_mcg
        fit = linregress(observed, predicted)
        rows.append({
            "view": view,
            **recovery_metrics(block),
            "slope": fit.slope,
            "intercept": fit.intercept,
            "delta_mcg_pearson_r": fit.rvalue,
        })
    return pd.DataFrame(rows)


def plot_grouped_heatmap(fig, subfigure, summary):
    grid = subfigure.subgridspec(2, 2, width_ratios=(1, .019), hspace=.25, wspace=.022)
    panels = (
        ("recall", "Concordant DMR recall"),
        ("f1", "Concordant DMR F1"),
    )
    columns = pd.MultiIndex.from_tuples(
        [(cell_class, view) for cell_class in CLASSES for view in VIEWS] + [("all_classes", "all_regions")]
    )
    ordered = summary.set_index(["cell_class", "view"]).reindex(columns)
    cmap = LinearSegmentedColormap.from_list(
        "nature_sapphire",
        ["#F7FAFC", "#D8E8F5", "#86B6DC", "#2B74B5", "#084594"],
    )
    cmap.set_bad("#e7e9ec")
    for row, (field, title) in enumerate(panels):
        ax = fig.add_subplot(grid[row, 0])
        values = ordered[field].to_numpy()
        mesh = ax.pcolormesh(values[None, :], cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=.9)
        ax.set_ylim(0, 1)
        ax.set_yticks([.5], [title], weight="bold")
        ax.set_xticks(np.arange(len(columns)) + .5,
                      [*list(REGIONS) * len(CLASSES), "Overall"] if row == len(panels) - 1 else [""] * len(columns))
        ax.tick_params(length=0, pad=5, labelsize=8.8)
        for boundary in (3, 6, 9):
            ax.axvline(boundary, color=INK, linewidth=1.3)
        for spine in ax.spines.values():
            spine.set(visible=True, color=INK, linewidth=1)
        if row == 0:
            for i, cell_class in enumerate(CLASSES):
                start = 3 * i
                ax.plot([start + .08, start + 2.92], [1.22, 1.22], color="#1d659d", lw=2, clip_on=False)
                ax.text(start + 1.5, 1.41, cell_class, ha="center", va="bottom", fontsize=10, weight="bold")
            ax.plot([9.08, 9.92], [1.22, 1.22], color=INK, lw=2, clip_on=False)
            ax.text(9.5, 1.41, "Pooled", ha="center", va="bottom", fontsize=10, weight="bold")
        for col, value in enumerate(values):
            label = f"{value:.2f}" if np.isfinite(value) else "NA"
            text_color = luminance_text_color(mesh.to_rgba(value))
            ax.text(col + .5, .5, label, color=text_color, weight="bold" if text_color == "white" else "normal",
                    ha="center", va="center", fontsize=9.3)
    bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[:, 1]), ticks=(0, .25, .5, .75, 1),
                       format=StrMethodFormatter("{x:.2f}"))
    bar.ax.tick_params(length=2, pad=2, labelsize=7.5)


def plot_effect_scatter(fig, subfigure, contrasts, stats):
    grid = subfigure.subgridspec(1, 3, wspace=.22)
    effect_columns = ["measured_delta_mcg", "predicted_delta_mcg"]
    extent = float(np.max(np.abs(contrasts[effect_columns].to_numpy())))
    limit = min(1, np.ceil((extent + .015) * 10) / 10)
    for i, (view, region) in enumerate(zip(VIEWS, REGIONS)):
        ax = fig.add_subplot(grid[0, i])
        block = contrasts.loc[contrasts.view.eq(view)]
        called = block.loc[block.measured_dmr]
        data = (
            (block.loc[~block.measured_dmr], BACKGROUND, .19),
            (called.loc[called.measured_delta_mcg.lt(0)], NEGATIVE, .34),
            (called.loc[called.measured_delta_mcg.gt(0)], POSITIVE, .34),
        )
        ax.axhspan(-DMR_DELTA, DMR_DELTA, color="#f1f2f3", zorder=0)
        for threshold in (-DMR_DELTA, DMR_DELTA):
            ax.axhline(threshold, color="#8a9098", lw=.8, ls=":", zorder=1)
        for subset, color, alpha in data:
            ax.scatter(subset[effect_columns[0]], subset[effect_columns[1]], s=6.5, color=color,
                       alpha=alpha, linewidths=0, rasterized=True, zorder=2)
        fit = stats.loc[view]
        x = np.array([called.measured_delta_mcg.min(), called.measured_delta_mcg.max()])
        ax.plot(x, fit.intercept + fit.slope * x, color="#121212", linewidth=1.4, zorder=3)
        ax.text(.045, .96, f"Slope β = {fit.slope:.3f}\nPearson r = {fit.delta_mcg_pearson_r:.3f}\n"
                           f"Recall = {fit.recall:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.2, zorder=4,
                bbox={"facecolor": "white", "alpha": .88, "edgecolor": "none", "pad": 2})
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        ax.set_title(region, fontsize=10, weight="bold", pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(labelsize=8)
        if i > 0:
            ax.tick_params(labelleft=False)
    fig.text(.036, .30, "Predicted ΔmCG", rotation="vertical", va="center", fontsize=10)
    fig.text(.54, .068, "Observed ΔmCG", ha="center", fontsize=10)
    legend = [
        Line2D([], [], color=color, marker="o", ms=5, linewidth=0, label=label)
        for color, label in ((NEGATIVE, "Hypomethylated DMR"), (POSITIVE, "Hypermethylated DMR"),
                             (BACKGROUND, "Other evaluable contrasts"))
    ]
    legend.append(Line2D([], [], color="#121212", lw=1.4, label="Fit to measured DMRs"))
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.54, .017), frameon=False, ncol=4,
               fontsize=8, handletextpad=.5, columnspacing=1.3)


def plot_summary(summary, contrasts, stats, destination):
    apply_pub_rcparams()
    fig = plt.figure(figsize=(10.8, 6.5))
    upper = fig.add_gridspec(1, 1, left=.203, right=.949, top=.82, bottom=.632)
    lower = fig.add_gridspec(1, 1, left=.115, right=.95, top=.495, bottom=.13)
    fig.text(.035, .962, "a", fontsize=14, weight="bold")
    fig.text(.203, .962, "Cell-class mCG DMR recovery in OF1A", fontsize=12, weight="bold")
    fig.text(.203, .92, "Five-model shared regions  ·  Each class vs. the other classes  ·  Both calls require |ΔmCG| ≥ 0.25",
             fontsize=8.8, color="#546274")
    plot_grouped_heatmap(fig, upper[0], summary)
    fig.text(.035, .559, "b", fontsize=14, weight="bold")
    fig.text(.115, .559, "Observed and predicted ΔmCG by region type", fontsize=12, weight="bold")
    plot_effect_scatter(fig, lower[0], contrasts, stats)
    save_pub_fig(fig, destination)


def render_quantification(tables_dir, figures_dir):
    contrasts = pd.read_csv(tables_dir / ALL_CONTRAST_FILE)
    keys = ["view", "cell_class", "feature_id"]
    effects = contrasts[["measured_delta_mcg", "predicted_delta_mcg"]]
    if (contrasts.duplicated(keys).any() or not np.isfinite(effects.to_numpy()).all()
            or not contrasts.delta_threshold.eq(DMR_DELTA).all()):
        raise ValueError("Expected one finite effect pair per evaluable Fig. 5c contrast")
    contrasts["predicted_dmr"] = contrasts.predicted_delta_mcg.abs().ge(DMR_DELTA)
    contrasts["concordant_dmr"] = (
        contrasts.measured_dmr & contrasts.predicted_dmr
        & (np.sign(contrasts.measured_delta_mcg) == np.sign(contrasts.predicted_delta_mcg))
    )
    summary = summarize(contrasts)
    scatter = summarize_scatter(contrasts)
    summary.to_csv(tables_dir / SUMMARY_FILE, index=False)
    scatter.to_csv(tables_dir / SCATTER_SUMMARY_FILE, index=False)
    plot_summary(summary, contrasts, scatter.set_index("view"), figures_dir / STEM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=MODULE / "tables")
    parser.add_argument("--figures-dir", type=Path, default=MODULE / "figures/supplement")
    args = parser.parse_args()
    render_quantification(args.tables_dir, args.figures_dir)


if __name__ == "__main__":
    main()
