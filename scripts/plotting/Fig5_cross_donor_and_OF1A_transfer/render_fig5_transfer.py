"""Render Fig. 5 using scMeReg-only mCG scores (with self-ceilings) and paired DMR heatmaps."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from prepare_fig5_mcg_data import ALL_CONTRAST_FILE, CLASSES, MODULE, VIEWS
from pub_style import INK, MUTED, apply_pub_rcparams, luminance_text_color, save_pub_fig
from render_of1a_dmr_quantification import render_quantification


REGIONS = ("Promoter", "Gene body", "Enhancer")

# Restore original distinct per-metric palettes (Blues / Greens / Purples / YlOrRd)
# so each of the four metric blocks is immediately distinguishable at a glance.
def _trim_cmap(name):
    return LinearSegmentedColormap.from_list(name, plt.get_cmap(name)(np.linspace(0.09, 0.97, 256)))


PANELS = (
    ("pearson", "Pearson r ↑", _trim_cmap("Blues"), 0.65, 0.90),
    ("spearman", "Spearman ρ ↑", _trim_cmap("Greens"), 0.50, 0.85),
    ("mae", "MAE ↓", _trim_cmap("Purples"), 0.12, 0.22),
    ("rmse", "RMSE ↓", _trim_cmap("YlOrRd"), 0.20, 0.30),
)
STEMS = (
    "Fig5a_GSE140493_LODO_generalization",
    "Fig5b_OF1A_zeroshot_vs_indomain_matched_panel",
    "Fig5c_OF1A_coverage_and_DMR_recovery",
)


def heading(fig, slot, letter, title, subtitle):
    ax = fig.add_subplot(slot)
    ax.set_axis_off()
    ax.text(0.0, 0.96, letter, fontsize=13.0, weight="bold", color=INK, va="top")
    ax.text(0.035, 1.00, title, fontsize=11.0, weight="bold", color=INK, va="top")
    ax.text(0.035, 0.34, subtitle, fontsize=7.9, color=MUTED, va="top")


def blocks(fig, spec, rows, labels, panels, header, divider_after=None,
           ref_row_idx=None, show_colorbars=True):
    count = len(panels)
    n_rows = len(rows)
    if show_colorbars:
        height_ratios = (0.50, 0.26, 0.36 * n_rows, 0.36, 0.095)
    else:
        height_ratios = (0.50, 0.26, 0.36 * n_rows, 0.22, 0.01)
    grid = spec.subgridspec(5, count, height_ratios=height_ratios, wspace=0.14, hspace=0)
    heading(fig, grid[0, :], *header)
    for col, (key, title, cmap, low, high) in enumerate(panels):
        ax = fig.add_subplot(grid[2, col])
        values = np.stack([row[key].to_numpy() for row in rows])
        assert np.isfinite(values).all() and values.min() >= low and values.max() <= high, (
            f"{key} out of [{low}, {high}]: min={values.min():.4f}, max={values.max():.4f}"
        )
        mesh = ax.pcolormesh(values, cmap=cmap, vmin=low, vmax=high,
                             edgecolors="white", linewidth=0.75)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=8.8, weight="bold", color=INK, pad=5)
        ax.set_xticks(np.arange(4) + 0.5, ["Overall", "Promoter", "Gene body", "Enhancer"])
        ax.set_yticks(np.arange(n_rows) + 0.5, labels if col == 0 else [])
        ax.tick_params(length=0, labelsize=7.7, pad=4.5)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.get_xticklabels()[0].set_weight("bold")
        if col == 0 and ref_row_idx is not None:
            yt = ax.get_yticklabels()[ref_row_idx]
            yt.set_style("italic")
            yt.set_color("#3C4B5C")

        # Subtle vertical rule separating Overall from the 3 regional columns
        ax.axvline(1.0, color=INK, linewidth=0.95, zorder=4)
        # Crisp horizontal divider separating cross-donor / zero-shot rows from self-ceiling reference
        if divider_after is not None:
            ax.axhline(divider_after, color=INK, linewidth=1.25, zorder=5)
        # Crisp 4-sided editorial frame
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(INK)
            spine.set_linewidth(0.75)

        for i, j in np.ndindex(values.shape):
            v = values[i, j]
            ax.text(
                j + 0.5, i + 0.5, f"{v:.3f}",
                ha="center", va="center", fontsize=7.7,
                weight="bold" if j == 0 else "normal",
                color=luminance_text_color(cmap(mesh.norm(v))),
            )

        if show_colorbars:
            bar = fig.add_subplot(grid[4, col])
            pos = bar.get_position()
            bar.set_position([pos.x0 + 0.08 * pos.width, pos.y0, 0.84 * pos.width, pos.height])
            mid = 0.5 * (low + high)
            cb = fig.colorbar(mesh, cax=bar, orientation="horizontal",
                              ticks=[low, mid, high], format="%.2f")
            cb.ax.tick_params(length=2, pad=2, labelsize=6.5, color=INK)
            cb.outline.set_visible(True)
            cb.outline.set_edgecolor(INK)
            cb.outline.set_linewidth(0.55)


def plot_lodo(fig, spec, data, show_colorbars=True):
    lodo, incohort = data
    pairs = [("UMB5577", "UMB5580"), ("UMB5580", "UMB5577")]
    rows = [
        lodo.loc[lodo.split == f"train_{a}_test_{b}"].set_index("scope").loc[["mCG", *VIEWS]]
        for a, b in pairs
    ]
    rows.append(incohort.set_index("scope").loc[["mCG", *VIEWS]])
    labels = [f"{a} → {b}" for a, b in pairs] + ["In-cohort 5-fold"]
    blocks(
        fig, spec, rows, labels, PANELS,
        ("a", "Cross-donor mCG prediction",
         "GSE140493  ·  scMeReg-Full  ·  Reciprocal donor holdout vs. in-cohort 5-fold reference  ·  Coverage ≥ 5"),
        divider_after=2.0, ref_row_idx=2, show_colorbars=show_colorbars,
    )


def plot_transfer(fig, spec, data, show_colorbars=True, shared_bar_note=False):
    zs, indomain = data
    rows = [
        zs.set_index("view").loc[["overall_mCG", *VIEWS]],
        indomain.set_index("view").loc[["overall_mCG", *VIEWS]],
    ]
    labels = ["GSE140493 → OF1A", "OF1A 5-fold (in-domain)"]
    sub = "scMeReg-Full  ·  3,269 nuclei  ·  5,783 strictly matched features (3.51M entries)  ·  Coverage ≥ 5"
    if shared_bar_note:
        sub += "  ·  Colorbars shared with a"
    blocks(
        fig, spec, rows, labels, PANELS,
        ("b", "Zero-shot mCG prediction in OF1A vs. in-domain ceiling", sub),
        divider_after=1.0, ref_row_idx=1, show_colorbars=show_colorbars,
    )


def plot_dmr(fig, spec, data):
    grid = spec.subgridspec(4, 3, height_ratios=(0.55, 1, 1, 1),
                            width_ratios=(1, 1, 0.034), hspace=0.60, wspace=0.09)
    heading(fig, grid[0, :], "c", "mCG at measured cell-type DMRs in OF1A",
            "3,232 labeled nuclei  ·  |ΔmCG| ≥ 0.25  ·  Shared five-model output regions  ·  Gray indicates insufficient coverage")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#cdd2d8")
    for row, (view, region) in enumerate(zip(VIEWS, REGIONS), start=1):
        block = data.loc[data.view == view]
        assert block.has_five_fold_prediction.all()
        order = sorted(block.order.unique())
        n = len(order)
        assert block.delta_threshold.eq(0.25).all() and block.groupby("order").measured_dmr.any().all()
        for col, (field, label) in enumerate([("measured_mcg", "Measured"), ("predicted_mcg", "scMeReg-Full")]):
            ax = fig.add_subplot(grid[row, col])
            matrix = block.pivot(index="cell_class", columns="order", values=field).loc[list(CLASSES), order].to_numpy()
            img = ax.imshow(matrix, aspect="auto", interpolation="none", vmin=0, vmax=1, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks(range(len(CLASSES)), CLASSES if col == 0 else [])
            ax.tick_params(length=0, labelsize=7.8, pad=4)
            for y in (0.5, 1.5):
                ax.axhline(y, color="white", alpha=0.72, linewidth=0.55)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(INK)
                spine.set_linewidth(0.75)
            if row == 1:
                ax.set_title(label, fontsize=9.5, weight="bold", color=INK, pad=15)
            if col == 0:
                ax.text(0, 1.04, f"{region} · {n:,} DMRs", transform=ax.transAxes,
                        fontsize=7.9, weight="medium", color=INK, va="bottom")
    colorbar = fig.colorbar(img, cax=fig.add_subplot(grid[1:, 2]),
                            ticks=[0.0, 0.25, 0.50, 0.75, 1.00],
                            format=StrMethodFormatter("{x:.2f}"))
    colorbar.ax.tick_params(labelsize=7.3, length=2, color=INK)
    colorbar.outline.set_edgecolor(INK)
    colorbar.outline.set_linewidth(0.6)
    colorbar.set_label("mCG level", fontsize=8.2, color=INK)


def make_figure(height, ratios, width=11.4, left=0.165):
    fig = plt.figure(figsize=(width, height))
    specs = fig.add_gridspec(len(ratios), 1, left=left, right=0.92,
                             top=0.985, bottom=0.12 / height, height_ratios=ratios, hspace=0.16)
    return fig, specs


def render_fig5(main_dir, supplement_dir, tables=MODULE / "tables"):
    apply_pub_rcparams()
    lodo = pd.read_csv(tables / "FIG5A_LODO_SCMEREG_MCG.csv")
    incohort = pd.read_csv(tables / "FIG5A_INCOHORT_5FOLD_SCMEREG_MCG.csv")
    transfer = pd.read_csv(tables / "FIG5B_OF1A_ZEROSHOT_MCG.csv")
    indomain = pd.read_csv(tables / "FIG5B_OF1A_INDOMAIN_MATCHED_MCG.csv")
    dmr = pd.read_csv(tables / "FIG5C_OF1A_MEASURED_DMR_MCG.csv.gz")

    # Combined main plate (shared colorbars across a and b)
    fig, specs = make_figure(9.05, [2.12, 2.08, 3.85], width=11.5, left=0.175)
    plot_lodo(fig, specs[0], (lodo, incohort), show_colorbars=False)
    plot_transfer(fig, specs[1], (transfer, indomain), show_colorbars=True, shared_bar_note=True)
    plot_dmr(fig, specs[2], dmr)
    save_pub_fig(fig, main_dir / "Fig5_cross_donor_and_OF1A_transfer")

    # Standalone panels
    panels = (
        (plot_lodo, (lodo, incohort), 2.75, 11.5, 0.175),
        (plot_transfer, (transfer, indomain), 2.45, 11.5, 0.175),
        (plot_dmr, dmr, 3.95, 8.6, 0.145),
    )
    for stem, (draw, data, height, width, left) in zip(STEMS, panels):
        fig, specs = make_figure(height, [1], width=width, left=left)
        if draw is not plot_dmr:
            fig.subplots_adjust(bottom=0.14)
            specs.update(bottom=0.14)
        draw(fig, specs[0], data)
        save_pub_fig(fig, main_dir / stem)

    if (tables / ALL_CONTRAST_FILE).is_file():
        render_quantification(tables, supplement_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-dir", type=Path, default=MODULE / "figures")
    parser.add_argument("--tables-dir", type=Path, default=MODULE / "tables")
    args = parser.parse_args()
    render_fig5(args.figures_dir / "main", args.figures_dir / "supplement", args.tables_dir)
