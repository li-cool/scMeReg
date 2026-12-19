"""Unified editorial figure styling directly inherited from the user's original
ScMeReg1 figure suite (integration/code/figure_palettes.py,
mask_cellRegion_predict/code/build_manuscript_assets.py, and
unseeded_cell_predict/code/draw_regional_dmr_results.py).
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Exact neutral & ink hierarchy from the user's original scripts ──────────
INK = "#192832"           # Deep slate ink (figure_palettes.py)
NAVY = "#252B3B"          # Editorial charcoal-navy (build_manuscript_assets.py)
MUTED = "#555F71"         # Subtitles & footnotes
SECONDARY_INK = "#485862"
GRAY = "#77838B"
AXIS = "#9DA7B6"          # Soft spine & tick color
FRAME = "#63737D"         # Thin 4-sided bar frame (plot_main_figures.py)
GRID = "#E2E7EE"          # Delicate horizontal gridlines
CONTEXT = "#D9DFE3"       # Context/background points
SOFT_BG = "#F4F6F8"       # Subtle strip header fill

# ── Okabe-Ito + Paul Tol restrained palette (Integration, Fig. 2) ───────────
BLUE = "#0072B2"          # scMeReg brand color in integration
VERMILION = "#D55E00"     # MOJITOO
TEAL = "#009E73"          # scVAEIT
PURPLE = "#CC79A7"        # scAI
SKY = "#56B4E9"           # MultiVI
GOLD = "#E69F00"          # scMAGCA
INDIGO = "#332288"        # SCOIT
WINE = "#882255"          # scBOND (Paul Tol muted)
SEAFOAM = "#44AA99"       # Concat PCA (Paul Tol muted)
SLATE = "#66717D"         # RNA-only PCA
OLIVE = "#999933"         # DNAm-only PCA (Paul Tol muted)

INTEGRATION_COLORS = {
    "scMeReg-Common": BLUE,
    "scMeReg-common": BLUE,
    "scMeReg-Full": BLUE,
    "MOJITOO": VERMILION,
    "scVAEIT": TEAL,
    "scAI": PURPLE,
    "MultiVI": SKY,
    "scMAGCA": GOLD,
    "SCOIT": INDIGO,
    "scBOND": WINE,
    "scBOND (log1p)": WINE,
    "Concat PCA": SEAFOAM,
    "Concat-PCA": SEAFOAM,
    "RNA-only PCA": SLATE,
    "DNAm-only PCA": OLIVE,
}

# ── Muted editorial palette (Prediction, Masking, Transfer, Ablation) ───────
# Directly inherited from build_manuscript_assets.py & draw_regional_dmr_results.py
BRICK = "#B14643"         # scMeReg-Full primary (Fig5 & Ablation)
STEEL = "#386FA1"         # RNA-kNN / secondary blue
PLUM = "#73549A"          # KNNImputer / MLP
MUTED_SLATE = "#66717D"   # Region mean
OCHRE = "#C47740"         # scBOND / warm ochre
SAGE = "#6F8959"          # scVAEIT / muted sage
TEAL_SOFT = "#4BA99F"     # Ridge / muted teal
LAVENDER = "#9C80B0"      # Masked-MLP / soft lavender
TAUPE = "#8E895E"         # RawMC diagnostic / muted taupe
DUSTY_BLUE = "#7998B4"    # Ablation variant I
SOFT_PLUM = "#9E82B4"     # Ablation variant II

PREDICTION_METHOD_STYLE = {
    "scMeReg-Full": (BRICK, "o", "-"),
    "scVAEIT":      (SAGE, "s", (0, (4, 2))),
    "scBOND":       (OCHRE, "D", (0, (3, 1.5))),
    "scBOND_rawMC": (WINE, "v", (0, (2, 1.5))),
    "MLP":          (PLUM, "^", (0, (4, 2, 1, 2))),
    "Masked-MLP":   (LAVENDER, "P", (0, (5, 2, 1, 2))),
    "Ridge":        (TEAL_SOFT, "X", (0, (2, 2))),
    "Ridge_rawMC":  (TAUPE, "d", (0, (1.5, 1.5))),
    "RNA-kNN":      (STEEL, "s", (0, (4, 2))),
    "KNNImputer":   (PLUM, "^", (0, (4, 2, 1, 2))),
    "Region-mean":  (MUTED_SLATE, "D", (0, (1, 2))),
    "Region mean":  (MUTED_SLATE, "D", (0, (1, 2))),
    "Measured_sparse": (INK, "o", ":"),
}

REGION_COLORS = {
    "Promoter": "#9C80B0",    # Soft lavender (matches CUX2 heatmap left bar)
    "Gene body": "#4BA99F",   # Soft teal (matches CUX2 heatmap left bar)
    "Enhancer": "#D8A24A",    # Warm amber (matches CUX2 heatmap left bar)
    "mCG": BRICK,
    "mCH": STEEL,
}

ABLATION_COLORS = {
    "full_reference": BRICK,
    "mse_rate_likelihood": OCHRE,
    "no_contrastive": DUSTY_BLUE,
    "no_gene_region_graph": SOFT_PLUM,
}


def apply_pub_rcparams():
    """Apply the user's exact DejaVu Sans editorial rcParams."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.2,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def add_header(fig, title, subtitle, left=0.085, top=0.975, title_size=12.5, sub_size=8.2):
    """Exact left-aligned 2-line editorial title + middle-dot subtitle."""
    fig.text(left, top, title, va="top", ha="left", fontsize=title_size,
             weight="bold", color=NAVY)
    offset = 19.0 / (fig.get_figheight() * 72.0)
    fig.text(left, top - offset, subtitle, va="top", ha="left", fontsize=sub_size,
             color=MUTED)


def add_panel_label(ax, letter, label, pad=7, fontsize=9.2):
    """Lowercase bold panel letter + two spaces + crisp panel heading."""
    ax.set_title(f"{letter}  {label}", loc="left", fontsize=fontsize,
                 weight="bold", color=NAVY, pad=pad)


def add_footnote(fig, text, left=0.085, y=0.015, fontsize=7.5):
    fig.text(left, y, text, va="bottom", ha="left", color=MUTED, fontsize=fontsize)


def style_axes(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)


def luminance_text_color(rgba):
    """Exact sRGB relative luminance threshold from plot_main_figures.py."""
    rgb = np.array(rgba[:3])
    lin = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lum = float(lin @ np.array([0.2126, 0.7152, 0.0722]))
    return "white" if lum < 0.22 else "#142531"


def save_pub_fig(fig, out_stem):
    """Export PDF (vector), SVG (vector), and PNG (330 dpi) with tight whitespace."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(
            out_stem.with_suffix(ext),
            dpi=330,
            bbox_inches="tight",
            pad_inches=0.10,
            facecolor="white",
        )
    plt.close(fig)
    print(f"[saved] {out_stem.name} (.pdf/.svg/.png)")
