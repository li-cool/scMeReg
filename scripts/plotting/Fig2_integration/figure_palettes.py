"""Colour definitions and categorical keys for the integration figures."""

import pandas as pd


# Okabe–Ito colour universal design palette.
BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
GOLD = "#E69F00"
SKY = "#56B4E9"
INDIGO = "#332288"  # Paul Tol's muted palette.

INK = "#192832"
SECONDARY_INK = "#485862"
GRAY = "#77838B"
CONTEXT = "#D9DFE3"
GRID = "#E5E9EC"
AXIS = "#A8B3BA"
OUTLIER = "#636E76"
CONTINUOUS = "cividis_r"

GROUP = {"A": BLUE, "B": VERMILION}
SUBTYPES = {"SLC35F3": TEAL, "NYAP2": PURPLE}
METHOD_COLORS = {
    "scMeReg-common": BLUE, "scMeReg-Full": BLUE, "MOJITOO": VERMILION, "scVAEIT": TEAL, "scAI": PURPLE,
    "MultiVI": SKY, "scMAGCA": GOLD, "SCOIT": INDIGO,
}

# Prefix of Colorcet 3.1.0's glasbey_dark, for categorical marks on a light background.
GLASBEY_DARK = (
    "#D60000", "#8C3BFF", "#018700", "#00ACC6", "#E6A500", "#FF7ED1", "#6B004F", "#573B00",
    "#005659", "#15E18C", "#0000DD", "#A17569", "#BCB6FF", "#BF03B8", "#645472", "#790000",
    "#0774D8", "#729A7C", "#FF7752", "#004B00", "#8E7B01", "#F2007B", "#8EBA00", "#A57BB8",
    "#5901A3", "#E2AFAF", "#A03A52", "#A1C8C8", "#9E4B00", "#546744", "#BAC389", "#5E7B87",
    "#60383B", "#8287FF", "#380000", "#E252FF", "#2F5282", "#7ECAFF", "#C4668E", "#008069",
    "#919EB6", "#CC7407", "#7E2A8E", "#00BDA3", "#2DB152", "#4D33FF", "#00E400", "#FF00CD",
    "#C85748", "#E49CFF", "#1CA1FF", "#6E70AA", "#C89A69", "#77563B", "#03DAE6", "#C1A3C3",
    "#FF6989", "#BA00FD", "#915280", "#9E0174", "#93A14F", "#364424", "#AF6DFF", "#596D00",
    "#FF3146", "#828056", "#006D2D", "#8956AF", "#5949A3", "#773416", "#85C39A", "#5E1123",
)


def categorical_colors(labels, fixed):
    """Assign colours in the frozen label order, reserving semantic colours."""
    available = iter(color for color in GLASBEY_DARK if color not in fixed.values())
    return {label: fixed[label] if label in fixed else next(available) for label in labels}


def write_figure_palettes(directory):
    path = directory / "GSE_major_palette.csv"
    palette = pd.read_csv(path)
    colors = categorical_colors(palette["label"], {"Exc_L1-3_CUX2": BLUE, "Outlier": OUTLIER})
    palette["color_hex"] = palette["label"].map(colors)
    palette.to_csv(path, index=False)

    path = directory / "GSE_subtype_palette.csv"
    palette = pd.read_csv(path)
    fixed = {f"Exc_L1-3_CUX2_{key}": value for key, value in SUBTYPES.items()}
    fixed["Outlier_-"] = OUTLIER
    colors = categorical_colors(palette["label"], fixed)
    palette["color_hex"] = palette["label"].map(colors)
    palette.to_csv(path, index=False)

    clusters = pd.read_csv(directory / "FigS3_PBMC_RNA11_palette.csv").set_index("label")["color_hex"].to_dict()
    keys = {"CUX2 group": GROUP, "CUX2 reference subtype": SUBTYPES, "PBMC RNA cluster": clusters,
            "Benchmark": METHOD_COLORS,
            "UMAP context": {"Other cells": CONTEXT, "Outlier": OUTLIER}}
    rows = [(panel, key, color) for panel, colors in keys.items() for key, color in colors.items()]
    pd.DataFrame(rows, columns=["palette", "label", "color_hex"]).to_csv(
        directory / "figure_color_keys.csv", index=False)
