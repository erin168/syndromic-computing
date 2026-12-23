"""Shared Nature Machine Intelligence figure style.

Arial-metric sans serif (Liberation Sans), 5-7 pt text, 8 pt bold lowercase panel labels,
0.5 pt axes, 180 mm double-column width, and one colour-blind-safe semantic palette
(based on Okabe-Ito) used across all main figures.
"""
import logging
import matplotlib as mpl
from matplotlib import font_manager

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in ["LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf",
          "LiberationSans-BoldItalic.ttf"]:
    font_manager.fontManager.addfont(f"/usr/share/fonts/truetype/liberation/{f}")

MM = 1 / 25.4
WIDTH = 180 * MM          # double column
HALF = 88 * MM            # single column

mpl.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 6,
    "axes.titlesize": 6.5,
    "axes.labelsize": 6,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "legend.fontsize": 5.5,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "axes.labelpad": 2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 0.9,
    "patch.linewidth": 0.5,
    "legend.frameon": False,
    "legend.handlelength": 1.0,
    "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
})

# ---- neutral tones
INK = "#222222"
GREY = "#6E6E6E"
MID = "#A6A6A6"
LIGHT = "#E9E9E9"
PALE = "#F5F5F5"

# ---- Okabe-Ito core
BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
MINT = "#8FD3BE"
ORANGE = "#E69F00"
VERM = "#D55E00"
PURPLE = "#CC79A7"
GOLD = "#BFA100"
BROWN = "#8C510A"

# ---- semantic palette: one colour per research line, reused in every figure
LINE_COL = {
    "Phenotypes and subtypes": BLUE,
    "Temporal phenotypes": SKY,
    "Multistate and HMM": GREEN,
    "Event and stage ordering": MINT,
    "Deep sequential": "#8A8A8A",
    "Generative trajectory": "#3A3A3A",
    "Deep sequential and generative": "#3A3A3A",
    "Counterfactual and RL": PURPLE,
    "Counterfactual": PURPLE,
    "Early warning": VERM,
    "Clinical staging": ORANGE,
    "TCM": BROWN,
    "Digital twins": GOLD,
    "Precursors and concepts": "#C4C4C4",
    "Evaluation and methods": "#DEDEDE",
}

# ---- framework semantics: state = blue, transition = green, treatment = purple, proximity = vermillion
STATE, TRANS, TREAT, PROX = BLUE, GREEN, PURPLE, VERM

# ---- model comparison semantics (Fig. 4)
CMP = {"grammar": VERM, "unconstrained": INK, "data-selected": PURPLE, "ordinal": BLUE, "null": "#C8C8C8"}
CMP_LS = {"grammar": "-", "unconstrained": (0, (3, 1.5)), "data-selected": (0, (5, 1.5)), "ordinal": (0, (1, 1.2))}


def tint(hex_colour, f=0.85):
    """Mix a colour with white (f = share of white)."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % tuple(int(c + (255 - c) * f) for c in (r, g, b))


def panel(ax, letter, x=-0.12, y=1.02, fig=None):
    """Bold lowercase 8 pt panel label at the top left of an axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK)


def fig_panel(fig, x, y, letter):
    fig.text(x, y, letter, fontsize=8, fontweight="bold", va="top", ha="left", color=INK)
