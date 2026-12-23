"""Shared Nature-style settings for the manuscript figures."""
import matplotlib as mpl
from matplotlib import font_manager

for f in ["FreeSans.ttf", "FreeSansBold.ttf", "FreeSansOblique.ttf", "FreeSansBoldOblique.ttf"]:
    font_manager.fontManager.addfont(f"/usr/share/fonts/truetype/freefont/{f}")

MM = 1 / 25.4          # inches per mm
WIDTH = 180 * MM       # Nature double-column width

mpl.rcParams.update({
    "font.family": "FreeSans",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.0,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "FreeSans",
    "mathtext.it": "FreeSans:italic",
    "mathtext.bf": "FreeSans:bold",
})

# Palette
INK = "#1A1A1A"
GREY = "#6B6B6B"
LIGHT = "#E6E8EB"
RULE = "#C9CDD2"
BLUE = "#1F5FA8"
BLUE_L = "#DCE8F5"
TEAL = "#2A8C82"
TEAL_L = "#DDF0EC"
ORANGE = "#D9822B"
ORANGE_L = "#FBEBD8"
RED = "#B83B3B"
RED_L = "#F6DEDE"
GREEN = "#3E8E5A"
GREEN_L = "#DFF0E4"
LIME = "#8DB255"

# Four health stages (after Sun et al., 2025)
STAGES = ["Health", "Sub-health", "Disease-susceptible\n(Weibing)", "Disease"]
STAGE_COL = [GREEN, LIME, ORANGE, RED]


def panel_label(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left", color=INK)
