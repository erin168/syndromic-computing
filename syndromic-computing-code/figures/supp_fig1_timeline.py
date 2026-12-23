"""Supplementary Fig. 1: parallel development of state-centred research lines.

Each mark is one of the 63 coded studies, placed by year. Open circles, no transition model;
squares, transitions learned from data (including comparisons of numbers of states); triangles,
transitions prespecified from a clinical theory or staging system.
Note: redrawn from the coding sheet for this repository; layout may differ slightly from the PDF
in the Supplementary Information, the data shown are identical.

Usage: python figures/supp_fig1_timeline.py data/coding_sheet.csv results/fig_timeline
"""
import csv
import sys

import numpy as np
import matplotlib.pyplot as plt
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from nmi_style import *

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8"))); out = sys.argv[2]
LINES = [("PHEN", "Phenotypes and subtypes"), ("TRAJ", "Temporal phenotypes"), ("MSM", "Multistate and HMM"),
         ("ORDER", "Event and stage ordering"), ("DEEP", "Deep sequential"), ("CF", "Counterfactual and RL"),
         ("GEN", "Generative trajectory"), ("EWS", "Early warning"), ("STAGE", "Clinical staging"), ("TCM", "TCM")]
MARK = {"none": ("o", True), "descriptive": ("o", True), "learned": ("s", False), "compared": ("s", False),
        "prespec": ("^", False), "tested": ("^", False)}
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(WIDTH, 70 * MM))
for k, (code, name) in enumerate(LINES):
    y0 = len(LINES) - 1 - k
    ax.axhline(y0, color=LIGHT, lw=0.5, zorder=0)
    for r in [r for r in rows if r["line"] == code]:
        m, hollow = MARK[r["trans"]]
        col = LINE_COL[name]
        ax.scatter(int(r["year"]), y0 + rng.uniform(-0.18, 0.18), marker=m, s=16,
                   facecolor="white" if hollow else col, edgecolor=col, lw=0.8, zorder=3)
ax.set_yticks(range(len(LINES))); ax.set_yticklabels([n for _, n in LINES][::-1])
ax.set_xlabel("Year of publication"); ax.tick_params(axis="y", length=0)
for side in ("left", "right", "top"):
    ax.spines[side].set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, label="No transition model"),
     plt.Line2D([], [], marker="s", ls="", mfc=GREY, mec=GREY, label="Transitions learned"),
     plt.Line2D([], [], marker="^", ls="", mfc=GREY, mec=GREY, label="Transitions prespecified")]
ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=6)
fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
