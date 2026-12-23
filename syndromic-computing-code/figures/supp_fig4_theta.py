"""Supplementary Fig. 4: simulating the level-3 pattern-by-treatment interaction.

Usage: python figures/supp_fig4_theta.py results/theta_simulation.json results/fig_theta
"""
import json
import sys

import numpy as np
import matplotlib.pyplot as plt
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from nmi_style import *

r = json.load(open(sys.argv[1])); out = sys.argv[2]
kaps = np.array(r["kappa"]); th_true = r["theta_true"]; a = r["trial_a"]
fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 62 * MM), gridspec_kw=dict(wspace=0.45))
ax = axs[0]
ax.hist(a["null"], bins=40, color=LIGHT, edgecolor="white", lw=0.3)
ax.axvline(a["theta_hat"], color=VERM, lw=1.2); ax.axvline(th_true, color=INK, lw=0.8, ls=(0, (3, 1.5)))
yt = ax.get_ylim()[1]
ax.text(0.12, yt * 0.95, "estimate (orange)\n" + f"$p$ = {a['p']:.3f}", color=VERM, ha="left", va="top", fontsize=6)
ax.text(0.12, yt * 0.72, "true θ (dashed)", color=INK, ha="left", va="top", fontsize=6)
ax.set_xlabel(r"Interaction $\hat{\theta}$ (risk difference)"); ax.set_ylabel("Permutations")
ax.set_title("Permuting state labels removes θ", fontsize=7, loc="left")
ax = axs[1]
m = r["by_size"]["800"]
ax.fill_between(kaps, m["lo"], m["hi"], color=tint(VERM, 0.75), lw=0)
ax.plot(kaps, m["mean"], color=VERM, lw=1.2, marker="o", ms=2.5)
ax.axhline(th_true, color=INK, lw=0.8, ls=(0, (3, 1.5))); ax.axhline(0, color=MID, lw=0.5)
ax.axvline(0.56, color=GREY, lw=0.6, ls=(0, (1, 1)))
ax.text(0.58, 0.05, "κ = 0.56\n(practitioner\nagreement)", fontsize=5.6, color=GREY, va="bottom")
ax.set_xlabel("Agreement of state labels (Cohen's κ)"); ax.set_ylabel(r"$\hat{\theta}$ (mean, 95% range)")
ax.set_title("Unreliable labels attenuate θ", fontsize=7, loc="left"); ax.set_ylim(-0.36, 0.2)
ax = axs[2]
for n, c, ls in [("400", MID, (0, (1, 1))), ("800", GREY, (0, (3, 1.5))), ("1600", INK, "-")]:
    ax.plot(kaps, r["by_size"][n]["power"], color=c, lw=1.1, ls=ls, marker="o", ms=2.2, label=f"n = {n}")
ax.axvline(0.56, color=GREY, lw=0.6, ls=(0, (1, 1))); ax.axhline(0.8, color=MID, lw=0.5)
ax.set_xlabel("Agreement of state labels (Cohen's κ)"); ax.set_ylabel("Power (α = 0.05)")
ax.set_ylim(0, 1.04); ax.legend(loc="upper left", fontsize=6, handlelength=2)
ax.set_title("Power depends on label agreement", fontsize=7, loc="left")
for a_, l in zip(axs, "abc"):
    fig_panel(fig, a_.get_position().x0 - 0.055, 0.98, l)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
