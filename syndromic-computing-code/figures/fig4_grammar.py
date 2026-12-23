"""Fig. 4: testing a prespecified transition grammar in simulation and on clinical data.

Usage: python figures/fig4_grammar.py results/fig_grammar results
(reads grammar_simulation.json, cav_results.json and cav_observation_model.json from the results folder)"""
import sys, json, itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from nmi_style import *

out = sys.argv[1]
res_dir = sys.argv[2] if len(sys.argv) > 2 else "results"
sim = json.load(open(f"{res_dir}/grammar_simulation.json"))
null = np.array(sim["null"]); ll_G = sim["ll_grammar"]; ll_full = sim["ll_unconstrained"]
ll_fwd = sim["ll_ordinal"]; ll_lrn = sim["ll_data_selected"]; rank = sim["rank"]; p_val = sim["p_value"]
NAMES = ["Wei", "Qi", "Ying", "Xue"]
SUBS = ["defence", "qi", "nutrient", "blood"]
G = {(0, 1): "ordinary", (1, 2): "ordinary", (2, 3): "ordinary", (0, 2): "abnormal", (2, 1): "reversal"}
PERM = {(1, 0): "ordinary", (3, 2): "ordinary", (0, 3): "ordinary", (3, 1): "ordinary", (2, 0): "ordinary"}
Q_TRUE = {(0, 1): 0.30, (1, 2): 0.20, (2, 3): 0.10, (0, 2): 0.05, (2, 1): 0.15}
S = 4
cav = json.load(open(f"{res_dir}/cav_results.json"))
om = json.load(open(f"{res_dir}/cav_observation_model.json"))
EDGE = {"ordinary": (INK, "-"), "abnormal": (ORANGE, (0, (4, 2))), "reversal": (GREEN, (0, (1, 1.3))),
        "death": (MID, (0, (3, 1.5)))}

fig = plt.figure(figsize=(WIDTH, 118 * MM))
g1 = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1.05], wspace=0.28, left=0.01, right=0.985, top=0.905, bottom=0.585)
g2 = GridSpec(1, 4, figure=fig, width_ratios=[0.95, 1, 1, 1], wspace=0.55, left=0.01, right=0.985, top=0.375, bottom=0.085)
fig.text(0.01, 0.985, "Simulated data: four-phase grammar of warm-disease theory", fontsize=6.3, color=GREY, va="top",
         fontweight="bold")
fig.text(0.01, 0.497, "Clinical data: cardiac allograft vasculopathy after heart transplantation (622 patients)",
         fontsize=6.3, color=GREY, va="top", fontweight="bold")


def node(ax, x, y, name, sub=None, w=0.74, h=0.42, fill="white"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fill, ec=GREY, lw=0.6, zorder=3))
    ax.text(x, y + (0.06 if sub else 0), name, ha="center", va="center", fontsize=6, fontweight="bold", zorder=4)
    if sub:
        ax.text(x, y - 0.1, sub, ha="center", va="center", fontsize=4.8, color=GREY, zorder=4)


def edge(ax, p, q, typ, rad=0.0, lw=0.9):
    col, ls = EDGE[typ]
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=6,
                                 color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=2))


def graph(ax, edges, colored=True):
    ax.set_xlim(-0.55, 3.55); ax.set_ylim(-0.95, 0.95); ax.axis("off")
    for k in range(S):
        node(ax, k, 0, NAMES[k], SUBS[k] if colored else None)
    for (i, j), typ in edges.items():
        typ = typ if colored else "ordinary"
        if abs(i - j) == 1 and not (colored and edges[(i, j)] == "reversal"):
            s = np.sign(j - i); edge(ax, (i + 0.37 * s, 0), (j - 0.37 * s, 0), typ)
        else:
            up = j > i; y0 = 0.21 if up else -0.21
            edge(ax, (i + (0.1 if up else -0.1), y0), (j - (0.1 if up else -0.1), y0), typ,
                 rad=(-0.45 if up else -0.45) / (1 + 0.2 * (abs(j - i) - 1)))


# ---- a, b
axa = fig.add_subplot(g1[0, 0]); graph(axa, G)
axa.text(0.06, 1.0, "Prespecified grammar $\\mathcal{G}$", transform=axa.transAxes, fontsize=6.3, fontweight="bold", va="bottom")
axa.legend(handles=[Line2D([], [], color=EDGE[k][0], ls=EDGE[k][1], lw=0.9, label=l) for k, l in
                    [("ordinary", "Ordinary transmission"), ("abnormal", "Skipped stage (abnormal)"),
                     ("reversal", "Reversal under treatment")]],
           loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=5.2, handlelength=2.2)
panel(axa, "a", x=-0.01, y=0.985)
axb = fig.add_subplot(g1[0, 1]); graph(axb, PERM, colored=False)
axb.text(0.06, 1.0, "Permuted control $\\mathcal{G}'$", transform=axb.transAxes, fontsize=6.3, fontweight="bold", va="bottom")
panel(axb, "b", x=-0.01, y=0.985)

# ---- c: permutation null
axc = fig.add_subplot(g1[0, 2])
axc.hist(null, bins=40, color=CMP["null"], edgecolor="white", lw=0.3, label="792 five-edge grammars")
ym = axc.get_ylim()[1] * 1.45; axc.set_ylim(0, ym)
for key, val in [("unconstrained", ll_full), ("data-selected", ll_lrn), ("ordinal", ll_fwd)]:
    axc.axvline(val, color=CMP[key], ls=CMP_LS[key], lw=0.8, label=key.capitalize())
axc.axvline(ll_G, color=CMP["grammar"], lw=1.3, label="$\\mathcal{G}$ (rank 1 of 792)")
axc.legend(loc="upper left", fontsize=5.1, handlelength=1.8, labelspacing=0.25)
axc.set_xlabel("Held-out log-likelihood per patient"); axc.set_ylabel("Number of grammars")
panel(axc, "c", x=-0.22, y=1.0)

# ---- d: two-way clinical grammar
axd = fig.add_subplot(g2[0, 0]); axd.set_xlim(-0.5, 2.6); axd.set_ylim(-1.3, 0.85); axd.axis("off")
Qh = np.array(cav["Qhat"])
pos = {0: (0, 0.15), 1: (1.05, 0.15), 2: (2.1, 0.15), 3: (1.05, -1.0)}
for k, (nm, sb) in {0: ("None", "no CAV"), 1: ("Mild\u2013mod.", "CAV"), 2: ("Severe", "CAV"), 3: ("Death", None)}.items():
    node(axd, *pos[k], nm, sb, w=0.98, fill=LIGHT if k == 3 else "white")


def lab(x, y, v, col):
    axd.text(x, y, f"{v:.2f}", fontsize=5, color=col, ha="center", va="center", zorder=5,
             bbox=dict(fc="white", ec="none", pad=0.2))


X = {k: pos[k][0] for k in pos}
for i, j, yy in [(0, 1, 0.62), (1, 2, 0.62)]:
    edge(axd, (X[i] + 0.1, 0.37), (X[j] - 0.1, 0.37), "ordinary", rad=-0.5); lab((X[i] + X[j]) / 2, yy, Qh[i, j], INK)
for i, j in [(1, 0), (2, 1)]:
    edge(axd, (X[i] - 0.1, -0.07), (X[j] + 0.1, -0.07), "reversal", rad=-0.5); lab((X[i] + X[j]) / 2, -0.3, Qh[i, j], GREEN)
for i, p, q, rad, lx in [(0, (0.0, -0.07), (0.6, -0.92), 0.15, 0.17), (1, (1.05, -0.07), (1.05, -0.79), 0, 1.05),
                         (2, (2.1, -0.07), (1.5, -0.92), -0.15, 1.93)]:
    edge(axd, p, q, "death", rad=rad); lab(lx, -0.55, Qh[i, 3], GREY)
axd.text(0.08, 1.0, "Two-way clinical grammar\n(transition rates per year)", transform=axd.transAxes, fontsize=6.3, fontweight="bold", va="bottom")
panel(axd, "d", x=-0.01, y=1.04)

# ---- e: rank of all 36 seven-edge grammars
axe = fig.add_subplot(g2[0, 1])
vals = np.array(cav["null"]); masks = [tuple(sorted(map(tuple, m))) for m in cav["null_masks"]]
gclin = ((0, 1), (0, 3), (1, 0), (1, 2), (1, 3), (2, 1), (2, 3))
is_g = np.array([m == gclin for m in masks]); order = np.argsort(-vals)
v, gg = vals[order], is_g[order]; r = np.arange(1, len(v) + 1)
LO, HI = -3.70, -3.17
inr = v >= LO
pl = np.array([all((k, 3) in m for k in range(3)) for m in masks])[order]   # keeps a death edge from every state
axe.scatter(r[~gg & inr & pl], v[~gg & inr & pl], s=7, color=MID, lw=0, zorder=3)
axe.scatter(r[~gg & inr & ~pl], v[~gg & inr & ~pl], s=7, facecolor="white", edgecolor=MID, lw=0.5, zorder=3)
axe.scatter(r[~gg & ~inr], np.full((~gg & ~inr).sum(), LO + 0.006), s=8, marker="v", color=MID, lw=0, zorder=3)
axe.scatter(r[gg], v[gg], s=22, color=CMP["grammar"], edgecolor="white", lw=0.4, zorder=4)
for key in ["unconstrained", "data-selected", "ordinal"]:
    axe.axhline(cav["cv"][key], color=CMP[key], ls=CMP_LS[key], lw=0.8)
axe.annotate("Two-way grammar:\nrank 1 of 36\nand 1 of 15 with all death edges", xy=(1, v[gg][0]), xytext=(1.5, -3.495), fontsize=5.1, va="top",
             color=CMP["grammar"], arrowprops=dict(arrowstyle="-", color=CMP["grammar"], lw=0.5))
axe.text(29.5, LO + 0.004, f"{(~inr).sum()} grammars below range", fontsize=4.8, color=GREY, ha="right", va="bottom")
axe.set_xlim(0, 37); axe.set_ylim(LO, HI)
axe.set_xlabel("Rank among 36 seven-edge grammars"); axe.set_ylabel("Held-out log-likelihood per patient")
panel(axe, "e", x=-0.36, y=1.0)

# ---- f: advantage over the unconstrained model
axf = fig.add_subplot(g2[0, 2])
sz = np.array(cav["sizes"])
axf.axhline(0, color=CMP["unconstrained"], ls=CMP_LS["unconstrained"], lw=0.8)
for k, (key, ck, mk) in enumerate([("clinical", "grammar", "o"), ("data-selected", "data-selected", "^"),
                                   ("ordinal", "ordinal", "s")]):
    m = np.array([c[0] for c in cav["paired"][key]]); se = np.array([c[1] for c in cav["paired"][key]])
    axf.errorbar(sz * (1 + 0.05 * (k - 1)), m, yerr=1.96 * se, color=CMP[ck], marker=mk, ms=2.8, lw=0.9,
                 capsize=1.2, elinewidth=0.6, mec="white", mew=0.3)
axf.set_xscale("log"); axf.set_xticks(sz); axf.set_xticklabels([str(s) for s in sz]); axf.minorticks_off()
axf.set_xlabel("Training patients"); axf.set_ylabel("Log-likelihood gain over\nunconstrained model per patient")
panel(axf, "f", x=-0.36, y=1.0)
fig.legend(handles=[Line2D([], [], color=CMP["grammar"], marker="o", ms=3, lw=1.1, label="Prespecified grammar"),
                    Line2D([], [], color=CMP["unconstrained"], ls=CMP_LS["unconstrained"], lw=0.8, label="Unconstrained"),
                    Line2D([], [], color=CMP["data-selected"], ls=CMP_LS["data-selected"], marker="^", ms=3, lw=0.8,
                           label="Data-selected"),
                    Line2D([], [], color=CMP["ordinal"], ls=CMP_LS["ordinal"], marker="s", ms=3, lw=0.8, label="Ordinal")],
           loc="upper center", bbox_to_anchor=(0.62, 0.455), ncol=4, fontsize=5.3, columnspacing=1.2, handlelength=2.2)

# ---- g: observation model
axg = fig.add_subplot(g2[0, 3])
XL = (-3.48, -2.95)
spec = [("two-way + misclassification", 1.15, "o", True), ("two-way, states observed", 0.85, "s", False),
        ("one-way + misclassification", 0.15, "o", True), ("one-way, states observed", -0.15, "s", False)]
for key, y, mk, filled in spec:
    col = CMP["grammar"] if key.startswith("two") else BROWN
    mval = om["cv"][key]
    if mval < -100:
        axg.annotate("", xy=(XL[0], y), xytext=(XL[0] + 0.13, y),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=6))
        axg.text(XL[0] + 0.15, y, "impossible: regressions\nobserved in the data", fontsize=4.8, color=col, va="center")
        continue
    pf = np.array(om["per_fold"][key])
    axg.scatter(pf, y + np.linspace(-0.06, 0.06, len(pf)), s=5, color=col, alpha=0.4, lw=0)
    axg.scatter([mval], [y], s=22, marker=mk, facecolor=col if filled else "white", edgecolor=col, lw=0.9, zorder=4)
axg.set_yticks([1.0, 0.0]); axg.set_yticklabels(["Two-way\ngrammar", "One-way\n(irreversible)"])
axg.set_xlim(*XL); axg.set_ylim(-0.5, 2.0); axg.tick_params(axis="y", length=0)
axg.set_xlabel("Held-out log-likelihood per patient")
axg.legend(handles=[Line2D([], [], ls="", marker="s", ms=3.5, mfc="white", mec=GREY, label="Grades taken as true"),
                    Line2D([], [], ls="", marker="o", ms=3.5, mfc=GREY, mec=GREY, label="Adjacent-grade misclassification")],
           loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=5.0, ncol=1)
panel(axg, "g", x=-0.36, y=1.0)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
print("ll_G", round(ll_G, 3), "p", p_val)
