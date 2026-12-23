"""Fig. 2: evidence map of the 63 coded studies.

a, count matrix of state validation x transition structure, with row and column totals.
b, per research tradition, each study classified jointly: both / states validated only /
   transitions modelled only / neither.
Usage: python fig2_evidence.py coding_sheet.csv out_basename
"""
import csv, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import LinearSegmentedColormap
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from nmi_style import *

sheet, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(sheet)))
LINES = [("PHEN", "Phenotypes"), ("TRAJ", "Temporal phenotypes"), ("MSM", "Multistate and HMM"),
         ("ORDER", "Stage ordering"), ("DEEP", "Deep sequential"), ("CF", "Counterfactual and RL"),
         ("GEN", "Generative trajectory"), ("EWS", "Early warning"), ("STAGE", "Clinical staging"), ("TCM", "TCM")]
XS = ["none", "outcome", "treat"]
XL = ["Internal\nor none", "External or\noutcome-based", "Treatment\nresponse"]
YS = ["none", "descriptive", "learned", "compared", "prespec", "tested"]
YL = ["None", "Counted only", "Learned from data", "Learned, alternatives\ncompared", "Prespecified",
      "Prespecified and\ntested against alternatives"]
VAL = lambda r: r["valid"] != "none"
TR = lambda r: r["trans"] not in ("none", "descriptive")
M = np.array([[sum(r["valid"] == x and r["trans"] == y for r in rows) for x in XS] for y in YS])
both = sum(VAL(r) and TR(r) for r in rows)
cmap = LinearSegmentedColormap.from_list("counts", ["#FFFFFF", "#08306B"])

fig = plt.figure(figsize=(WIDTH, 82 * MM))

# ---- a: count matrix ----
ax = fig.add_axes([0.185, 0.19, 0.24, 0.64])
axt = fig.add_axes([0.185, 0.845, 0.24, 0.07])
axr = fig.add_axes([0.430, 0.19, 0.045, 0.64])
for j in range(6):
    for i in range(3):
        k = M[j, i]
        if j == 5:
            ax.add_patch(Rectangle((i - .5, j - .5), 1, 1, fc=tint(VERM, 0.9), ec="white", lw=1.5, hatch="////"))
            ax.text(i, j, "0", ha="center", va="center", fontsize=8, color=VERM, fontweight="bold")
            continue
        fc = cmap(0.08 + 0.8 * k / M.max()) if k else "white"
        ax.add_patch(Rectangle((i - .5, j - .5), 1, 1, fc=fc, ec="white" if k else LIGHT, lw=1.5 if k else .6))
        ax.text(i, j, str(k) if k else "–", ha="center", va="center", fontsize=8 if k else 7,
                color=("white" if k / M.max() > .45 else INK) if k else MID)
ax.add_patch(Rectangle((0.52, 1.52), 1.96, 3.96, fill=False, ec=INK, lw=1.0, ls=(0, (3, 1.5)), zorder=5))
ax.text(2.46, 1.6, f"Both: {both}", ha="right", va="bottom", fontsize=6, color=INK, zorder=6)
ax.set_xlim(-.5, 2.5); ax.set_ylim(-.5, 5.5)
ax.set_xticks(range(3)); ax.set_xticklabels(XL)
ax.set_yticks(range(6)); ax.set_yticklabels(YL); ax.tick_params(length=0)
ax.get_yticklabels()[5].set_color(VERM)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("State validation (more stringent →)")
ax.set_ylabel("Transition structure (more explicit →)")
axt.bar(range(3), M.sum(0), color=MID, width=.55); axt.set_xlim(-.5, 2.5); axt.set_ylim(0, 48); axt.axis("off")
for i, v in enumerate(M.sum(0)):
    axt.text(i, v + 2, str(v), ha="center", va="bottom", fontsize=6, color=GREY)
axr.barh(range(6), M.sum(1), color=MID, height=.55); axr.set_ylim(-.5, 5.5); axr.set_xlim(0, 48); axr.axis("off")
for j, v in enumerate(M.sum(1)):
    axr.text(v + 2, j, str(v), ha="left", va="center", fontsize=6, color=VERM if j == 5 else GREY)
fig_panel(fig, 0.008, 0.985, "a")

# ---- b: joint classification per research tradition ----
stats = {}
for c, n in LINES:
    sub = [r for r in rows if r["line"] == c]
    k = len(sub)
    b = sum(VAL(r) and TR(r) for r in sub)
    vo = sum(VAL(r) and not TR(r) for r in sub)
    mo = sum(TR(r) and not VAL(r) for r in sub)
    stats[c] = dict(n=n, k=k, both=b, vo=vo, mo=mo, ne=k - b - vo - mo,
                    d=(b + mo) / k - (b + vo) / k)
order = sorted(stats, key=lambda c: stats[c]["d"])
SEGS = [("both", "Both", INK), ("vo", "States validated only", STATE),
        ("mo", "Transitions modelled only", tint(TRANS, 0.35)), ("ne", "Neither", LIGHT)]
axb = fig.add_axes([0.725, 0.19, 0.255, 0.64])
y = np.arange(len(order))
for yy, c in zip(y, order):
    s, left = stats[c], 0
    for key, _, col in SEGS:
        w = 100 * s[key] / s["k"]
        axb.barh(yy, w, left=left, color=col, height=.64, ec="white", lw=.4)
        if s[key] and key != "ne" and w >= 9:
            axb.text(left + w / 2, yy, str(s[key]), ha="center", va="center", fontsize=6,
                     color=INK if key == "mo" else "white")
        left += w
axb.set_yticks(y); axb.set_yticklabels([f'{stats[c]["n"]} ({stats[c]["k"]})' for c in order])
axb.tick_params(axis="y", length=0); axb.spines["left"].set_visible(False)
axb.set_xlim(0, 100); axb.set_xticks([0, 50, 100]); axb.set_xlabel("Studies in research tradition (%)")
axb.legend(handles=[Patch(fc=c, label=f'{l} ({sum(stats[x][k] for x in stats)})') for k, l, c in SEGS],
           loc="lower center", bbox_to_anchor=(0.32, 1.01), ncol=2, fontsize=6, handlelength=1,
           columnspacing=0.8)
fig_panel(fig, 0.52, 0.985, "b")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
