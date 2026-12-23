"""Figure: conventional computation versus syndromic computing for one patient.

Numbers match the worked example in the text and are illustrative. The forecast
curves in panel b are computed exactly from a continuous-time Markov chain whose
generator obeys the four-phase grammar; the q_QY rate is calibrated so that the
48-h risk of ying-or-deeper is 0.25 under current care, and the formula lowers
q_QY and raises the ying-to-qi reversal so that it is 0.12.
"""
import sys
import logging
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.linalg import expm
from scipy.optimize import brentq
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from style import *

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
out = sys.argv[1]

ST = ["Wei", "Qi", "Ying", "Xue"]
ST_COL = ["#9DC3E6", BLUE, ORANGE, RED]


def generator(q_qy, q_yq, q_wq=0.6, q_yx=0.15, q_wy=0.04):
    Q = np.zeros((4, 4))
    Q[0, 1], Q[0, 2], Q[1, 2], Q[2, 1], Q[2, 3] = q_wq, q_wy, q_qy, q_yq, q_yx
    np.fill_diagonal(Q, -Q.sum(1))
    return Q


pi3 = np.array([0.20, 0.70, 0.10, 0.0])          # state distribution on day 3
deep = lambda Q, h: (pi3 @ expm(Q * h))[2:].sum()  # P(ying or xue) after h days
q_cur = brentq(lambda r: deep(generator(r, 0.10), 2.0) - 0.25, 1e-4, 5)
Q_cur = generator(q_cur, 0.10)
q_frm = brentq(lambda r: deep(generator(r, 0.60), 2.0) - 0.12, 1e-6, 5)
Q_frm = generator(q_frm, 0.60)

fig = plt.figure(figsize=(WIDTH, 128 * MM))
gs = GridSpec(2, 1, figure=fig, height_ratios=[0.82, 1.0], hspace=0.30,
              left=0.035, right=0.985, top=0.965, bottom=0.075)

# ======================= a: conventional =======================
axa = fig.add_subplot(gs[0]); axa.set_xlim(0, 180); axa.set_ylim(0, 50); axa.axis("off")
axa.add_patch(FancyBboxPatch((0, 0), 180, 50, boxstyle="round,pad=0,rounding_size=2.5",
                             fc="#F4F5F7", ec="none", zorder=0))
axa.text(2.5, 46.5, "a", fontsize=9, fontweight="bold", va="center")
axa.text(7, 46.5, "Conventional computation: each visit is mapped to a label or score",
         fontsize=7.2, fontweight="bold", va="center", color=INK)


def chip(ax, x, y, w, h, lines, ec, fc="white", fs=6.0, bold_first=True, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=fc, ec=ec, lw=0.8, zorder=z))
    n = len(lines)
    for k, ln in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (n - 1) * 2.1 - 4.2 * k, ln, ha="center", va="center",
                fontsize=fs, fontweight="bold" if (bold_first and k == 0) else "normal",
                color=INK, zorder=z + 1)


def arr(ax, p, q, col=GREY, ls="-", lw=0.8, ms=7, rad=0.0, z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0, zorder=z))


visits = [("Day 1", ["Fever, chills,", "floating pulse"], ["Wei pattern", "score 14"]),
          ("Day 3", ["High fever, thirst,", "flooding pulse"], ["Qi pattern", "score 18"]),
          ("Day 5", ["Fever at night,", "crimson tongue"], ["Ying pattern", "score 16"])]
xs = [8, 62, 116]
for (day, ev, lab), x in zip(visits, xs):
    axa.text(x + 22, 39.5, day, ha="center", fontsize=6.6, fontweight="bold", color=GREY)
    chip(axa, x, 25, 21, 10, ev, RULE, fs=5.6, bold_first=False)
    arr(axa, (x + 21.5, 30), (x + 25.5, 30))
    axa.text(x + 23.5, 32.6, "score", ha="center", fontsize=5, color=GREY)
    chip(axa, x + 26, 25, 21, 10, lab, GREY, fs=6.0)
    if day != "Day 5":
        xa = x + 48.5
        axa.plot([xa, xa + 12], [30, 30], color=RULE, lw=0.8, ls=(0, (2, 2)), zorder=1)
        axa.text(xa + 6, 30, "×", ha="center", va="center", fontsize=9, color=RED, zorder=3)
# disease model on day 3
chip(axa, 66, 9, 39, 9.5, ["Disease model", "pneumonia · 30-day mortality risk 8%"], GREY, fs=5.8)
arr(axa, (85.5, 24.5), (85.5, 18.8))
axa.text(30, 13.5, "No state is carried between visits;\nclassical transmission rules are not used.",
         ha="center", va="center", fontsize=5.8, color=RED, linespacing=1.25)
axa.text(150, 13.5, "Answers: what does the\npatient have now?", ha="center", va="center", fontsize=6.4,
         color=INK, fontweight="bold", linespacing=1.2)
axa.text(150, 5.0, "Day 5 is recognized only after it happens.", ha="center", va="center",
         fontsize=5.6, color=GREY)

# ======================= b: syndromic =======================
gsb = gs[1].subgridspec(1, 4, width_ratios=[1.15, 1.25, 0.9, 0.95], wspace=0.42)
axbg = fig.add_subplot(gs[1]); axbg.axis("off")
axbg.add_patch(FancyBboxPatch((-0.02, -0.11), 1.04, 1.17, boxstyle="round,pad=0,rounding_size=0.02",
                              transform=axbg.transAxes, fc=BLUE_L, ec="none", alpha=0.45, zorder=0,
                              clip_on=False))
axbg.text(-0.005, 1.025, "b", transform=axbg.transAxes, fontsize=9, fontweight="bold", va="center")
axbg.text(0.022, 1.025, "Syndromic computing: a state distribution evolves under a grammar and is forecast",
          transform=axbg.transAxes, fontsize=7.2, fontweight="bold", va="center")

# b1: state distributions
ax1 = fig.add_subplot(gsb[0]); ax1.set_facecolor("none")
pis = {"Day 1": [0.70, 0.25, 0.05, 0.0], "Day 3": list(pi3)}
for k, (d, p) in enumerate(pis.items()):
    left = 0
    for j, v in enumerate(p):
        if v > 0:
            ax1.barh(k, v, left=left, color=ST_COL[j], height=0.55, edgecolor="white", lw=0.6)
            if v >= 0.10:
                ax1.text(left + v / 2, k, f"{ST[j]}\n{v:.2f}", ha="center", va="center", fontsize=5.2,
                         color="white" if j in (1, 3) else INK, linespacing=1.0)
        left += v
ax1.set_yticks([0, 1]); ax1.set_yticklabels(["Day 1", "Day 3"]); ax1.invert_yaxis()
ax1.set_xlim(0, 1); ax1.set_xlabel(r"State distribution $\pi_t(s)$")
ax1.annotate("", xy=(0.5, 0.70), xytext=(0.5, 0.30),
             arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
ax1.text(0.53, 0.5, r"update with $Q$ constrained by $\mathcal{G}$", fontsize=5.4, va="center", color=INK)
ax1.spines["left"].set_visible(False); ax1.tick_params(axis="y", length=0)

# b2: forecast
ax2 = fig.add_subplot(gsb[1]); ax2.set_facecolor("none")
h = np.linspace(0, 2.0, 120)
r_cur = [deep(Q_cur, t) for t in h]; r_frm = [deep(Q_frm, t) for t in h]
ax2.plot(h * 24, r_cur, color=RED, lw=1.4, label="current care")
ax2.plot(h * 24, r_frm, color=GREEN, lw=1.4, ls=(0, (4, 2)), label="qi-clearing formula")
ax2.scatter([48, 48], [0.25, 0.12], color=[RED, GREEN], s=14, zorder=5, edgecolor="white", lw=0.5)
ax2.text(46, 0.262, "0.25", color=RED, fontsize=6, ha="right", va="bottom")
ax2.text(46, 0.108, "0.12", color=GREEN, fontsize=6, ha="right", va="top")
ax2.annotate("", xy=(51, 0.12), xytext=(51, 0.25),
             arrowprops=dict(arrowstyle="<->", color=GREY, lw=0.6, mutation_scale=5))
ax2.text(52.5, 0.185, "−0.13", fontsize=5.8, color=GREY, va="center")
ax2.set_xlim(0, 58); ax2.set_xticks([0, 12, 24, 36, 48])
ax2.set_ylim(0, 0.32)
ax2.set_xlabel("Hours after day-3 assessment")
ax2.set_ylabel("P(ying stage or deeper)")
ax2.legend(frameon=False, loc="upper left", handlelength=2.2)

# b3: transition proximity
ax3 = fig.add_subplot(gsb[2]); ax3.set_facecolor("none")
days = np.linspace(0, 3, 60)
prox = 0.25 + 0.55 / (1 + np.exp(-(days - 2.3) * 3.2))
ax3.plot(days, prox, color=ORANGE, lw=1.3)
ax3.axhline(0.6, color=GREY, lw=0.6, ls=(0, (2, 2)))
ax3.text(0.05, 0.62, "prespecified threshold", fontsize=5.2, color=GREY, va="bottom")
ax3.fill_between(days, prox, 0.6, where=prox > 0.6, color=ORANGE, alpha=0.18, lw=0)
ax3.set_xlim(0, 3); ax3.set_ylim(0, 1); ax3.set_xticks([0, 1, 2, 3])
ax3.set_xlabel("Day"); ax3.set_ylabel(r"Transition proximity ($\hat\kappa^{-1}$, CI)")

# b4: answers
ax4 = fig.add_subplot(gsb[3]); ax4.axis("off"); ax4.set_xlim(0, 1); ax4.set_ylim(0, 1)
ax4.text(0.0, 0.97, "Answers:", fontsize=6.6, fontweight="bold", va="top")
items = [("which state?", r"$\pi_t$: qi 0.70"), ("where is it heading?", "ying stage"),
         ("how soon?", "48-h risk 0.25"), ("what would change it?", "formula: −0.13"),
         ("is a transition near?", "proximity rising")]
for k, (q, a_) in enumerate(items):
    y = 0.82 - k * 0.17
    ax4.text(0.0, y, q, fontsize=6.0, color=INK, va="center")
    ax4.text(0.0, y - 0.075, a_, fontsize=6.0, color=BLUE, va="center", fontweight="bold")

for ax, L in [(ax1, ""), (ax2, ""), (ax3, "")]:
    pass

fig.savefig(f"{out}/fig_contrast.pdf"); fig.savefig(f"{out}/fig_contrast.png", dpi=300)
print("q_QY current", round(q_cur, 3), "formula", round(q_frm, 3))
