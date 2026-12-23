"""Fig. 3: syndromic computing as stacked levels (schematic).
Evidence at the base; level 1 (state), level 2 (transition grammar) and level 3 (intervention) stacked
above it, aligned so that each state sits directly beneath its node in the grammar and its lane in the
trajectory. Usage: python fig3_stack.py out_basename"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse, FancyArrowPatch
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from nmi_style import *

out = sys.argv[1]
W, H = 180, 99
fig = plt.figure(figsize=(WIDTH, H * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

X0, PW, SK, PD = 52, 68, 27, 15          # plane origin, width, skew, depth
BASE = {"E": 2, 1: 32, 2: 54, 3: 76}
DEPTH = {"E": 24}
SX = [0.2, 0.5, 0.8]                       # state positions across every plane


def P(level, x, y):
    d = DEPTH.get(level, PD)
    return X0 + x * PW + y * SK, BASE[level] + y * d


def slab(level, col, fc, lw=0.8):
    pts = [P(level, 0, 0), P(level, 1, 0), P(level, 1, 1), P(level, 0, 1)]
    # thickness
    th = 1.6
    side = [P(level, 0, 0), P(level, 1, 0), (P(level, 1, 0)[0], P(level, 1, 0)[1] - th),
            (P(level, 0, 0)[0], P(level, 0, 0)[1] - th)]
    rs = [P(level, 1, 0), P(level, 1, 1), (P(level, 1, 1)[0], P(level, 1, 1)[1] - th),
          (P(level, 1, 0)[0], P(level, 1, 0)[1] - th)]
    ax.add_patch(Polygon(side, closed=True, fc=tint(col, 0.55) if col != MID else "#CFCFCF", ec="none", zorder=1))
    ax.add_patch(Polygon(rs, closed=True, fc=tint(col, 0.7) if col != MID else "#DDDDDD", ec="none", zorder=1))
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=col, lw=lw, zorder=2, joinstyle="round"))


def arr(p, q, col, ls="-", rad=0.0, lw=0.9, ms=6, z=6, sa=0, sb=0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=sa, shrinkB=sb, zorder=z))


# ------------------------------------------------------------------ vertical guides (behind)
for x in SX:
    a, b = P(1, x, 0.5), P(3, x, 0.5)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=MID, lw=0.5, ls=(0, (1.5, 1.5)), zorder=0.5)

# ------------------------------------------------------------------ evidence
slab("E", MID, PALE)
rng = np.random.default_rng(7)
from matplotlib.patches import FancyBboxPatch, Circle


def ic_person(cx, cy, c, k):
    ax.add_patch(Circle((cx, cy + 1.3 * k), 0.95 * k, fc=c, ec="none", zorder=4))
    ax.add_patch(FancyBboxPatch((cx - 1.6 * k, cy - 1.9 * k), 3.2 * k, 2.4 * k,
                                boxstyle=f"round,pad=0,rounding_size={1.1 * k}", fc=c, ec="none", zorder=4))


def ic_frame(cx, cy, c, k):
    ax.add_patch(FancyBboxPatch((cx - 2.2 * k, cy - 1.8 * k), 4.4 * k, 3.6 * k,
                                boxstyle=f"round,pad=0,rounding_size={0.5 * k}", fc="white", ec=c, lw=0.5, zorder=4))


def ic_lab(cx, cy, c, k):
    ic_frame(cx, cy, c, k)
    xs = np.linspace(-1.7, 1.7, 7) * k; ys = np.array([-0.9, -0.4, -0.7, 0.2, 0.0, 0.9, 1.1]) * k
    ax.plot(cx + xs, cy + ys, color=c, lw=0.5, zorder=5)


def ic_wave(cx, cy, c, k):
    ic_frame(cx, cy, c, k)
    t = np.linspace(-1.8, 1.8, 60)
    y = 0.25 * np.sin(6 * t) + 1.1 * np.exp(-((t - 0.2) / 0.12) ** 2) - 0.4 * np.exp(-((t - 0.45) / 0.1) ** 2)
    ax.plot(cx + t * k, cy + (y - 0.3) * k, color=c, lw=0.5, zorder=5)


def ic_note(cx, cy, c, k):
    ax.add_patch(Polygon([(cx - 1.6 * k, cy - 2 * k), (cx + 1.6 * k, cy - 2 * k), (cx + 1.6 * k, cy + 1.2 * k),
                          (cx + 0.8 * k, cy + 2 * k), (cx - 1.6 * k, cy + 2 * k)], closed=True, fc="white", ec=c,
                         lw=0.5, zorder=4))
    for q, yy in enumerate([1.0, 0.2, -0.6, -1.3]):
        ax.plot([cx - 1.0 * k, cx + (0.9 if q < 3 else 0.2) * k], [cy + yy * k] * 2, color=c, lw=0.4, zorder=5)


def ic_pill(cx, cy, c, k):
    a = np.deg2rad(35); u = np.array([np.cos(a), np.sin(a)]); L, R = 3.6 * k, 0.9 * k
    p1 = np.array([cx, cy]) - u * (L / 2 - R); p2 = np.array([cx, cy]) + u * (L / 2 - R)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=c, lw=R * 2 * 2.83, solid_capstyle="round", zorder=4)
    mid = (p1 + p2) / 2
    ax.plot([mid[0], p2[0]], [mid[1], p2[1]], color=tint(c, 0.55), lw=R * 2 * 2.83, solid_capstyle="round",
            zorder=5)


EV = [(0.13, ic_person, "Signs", "ticks", 9), (0.32, ic_lab, "Labs", "ticks", 5),
      (0.51, ic_wave, "Waveforms", "wave", 0), (0.70, ic_note, "Notes", "ticks", 4),
      (0.89, ic_pill, "Treatment", "bar", 0)]
OBS = []
NOW = 0.6
for yy, icon, name, kind, n in EV:
    lx, ly = P("E", 0, yy)
    icon(lx - 4.2, ly, GREY if name != "Treatment" else TREAT, 0.8)
    ax.text(lx - 7.8, ly, name, fontsize=6.3, ha="right", va="center", color=INK if name != "Treatment" else TREAT)
    if kind == "ticks":
        for t in np.sort(rng.uniform(0.06, 0.95, n)):
            OBS.append((t, yy))
            a = P("E", t, yy)
            ax.plot([a[0], a[0]], [a[1] - 0.6, a[1] + 0.6], color=GREY, lw=0.8, zorder=3)
    elif kind == "wave":
        for a0, b0 in [(0.08, 0.26), (0.42, 0.58)]:
            OBS.append((0.52, yy))
            tw = np.linspace(a0, b0, 120)
            yv = 0.45 * np.sin(tw * 90) * np.exp(-((tw - (a0 + b0) / 2) / 0.07) ** 2) + 0.15 * np.sin(tw * 240)
            pts = [P("E", t, yy) for t in tw]
            ax.plot([p[0] for p in pts], [p[1] + v for p, v in zip(pts, yv)], color=GREY, lw=0.5, zorder=3)
    else:
        a, b = P("E", 0.64, yy), P("E", 0.82, yy)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=TREAT, lw=2.2, solid_capstyle="butt", zorder=3)
# evidence feeding the state: a few faint rays converging on S2
a, b = P("E", NOW, 0.02), P("E", NOW, 0.98)
ax.plot([a[0], b[0]], [a[1], b[1]], color=STATE, lw=0.7, ls=(0, (3, 1.5)), zorder=3)
ax.text(a[0], a[1] - 1.0, "now", fontsize=6.3, color=STATE, ha="center", va="top")
for t, yy in OBS:
    if NOW - 0.3 <= t <= NOW:
        a = P("E", t, yy); b = P(1, SX[1], 0.5)
        ax.plot([a[0], b[0]], [a[1] + 0.7, b[1] - 2.2], color=tint(STATE, 0.4), lw=0.5, zorder=2.5)
        ax.add_patch(Ellipse(a, 1.3, 1.3, fc=STATE, ec="none", zorder=3.5))

# ------------------------------------------------------------------ level 1: states as posterior clouds
slab(1, STATE, tint(STATE, 0.92))
for x, w in zip(SX, [0.25, 1.0, 0.45]):
    cx, cy = P(1, x, 0.5)
    for s, a in [(1.0, 0.18), (0.72, 0.3), (0.45, 0.55)]:
        ax.add_patch(Ellipse((cx, cy), 15 * s, 5.6 * s, fc=STATE, ec="none", alpha=a * w, zorder=3))
    ax.text(cx, cy, f"S$_{SX.index(x) + 1}$", fontsize=8.3, ha="center", va="center", zorder=4,
            color="white" if w > 0.9 else STATE, fontweight="bold")


tx_, ty_ = P(1, 0.05, 0.86)
ax.text(tx_, ty_, r"shading $\propto\, p(S_k \mid \mathbf{e}_{\leq t})$", fontsize=6.6, color=STATE,
        ha="left", va="center", zorder=4)

# ------------------------------------------------------------------ level 2: grammar
slab(2, TRANS, tint(TRANS, 0.92))
nodes = [P(2, x, 0.5) for x in SX]
for k, (cx, cy) in enumerate(nodes):
    ax.add_patch(Ellipse((cx, cy), 7.0, 4.2, fc="white", ec=TRANS, lw=1.0, zorder=5))
    ax.text(cx, cy, f"S$_{k + 1}$", fontsize=7.7, ha="center", va="center", color=TRANS, fontweight="bold", zorder=6)
arr(nodes[0], nodes[1], INK, sa=10, sb=10)
arr(nodes[1], nodes[2], INK, sa=10, sb=10)
arr(P(2, SX[0], 0.62), P(2, SX[2], 0.62), ORANGE, ls=(0, (3, 1.5)), rad=-0.35, sa=6, sb=6)
arr(P(2, SX[2], 0.38), P(2, SX[1], 0.38), TRANS, ls=(0, (1, 1)), rad=-0.45, sa=6, sb=6)
ex, ey = P(2, 0.95, 0.86)
ax.add_patch(Ellipse((ex, ey), 6.2, 3.4, fc=PALE, ec=MID, lw=0.7, zorder=5))
ax.text(ex, ey, "exit", fontsize=6.3, color=GREY, ha="center", va="center", zorder=6)
arr(nodes[2], (ex, ey), MID, ls=(0, (2, 1)), lw=0.7, sa=8, sb=6)
# proximity: halo where the next transition is near
for lw_, a in [(8, 0.14), (5, 0.25), (3, 0.45)]:
    ax.plot([nodes[1][0] + 4, nodes[2][0] - 4], [nodes[1][1], nodes[2][1]], color=PROX, lw=lw_, alpha=a,
            solid_capstyle="round", zorder=4)

# ------------------------------------------------------------------ level 3: trajectory and treatment
slab(3, TREAT, tint(TREAT, 0.93))
for k, x in enumerate(SX):
    cx, cy = P(3, x, 0.5)
    ax.add_patch(Ellipse((cx, cy), 9.0, 3.6, fc=tint(TREAT, 0.75), ec="none", zorder=3))
def path(pts, n=80):
    pts = np.array(pts); t = np.linspace(0, 1, len(pts)); u = np.linspace(0, 1, n)
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(t, pts)
    return [P(3, a, b) for a, b in cs(u)]
pre = path([(0.08, 0.30), (0.2, 0.5), (0.35, 0.48), (0.5, 0.5), (0.64, 0.52)])
ax.plot(*zip(*pre), color=INK, lw=1.2, zorder=5, solid_capstyle="round")
unt = path([(0.64, 0.52), (0.8, 0.5), (0.93, 0.45)], 40)
ax.plot(*zip(*unt), color=GREY, lw=0.9, ls=(0, (3, 1.5)), zorder=5)
trt = path([(0.64, 0.52), (0.70, 0.30), (0.62, 0.13), (0.53, 0.20), (0.505, 0.36)], 70)
ax.plot(*zip(*trt[:-4]), color=TREAT, lw=1.3, zorder=5)
arr(trt[-6], trt[-1], TREAT, lw=1.3, ms=7)
ax.add_patch(Ellipse(pre[-1], 3.4, 2.1, fc=TREAT, ec="white", lw=0.6, zorder=6))
ax.text(pre[-1][0], pre[-1][1] + 1.6, "treatment", fontsize=6.3, color=TREAT, ha="center", va="bottom")
ax.text(trt[25][0] + 1.6, trt[25][1] - 0.2, "treated", fontsize=6.6, color=TREAT, ha="left", va="top")
ax.text(unt[-1][0] + 1.0, unt[-1][1] + 0.8, "untreated", fontsize=6.6, color=GREY, ha="left", va="bottom")

# ------------------------------------------------------------------ build-up arrow
ax.add_patch(FancyArrowPatch((45.5, 12), (45.5, 88), arrowstyle="-|>", mutation_scale=7, color=MID, lw=0.7, zorder=1))
ax.text(43.6, 50, "each level builds on the one below", fontsize=6.3, color=GREY, rotation=90, ha="center",
        va="center")

# ------------------------------------------------------------------ left labels
LX = 3
lab = [(3, TREAT, "3  Intervention", "treatment redirects\nthe trajectory"),
       (2, TRANS, "2  Transitions", "a stated grammar constrains\nhow states may change"),
       (1, STATE, "1  State", "a clinical state inferred\nfrom partial evidence"),
       ("E", GREY, "Evidence", "measured irregularly;\nwhen and how often is\nitself informative")]
for lv, col, name, desc in lab:
    y = BASE[lv] + DEPTH.get(lv, PD) * (0.38 if lv == 1 else 0.55)
    ax.text(LX, y + 1.2, name, fontsize=8.8, fontweight="bold", color=col, va="bottom")
    ax.text(LX, y + 0.4, desc, fontsize=6.6, color=INK, va="top", linespacing=1.15)

# ------------------------------------------------------------------ proximity line under level 2 text
y2 = BASE[2] + PD * 0.55
for k, (lbl, c, ls) in enumerate([("progression", INK, "-"), ("skipped stage", ORANGE, (0, (3, 1.5))),
                                  ("reversal", TRANS, (0, (1, 1))), ("proximity to transition", PROX, "glow")]):
    yy = y2 - 6.6 - k * 2.8
    if ls == "glow":
        for lw_, a in [(5, 0.2), (3, 0.45)]:
            ax.plot([LX + 0.3, LX + 3.6], [yy, yy], color=PROX, lw=lw_, alpha=a, solid_capstyle="round")
    else:
        ax.plot([LX, LX + 3.9], [yy, yy], color=c, lw=0.9, ls=ls)
    ax.text(LX + 5.0, yy, lbl, fontsize=6.3, va="center", color=PROX if ls == "glow" else INK)

# ------------------------------------------------------------------ right labels: tests and the gap
RX = 151
ax.text(RX - 1.5, BASE[3] + PD + 2.0, "Evaluated by", fontsize=6.6, color=GREY, style="italic", va="bottom")
tests = [(3, [(TREAT, "Intervention response")]),
         (2, [(TRANS, "Transition validity"), (PROX, "Early warning")]),
         (1, [(STATE, "Construct validity"), (STATE, "Robustness"), (STATE, "Temporal coherence"),
              (STATE, "Transport"), (STATE, "Contestability"), (STATE, "Utility")])]
for lv, items in tests:
    y = BASE[lv] + PD * 0.55 + (len(items) - 1) * 1.35
    for k, (col, t) in enumerate(items):
        yy = y - k * 2.7
        ax.plot([RX - 1.5, RX - 0.2], [yy, yy], color=col, lw=1.6, solid_capstyle="butt")
        ax.text(RX + 0.6, yy, t, fontsize=6.6, color=INK, va="center")
y = BASE[2] + PD * 0.55 - 5.2
ax.text(RX - 1.5, y, "0 of 63 studies tested a\nstated grammar against\nmatched alternatives", fontsize=6.6, color=VERM,
        fontweight="bold", va="top", linespacing=1.15)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
