"""Supplementary Fig. 2 (originally drafted as Fig. 2): from health to disease -- landscape, critical slowing down and DNB signals.

All curves are computed from a stated model (tilted double-well potential and a
linear Gaussian network); nothing here is clinical data.
"""
import sys
import logging
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from style import *

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
rng = np.random.default_rng(7)
out = sys.argv[1]

# ---------------- model ----------------
# U(z;P) = z^4/4 - z^2/2 - P z ; left well = health, right well = disease.
U = lambda z, P: z**4 / 4 - z**2 / 2 - P * z
dU = lambda z, P: z**3 - z - P
d2U = lambda z, P: 3 * z**2 - 1
P_C = 2 / (3 * np.sqrt(3))            # saddle-node: health well disappears


def roots(P):
    r = np.roots([1, 0, -1, -P])
    return np.sort(r[np.abs(r.imag) < 1e-9].real)


def left_min(P):
    r = roots(P)
    return r[0] if len(r) == 3 else None


def right_min(P):
    return roots(P).max()


stageP = [-0.25, 0.10, 0.34, 0.50]
ABBR = ["H", "SH", "DS", "D"]

fig = plt.figure(figsize=(WIDTH, 112 * MM))
gs = GridSpec(2, 12, figure=fig, height_ratios=[1.0, 1.25], hspace=0.55, wspace=1.4,
              left=0.06, right=0.985, top=0.92, bottom=0.10)

# ---------------- a: four landscapes ----------------
z = np.linspace(-1.75, 1.75, 400)
for k, (P, name, col) in enumerate(zip(stageP, STAGES, STAGE_COL)):
    ax = fig.add_subplot(gs[0, 3 * k:3 * k + 3])
    u = U(z, P)
    ax.fill_between(z, u, 1.3, color=col, alpha=0.06, lw=0)
    ax.plot(z, u, color=col, lw=1.5, solid_capstyle="round")
    zm = left_min(P) if k < 3 else right_min(P)
    ax.scatter([zm], [U(zm, P) + 0.075], s=24, color=col, edgecolor="white", lw=0.6, zorder=5)
    if k < 3:
        saddle = roots(P)[1]
        ub, um = U(saddle, P), U(zm, P)
        ax.plot([zm - 0.35, saddle], [ub, ub], color=GREY, lw=0.5, ls=(0, (2, 1.5)))
        ax.annotate("", xy=(zm - 0.3, ub), xytext=(zm - 0.3, um),
                    arrowprops=dict(arrowstyle="<->", color=GREY, lw=0.6, shrinkA=0, shrinkB=0,
                                    mutation_scale=5))
        ax.text(zm - 0.36, (ub + um) / 2 - 0.02, f"$\\Delta U$ = {ub - um:.2f}", fontsize=5.5,
                color=GREY, ha="right", va="center")
        ax.text(0.97, 0.06, f"$\\kappa$ = {d2U(zm, P):.2f}", transform=ax.transAxes, fontsize=5.5,
                color=GREY, ha="right")
    else:
        ax.text(0.04, 0.06, "health basin lost", transform=ax.transAxes, fontsize=5.5, color=GREY)
    ax.set_ylim(-0.75, 1.3); ax.set_xlim(-1.75, 1.75)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines["left"].set_visible(k == 0); ax.spines["bottom"].set_color(RULE)
    if k == 0:
        ax.set_ylabel("Potential $U(z)$")
        panel_label(ax, "a", x=-0.16)
    ax.set_title(name, color=col, fontweight="bold", pad=3, linespacing=1.0)
    ax.text(0.04, 0.92, f"$P$ = {P:+.2f}", transform=ax.transAxes, fontsize=5.5, color=GREY)
    if k < 3:
        ax.annotate("", xy=(3.05, 0.5), xytext=(1.85, 0.5), xycoords="data",
                    arrowprops=dict(arrowstyle="-|>", color=RULE, lw=0.8, mutation_scale=7),
                    annotation_clip=False)
fig.text(0.52, 0.505, "State variable $z$   (left basin: health; right basin: disease)", ha="center",
         color=GREY, fontsize=6)

# ---------------- b: simulated trajectory ----------------
dt, T, sigma = 0.01, 1600.0, 0.16
n = int(T / dt)
Pt = np.linspace(-0.25, 0.50, n)
zt = np.empty(n); zt[0] = left_min(-0.25)
noise = rng.standard_normal(n) * np.sqrt(dt) * sigma
for i in range(1, n):
    zt[i] = zt[i - 1] - dU(zt[i - 1], Pt[i - 1]) * dt + noise[i]
t = np.arange(n) * dt
cross = np.argmax(zt > 0.3)          # first passage into the disease basin
ts, zs = t[::50], zt[::50]

axb = fig.add_subplot(gs[1, 0:5])
bounds = [0, np.interp(0.0, Pt, t), np.interp(0.22, Pt, t), t[cross], T]
for k in range(4):
    axb.axvspan(bounds[k], bounds[k + 1], color=STAGE_COL[k], alpha=0.10, lw=0)
    axb.text((bounds[k] + bounds[k + 1]) / 2, 1.72, ABBR[k], ha="center",
             fontsize=6, color=STAGE_COL[k], fontweight="bold")
axb.plot(ts, zs, color=INK, lw=0.45)
axb.axvline(t[cross], color=RED, lw=0.8, ls=(0, (3, 2)))
axb.text(t[cross] - 15, -1.65, "transition", color=RED, fontsize=5.5, ha="right")
axb.set_xlim(0, T); axb.set_ylim(-1.8, 1.95)
axb.set_xlabel("Time (arbitrary units)"); axb.set_ylabel("State $z(t)$")
top = axb.secondary_xaxis("top", functions=(lambda x: -0.25 + 0.75 * x / T,
                                             lambda p: (p + 0.25) * T / 0.75))
top.set_xticks([-0.2, 0.0, 0.2, 0.4]); top.tick_params(colors=GREY, labelsize=5.5, length=2)
top.spines["top"].set_color(GREY)
top.set_xlabel("Control parameter $P(t)$", color=GREY, fontsize=6, labelpad=2)
panel_label(axb, "b", x=-0.13, y=1.12)

# ---------------- c: critical slowing down ----------------
sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 5:8], hspace=0.18)
win, stepw, lag = int(150 / dt), int(8 / dt), int(1.0 / dt)
idx = np.arange(win, cross - int(5 / dt), stepw)
var, ac, Pc = [], [], []
for j in idx:
    seg = zt[j - win:j]
    tt = np.arange(win)
    seg = seg - np.polyval(np.polyfit(tt, seg, 1), tt)       # linear detrend
    s = seg[::lag]
    var.append(seg.var()); ac.append(np.corrcoef(s[:-1], s[1:])[0, 1]); Pc.append(Pt[j - win // 2])
Pc = np.array(Pc)
kap = np.array([d2U(left_min(p), p) for p in Pc])
axc1 = fig.add_subplot(sub[0]); axc2 = fig.add_subplot(sub[1], sharex=axc1)
axc1.plot(Pc, var, color=BLUE, lw=1.0, label="estimated")
axc1.plot(Pc, sigma**2 / (2 * kap), color=BLUE, lw=0.8, ls=(0, (3, 1.5)), label=r"theory $\sigma^2/2\kappa$")
axc1.set_ylabel("Variance")
axc1.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.1)
plt.setp(axc1.get_xticklabels(), visible=False)
axc2.plot(Pc, ac, color=ORANGE, lw=1.0, label="estimated")
axc2.plot(Pc, np.exp(-kap * 1.0), color=ORANGE, lw=0.8, ls=(0, (3, 1.5)), label=r"theory $e^{-\kappa\Delta}$")
axc2.set_ylabel("Lag-1 AC"); axc2.set_xlabel("Control parameter $P$")
axc2.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.1)
for a in (axc1, axc2):
    a.axvspan(0.22, Pc.max(), color=ORANGE, alpha=0.10, lw=0)
panel_label(axc1, "c", x=-0.36, y=1.12)

# ---------------- d: DNB indicators ----------------
subd = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 9:12], hspace=0.18)
m, nD, N, reps, dlt = 40, 8, 60, 200, 0.2
lam = []
for k, P in enumerate(stageP):
    zm = left_min(P) if k < 3 else right_min(P)
    lam.append(np.exp(-d2U(zm, P) * dlt))
res = np.zeros((4, 4))
for k, l in enumerate(lam):
    acc = []
    for _ in range(reps):
        y = rng.standard_normal(N) * np.sqrt(1 / (1 - l**2))       # critical mode
        w = rng.uniform(0.7, 1.0, nD)
        XD = np.outer(y, w) + 1.0 * rng.standard_normal((N, nD))    # dominant (DNB) group
        XO = rng.standard_normal((N, m - nD)) + 0.05 * y[:, None]   # rest of the network
        C = np.corrcoef(np.hstack([XD, XO]).T)
        sd_in = XD.std(0).mean()
        pcc_in = np.abs(C[:nD, :nD][np.triu_indices(nD, 1)]).mean()
        pcc_out = np.abs(C[:nD, nD:]).mean()
        acc.append([sd_in, pcc_in, pcc_out, sd_in * pcc_in / pcc_out])
    res[k] = np.mean(acc, 0)
xs = np.arange(4)
axd1 = fig.add_subplot(subd[0]); axd2 = fig.add_subplot(subd[1], sharex=axd1)
axd1.plot(xs, res[:, 1], color=TEAL, marker="s", ms=3, lw=0.9, mec="white", mew=0.4, label="PCC$_{in}$")
axd1.plot(xs, res[:, 2], color=GREY, marker="^", ms=3, lw=0.9, mec="white", mew=0.4, label="PCC$_{out}$")
axd1.plot(xs, res[:, 0] / res[:, 0].max(), color=BLUE, marker="o", ms=3, lw=0.9, mec="white", mew=0.4,
          label="SD$_{in}$ (scaled)")
axd1.set_ylim(0, 1.05); axd1.set_ylabel("Index")
axd1.legend(frameon=False, fontsize=5.5, loc="center left", bbox_to_anchor=(0.0, 0.62),
            handlelength=1.3, borderaxespad=0.1)
plt.setp(axd1.get_xticklabels(), visible=False)
bars = axd2.bar(xs, res[:, 3], color=STAGE_COL, width=0.62, edgecolor="none")
axd2.set_ylabel("CI"); axd2.set_xticks(xs); axd2.set_xticklabels(ABBR)
for tl, c in zip(axd2.get_xticklabels(), STAGE_COL):
    tl.set_color(c); tl.set_fontweight("bold")
axd2.set_xlabel("Stage")
axd2.text(2, res[2, 3] * 1.02, "peak", ha="center", va="bottom", fontsize=5.5, color=ORANGE)
axd2.set_ylim(0, res[:, 3].max() * 1.25)
panel_label(axd1, "d", x=-0.36, y=1.12)

fig.savefig(f"{out}/fig_landscape.pdf"); fig.savefig(f"{out}/fig_landscape.png", dpi=300)
print("lambda", np.round(lam, 3), "res", np.round(res, 3), "cross P", round(Pt[cross], 3))
