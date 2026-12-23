"""Level-3 pattern-by-treatment interaction theta in simulation (Supplementary Fig. 4; main-text Box 3).

Patients have one of two baseline patterns, a or b (equal prevalence), and are randomized 1:1 to the
treatment indicated for a (I_a) or to control. From either pattern the adverse state is reached at
0.08 per day and recovery at 0.10 per day (competing risks); I_a multiplies the a -> adverse intensity
by a hazard ratio of 0.4 and leaves b unchanged. Risk is counted at 14 days. Observed pattern labels
are the true pattern flipped with probability (1 - kappa)/2, so Cohen's kappa between observed and
true labels equals kappa.

theta_hat = [risk(I_a) - risk(control) in observed a] - [the same in observed b]   (main-text eq. 3)

Usage: python analysis/theta_simulation.py results
"""
import json
import sys
from math import erf, sqrt

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng(20261214)
LAM, R_REC, H, HR = 0.08, 0.10, 14.0, 0.4


def risk(lam):
    return lam / (lam + R_REC) * (1 - np.exp(-(lam + R_REC) * H))


theta_true = risk(LAM * HR) - risk(LAM)


def trial(n, kappa):
    s = rng.integers(0, 2, n)                    # 0 = pattern a, 1 = pattern b
    t = rng.integers(0, 2, n)                    # 1 = I_a, 0 = control
    y = rng.random(n) < risk(np.where((s == 0) & (t == 1), LAM * HR, LAM))
    obs = np.where(rng.random(n) < (1 - kappa) / 2, 1 - s, s)
    return obs, t, y


def theta_hat(obs, t, y):
    m = lambda g, tr: y[(obs == g) & (t == tr)].mean()
    return (m(0, 1) - m(0, 0)) - (m(1, 1) - m(1, 0))


def wald_p(obs, t, y):
    v = sum(p * (1 - p) / len(yy) for g in (0, 1) for tr in (0, 1)
            for yy in [y[(obs == g) & (t == tr)]] for p in [yy.mean()])
    z = theta_hat(obs, t, y) / np.sqrt(v)
    return 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))


# a: one trial against a permutation null of the state labels
obs, t, y = trial(800, 0.9)
th1 = theta_hat(obs, t, y)
null = np.array([theta_hat(rng.permutation(obs), t, y) for _ in range(5000)])
p1 = (1 + np.sum(np.abs(null) >= abs(th1))) / (1 + len(null))

# b, c: attenuation and power by label agreement and trial size
kaps = np.round(np.linspace(0, 1, 11), 2)
res = {}
for n in (400, 800, 1600):
    th = np.zeros((len(kaps), 500)); pw = np.zeros(len(kaps))
    for i, k in enumerate(kaps):
        ps = []
        for r in range(500):
            o, tt, yy = trial(n, k)
            th[i, r] = theta_hat(o, tt, yy); ps.append(wald_p(o, tt, yy))
        pw[i] = np.mean(np.array(ps) < 0.05)
    res[n] = dict(mean=th.mean(1).tolist(), lo=np.percentile(th, 2.5, axis=1).tolist(),
                  hi=np.percentile(th, 97.5, axis=1).tolist(), power=pw.tolist())

out_d = dict(theta_true=float(theta_true), trial_a=dict(n=800, kappa=0.9, theta_hat=float(th1), p=float(p1),
             null=null.tolist()), kappa=kaps.tolist(), by_size={str(n): v for n, v in res.items()})
json.dump(out_d, open(f"{out}/theta_simulation.json", "w"), indent=1)
print(f"true theta {theta_true:.3f}; one trial: theta_hat {th1:.3f}, permutation p {p1:.4f}")
for i, k in enumerate(kaps):
    print(f"kappa {k:.1f}: mean theta_hat {res[800]['mean'][i]:.3f}; power n=400/800/1600 "
          + "/".join(f"{res[n]['power'][i]:.2f}" for n in res))
print("power at kappa 0.56 (interpolated):", {n: round(float(np.interp(0.56, kaps, res[n]["power"])), 2) for n in res})
