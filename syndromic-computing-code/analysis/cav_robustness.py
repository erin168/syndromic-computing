"""Robustness of the CAV grammar test to how the alternatives and the model are specified.

(1) Plausible alternatives only: rank of the two-way grammar among the 15 seven-edge grammars that keep
    a death edge from every living state (deaths are observed from all three), with its margin over the
    best of them. Taken from results/cav_results.json (main analysis, soft constraints, eps = 1e-3).
(2) Hard constraints: the same 36-grammar comparison with non-admissible rates exactly zero (eps = 0).
(3) Time-inhomogeneous intensities: piecewise-constant generators before and after 5 years from
    transplant, each grammar constraining both periods (soft constraints, eps = 1e-3).
Each comparison uses the five cross-validation folds of the main analysis (seed 2026).

Usage: python analysis/cav_robustness.py data/cav.csv results
"""
import itertools
import json
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
import numpy as np
from scipy.optimize import minimize

from cav_core import DEATH, EDGES, G_CLIN, fit_panel, generator, intervals, load, panel_loglik, transition_matrices

src, out = _sys.argv[1], _sys.argv[2]
pats = load(src)
pids = np.array(sorted(pats))
ALL = [tuple(sorted(m)) for m in itertools.combinations(EDGES, 7)]
CLIN = tuple(sorted(G_CLIN))
PLAUS = [m for m in ALL if all((s, DEATH) in m for s in range(3))]
CUT = 5.0
res = {}

# ------------------------------------------------------------------ (1) plausible subset of the main analysis
main = json.load(open(f"{out}/cav_results.json"))
ll_main = {tuple(sorted(map(tuple, m))): v for m, v in zip(main["null_masks"], main["null"])}
others = [ll_main[m] for m in PLAUS if m != CLIN]
res["plausible"] = dict(n_grammars=len(PLAUS), rank=1 + int(sum(o > ll_main[CLIN] for o in others)),
                        margin=ll_main[CLIN] - max(others), min_rank_p=1 / len(PLAUS))
print("plausible subset:", res["plausible"], flush=True)

rng = np.random.default_rng(2026)
folds = np.array_split(rng.permutation(pids), 5)


def cv(score_fn):
    ll = {m: 0.0 for m in ALL}
    for f in range(5):
        test = folds[f]
        train = np.concatenate([folds[g] for g in range(5) if g != f])
        for m in ALL:
            ll[m] += score_fn(m, train, test)
    return {m: v / len(pids) for m, v in ll.items()}


def summarize(ll, name):
    others = [ll[m] for m in ALL if m != CLIN]
    feasible = [m for m in ALL if ll[m] > -50]
    r = dict(rank=1 + int(sum(o > ll[CLIN] for o in others)), n_grammars=len(ALL), ll_clin=ll[CLIN],
             margin=ll[CLIN] - max(others), n_compatible=len(feasible),
             best=[list(map(list, m)) for m in sorted(ALL, key=lambda m: -ll[m])[:3]])
    print(name, {k: v for k, v in r.items() if k != "best"}, flush=True)
    return r


# ------------------------------------------------------------------ (2) hard constraints
def hard(m, train, test):
    Q = fit_panel(m, *intervals(pats, train), eps=0.0)
    return panel_loglik(Q, *intervals(pats, test))


res["hard_constraints"] = summarize(cv(hard), "hard constraints:")


# ------------------------------------------------------------------ (3) piecewise-constant intensities
def intervals_t(pid_list):
    a, b, t0, t1 = [], [], [], []
    for p in pid_list:
        t, s = pats[p]
        k = np.diff(t) > 0
        a.append(s[:-1][k]); b.append(s[1:][k]); t0.append(t[:-1][k]); t1.append(t[1:][k])
    return [np.concatenate(x) for x in (a, b, t0, t1)]


def pw_loglik(Q1, Q2, a, b, t0, t1):
    n = len(a); P = np.empty((n, 4, 4))
    e1, e2 = t1 <= CUT, t0 >= CUT
    cr = ~(e1 | e2)
    P[e1] = transition_matrices(Q1, t1[e1] - t0[e1])
    P[e2] = transition_matrices(Q2, t1[e2] - t0[e2])
    if cr.any():
        P[cr] = np.einsum("nij,njk->nik", transition_matrices(Q1, CUT - t0[cr]), transition_matrices(Q2, t1[cr] - CUT))
    P = np.clip(P, 1e-300, None)
    alive = b != DEATH
    ll = np.log(P[np.arange(n), a, b])[alive].sum()
    d = ~alive
    qd = np.where((t1[d] <= CUT)[:, None], Q1[:3, DEATH][None, :], Q2[:3, DEATH][None, :])
    Pd = P[d][:, :, :3][np.arange(d.sum()), a[d]]
    return ll + np.log(np.clip((Pd * qd).sum(1), 1e-300, None)).sum()


def fit_pw(m, data, A=1.0, B=0.1, eps=1e-3):
    edges = [e for e in EDGES if e in m]; k = len(edges)

    def nlp(x):
        q1, q2 = np.exp(x[:k]), np.exp(x[k:])
        Q1 = generator(dict(zip(edges, q1)), m, eps); Q2 = generator(dict(zip(edges, q2)), m, eps)
        return -(pw_loglik(Q1, Q2, *data) + ((A - 1) * x - B * np.r_[q1, q2]).sum() + x.sum())

    r = minimize(nlp, np.full(2 * k, np.log(0.1)), method="L-BFGS-B", bounds=[(-9, 3)] * (2 * k))
    return (generator(dict(zip(edges, np.exp(r.x[:k]))), m, eps), generator(dict(zip(edges, np.exp(r.x[k:]))), m, eps))


def piecewise(m, train, test):
    Q1, Q2 = fit_pw(m, intervals_t(train))
    return pw_loglik(Q1, Q2, *intervals_t(test))


res["piecewise_5y"] = summarize(cv(piecewise), "piecewise (cut 5 y):")
# homogeneous vs piecewise for the two-way grammar
res["piecewise_5y"]["ll_clin_homogeneous"] = ll_main[CLIN]
json.dump(res, open(f"{out}/cav_robustness.json", "w"), indent=1)
