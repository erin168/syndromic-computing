"""Does the conclusion depend on the observation model? (main-text Fig. 4g)

Four models are compared by five-fold cross-validated held-out log-likelihood per patient:
  two-way grammar, states observed without error
  one-way (irreversible) grammar, states observed without error
  one-way grammar + misclassification between adjacent angiographic grades (hidden Markov model)
  two-way grammar + the same misclassification model
Grammars are hard constraints here (rates of non-admissible edges are exactly zero). Under the
one-way grammar with error-free states, any observed regression has probability zero; such a fold is
scored as -1e12 in total (reported per patient), i.e. the model is incompatible with the data.

Hidden Markov likelihood: everyone starts in state 0 (no CAV) at the first examination; grade
i in {0, 1, 2} is observed as an adjacent grade with probabilities e_{i,i+-1}; death is observed
exactly, at its time. Rates take a Gamma(1, 0.1) prior; misclassification probabilities are
estimated by maximum likelihood on a logit scale, with four random restarts.

Usage: python analysis/cav_observation_model.py data/cav.csv results
"""
import json
import sys

import numpy as np
from scipy.optimize import minimize

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from cav_core import DEATH, EDGES, G_CLIN, G_ONEWAY, S, generator, intervals, load, panel_loglik, transition_matrices

src, out = sys.argv[1], sys.argv[2]
pats = load(src)
pids = np.array(sorted(pats))
A, B = 1.0, 0.1
MIS = [(0, 1), (1, 0), (1, 2), (2, 1)]                       # adjacent misclassification
IMPOSSIBLE = -1e12


def seqs(pid_list):
    """Per patient: observed states and time gaps, dropping repeated examination times."""
    res = []
    for p in pid_list:
        t, s = pats[p]
        k = np.r_[True, np.diff(t) > 0]
        res.append((s[k], np.diff(t[k])))
    return res


def emission(e):
    E = np.eye(S)
    for (i, j), v in zip(MIS, e):
        E[i, j] = v
    for i in range(3):
        E[i, i] = 1 - E[i, :3].sum() + E[i, i]
    return E


def hmm_loglik(Q, E, data):
    dts = np.concatenate([d for _, d in data])
    P_all = transition_matrices(Q, dts)
    ll, k = 0.0, 0
    for obs, d in data:
        alpha = np.zeros(S); alpha[0] = E[0, obs[0]]
        c = alpha.sum(); ll += np.log(max(c, 1e-300)); alpha /= max(c, 1e-300)
        for o in obs[1:]:
            P = P_all[k]; k += 1
            if o == DEATH:
                new = np.zeros(S); new[DEATH] = (alpha @ P[:, :3] * Q[:3, DEATH]).sum()
            else:
                new = (alpha @ P) * E[:, o]
            c = new.sum(); ll += np.log(max(c, 1e-300)); alpha = new / max(c, 1e-300)
    return ll


def fit_hmm(mask, data, rng, restarts=4):
    edges = [e for e in EDGES if e in mask]
    ne = len(edges)

    def nlp(x):
        q = np.exp(x[:ne]); e = 0.5 / (1 + np.exp(-x[ne:]))          # each error probability < 0.5
        Q = generator(dict(zip(edges, q)), mask)
        return -(hmm_loglik(Q, emission(e), data) + ((A - 1) * x[:ne] - B * q).sum() + x[:ne].sum())

    best = None
    for r in range(restarts):
        x0 = np.r_[np.log(0.1) + 0.5 * rng.standard_normal(ne) * (r > 0), -3 + rng.standard_normal(4) * (r > 0)]
        fit = minimize(nlp, x0, method="L-BFGS-B", bounds=[(-9, 3)] * ne + [(-12, 6)] * 4)
        if best is None or fit.fun < best.fun:
            best = fit
    q = np.exp(best.x[:ne]); e = 0.5 / (1 + np.exp(-best.x[ne:]))
    return generator(dict(zip(edges, q)), mask), emission(e)


def fit_observed(mask, a, b, dt):
    """Error-free states, hard grammar; None if an observed change cannot be reached along admissible edges."""
    reach = np.eye(S, dtype=bool)                                   # states reachable along admissible edges
    for (i, j) in mask:
        reach[i, j] = True
    for _ in range(S):
        reach = reach | (reach.astype(int) @ reach.astype(int) > 0)
    if not all(reach[x, y] for x, y in zip(a, b)):
        return None
    edges = [e for e in EDGES if e in mask]

    def nlp(x):
        q = np.exp(x)
        return -(panel_loglik(generator(dict(zip(edges, q)), mask), a, b, dt) + ((A - 1) * x - B * q).sum() + x.sum())

    r = minimize(nlp, np.full(len(edges), np.log(0.1)), method="L-BFGS-B", bounds=[(-9, 3)] * len(edges))
    return generator(dict(zip(edges, np.exp(r.x))), mask)


rng = np.random.default_rng(2026)
folds = np.array_split(rng.permutation(pids), 5)
KEYS = ["two-way, states observed", "one-way, states observed", "one-way + misclassification",
        "two-way + misclassification"]
per_fold = {k: [] for k in KEYS}
for f in range(5):
    test = folds[f]
    train = np.concatenate([folds[g] for g in range(5) if g != f])
    tr, te = intervals(pats, train), intervals(pats, test)
    for key, mask in [("two-way, states observed", G_CLIN), ("one-way, states observed", G_ONEWAY)]:
        Q = fit_observed(mask, *tr)
        ok = Q is not None and fit_observed(mask, *te) is not None
        per_fold[key].append(panel_loglik(Q, *te) / len(test) if ok else IMPOSSIBLE / len(test))
    for key, mask in [("one-way + misclassification", G_ONEWAY), ("two-way + misclassification", G_CLIN)]:
        Q, E = fit_hmm(mask, seqs(train), rng)
        per_fold[key].append(hmm_loglik(Q, E, seqs(test)) / len(test))
    print(f"fold {f + 1}:", {k: round(v[-1], 3) for k, v in per_fold.items()}, flush=True)

cv = {k: float(np.mean(v)) for k, v in per_fold.items()}
Q1, E1 = fit_hmm(G_ONEWAY, seqs(pids), rng)
res = dict(cv=cv, per_fold=per_fold, Q_oneway_hmm=Q1.tolist(), E_oneway_hmm=E1.tolist())
json.dump(res, open(f"{out}/cav_observation_model.json", "w"), indent=1)
print("cross-validated held-out log-likelihood per patient:")
for k, v in cv.items():
    print(f"  {k:32s} {v:.4f}" if v > -1e6 else f"  {k:32s} incompatible with the data")
print("misclassification (one-way HMM, full data):\n", np.round(E1, 3))
