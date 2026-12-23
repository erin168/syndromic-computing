"""Grammar test under a misclassification (hidden Markov) observation model.

Addresses whether the reversal edges of the two-way grammar are needed once angiographic grades are
allowed to be misclassified between adjacent grades. The 15 seven-edge grammars that keep a death edge
from every living state are fitted as hard constraints in the hidden Markov model of
cav_observation_model.py and compared by five-fold cross-validated held-out log-likelihood per patient
(folds as in the main analysis, seed 2026).

Usage: python analysis/cav_hmm_grammar_test.py data/cav.csv results
"""
import itertools
import json
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
import numpy as np
from scipy.optimize import minimize

from cav_core import DEATH, EDGES, G_CLIN, G_ONEWAY, S, generator, load, transition_matrices

src, out = _sys.argv[1], _sys.argv[2]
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



ALL = [tuple(sorted(m)) for m in itertools.combinations(EDGES, 7)]
PLAUS = [m for m in ALL if all((s, DEATH) in m for s in range(3))]
CLIN = tuple(sorted(G_CLIN))
rng = np.random.default_rng(2026)
folds = np.array_split(rng.permutation(pids), 5)
ll = {m: 0.0 for m in PLAUS}
for f in range(5):
    test = folds[f]
    train = np.concatenate([folds[g] for g in range(5) if g != f])
    dtr, dte = seqs(train), seqs(test)
    for m in PLAUS:
        Q, E = fit_hmm(m, dtr, rng, restarts=2)
        ll[m] += hmm_loglik(Q, E, dte)
    print(f"fold {f + 1} done", flush=True)
ll = {m: v / len(pids) for m, v in ll.items()}
order = sorted(PLAUS, key=lambda m: -ll[m])
others = [ll[m] for m in PLAUS if m != CLIN]
reversal = lambda m: [e for e in m if e[1] < e[0] and e[1] != DEATH]
res = dict(n_grammars=len(PLAUS), rank=1 + int(sum(o > ll[CLIN] for o in others)), ll_clin=ll[CLIN],
           margin=ll[CLIN] - max(others),
           table=[dict(edges=list(map(list, m)), reversal_edges=list(map(list, reversal(m))), ll=ll[m]) for m in order])
json.dump(res, open(f"{out}/cav_hmm_grammar_test.json", "w"), indent=1)
print({k: v for k, v in res.items() if k != "table"})
for r in res["table"][:6]:
    print(round(r["ll"], 4), "reversal edges:", r["reversal_edges"], r["edges"])
