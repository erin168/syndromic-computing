"""Grammar test on real panel data: cardiac allograft vasculopathy (CAV) after heart transplantation.

Data: `cav` from the R package msm (Jackson 2011, J. Stat. Softw. 38(8)), Papworth Hospital, UK
(Sharples et al. 2003, Transplantation 76, 679-682). 622 patients, 2,846 examinations, roughly yearly
angiograms. States: 1 no CAV, 2 mild/moderate CAV, 3 severe CAV, 4 death (death times exact).

Candidate grammars constrain a time-homogeneous continuous-time Markov generator Q. Non-admissible
edges take a soft floor eps (equation 4, soft form). Rates are estimated by penalized maximum
likelihood (Gamma(a, b) prior on admissible edges) on training patients and scored by held-out
log-likelihood per patient on test patients.

Usage: python analysis/cav_grammar_test.py data/cav.csv results

Reproduces main-text Fig. 4d-f and Box 3 (rank 1 of 36, p = 1/36; learning curve).
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

src, out = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(2026)

d = pd.read_csv(src).sort_values(["PTNUM", "years"])
S, DEATH = 4, 3
EPS, A_PRIOR, B_PRIOR = 1e-3, 1.0, 0.1

# ------------------------------------------------------------------ data to intervals
pats = {}
for p, g in d.groupby("PTNUM"):
    s = g.state.astype(int).values - 1
    t = g.years.values
    pats[p] = [(s[k], s[k + 1], t[k + 1] - t[k]) for k in range(len(s) - 1) if t[k + 1] > t[k]]
pids = np.array(sorted(pats))

EDGES = [(i, j) for i in range(3) for j in range(S) if i != j]        # 9 possible edges (death absorbing)
NAME = {0: "1", 1: "2", 2: "3", 3: "D"}

# Clinical grammar (Sharples et al. 2003; msm 'twoway4.q'): progression to the next grade,
# regression to the previous grade, death from any grade.
G_CLIN = ((0, 1), (0, 3), (1, 0), (1, 2), (1, 3), (2, 1), (2, 3))
G_ORD = tuple(e for e in EDGES if e[1] > e[0])                         # every forward edge (6)
K = len(G_CLIN)


def stack(pid_list):
    a = np.array([iv[0] for p in pid_list for iv in pats[p]])
    b = np.array([iv[1] for p in pid_list for iv in pats[p]])
    dt = np.array([iv[2] for p in pid_list for iv in pats[p]])
    return a, b, dt


def generator(logq, mask):
    Q = np.zeros((S, S))
    for k, (i, j) in enumerate(EDGES):
        Q[i, j] = np.exp(logq[k]) if (i, j) in mask else EPS
    np.fill_diagonal(Q, -Q.sum(1))
    return Q


def loglik(Q, a, b, dt):
    """Panel-data likelihood; death is observed at its exact time (msm 'deathexact')."""
    lam, V = np.linalg.eig(Q)
    Vi = np.linalg.inv(V)
    E = np.exp(np.outer(dt, lam))                                       # (n, S)
    P = np.real(np.einsum("ik,nk,kj->nij", V, E, Vi))                   # P(dt) for each interval
    P = np.clip(P, 1e-300, None)
    alive = b != DEATH
    ll = np.log(P[np.arange(len(a)), a, b])[alive].sum()
    # death: alive (in any transient state m) just before dt, then instantaneous m -> death
    pd = (P[~alive][:, :, :3][np.arange((~alive).sum()), a[~alive]] * Q[:3, DEATH]).sum(1)
    return ll + np.log(np.clip(pd, 1e-300, None)).sum()


def fit(mask, a, b, dt):
    idx = [k for k, e in enumerate(EDGES) if e in mask]

    def nlp(x):
        logq = np.full(len(EDGES), np.log(EPS)); logq[idx] = x
        Q = generator(logq, mask)
        q = np.exp(x)
        prior = ((A_PRIOR - 1) * x - B_PRIOR * q).sum() + x.sum()      # Gamma prior on q, Jacobian for log q
        return -(loglik(Q, a, b, dt) + prior)

    x0 = np.full(len(idx), np.log(0.1))
    r = minimize(nlp, x0, method="L-BFGS-B", bounds=[(-9, 3)] * len(idx))
    logq = np.full(len(EDGES), np.log(EPS)); logq[idx] = r.x
    return generator(logq, mask)


def learned(a, b):
    """Data-selected control: the K edges with most observed transitions in the training split."""
    c = {e: np.sum((a == e[0]) & (b == e[1])) for e in EDGES}
    return tuple(sorted(EDGES, key=lambda e: (-c[e], rng.random()))[:K])


ALL_K = list(itertools.combinations(EDGES, K))                          # 36 seven-edge grammars

# ------------------------------------------------------------------ 5-fold cross-validation, full data
folds = np.array_split(rng.permutation(pids), 5)
models = {"clinical": G_CLIN, "ordinal": G_ORD, "unconstrained": tuple(EDGES)}
cv = {m: 0.0 for m in models}; cv["data-selected"] = 0.0
null = np.zeros(len(ALL_K))
for f in range(5):
    test = folds[f]; train = np.concatenate([folds[g] for g in range(5) if g != f])
    tr, te = stack(train), stack(test)
    for m, mask in models.items():
        cv[m] += loglik(fit(mask, *tr), *te)
    cv["data-selected"] += loglik(fit(learned(tr[0], tr[1]), *tr), *te)
    for k, mask in enumerate(ALL_K):
        null[k] += loglik(fit(mask, *tr), *te)
n_pat = len(pids)
cv = {m: v / n_pat for m, v in cv.items()}
null /= n_pat
ll_G = cv["clinical"]
others = null[[mask != tuple(sorted(G_CLIN)) for mask in [tuple(sorted(m)) for m in ALL_K]]]
p_perm = (1 + np.sum(others >= ll_G)) / (1 + len(others))
rank = 1 + int(np.sum(others > ll_G))

# full-data fit of the clinical grammar for reporting
Qhat = fit(G_CLIN, *stack(pids))

# ------------------------------------------------------------------ learning curve
sizes = [25, 50, 100, 200, 400]
curve = {m: [] for m in ["clinical", "data-selected", "ordinal", "unconstrained"]}
paired = {m: [] for m in ["clinical", "data-selected", "ordinal"]}      # gain over unconstrained, same splits
for n in sizes:
    rows = []
    for rep in range(20):
        perm = rng.permutation(pids)
        test = perm[:150]; train = perm[150:150 + n]
        tr, te = stack(train), stack(test)
        rows.append([loglik(fit(G_CLIN, *tr), *te) / len(test),
                     loglik(fit(learned(tr[0], tr[1]), *tr), *te) / len(test),
                     loglik(fit(G_ORD, *tr), *te) / len(test),
                     loglik(fit(tuple(EDGES), *tr), *te) / len(test)])
    rows = np.array(rows)
    for k, m in enumerate(curve):
        curve[m].append([float(rows[:, k].mean()), float(rows[:, k].std())])
    gain = rows[:, :3] - rows[:, [3]]                                  # paired by split
    for k, m in enumerate(paired):
        paired[m].append([float(gain[:, k].mean()), float(gain[:, k].std(ddof=1) / np.sqrt(len(gain)))])  # mean, SE

# observed transition table (consecutive examinations)
a, b, _ = stack(pids)
table = [[int(np.sum((a == i) & (b == j))) for j in range(S)] for i in range(3)]

res = dict(n_patients=int(n_pat), n_examinations=int(len(d)), n_intervals=int(len(a)), table=table,
           cv=cv, null=null.tolist(), null_masks=[[list(e) for e in m] for m in ALL_K],
           p_perm=float(p_perm), rank=rank, n_alternatives=int(len(others)),
           Qhat=Qhat.tolist(), sizes=sizes, curve=curve, paired=paired,
           edges=[[NAME[i], NAME[j]] for i, j in EDGES])
json.dump(res, open(f"{out}/cav_results.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ["n_patients", "n_examinations", "n_intervals", "table", "cv",
                                       "p_perm", "rank", "n_alternatives"]}, indent=1))
print("null range", null.min().round(3), null.max().round(3))
print("Qhat\n", np.round(Qhat, 3))
for m in curve: print(m, [round(c[0], 3) for c in curve[m]])
for m in paired: print("gain over unconstrained", m, [round(c[0], 4) for c in paired[m]], "SE", [round(c[1], 4) for c in paired[m]])
