"""Shared pieces for the cardiac allograft vasculopathy (CAV) analyses.

States: 0 no CAV, 1 mild/moderate CAV, 2 severe CAV, 3 death (absorbing; death times exact).
A grammar is a set of admissible edges of the generator Q of a continuous-time Markov chain.
"""
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

S, DEATH = 4, 3
EDGES = [(i, j) for i in range(3) for j in range(S) if i != j]        # 9 possible edges
G_CLIN = ((0, 1), (0, 3), (1, 0), (1, 2), (1, 3), (2, 1), (2, 3))      # two-way clinical grammar
G_ONEWAY = ((0, 1), (0, 3), (1, 2), (1, 3), (2, 3))                     # irreversible grammar
G_ORD = tuple(e for e in EDGES if e[1] > e[0])                         # every forward edge


def load(path):
    """Return {patient: (times, observed states 0-3)} sorted by time."""
    d = pd.read_csv(path).sort_values(["PTNUM", "years"])
    return {p: (g.years.values, g.state.astype(int).values - 1) for p, g in d.groupby("PTNUM")}


def intervals(pats, pids):
    """Consecutive examinations with a positive time gap, as in cav_grammar_test.py."""
    a = np.concatenate([pats[p][1][:-1] for p in pids])
    b = np.concatenate([pats[p][1][1:] for p in pids])
    dt = np.concatenate([np.diff(pats[p][0]) for p in pids])
    k = dt > 0
    return a[k], b[k], dt[k]


def generator(rates, mask, eps=0.0):
    Q = np.zeros((S, S))
    for (i, j) in EDGES:
        Q[i, j] = rates[(i, j)] if (i, j) in mask else eps
    np.fill_diagonal(Q, -Q.sum(1))
    return Q


def transition_matrices(Q, dt):
    """P(dt) for every interval; eigendecomposition, with expm as a fallback for defective Q."""
    lam, V = np.linalg.eig(Q)
    if np.linalg.cond(V) < 1e8:
        Vi = np.linalg.inv(V)
        return np.real(np.einsum("ik,nk,kj->nij", V, np.exp(np.outer(dt, lam)), Vi))
    return np.array([expm(Q * x) for x in dt])


def panel_loglik(Q, a, b, dt):
    """Likelihood with states observed without error; death observed at its exact time."""
    P = np.clip(transition_matrices(Q, dt), 1e-300, None)
    alive = b != DEATH
    ll = np.log(P[np.arange(len(a)), a, b])[alive].sum()
    Pd = P[~alive][:, :, :3][np.arange((~alive).sum()), a[~alive]]
    return ll + np.log(np.clip((Pd * Q[:3, DEATH]).sum(1), 1e-300, None)).sum()


def fit_panel(mask, a, b, dt, A=1.0, B=0.1, eps=1e-3):
    """Penalized ML: Gamma(A, B) prior on admissible rates, floor eps on the others."""
    edges = [e for e in EDGES if e in mask]

    def nlp(x):
        Q = generator(dict(zip(edges, np.exp(x))), mask, eps)
        q = np.exp(x)
        return -(panel_loglik(Q, a, b, dt) + ((A - 1) * x - B * q).sum() + x.sum())

    r = minimize(nlp, np.full(len(edges), np.log(0.1)), method="L-BFGS-B", bounds=[(-9, 3)] * len(edges))
    return generator(dict(zip(edges, np.exp(r.x))), mask, eps)
