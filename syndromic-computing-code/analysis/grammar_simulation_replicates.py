"""Positive and negative controls for the grammar test in simulation (Box 3; Supplementary Table 8).

The single run of grammar_simulation.py shows that the stated grammar G ranks first when it generated the
data. Here the run is repeated 200 times (a) with data generated from G (power) and (b) with data
generated from three wrong grammars of the same size (false positives): the permuted control G',
G with its reversal edge reattached to the wrong pair of states, and G with its abnormal edge removed in
favour of an extra ordinary edge. For each replicate we record whether G ranks first among all 792
five-edge grammars, and whether it does at least as well as the data-selected control and better than the ordinal one. Settings as in
grammar_simulation.py: 20 training and 400 held-out patients, complete data, Gamma(0.5, 1) prior.

Usage: python analysis/grammar_simulation_replicates.py results
"""
import itertools
import json
import sys

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng(2027)
S = 4
OFF = [(i, j) for i in range(S) for j in range(S) if i != j]
ALL = list(itertools.combinations(OFF, 5))
G = {(0, 1): 0.30, (1, 2): 0.20, (2, 3): 0.10, (0, 2): 0.05, (2, 1): 0.15}
TRUTHS = {
    "G (stated grammar is true)": G,
    "permuted G'": {(1, 0): 0.30, (3, 2): 0.20, (0, 3): 0.10, (3, 1): 0.05, (2, 0): 0.15},
    "reversal on the wrong edge": {(0, 1): 0.30, (1, 2): 0.20, (2, 3): 0.10, (0, 2): 0.05, (3, 2): 0.15},
    "no skip, extra ordinary edge": {(0, 1): 0.30, (1, 2): 0.20, (2, 3): 0.10, (1, 3): 0.05, (2, 1): 0.15},
}
G_MASK = tuple(sorted(G)); FWD = tuple((i, j) for (i, j) in OFF if j > i)
IDX_G = ALL.index(G_MASK)


def simulate(Q, n_pat, horizon=20.0):
    n = np.zeros((S, S)); T = np.zeros(S)
    out_rate = np.zeros(S); dest = {i: [] for i in range(S)}
    for (i, j), q in Q.items():
        out_rate[i] += q; dest[i].append((j, q))
    for _ in range(n_pat):
        s, t = 0, 0.0
        while True:
            if out_rate[s] == 0:
                T[s] += horizon - t; break
            dwell = rng.exponential(1 / out_rate[s])
            if t + dwell > horizon:
                T[s] += horizon - t; break
            T[s] += dwell; t += dwell
            js, qs = zip(*dest[s])
            j = rng.choice(js, p=np.array(qs) / out_rate[s])
            n[s, j] += 1; s = j
    return n, T


M = np.zeros((len(ALL), S, S), dtype=bool)
for k, m in enumerate(ALL):
    for e in m:
        M[k][e] = True
off = ~np.eye(S, dtype=bool)


def scores(ntr, Ttr, nte, Tte, a=0.5, b=1.0, eps=1e-3):
    """Held-out log-likelihood of all 792 grammars at once (posterior-mean rates)."""
    rate = (ntr + a) / (Ttr[:, None] + b)
    Q = np.where(M, rate[None], eps); Q[:, ~off] = 0
    return ((nte[None] * np.log(np.where(off[None], Q, 1))).sum((1, 2)) - (Tte[None] * Q.sum(2)).sum(1))


def single(Q, ntr, Ttr, nte, Tte, a=0.5, b=1.0, eps=1e-3):
    rate = (ntr + a) / (Ttr[:, None] + b)
    Qh = np.where(Q, rate, eps); Qh[~off] = 0
    return (nte[off] * np.log(Qh[off])).sum() - (Tte * Qh.sum(1)).sum()


def mask_of(edges):
    m = np.zeros((S, S), dtype=bool)
    for e in edges:
        m[e] = True
    return m


res = {}
for name, Q in TRUTHS.items():
    first = beats_controls = 0
    ranks = []
    for r in range(200):
        ntr, Ttr = simulate(Q, 20); nte, Tte = simulate(Q, 400)
        sc = scores(ntr, Ttr, nte, Tte)
        rank = 1 + int(np.sum(sc > sc[IDX_G])); ranks.append(rank)
        first += rank == 1
        order = sorted(OFF, key=lambda e: (-ntr[e], rng.random()))
        lrn = single(mask_of(order[:5]), ntr, Ttr, nte, Tte)
        fwd = single(mask_of(FWD), ntr, Ttr, nte, Tte)
        beats_controls += (sc[IDX_G] >= lrn - 1e-9) and (sc[IDX_G] > fwd)   # data-selected may equal G
    res[name] = dict(replicates=200, share_G_ranked_first=first / 200, share_G_beats_both_controls=beats_controls / 200,
                     median_rank=float(np.median(ranks)))
    print(f"{name:32s} G first in {first}/200; at least as good as data-selected and better than ordinal in {beats_controls}/200; "
          f"median rank {np.median(ranks):.0f} of 792", flush=True)
json.dump(res, open(f"{out}/grammar_simulation_replicates.json", "w"), indent=1)
