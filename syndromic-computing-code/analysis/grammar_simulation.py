"""Simulation test of a prespecified transition grammar (main-text Fig. 4a-c; Box 3, "Demonstrations").

The four-phase grammar of warm-disease theory (wei, qi, ying, xue) with three ordinary edges, one
abnormal (skipped) edge and one treatment-enabled reversal generates complete-data paths. Each of the
792 five-edge grammars on four states is fitted to 20 training patients (posterior-mean rates under a
Gamma(0.5, 1) prior, floor 1e-3 on non-admissible edges) and scored on 400 held-out patients.

Usage: python analysis/grammar_simulation.py results
"""
import sys, json, itertools
import numpy as np

out = sys.argv[1]
rng = np.random.default_rng(11)
NAMES = ["Wei", "Qi", "Ying", "Xue"]
SUBS = ["defence", "qi", "nutrient", "blood"]
G = {(0, 1): "ordinary", (1, 2): "ordinary", (2, 3): "ordinary", (0, 2): "abnormal", (2, 1): "reversal"}
PERM = {(1, 0): "ordinary", (3, 2): "ordinary", (0, 3): "ordinary", (3, 1): "ordinary", (2, 0): "ordinary"}
Q_TRUE = {(0, 1): 0.30, (1, 2): 0.20, (2, 3): 0.10, (0, 2): 0.05, (2, 1): 0.15}
S = 4
OFF = [(i, j) for i in range(S) for j in range(S) if i != j]
def simulate(n_pat, horizon=20.0):
    """Complete-data sufficient statistics (n_ij, T_i) for n_pat paths started in Wei."""
    n = np.zeros((S, S)); T = np.zeros(S)
    out_rate = np.zeros(S); dest = {i: [] for i in range(S)}
    for (i, j), q in Q_TRUE.items():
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


def fit(n, T, mask, a=0.5, b=1.0, eps=1e-3):
    """Posterior-mean rates (Gamma(a,b) prior) on admissible edges; floor eps elsewhere."""
    Q = np.full((S, S), eps); np.fill_diagonal(Q, 0)
    for (i, j) in mask:
        Q[i, j] = (n[i, j] + a) / (T[i] + b)
    return Q


def loglik(Q, n, T):
    off = ~np.eye(S, dtype=bool)
    return (n[off] * np.log(Q[off])).sum() - (T * Q.sum(1)).sum()


ALL_MASKS = list(itertools.combinations(OFF, 5))
G_MASK = tuple(sorted(G)); FULL = OFF

# held-out comparison at a small training size
N_TRAIN, N_TEST = 20, 400
ntr, Ttr = simulate(N_TRAIN); nte, Tte = simulate(N_TEST)
null = np.array([loglik(fit(ntr, Ttr, m), nte, Tte) for m in ALL_MASKS]) / N_TEST
ll_G = loglik(fit(ntr, Ttr, G_MASK), nte, Tte) / N_TEST
ll_full = loglik(fit(ntr, Ttr, FULL), nte, Tte) / N_TEST
FWD = tuple((i, j) for (i, j) in OFF if j > i)          # ordinal control: every forward edge, no content


def learned(n):
    """Data-driven control: the five edges with most training transitions (ties broken at random)."""
    order = sorted(OFF, key=lambda e: (-n[e], rng.random()))
    return tuple(order[:5])


ll_fwd = loglik(fit(ntr, Ttr, FWD), nte, Tte) / N_TEST
ll_lrn = loglik(fit(ntr, Ttr, learned(ntr)), nte, Tte) / N_TEST
rank = int(np.sum(null >= ll_G))            # G is one of the 792 masks
p_val = rank / len(null)



res = dict(n_train=N_TRAIN, n_test=N_TEST, n_grammars=len(ALL_MASKS), rank=rank, p_value=p_val,
           ll_grammar=float(ll_G), ll_unconstrained=float(ll_full), ll_ordinal=float(ll_fwd),
           ll_data_selected=float(ll_lrn), null=null.tolist())
json.dump(res, open(f"{out}/grammar_simulation.json", "w"), indent=1)
print(f"grammar rank {rank} of {len(ALL_MASKS)} (p = {rank}/{len(ALL_MASKS)} = {p_val:.4f})")
print(f"held-out log-likelihood per patient: grammar {ll_G:.3f}, unconstrained {ll_full:.3f}, "
      f"ordinal {ll_fwd:.3f}, data-selected {ll_lrn:.3f}; null range {null.min():.3f} to {null.max():.3f}")
