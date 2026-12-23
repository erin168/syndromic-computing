"""Sensitivity of the CAV grammar test to the prior, the floor on non-admissible edges and the data split.

For each setting, all 36 seven-edge grammars plus the ordinal and unconstrained models are fitted on
each of five cross-validation folds and scored by held-out log-likelihood per patient. Reported: the
rank of the clinical two-way grammar among the 36 and its margin over the best other grammar
(positive = clinical grammar ahead). Main-text Box 3: "robust to the prior, to the floor eps (except
at 1e-2) and to the data split, but the runner-up differs by one edge and less than 0.002 nats".

Usage: python analysis/cav_sensitivity.py data/cav.csv results
"""
import itertools
import json
import sys

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from cav_core import EDGES, G_CLIN, G_ORD, fit_panel, intervals, load, panel_loglik

src, out = sys.argv[1], sys.argv[2]
pats = load(src)
pids = np.array(sorted(pats))
ALL = [tuple(sorted(m)) for m in itertools.combinations(EDGES, len(G_CLIN))]
CLIN = tuple(sorted(G_CLIN))

SETTINGS = [dict(A=1.0, B=0.1, eps=1e-3, seed=2026),   # main analysis
            dict(A=0.5, B=1.0, eps=1e-3, seed=2026), dict(A=2.0, B=1.0, eps=1e-3, seed=2026),
            dict(A=1.0, B=1e-3, eps=1e-3, seed=2026),
            dict(A=1.0, B=0.1, eps=1e-4, seed=2026), dict(A=1.0, B=0.1, eps=1e-2, seed=2026),
            dict(A=1.0, B=0.1, eps=1e-3, seed=1), dict(A=1.0, B=0.1, eps=1e-3, seed=2),
            dict(A=1.0, B=0.1, eps=1e-3, seed=3)]

res = []
for st in SETTINGS:
    rng = np.random.default_rng(st["seed"])
    folds = np.array_split(rng.permutation(pids), 5)
    ll = {m: 0.0 for m in ALL + ["ordinal", "unconstrained"]}
    for f in range(5):
        test = folds[f]
        train = np.concatenate([folds[g] for g in range(5) if g != f])
        tr, te = intervals(pats, train), intervals(pats, test)
        kw = dict(A=st["A"], B=st["B"], eps=st["eps"])
        for m in ALL:
            ll[m] += panel_loglik(fit_panel(m, *tr, **kw), *te)
        ll["ordinal"] += panel_loglik(fit_panel(G_ORD, *tr, **kw), *te)
        ll["unconstrained"] += panel_loglik(fit_panel(tuple(EDGES), *tr, **kw), *te)
    ll = {k: v / len(pids) for k, v in ll.items()}
    others = [ll[m] for m in ALL if m != CLIN]
    r = dict(st, rank=1 + int(sum(o > ll[CLIN] for o in others)), ll_clin=ll[CLIN], ll_ord=ll["ordinal"],
             ll_unc=ll["unconstrained"], runner_up_gap=ll[CLIN] - max(others))
    res.append(r)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(res, open(f"{out}/cav_sensitivity.json", "w"), indent=1)
