"""Inter-coder agreement for the structured coded sample.

Usage:
    python coding_agreement.py CODER_A.csv CODER_B.csv [OUT.csv]

Each file needs a `key` column and the six coded dimensions of Box 1
(state, valid, long, trans, interv, prox), coded as in docs/codebook.md.
Only keys present in both files are compared. Reports, per dimension and for
the two binary indicators behind the headline counts (states validated,
transitions modelled): percentage agreement, Cohen's kappa (unweighted) and a
bootstrap 95% interval over studies (5,000 resamples, seed 20261217).
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

DIMS = ["state", "valid", "long", "trans", "interv", "prox"]
DERIVED = {
    "validated (any)": ("valid", lambda s: s != "none"),
    "transitions modelled": ("trans", lambda s: ~s.isin(["none", "descriptive"])),
}


def kappa_ci(a, b, rng, n_boot=5000):
    k = cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else np.nan
    boots = []
    n = len(a)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        aa, bb = a.iloc[i], b.iloc[i]
        if aa.nunique() > 1 or bb.nunique() > 1:
            boots.append(cohen_kappa_score(aa, bb))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return k, lo, hi


def main(path_a, path_b, out=None):
    a = pd.read_csv(path_a, dtype=str)
    b = pd.read_csv(path_b, dtype=str)
    m = a[["key"] + DIMS].merge(b[["key"] + DIMS], on="key", suffixes=("_a", "_b"))
    rng = np.random.default_rng(20261217)
    rows = []
    for d in DIMS:
        x, y = m[d + "_a"].str.strip(), m[d + "_b"].str.strip()
        k, lo, hi = kappa_ci(x, y, rng)
        rows.append(dict(dimension=d, n=len(m), agreement=(x == y).mean(), kappa=k, ci_lo=lo, ci_hi=hi))
    for name, (d, f) in DERIVED.items():
        x = f(m[d + "_a"].str.strip()).astype(int)
        y = f(m[d + "_b"].str.strip()).astype(int)
        k, lo, hi = kappa_ci(x, y, rng)
        rows.append(dict(dimension=name, n=len(m), agreement=(x == y).mean(), kappa=k, ci_lo=lo, ci_hi=hi))
    res = pd.DataFrame(rows).round(3)
    print(res.to_string(index=False))
    if out:
        res.to_csv(out, index=False)
    return res


if __name__ == "__main__":
    main(*sys.argv[1:4])
