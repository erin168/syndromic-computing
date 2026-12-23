"""Independent double coding of the 63-study structured sample: agreement, adjudication and consensus.

Step 1, agreement (after both coders return their workbooks):
    python analysis/double_coding.py agree coderA.xlsx coderB.xlsx results/double_coding
  -> results/double_coding/agreement.csv      per dimension: n, % agreement, Cohen's kappa, bootstrap 95% CI,
                                             plus the two binary indicators behind the headline counts
     results/double_coding/adjudication.xlsx  one row per study and dimension where the coders differ,
                                             with both codes and both coders' evidence; the adjudicator fills
                                             'final' and 'reason'
Step 2, consensus (after adjudication):
    python analysis/double_coding.py consensus coderA.xlsx coderB.xlsx results/double_coding/adjudication.xlsx \
        data/coding_sheet.csv results/double_coding
  -> results/double_coding/coding_sheet_consensus.csv  agreed codes, adjudicated where the coders differed;
                                                      line, domain, data and region kept from the original sheet
     results/double_coding/consensus_vs_original.csv   every code that differs from the original sheet
  Then rerun the survey counts on the consensus sheet:
    mkdir -p results/double_coding/data && cp results/double_coding/coding_sheet_consensus.csv \
        results/double_coding/data/coding_sheet.csv && cp data/literature_list_2026.csv results/double_coding/data/
    python analysis/survey_counts.py results/double_coding/data results/double_coding
Kappa is unweighted; 95% intervals are percentile bootstrap intervals over studies (5,000 resamples,
seed 20261217). Calibration studies are not used.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.metrics import cohen_kappa_score

DIMS = ["state", "valid", "long", "trans", "interv", "prox"]
OPTIONS = {"state": "named,derived,latent", "valid": "none,outcome,treat", "long": "Y,N",
           "trans": "none,descriptive,learned,compared,prespec,tested", "interv": "Y,N", "prox": "Y,N"}
BINARY = {"states validated (any)": ("valid", lambda s: s != "none"),
          "transitions modelled": ("trans", lambda s: ~s.isin(["none", "descriptive"]))}


def read_coder(path):
    ws = load_workbook(path, data_only=True)["Coding"]
    rows = list(ws.iter_rows(min_row=1, values_only=True))
    hdr = list(rows[0])
    df = pd.DataFrame([r for r in rows[2:] if r[1]], columns=hdr)
    df = df.set_index("key")
    for d in DIMS + ["conf"]:
        df[d] = df[d].astype(str).str.strip()
    missing = [(k, d) for k in df.index for d in DIMS if df.at[k, d] in ("", "None", "nan")]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} empty codes, e.g. {missing[:5]}")
    bad = [(k, d, df.at[k, d]) for k in df.index for d in DIMS if df.at[k, d] not in OPTIONS[d].split(",")]
    if bad:
        raise SystemExit(f"{path}: invalid codes {bad[:5]}")
    return df


def kappa_ci(x, y, rng, n_boot=5000):
    k = cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else np.nan
    n, boots = len(x), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        a, b = x.iloc[i], y.iloc[i]
        if a.nunique() > 1 or b.nunique() > 1:
            boots.append(cohen_kappa_score(a, b))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return k, lo, hi


def agree(pa, pb, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    a, b = read_coder(pa), read_coder(pb)
    assert set(a.index) == set(b.index), "the two workbooks hold different studies"
    keys = sorted(a.index); a, b = a.loc[keys], b.loc[keys]
    rng = np.random.default_rng(20261217)
    res = []
    for d in DIMS:
        k, lo, hi = kappa_ci(a[d], b[d], rng)
        res.append(dict(dimension=d, n=len(keys), agreement=(a[d] == b[d]).mean(), kappa=k, ci_lo=lo, ci_hi=hi))
    for name, (d, f) in BINARY.items():
        x, y = f(a[d]).astype(int), f(b[d]).astype(int)
        k, lo, hi = kappa_ci(x, y, rng)
        res.append(dict(dimension=name, n=len(keys), agreement=(x == y).mean(), kappa=k, ci_lo=lo, ci_hi=hi))
    res = pd.DataFrame(res).round(3)
    res.to_csv(out / "agreement.csv", index=False)
    print(res.to_string(index=False))

    wb = Workbook(); ws = wb.active; ws.title = "Adjudication"
    hdr = ["key", "dimension", "coder A", "coder B", "evidence A", "evidence B", "final", "reason"]
    ws.append(hdr)
    n = 0
    for k in keys:
        for d in DIMS:
            if a.at[k, d] != b.at[k, d]:
                ws.append([k, d, a.at[k, d], b.at[k, d], str(a.at[k, "evidence"] or ""), str(b.at[k, "evidence"] or ""), "", ""])
                n += 1
                dv = DataValidation(type="list", formula1=f'"{OPTIONS[d]}"', allow_blank=True)
                ws.add_data_validation(dv); dv.add(f"G{ws.max_row}")
    for c, w in zip("ABCDEFGH", [16, 10, 10, 10, 50, 50, 10, 50]):
        ws.column_dimensions[c].width = w
        ws[f"{c}1"].font = Font(name="Arial", bold=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Arial"); cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[6].fill = PatternFill("solid", fgColor="FFFF00"); row[7].fill = PatternFill("solid", fgColor="FFFF00")
    wb.save(out / "adjudication.xlsx")
    print(f"{n} disagreements written to {out / 'adjudication.xlsx'}")


def consensus(pa, pb, padj, poriginal, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    a, b = read_coder(pa), read_coder(pb)
    adj = pd.DataFrame([r[:8] for r in load_workbook(padj, data_only=True)["Adjudication"].iter_rows(min_row=2, values_only=True)],
                       columns=["key", "dimension", "A", "B", "eA", "eB", "final", "reason"])
    open_items = adj[adj["final"].isna() | (adj["final"].astype(str).str.strip() == "")]
    if len(open_items):
        raise SystemExit(f"{len(open_items)} disagreements have no final code yet")
    orig = list(csv.DictReader(open(poriginal, encoding="utf-8")))
    fields = list(orig[0].keys())
    changes, rows = [], []
    for r in orig:
        k = r["key"]; new = dict(r)
        for d in DIMS:
            if a.at[k, d] == b.at[k, d]:
                v = a.at[k, d]
            else:
                v = str(adj[(adj.key == k) & (adj.dimension == d)]["final"].iloc[0]).strip()
            if v != r[d]:
                changes.append(dict(key=k, dimension=d, original=r[d], consensus=v))
            new[d] = v
        new["conf"] = "high" if a.at[k, "conf"] == b.at[k, "conf"] == "high" else "medium"
        new["note"] = "double coded; " + (r.get("note") or "")
        rows.append(new)
    with open(out / "coding_sheet_consensus.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    pd.DataFrame(changes, columns=["key", "dimension", "original", "consensus"]).to_csv(out / "consensus_vs_original.csv", index=False)
    print(f"consensus sheet written; {len(changes)} codes differ from the original sheet")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "agree":
        agree(*sys.argv[2:5])
    elif cmd == "consensus":
        consensus(*sys.argv[2:7])
    else:
        raise SystemExit(__doc__)
