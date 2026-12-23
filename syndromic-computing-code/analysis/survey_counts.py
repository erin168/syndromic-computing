"""Every survey count quoted in the manuscript, recomputed from Supplementary Data 1 and 2.

Inputs : data/coding_sheet.csv (Supplementary Data 2; 63 coded studies)
         data/literature_list_2026.csv (Supplementary Data 1; 237 records with verification flags)
Output : results/survey_counts.json, and a table comparing each count with the value in the text.

Usage: python analysis/survey_counts.py data results
"""
import csv
import json
import sys
from collections import Counter

src, out = sys.argv[1], sys.argv[2]

# ------------------------------------------------------------------ coded sample (Box 1, Fig. 2)
rows = list(csv.DictReader(open(f"{src}/coding_sheet.csv", encoding="utf-8")))
VAL = lambda r: r["valid"] != "none"                                   # validated beyond training data
TR = lambda r: r["trans"] not in ("none", "descriptive")             # transitions learned or prespecified
c = {
    "coded_studies": len(rows),
    "states_validated": sum(map(VAL, rows)),
    "transitions_modelled": sum(map(TR, rows)),
    "both_validated_and_modelled": sum(VAL(r) and TR(r) for r in rows),
    "prespecified_structure": sum(r["trans"] == "prespec" for r in rows),
    "compared_alternatives": sum(r["trans"] == "compared" for r in rows),
    "tested_against_matched_alternatives": sum(r["trans"] == "tested" for r in rows),
    "treatment_in_dynamics": sum(r["interv"] == "Y" for r in rows),
    "treatment_in_dynamics_with_interpretable_states":
        sum(r["interv"] == "Y" and r["state"] in ("named", "derived") for r in rows),
    "proximity_estimated": sum(r["prox"] == "Y" for r in rows),
}
per_line = {}
for line in sorted({r["line"] for r in rows}):
    sub = [r for r in rows if r["line"] == line]
    per_line[line] = dict(n=len(sub), validated=sum(map(VAL, sub)), transitions=sum(map(TR, sub)),
                          both=sum(VAL(r) and TR(r) for r in sub))
cross = Counter((r["trans"], r["valid"]) for r in rows)              # Fig. 2a cells

# ------------------------------------------------------------------ wider literature list (Fig. 1)
lit = list(csv.DictReader(open(f"{src}/literature_list_2026.csv", encoding="utf-8")))
ver = [r for r in lit if r["年份核实"] == "是"]
R = [r for r in ver if int(r["年份"]) >= 1996]
recent = [r for r in R if int(r["年份"]) >= 2021]
is_tcm = lambda r: r["类别"].split("｜")[0] == "中医"
is_pre = lambda r: "arXiv" in r["期刊／出处"]
staging = [r for r in R if r["类别"].split("｜")[-1] == "临床分期"]
L = {
    "records_listed": len(lit),
    "records_verified": len(ver),
    "verified_1996_2026": len(R),
    "verified_since_2021": len(recent),
    "tcm_records": sum(map(is_tcm, R)),
    "tcm_since_2021": sum(map(is_tcm, recent)),
    "preprint_share_since_2021_pct": round(100 * sum(map(is_pre, recent)) / len(recent)),
    "clinical_staging_records": len(staging),
    "clinical_staging_since_2021": sum(int(r["年份"]) >= 2021 for r in staging),
    "tcm_pattern_change_over_time": sum(r["类别"] == "中医｜证候演变与纵向研究" for r in R),
}

# ------------------------------------------------------------------ compare with the manuscript
TEXT = {"coded_studies": 63, "states_validated": 23, "transitions_modelled": 22, "both_validated_and_modelled": 7,
        "prespecified_structure": 6, "compared_alternatives": 7, "tested_against_matched_alternatives": 0,
        "treatment_in_dynamics": 4, "treatment_in_dynamics_with_interpretable_states": 0, "proximity_estimated": 6,
        "records_listed": 237, "records_verified": 215, "verified_1996_2026": 211, "verified_since_2021": 91,
        "tcm_records": 56, "tcm_since_2021": 32, "preprint_share_since_2021_pct": 31,
        "clinical_staging_records": 9, "clinical_staging_since_2021": 1, "tcm_pattern_change_over_time": 4}
allc = {**c, **L}
print(f"{'quantity':52s}{'computed':>10s}{'in text':>10s}")
for k, v in TEXT.items():
    print(f"{k:52s}{allc[k]:>10}{v:>10}  {'ok' if allc[k] == v else 'DIFFERS'}")
print("\nper research tradition (n, validated, transitions, both):")
for k, v in per_line.items():
    print(f"  {k:6s} {v['n']:3d} {v['validated']:3d} {v['transitions']:3d} {v['both']:3d}")
json.dump(dict(coded=c, per_line=per_line, fig2a_cells={f"{a}|{b}": n for (a, b), n in cross.items()},
               literature=L, matches_text={k: allc[k] == v for k, v in TEXT.items()}),
          open(f"{out}/survey_counts.json", "w"), indent=1, ensure_ascii=False)
