"""Build the two coder workbooks for independent double coding of the 63-study structured sample.

Each workbook holds: Instructions, Calibration (5 studies outside the sample), Coding (the 63 studies in
an order shuffled separately for each coder), Codebook and Queries. The workbooks carry no existing codes.

Usage: python tools/make_double_coding_workbooks.py <references.tex> <si_references.tex> <out_dir>
"""
import csv
import random
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
main_bib, si_bib, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

CODERS = [("A", "Jiawei Mo", 101), ("B", "Hongtao Zhao", 202)]
CALIBRATION = ["gill2006", "bracht2025", "smit2025", "cheny2024", "satten1996"]
DIMS = ["state", "valid", "long", "trans", "interv", "prox", "conf"]
OPTIONS = {
    "state": "named,derived,latent", "valid": "none,outcome,treat", "long": "Y,N",
    "trans": "none,descriptive,learned,compared,prespec,tested", "interv": "Y,N", "prox": "Y,N",
    "conf": "high,medium", "source": "full text,abstract only",
}
HINTS = ["named / derived / latent", "none / outcome / treat", "Y / N",
         "none / descriptive / learned / compared / prespec / tested", "Y / N", "Y / N", "high / medium"]

bib = open(main_bib, encoding="utf-8").read() + open(si_bib, encoding="utf-8").read()


def ref_text(key):
    m = re.search(r"\\bibitem\{" + re.escape(key) + r"\}(.*?)(?=\\bibitem|\\end\{thebibliography\}|\Z)", bib, re.S)
    if not m:
        raise KeyError(key)
    s = m.group(1).split("\\\\")[0]
    s = re.sub(r"\\textbf\{(\d+)\}", r"\1", s)
    s = re.sub(r"\\textbf\{[^}]*\}", "", s)
    s = re.sub(r"\\(emph|texttt|textit)\{([^}]*)\}", r"\2", s)
    s = s.replace("\\&", "&").replace("--", "-").replace("``", '"').replace("''", '"')
    return re.sub(r"[{}\\]|~", " ", s).replace("  ", " ").strip()


keys = [r["key"] for r in csv.DictReader(open(ROOT / "data" / "coding_sheet.csv", encoding="utf-8"))]
assert len(keys) == 63 and not set(CALIBRATION) & set(keys)

F = "Arial"
bold, norm, small = Font(name=F, bold=True), Font(name=F), Font(name=F, size=9)
yellow = PatternFill("solid", fgColor="FFFF00")
grey = PatternFill("solid", fgColor="D9D9D9")
thin = Side(style="thin", color="999999")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
wrap = Alignment(wrap_text=True, vertical="top")

CODEBOOK = [
    ("state", "named", "States defined before the analysis by clinical criteria, a staging system or a theory (incl. TCM patterns, 'pre-disease')."),
    ("state", "derived", "States found from data (clustering, mixture models, SuStaIn) and then given a clinical interpretation or label. Clusters the authors name and characterize clinically are 'derived'."),
    ("state", "latent", "Learned states or representations not mapped to clinically named categories (hidden states, embeddings, uninterpreted clusters)."),
    ("valid", "treat", "The study shows empirically that a treatment's effect differs between states (e.g. a significant state-by-treatment interaction in trial data). Simulation alone does not count."),
    ("valid", "outcome", "States replicated in an independent cohort, or associated with outcomes, diagnoses or criteria not used to derive them."),
    ("valid", "none", "Internal validation only (fit, stability, held-out accuracy of the model itself, agreement with its own training labels) or none. The highest level reached wins (treat > outcome > none). Validating a policy or predictor built on the states is not validating the states."),
    ("long", "Y", "The same patients are assessed at more than one time point and the analysis uses the repeated assessments to assign, update or track states."),
    ("long", "N", "States assigned once (e.g. at baseline), even if outcomes are followed up; or time points come from different individuals."),
    ("trans", "none", "No transitions between states reported."),
    ("trans", "descriptive", "Transitions counted, illustrated or summarized (e.g. pooled transition rates), but no transition model fitted."),
    ("trans", "learned", "A transition model is estimated and its structure learned from data, or only generic constraints are placed on learned states (e.g. monotone ordering of latent stages)."),
    ("trans", "compared", "As 'learned', and alternative structures or numbers of states or subtypes are compared formally (e.g. choosing the number of subtypes by cross-validation)."),
    ("trans", "prespec", "The permitted transitions between named states are fixed by the investigators before fitting, from clinical knowledge or natural history."),
    ("trans", "tested", "As 'prespec', and the prespecified structure is tested against alternative structures of matched complexity. Sensitivity analyses that change state definitions or data handling, not the permitted transitions, do not count as compared or tested."),
    ("interv", "Y", "A treatment or action enters the dynamic model as an input that changes states or transition probabilities (MDP action, input-output HMM)."),
    ("interv", "N", "Treatment only as a state, a censoring event, a study-level moderator in a meta-regression, or absent."),
    ("prox", "Y", "The study estimates how close an individual or system is to a state transition from within-system signals (early-warning indicators, critical slowing down, DNB, entropy scores)."),
    ("prox", "N", "Ordinary risk prediction of an outcome."),
    ("conf", "high / medium", "high: the code follows directly from the text. medium: a decision rule was needed for an unclear report, or only the abstract was available."),
    ("General", "", "Code what the study itself did and reported, not what it might permit or what later work did. When two codes fit after the rules, choose the more conservative one (lower in the list) and set conf = medium."),
]


def coding_sheet(wb, title, study_keys, n_hint_rows=True):
    ws = wb.create_sheet(title)
    hdr = ["order", "key", "reference"] + DIMS + ["source", "minutes", "evidence"]
    ws.append(hdr)
    ws.append(["", "", "allowed values"] + HINTS + ["full text / abstract only", "time spent", "quote or page, and the reason"])
    for i, k in enumerate(study_keys, 1):
        ws.append([i, k, ref_text(k)] + [""] * (len(DIMS) + 3))
    widths = [6, 16, 62, 10, 10, 6, 13, 7, 6, 8, 13, 8, 60]
    for j, w in enumerate(widths):
        ws.column_dimensions[chr(65 + j)].width = w
    for c in range(1, len(hdr) + 1):
        h = ws.cell(1, c); h.font = bold; h.fill = grey; h.border = box; h.alignment = wrap
        g = ws.cell(2, c); g.font = Font(name=F, size=8, italic=True, color="555555"); g.alignment = wrap
    last = 2 + len(study_keys)
    for r in range(3, last + 1):
        for c in range(1, len(hdr) + 1):
            cell = ws.cell(r, c); cell.border = box; cell.alignment = wrap
            cell.font = small if c <= 3 else norm
            if c >= 4:
                cell.fill = yellow
    for col, dim in zip("DEFGHIJ", DIMS):
        dv = DataValidation(type="list", formula1=f'"{OPTIONS[dim]}"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Invalid code", error="Choose a value from the list (see Codebook).")
        ws.add_data_validation(dv); dv.add(f"{col}3:{col}{last}")
    dv = DataValidation(type="list", formula1=f'"{OPTIONS["source"]}"', allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"K3:K{last}")
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="600", allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"L3:L{last}")
    ws.freeze_panes = "D3"
    ws["B1"].comment = Comment("Do not edit the key column: it links the two coders' sheets.", "Coordinator")
    return ws


for letter, name, seed in CODERS:
    wb = Workbook()
    ins = wb.active; ins.title = "Instructions"
    rows = [
        (f"Independent coding workbook, coder {letter}",),
        ("",),
        ("Coder", name),
        ("Step 1. Calibration", "Code the 5 studies on the 'Calibration' sheet first, alone. Then meet the other coder and the coordinator to compare them and agree how the rules apply. Calibration studies are outside the sample and are not used to compute agreement."),
        ("Step 2. Independent coding", "Code all 63 studies on the 'Coding' sheet, in the order given (your order differs from the other coder's). Read the full text of each study; if it is not accessible, use the abstract and choose 'abstract only' in the source column."),
        ("What to fill", "Only the yellow cells. Use the drop-down lists for the seven code columns. Record the minutes spent per study and, in 'evidence', a short quote or page number and the reason for each non-obvious code."),
        ("Independence", "Until you return this file, do not look at the existing coding sheet (coding_sheet.csv), Supplementary Tables 7 and 9, Fig. 2 of the manuscript or its descriptions of these studies, or the other coder's workbook, and do not discuss individual studies with anyone."),
        ("No AI tools", "Do not use AI tools, including large language models, to read studies or to decide codes. A dictionary or a translation of single terms is fine."),
        ("Questions", "Ask the coordinator in writing about the meaning of a rule, never about the code of a particular study. Questions and answers are logged on the 'Queries' sheet and sent to both coders."),
        ("When unsure", "Apply the decision rules on the 'Codebook' sheet, choose the more conservative code, set conf to medium and explain in 'evidence'."),
        ("Time", "About 15 to 25 minutes per study, 16 to 26 hours for the 63 studies."),
        ("Return", "Return this file to the coordinator (Junwei Duan) when all 63 rows are complete. Do not change the 'key' column or the order of rows."),
    ]
    for r in rows:
        ins.append(r)
    ins["A1"].font = Font(name=F, bold=True, size=13)
    for r in range(3, len(rows) + 1):
        ins.cell(r, 1).font = bold; ins.cell(r, 2).font = norm
        ins.cell(r, 1).alignment = wrap; ins.cell(r, 2).alignment = wrap
    ins.column_dimensions["A"].width = 26; ins.column_dimensions["B"].width = 110

    coding_sheet(wb, "Calibration", CALIBRATION)
    order = keys[:]
    random.Random(seed).shuffle(order)
    coding_sheet(wb, "Coding", order)

    cb = wb.create_sheet("Codebook")
    cb.append(("Dimension", "Code", "Definition and decision rule"))
    for r in CODEBOOK:
        cb.append(r)
    for c in range(1, 4):
        cb.cell(1, c).font = bold; cb.cell(1, c).fill = grey
    for r in range(2, len(CODEBOOK) + 2):
        for c in range(1, 4):
            cb.cell(r, c).font = norm; cb.cell(r, c).alignment = wrap
    cb.column_dimensions["A"].width = 12; cb.column_dimensions["B"].width = 14; cb.column_dimensions["C"].width = 110

    q = wb.create_sheet("Queries")
    q.append(("date", "question (about a rule, not a study's code)", "answer from the coordinator"))
    for c in range(1, 4):
        q.cell(1, c).font = bold; q.cell(1, c).fill = grey
    q.column_dimensions["A"].width = 12; q.column_dimensions["B"].width = 60; q.column_dimensions["C"].width = 60

    fname = out / f"double_coding_coder{letter}.xlsx"
    wb.save(fname)
    print("saved", fname, "first five keys:", order[:5])
