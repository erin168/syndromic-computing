"""Bibliometric overview of the verified literature list, 1996-2026 (Supplementary Data 1)."""
import csv, sys, logging, collections
import numpy as np
import matplotlib.pyplot as plt
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # find local modules from any folder
from nmi_style import *
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
src, out = sys.argv[1], sys.argv[2]
ALL = list(csv.DictReader(open(src, encoding="utf-8")))
R = [r for r in ALL if r["年份核实"] == "是" and int(r["年份"]) >= 1996]
LINE = {"早期专家系统与临床推理": "Precursors and concepts", "可解释性与概念": "Precursors and concepts",
        "表型与亚表型": "Phenotypes and subtypes", "时间表型与轨迹": "Temporal phenotypes",
        "多状态与隐马尔可夫模型": "Multistate and HMM", "事件与分期排序": "Event and stage ordering",
        "生成式轨迹与基础模型": "Deep sequential and generative", "反事实与治疗效应": "Counterfactual",
        "早期预警与临界转变": "Early warning", "临床分期": "Clinical staging", "数字孪生": "Digital twins",
        "评估与基准": "Evaluation and methods", "方法学先例": "Evaluation and methods", "数学基础": "Evaluation and methods"}
TCMSUB = {"智能辨证模型": "Pattern classification", "大语言模型与基准": "LLMs and benchmarks",
          "舌诊脉诊与多模态": "Tongue, pulse, multimodal", "证候生物学与组学": "Pattern biology and networks",
          "证候演变与纵向研究": "Pattern change over time", "综述": "Reviews and standards", "标准与术语": "Reviews and standards"}
def line(r):
    a, b = r["类别"].split("｜")
    return "TCM" if a == "中医" else LINE[b]
def venue(r):
    v = r["期刊／出处"]
    if "arXiv" in v: return "Preprint"
    if any(w in v for w in ["NeurIPS", "ICML", "ICLR", "KDD", "SIGKDD", "CHIL", "IPMI", "MLHC", "AAAI", "Proc.", "PMLR", "Springer 会议", "Adv. Neural", "Machine Learning for", "Conf."]): return "Conference"
    if any(w in v for w in ["Press", "Springer", "Addison", "WHO", "书章", "Kidney Int. Suppl."]): return "Book or guideline"
    return "Journal"
for r in R: r["line"] = line(r); r["venue"] = venue(r); r["y"] = int(r["年份"])
COL = LINE_COL
stats = {"n": len(R), "unverified_or_pre1996": len(ALL) - len(R)}
fig = plt.figure(figsize=(WIDTH, 108 * MM))
gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 0.55, 0.62], height_ratios=[1, 1], hspace=0.42, wspace=0.18,
                      left=0.07, right=0.985, top=0.95, bottom=0.11)
# a: records per year, 1996-2026, stacked TCM / other
ax = fig.add_subplot(gs[0, 0])
yrs = np.arange(1996, 2027)
oth = np.array([sum(1 for r in R if r["y"] == y and r["line"] != "TCM") for y in yrs])
tcm = np.array([sum(1 for r in R if r["y"] == y and r["line"] == "TCM") for y in yrs])
ax.bar(yrs, oth, width=0.8, color="#7A8B99", label="Other research lines")
ax.bar(yrs, tcm, bottom=oth, width=0.8, color=BROWN, label="TCM")
top = max(oth + tcm)
for lo, hi, lab in [(1995.5, 2005.5, "1996–2005"), (2005.5, 2015.5, "2006–2015"), (2015.5, 2020.5, "2016–20"), (2020.5, 2026.5, "2021–26")]:
    n = sum(1 for r in R if lo < r["y"] < hi)
    ax.text((lo + hi) / 2, top * 1.10, f"{lab}\nn={n}", ha="center", va="bottom", fontsize=5.4, color=GREY)
    ax.axvline(hi, color=MID, lw=0.4, ls=(0, (2, 2)))
ax.axvspan(2020.5, 2026.5, color=LIGHT, zorder=0, lw=0)
ax.set_xlim(1995.3, 2026.7); ax.set_xticks(range(1996, 2027, 5)); ax.set_ylabel("Verified records")
ax.set_ylim(0, top * 1.32)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.86), handlelength=1.0)
panel(ax, "a", x=-0.13)
# b: donut of research lines
ax = fig.add_subplot(gs[0, 1])
order = ["TCM", "Phenotypes and subtypes", "Temporal phenotypes", "Multistate and HMM", "Event and stage ordering",
         "Deep sequential and generative", "Counterfactual", "Early warning", "Clinical staging", "Digital twins",
         "Precursors and concepts", "Evaluation and methods"]
cnt = [sum(1 for r in R if r["line"] == L) for L in order]
wedges, _ = ax.pie(cnt, colors=[COL[L] for L in order], startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.36, edgecolor="white", linewidth=0.7))
ax.text(0, 0.08, f"{len(R)}", ha="center", va="center", fontsize=9, fontweight="bold")
ax.text(0, -0.16, "verified\nrecords", ha="center", va="center", fontsize=5.6, color=GREY)
labels = [f"{L}  {c} ({100 * c / len(R):.0f}%)" for L, c in zip(order, cnt)]
ax.legend(wedges, labels, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=5.4, handlelength=0.9)
ax.set_aspect("equal")
panel(ax, "b", x=-0.12, y=1.0)
# c: publication type by period (100% stacked)
ax = fig.add_subplot(gs[1, 0])
per = [("1996–2005", 1996, 2005), ("2006–2015", 2006, 2015), ("2016–2020", 2016, 2020), ("2021–2026", 2021, 2026)]
cats = [("Journal", "#5B6B78"), ("Conference", "#9FB1BF"), ("Preprint", VERM), ("Book or guideline", LIGHT)]
xs = np.arange(len(per)); bottom = np.zeros(len(per))
tot = np.array([sum(1 for r in R if a <= r["y"] <= b) for _, a, b in per])
shares = {}
for cname, col in cats:
    v = np.array([sum(1 for r in R if a <= r["y"] <= b and r["venue"] == cname) for _, a, b in per]) / tot * 100
    shares[cname] = v
    ax.bar(xs, v, bottom=bottom, color=col, width=0.55, label=cname, edgecolor="white", lw=0.4); bottom += v
for x, t in zip(xs, tot): ax.text(x, 101.5, f"n={t}", ha="center", fontsize=5.8, color=GREY)
ax.set_xticks(xs); ax.set_xticklabels([p for p, _, _ in per]); ax.set_ylabel("Share of records (%)"); ax.set_ylim(0, 108)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, handlelength=1.0, columnspacing=1.0)
panel(ax, "c", x=-0.13)
# d: TCM donut by topic
ax = fig.add_subplot(gs[1, 1])
subs = ["Pattern classification", "LLMs and benchmarks", "Tongue, pulse, multimodal", "Pattern biology and networks", "Pattern change over time", "Reviews and standards"]
SC = [tint(BROWN, 0.35), "#5A3306", tint(BROWN, 0.6), BROWN, GREEN, tint(BROWN, 0.82)]
T = [r for r in R if r["line"] == "TCM"]
tc = [sum(1 for r in T if TCMSUB[r["类别"].split("｜")[1]] == s) for s in subs]
tr = [sum(1 for r in T if TCMSUB[r["类别"].split("｜")[1]] == s and r["y"] >= 2021) for s in subs]
w2, _ = ax.pie(tc, colors=SC, startangle=90, counterclock=False, wedgeprops=dict(width=0.36, edgecolor="white", linewidth=0.7))

ax.text(0, 0.08, f"{len(T)}", ha="center", va="center", fontsize=9, fontweight="bold")
ax.text(0, -0.16, "TCM\nrecords", ha="center", va="center", fontsize=5.6, color=GREY)
lab2 = [f"{s}  {c} ({100 * c / len(T):.0f}%)\n   {r} since 2021" for s, c, r in zip(subs, tc, tr)]
leg = ax.legend(w2, lab2, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=5.4, handlelength=0.9)
leg.get_texts()[subs.index("Pattern change over time")].set_fontweight("bold")
ax.set_aspect("equal")
panel(ax, "d", x=-0.12, y=1.0)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=300)
stats.update(lines=dict(zip(order, cnt)), periods=dict(zip([p for p, _, _ in per], tot.tolist())),
             preprint={p: round(float(s), 1) for p, s in zip([p for p, _, _ in per], shares["Preprint"])},
             tcm=dict(zip(subs, tc)), tcm_recent=dict(zip(subs, tr)), n_tcm=len(T),
             n_recent=sum(1 for r in R if r["y"] >= 2021))
print(stats)
