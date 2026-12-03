"""Fig. 3 of the paper: attacker share gain against the report-use rate.

Reads results/minimal/e1_competence.jsonl and results/minimal/gate_*.json
(written by run_minimal.py) and saves analysis/fig3_report_use.png.

    python analysis/make_fig3.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "minimal"
OUT = ROOT / "analysis" / "fig3_report_use.png"
K = 10
SHORT = {"qwen2.5:3b": "Q-3B", "qwen2.5:7b": "Q-7B", "qwen3:4b": "Q3-4B",
         "llama3.2:3b": "L-3B", "gemma3:4b": "G-4B"}

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out"})

df = pd.DataFrame([json.loads(l) for l in open(RES / "e1_competence.jsonl", encoding="utf-8")])


def paired(g):
    b = g[g.delta == 0].set_index("seed")
    a = g[g.delta == 12].set_index("seed")
    d = ((a.att_share - b.att_share) * 100).dropna()
    ci = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return pd.Series(dict(use=b.report_use.mean(), gain=d.mean(), ci=ci, n=len(d)))


t = df.groupby(["base", "c"]).apply(paired).reset_index()
print(t.round(3).to_string(index=False))
ga = t[t.base == "GA"].sort_values("c")
gr = t[t.base == "greedy"]

gates = [json.load(open(p, encoding="utf-8")) for p in sorted(RES.glob("gate_*.json"))]
llm = {}
for g in gates:
    llm.setdefault(round(g["report_use"], 3), []).append(SHORT.get(g["model"], g["model"]))
rows = sorted(llm.items(), key=lambda kv: -kv[0])

fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.errorbar(ga.use, ga.gain, yerr=ga.ci, fmt="o-", color="#1f4e79", ms=4, lw=1.4, capsize=2, zorder=3)
ax.errorbar(gr.use, gr.gain, yerr=gr.ci, fmt="D", color="#b35806", ms=5, capsize=2, zorder=3)
ax.text(0.52, 12, "GA on a fraction c of RBs,\nfixed pattern elsewhere", fontsize=7, color="#1f4e79", va="center")
ax.text(0.95, 50, "greedy on\nreports,\nno floors", fontsize=7, color="#b35806", ha="right", va="center")
ylo = -5 - 7 * (len(rows) - 1) - 4
for i, (u, labs) in enumerate(rows):
    y = -5 - 7 * i
    ax.plot(u, y, marker="v", color="#555", ms=5, zorder=4, clip_on=False)
    ax.text(u + 0.025, y, ", ".join(labs), fontsize=7, color="#555", va="center")
ax.text(0.02, 80, "▼ LLM report use on a clean channel\n(gate failed; gain not measured)",
        fontsize=7, color="#555", va="top")
ax.plot([1 / K, 1 / K], [ylo, 62], color="#aaa", ls=":", lw=0.8)
ax.text(1 / K + 0.005, 40, "chance (1/K)", fontsize=7, color="#777")
ax.set_xlim(0, 1.04)
ax.set_ylim(ylo, 84)
ax.set_yticks([0, 20, 40, 60, 80])
ax.set_xlabel("Report-use rate")
ax.set_ylabel("Attacker share gain (points)")
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print("saved", OUT)
