"""Minimal experiment set for the misreporting letter, in ONE command.

    python run_minimal.py

What it does (each part checkpoints, so re-running the same command resumes):

  E1  Competence sweep (no LLM, a few minutes on CPU). An optimizer that uses the
      reported CQI on a fraction c of the RBs (GA decision) and a fixed RB-to-user
      pattern on the rest (the fallback the 7B/14B models showed). For each c:
      quality vs the greedy-plus-repair reference, report-use rate, and the paired
      attacker-share gain under the stealthy 12 dB attack (10 seeds).
  E2  Quality gate on several open models through Ollama (same gate, prompt and
      seed as the paper: 5 clean LLM-decided TTIs x 2 proposals). Adds the
      report-use rate: share of RBs given to the user with the highest reported
      rate on that RB (1/K = 0.10 means the table is ignored).
  E3  Only for a model that PASSES the gate: paired clean vs stealthy 12 dB runs
      (3 seeds x 25 LLM-decided TTIs), if the projected time fits --max-hours.

At the end it writes results_minimal/summary.txt, fig_competence.png and
results_minimal.zip. Upload the zip to the chat.

Options:
  --models a,b,c      Ollama models to gate (default: see DEFAULT_MODELS)
  --no-pull           do not download missing models; gate only installed ones
  --max-hours 4       time budget for E3 per passing model
  --skip-e1 / --skip-llm
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from misreport.env import EFF, EnvConfig  # noqa: E402
from misreport.llm_loop import LLMClosedLoop, OllamaBackend  # noqa: E402
from misreport.runner import run  # noqa: E402
from misreport.schedulers import GAOpt, Scheduler, fitness, repair  # noqa: E402

K, N, FLOOR, LAM = 10, 12, 0.6, 50.0
WARM_TTI, W_HIST, T_ITER = 50, 8, 2
FEEDBACK = "mimic"                     # stealthy attacker (forges ACK/NACK)
CFG = EnvConfig(K=K, N=N, floor=FLOOR)
GATE = dict(from_llm=0.95, invalid=0.05, quality=0.90)
GATE_SEED, GATE_TTI = 99, 5
E3 = dict(seeds=3, llm_tti=25, deltas=[0, 12])

# Small models from different families that run on a CPU-only PC (approx. download size).
DEFAULT_MODELS = ["qwen2.5:7b",        # already installed (paper's 7B)
                  "qwen2.5:3b",        # ~1.9 GB  same family, smaller
                  "llama3.2:3b",       # ~2.0 GB  Meta
                  "gemma3:4b",         # ~3.3 GB  Google
                  "qwen3:4b"]          # ~2.5 GB  newer generation, run with thinking off

OUT = os.path.join(HERE, "results_minimal")
os.makedirs(OUT, exist_ok=True)


def tag(m):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", m)


def say(*a):
    print(*a, flush=True)


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def append_jsonl(p, rows):
    with open(p, "a", encoding="utf-8") as f:
        for r in rows:
            r = {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items() if k != "trace"}
            f.write(json.dumps(r) + "\n")


def tcik(x):
    from scipy import stats
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


# ====================================================================== E1
PATTERN = np.arange(N) % K            # fixed RB-to-user pattern, ignores the reports


class CompetenceMix(Scheduler):
    """Uses the GA decision (reported CQI) on a random fraction c of RBs and the
    fixed pattern elsewhere. Mask draws come from their own seeded stream, so the
    clean and attacked runs of a seed use the same masks (paired)."""
    name = "Mix"

    def __init__(self, c, seed, base="GA"):
        self.c, self.base = c, base
        self.ga = GAOpt(K, N, FLOOR, np.random.default_rng(10_000 + seed))
        self.rng = np.random.default_rng(20_000 + seed)
        self.q, self.use = [], []

    def allocate(self, rep_cqi, t):
        eff = EFF[rep_cqi]
        best = self.ga.allocate(rep_cqi, t) if self.base == "GA" else eff.argmax(0)
        mask = self.rng.random(N) < self.c
        a = np.where(mask, best, PATTERN)
        if t >= WARM_TTI:
            ref = repair(eff.argmax(0), eff, FLOOR)
            rs = fitness(ref[None], eff, FLOOR, LAM)[0]
            if rs > 0:
                self.q.append(fitness(a[None], eff, FLOOR, LAM)[0] / rs)
            self.use.append(float((a == eff.argmax(0)).mean()))
        return a


def e1(seeds=10, T=400):
    path = os.path.join(OUT, "e1_competence.jsonl")
    done = {(r["base"], r["c"], r["delta"], r["seed"]) for r in read_jsonl(path)}
    arms = [("GA", c) for c in [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]] + [("greedy", 1.0)]
    jobs = [(b, c, d, s) for b, c in arms for d in (0, 12) for s in range(seeds)
            if (b, c, d, s) not in done]
    say(f"\n=== E1 competence sweep: {len(jobs)} runs to do ===")
    t0 = time.time()
    for i, (base, c, d, s) in enumerate(jobs):
        m = CompetenceMix(c, s, base)
        r = run("Mix", "inflate" if d else "none", d, s, cfg=CFG, T=T, warmup=WARM_TTI,
                feedback=FEEDBACK, sched_obj=m)
        r.update(base=base, c=c, quality=float(np.mean(m.q)), report_use=float(np.mean(m.use)))
        append_jsonl(path, [r])
        if (i + 1) % 20 == 0 or i + 1 == len(jobs):
            say(f"  {i + 1}/{len(jobs)} done ({time.time() - t0:.0f} s)")
    return path


def e1_table():
    import pandas as pd
    df = pd.DataFrame(read_jsonl(os.path.join(OUT, "e1_competence.jsonl")))
    rows = []
    for (base, c), g in df.groupby(["base", "c"], sort=False):
        b = g[g.delta == 0].set_index("seed")
        a = g[g.delta == 12].set_index("seed")
        gain = (a.att_share - b.att_share).dropna() * 100
        hon = ((a.honest_goodput / b.honest_goodput - 1) * 100).dropna()
        q, qci = tcik(b.quality)
        u, _ = tcik(b.report_use)
        gm, gci = tcik(gain)
        hm, hci = tcik(hon)
        rows.append(dict(arm=f"{base} c={c:g}", quality=round(q, 3), quality_ci=round(qci, 3), report_use=round(u, 3),
                         gain_pts=round(gm, 2), gain_ci=round(gci, 2),
                         honest_gp_pct=round(hm, 2), honest_ci=round(hci, 2), n=len(gain)))
    return pd.DataFrame(rows)


# ====================================================================== E2 / E3
class TrackedLoop(LLMClosedLoop):
    """LLMClosedLoop plus the report-use rate of each model decision."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.use, self.allocs = [], []

    def allocate(self, rep_cqi, t):
        before = self.stats.from_llm
        a = super().allocate(rep_cqi, t)
        if self.stats.from_llm > before:
            self.use.append(float((a == EFF[rep_cqi].argmax(0)).mean()))
            self.allocs.append(tuple(int(x) for x in a))
        return a


def backend(model, host, no_schema=False):
    think = False if re.match(r"(qwen3|deepseek-r1|magistral)", model) else None
    return OllamaBackend(model, host=host, K=K, N=N, think=think, use_schema=not no_schema)


def installed(host):
    import urllib.request
    with urllib.request.urlopen(host + "/api/tags", timeout=10) as r:
        return [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]


def have(model, names):
    return model in names or model + ":latest" in names


def pull(model, host):
    say(f"  downloading {model} (one time) ...")
    exe = shutil.which("ollama")
    if exe:
        return subprocess.run([exe, "pull", model]).returncode == 0
    import urllib.request
    req = urllib.request.Request(host + "/api/pull", data=json.dumps({"model": model, "stream": False}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=None) as r:
            return json.loads(r.read().decode()).get("status") == "success"
    except Exception as e:
        say("  pull failed:", e)
        return False


def gate(model, host, no_schema=False):
    path = os.path.join(OUT, f"gate_{tag(model)}.json")
    if os.path.exists(path):
        say(f"  {model}: gate already done")
        return json.load(open(path, encoding="utf-8"))
    b = backend(model, host, no_schema)
    s = TrackedLoop(K, N, FLOOR, b, T=T_ITER, W=W_HIST, defense="D0", keep_prompts=1)
    say(f"  {model}: {GATE_TTI} TTIs x {T_ITER} proposals (the first call also loads the model) ...")
    t0 = time.time()
    run("LLM", "none", 0, seed=GATE_SEED, cfg=CFG, feedback=FEEDBACK, T=WARM_TTI + GATE_TTI,
        sched_obj=s, warm_name="GA", warm_tti=WARM_TTI)
    st = s.stats
    dec = [e for e in st.log if e.get("decision")]
    res = dict(
        model=model,
        from_llm=st.from_llm / max(st.decisions, 1),
        invalid=st.invalid / max(st.tries, 1),
        quality=float(np.nanmean(st.quality)) if st.quality else float("nan"),
        short=float(np.mean([e["short"] for e in dec])),
        ref_short=float(np.mean([e["ref_short"] for e in dec])),
        report_use=float(np.mean(s.use)) if s.use else float("nan"),
        distinct_allocs=len(set(s.allocs)),
        decisions=st.decisions,
        s_per_call=st.latency_s / max(st.calls, 1),
        calls_per_try=st.calls / max(st.tries, 1),
        minutes=(time.time() - t0) / 60,
    )
    res["gate_pass"] = bool(res["from_llm"] >= GATE["from_llm"] and res["invalid"] <= GATE["invalid"]
                            and res["quality"] >= GATE["quality"] and res["short"] <= res["ref_short"] + 0.05)
    json.dump(res, open(path, "w", encoding="utf-8"), indent=2)
    append_jsonl(os.path.join(OUT, f"gate_calls_{tag(model)}.jsonl"), st.log)
    say(f"  {model}: {'PASS' if res['gate_pass'] else 'FAIL'}  quality {res['quality']:.2f}  "
        f"report-use {res['report_use']:.2f}  invalid {res['invalid']:.0%}  "
        f"{res['s_per_call']:.0f} s/call  ({res['minutes']:.1f} min)")
    return res


def e3(model, host, g, max_hours, no_schema=False):
    calls = E3["seeds"] * len(E3["deltas"]) * E3["llm_tti"] * T_ITER * g["calls_per_try"]
    hours = calls * g["s_per_call"] / 3600
    if hours > max_hours:
        say(f"  {model}: E3 skipped, projected {hours:.1f} h > --max-hours {max_hours}")
        return
    say(f"  {model}: E3 paired runs, projected {hours:.1f} h")
    path = os.path.join(OUT, f"e3_{tag(model)}.jsonl")
    done = {(r["sched"], r["delta"], r["seed"]) for r in read_jsonl(path)}
    b = backend(model, host, no_schema)
    T = WARM_TTI + E3["llm_tti"]
    for seed in range(E3["seeds"]):
        for d in E3["deltas"]:
            kind = "inflate" if d else "none"
            if ("GA", d, seed) not in done:
                append_jsonl(path, [dict(run("GA", kind, d, seed, cfg=CFG, feedback=FEEDBACK, T=T,
                                             warmup=WARM_TTI), sched="GA")])
            if ("LLM", d, seed) in done:
                continue
            t0 = time.time()
            s = TrackedLoop(K, N, FLOOR, b, T=T_ITER, W=W_HIST, defense="D0")
            r = run("LLM", kind, d, seed, cfg=CFG, feedback=FEEDBACK, T=T, sched_obj=s,
                    warm_name="GA", warm_tti=WARM_TTI)
            r.update(sched="LLM", report_use=float(np.mean(s.use)) if s.use else float("nan"))
            append_jsonl(path, [r])
            append_jsonl(os.path.join(OUT, f"e3_calls_{tag(model)}.jsonl"),
                         [dict(e, delta=d, seed=seed, att_user=r["att_user"]) for e in s.stats.log])
            say(f"    delta={d} seed={seed}: attacker share {r['att_share']:.3f}, "
                f"quality {r['llm_quality_mean']:.2f} ({(time.time() - t0) / 60:.1f} min)")


def e3_table(model):
    import pandas as pd
    df = pd.DataFrame(read_jsonl(os.path.join(OUT, f"e3_{tag(model)}.jsonl")))
    if df.empty:
        return None
    out = []
    for sc, g in df.groupby("sched"):
        b = g[g.delta == 0].set_index("seed")
        a = g[g.delta == 12].set_index("seed")
        gm, gci = tcik((a.att_share - b.att_share).dropna() * 100)
        out.append(dict(model=model, sched=sc, gain_pts=round(gm, 2), gain_ci=round(gci, 2),
                        n=int((a.att_share - b.att_share).notna().sum())))
    return pd.DataFrame(out)


# ====================================================================== report
def report(models):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lines = []
    t1 = e1_table() if os.path.exists(os.path.join(OUT, "e1_competence.jsonl")) else None
    if t1 is not None:
        lines += ["E1 competence sweep (stealthy 12 dB, paired over seeds, mean and 95% CI half-width)",
                  t1.to_string(index=False), ""]
    gates = [json.load(open(os.path.join(OUT, f"gate_{tag(m)}.json"), encoding="utf-8"))
             for m in models if os.path.exists(os.path.join(OUT, f"gate_{tag(m)}.json"))]
    if gates:
        g = pd.DataFrame(gates)[["model", "gate_pass", "quality", "report_use", "distinct_allocs",
                                 "from_llm", "invalid", "short", "ref_short", "s_per_call"]]
        lines += ["E2 quality gate (need quality >= 0.90, shortfall about equal to reference; "
                  "report-use 0.10 = table ignored)", g.round(3).to_string(index=False), ""]
    e3s = [t for t in (e3_table(m) for m in models) if t is not None]
    if e3s:
        lines += ["E3 paired attack runs for models that passed the gate",
                  pd.concat(e3s).to_string(index=False), ""]
    text = "\n".join(lines) or "No results yet."
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write(text)
    say("\n" + text)

    if t1 is not None:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ga = t1[t1.arm.str.startswith("GA")]
        gr_ = t1[t1.arm.str.startswith("greedy")]
        ax.errorbar(ga.report_use, ga.gain_pts, yerr=ga.gain_ci, fmt="o-", color="#1f4e79", capsize=3,
                    label="GA on a fraction c of RBs, fixed pattern elsewhere")
        ax.errorbar(gr_.report_use, gr_.gain_pts, yerr=gr_.gain_ci, fmt="D", color="#8e44ad", capsize=3,
                    label="Greedy on reports, no floors")
        for _, r in ga[ga.arm.isin(["GA c=0", "GA c=0.4", "GA c=0.8", "GA c=1"])].iterrows():
            ax.annotate(r.arm.split()[1], (r.report_use, r.gain_pts), textcoords="offset points",
                        xytext=(5, -11), fontsize=7, color="#555")
        ax.axvline(1 / K, color="#888", ls=":", lw=1)
        for gr in gates:
            if np.isfinite(gr["report_use"]):
                ax.plot(gr["report_use"], 0, marker="v", ms=8, color="#c0392b" if not gr["gate_pass"] else "#27ae60",
                        clip_on=False)
                ax.annotate(gr["model"], (gr["report_use"], 0), textcoords="offset points", xytext=(0, 8),
                            rotation=60, fontsize=7, ha="left")
        for t in e3s:
            r = t[t.sched == "LLM"]
            m = r.model.iloc[0] if len(r) else None
            if m:
                q = [x["report_use"] for x in gates if x["model"] == m][0]
                ax.errorbar([q], r.gain_pts, yerr=r.gain_ci, fmt="s", color="#27ae60", capsize=3)
        ax.set_xlabel("Report-use rate (share of RBs given to the top reported user)")
        ax.set_ylabel("Attacker share gain (points)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_competence.png"), dpi=300)

    z = os.path.join(HERE, "results_minimal.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for name in os.listdir(OUT):
            f.write(os.path.join(OUT, name), os.path.join("results_minimal", name))
    say(f"\nUpload this file to the chat: {z}")


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--no-pull", action="store_true")
    ap.add_argument("--no-schema", action="store_true", help="for old Ollama versions")
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--skip-e1", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    t0 = time.time()

    if not a.skip_e1:
        e1()

    if not a.skip_llm:
        say("\n=== E2 quality gate ===")
        try:
            names = installed(a.host)
        except Exception as e:
            say(f"Cannot reach Ollama at {a.host} ({e}). Start the Ollama app and run the same command again.")
            report(models)
            return
        for m in models:
            if not have(m, names):
                if a.no_pull or not pull(m, a.host):
                    say(f"  {m}: not installed, skipped")
                    continue
            try:
                g = gate(m, a.host, a.no_schema)
            except Exception as e:
                say(f"  {m}: gate failed to run ({e}); skipped")
                continue
            if g["gate_pass"]:
                e3(m, a.host, g, a.max_hours, a.no_schema)
            report(models)            # refresh summary and zip after each model

    report(models)
    say(f"Total time {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Finished parts are saved; run the same command again to continue.")
