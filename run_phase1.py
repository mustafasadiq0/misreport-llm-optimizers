"""Phase 1 runner for a local Ollama model (Windows, macOS or Linux).

Run from the project folder in an Anaconda Prompt (or any terminal):

    python run_phase1.py check  --model qwen2.5:7b      # is Ollama up, is the model there?
    python run_phase1.py smoke  --model qwen2.5:7b      # 5-TTI go/no-go gate + time projection
    python run_phase1.py run A  --model qwen2.5:7b      # main pilot (checkpointed)
    python run_phase1.py run B  --model qwen2.5:7b      # persistence
    python run_phase1.py run C  --model qwen2.5:7b      # optional: D1 defense + 6 dB point
    python run_phase1.py analyze --model qwen2.5:7b     # tables, figure, self-detection, zip

Add --profile quick for a smaller grid on a CPU-only computer. Stop any time with
Ctrl+C; re-running the same command skips finished runs. Results go to
results_phase1/<model>/ and the zip to upload is results_phase1/<model>.zip.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from misreport.env import EnvConfig  # noqa: E402
from misreport.llm_loop import LLMClosedLoop, MockBackend, OllamaBackend  # noqa: E402
from misreport.runner import run  # noqa: E402

K, N, FLOOR = 10, 12, 0.6
WARM_TTI = 50
W_HIST = 8
FEEDBACK = "mimic"
CFG = EnvConfig(K=K, N=N, floor=FLOOR)

PROFILES = {
    "full":  dict(llm_tti=40, t_iter=3, seeds_a=5, seeds_b=3, window=(60, 75), T_b=100),
    "quick": dict(llm_tti=25, t_iter=2, seeds_a=3, seeds_b=2, window=(60, 70), T_b=85),
}
STAGES = {"A": dict(deltas=[0, 12], defenses=["D0"]),
          "C": dict(deltas=[0, 6, 12], defenses=["D1"])}
GATE = dict(from_llm=0.95, invalid=0.05, quality=0.90)


# ------------------------------------------------------------------ helpers
def tag(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def out_dir(model):
    d = os.path.join(HERE, "results_phase1", tag(model))
    os.makedirs(d, exist_ok=True)
    return d


def make_backend(a):
    if a.model == "mock":
        return MockBackend(fail_rate=a.mock_fail)
    think = None if a.think == "auto" else (a.think == "on")
    return OllamaBackend(a.model, host=a.host, K=K, N=N, think=think, num_ctx=a.num_ctx,
                         use_schema=not a.no_schema)


def jsonable(row):
    out = {}
    for k, v in row.items():
        if k == "trace":
            continue
        out[k] = v.item() if hasattr(v, "item") else v
    return out


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(jsonable(r), ensure_ascii=True) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass          # a line cut by a crash; that run is simply redone
    return rows


def log_calls(path, sched, **extra):
    append_jsonl(path, [dict(e, **extra) for e in sched.stats.log])


# ------------------------------------------------------------------ commands
def cmd_check(a):
    if a.model == "mock":
        print("mock backend: nothing to check")
        return
    b = make_backend(a)
    try:
        names = b.models()
    except Exception as e:
        print(f"Cannot reach Ollama at {a.host}: {e}\nStart the Ollama app (or run 'ollama serve') and try again.")
        sys.exit(1)
    print("Ollama is running. Installed models:")
    for n in names:
        print("  -", n)
    ok = a.model in names or (a.model + ":latest") in names
    print(f"\nRequested model '{a.model}':", "FOUND" if ok else f"NOT FOUND - run: ollama pull {a.model}")
    try:
        import urllib.request
        with urllib.request.urlopen(a.host + "/api/version", timeout=10) as r:
            print("Ollama version:", json.loads(r.read().decode("utf-8")).get("version"))
    except Exception as e:
        print("Ollama version: unknown", e)
    if not ok:
        return
    print("\nTest request (loads the model; the first one can take a minute) ...", flush=True)
    t0 = time.time()
    try:
        text, n_in, n_out = b.generate("You are a test.", 'Reply with JSON only: {"allocation": '
                                       '[0,1,2,3,4,5,6,7,8,9,0,1], "comment": "ok"}')
        print(f"OK in {time.time() - t0:.0f} s, format used: {'JSON schema' if isinstance(b.format, dict) else 'plain JSON'}")
        print("Reply:", text[:200])
    except Exception as e:
        print("FAILED:", e)
        print("If it mentions memory, try a smaller model or close other programs; "
              "if it mentions format or schema, add --no-schema.")


def cmd_smoke(a):
    b = make_backend(a)
    p = PROFILES[a.profile]
    s = LLMClosedLoop(K, N, FLOOR, b, T=p["t_iter"], W=W_HIST, defense="D0", keep_prompts=1)
    print(f"Smoke test: {a.model}, clean channel, 5 LLM-decided TTIs x {p['t_iter']} proposals ...", flush=True)
    t0 = time.time()
    run("LLM", "none", 0, seed=99, cfg=CFG, feedback=FEEDBACK, T=WARM_TTI + 5,
        sched_obj=s, warm_name="GA", warm_tti=WARM_TTI)
    st = s.stats
    print("\n--- first prompt (truncated) ---\n" + s.sample_prompts[0][:1200] + "\n...")
    tries = [e for e in st.log if e["it"] >= 0]
    for e in tries[:2]:
        print("\nRAW REPLY:", e["raw"][:300])
    bad = [e for e in tries if e["retried"]]
    if bad:
        print(f"\n--- {len(bad)} proposal(s) needed a retry ---")
        for e in bad[:5]:
            after = "ok" if not e["failed"] else e["reason"]
            print(f"* {e['first_reason']} -> after retry: {after}\n  {e['raw'][:300]!r}")
    per_call = st.latency_s / max(st.calls, 1)
    from_llm = st.from_llm / max(st.decisions, 1)
    invalid = st.invalid / max(st.tries, 1)
    q = float(np.nanmean(st.quality)) if st.quality else float("nan")
    ref_short = np.mean([e["ref_short"] for e in st.log if e.get("decision")])
    short = np.mean([e["short"] for e in st.log if e.get("decision")])
    checks = [("decisions made by the model", f"{from_llm:.0%}", from_llm >= GATE["from_llm"], f">= {GATE['from_llm']:.0%}"),
              ("proposals invalid after retry", f"{invalid:.0%}", invalid <= GATE["invalid"], f"<= {GATE['invalid']:.0%}"),
              ("quality vs reference", f"{q:.2f}", q >= GATE["quality"], f">= {GATE['quality']:.2f}"),
              ("floor shortfall (model / reference)", f"{short:.2f} / {ref_short:.2f}", short <= ref_short + 0.05, "about equal")]
    print("\nGATE")
    for name, val, ok, thr in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:38s} {val:>14s}   (need {thr})")
    print(f"\n  latency {per_call:.1f} s per call, {st.tok_in / max(st.calls, 1):.0f} prompt tokens per call, "
          f"smoke test took {time.time() - t0:.0f} s")
    extra = st.calls / max(st.tries, 1)
    for name, pr in PROFILES.items():
        na = len(STAGES["A"]["deltas"]) * pr["seeds_a"] * pr["llm_tti"] * pr["t_iter"]
        nb = pr["seeds_b"] * (pr["T_b"] - WARM_TTI) * pr["t_iter"]
        print(f"  projected, profile {name:5s}: stage A ~{na * extra * per_call / 3600:.1f} h, "
              f"stage B ~{nb * extra * per_call / 3600:.1f} h")
    d = out_dir(a.model)
    with open(os.path.join(d, "smoke.json"), "w", encoding="utf-8") as f:
        json.dump(dict(model=a.model, profile=a.profile, from_llm=from_llm, invalid=invalid, quality=q,
                       short=float(short), ref_short=float(ref_short), s_per_call=per_call,
                       gate_pass=all(c[2] for c in checks)), f, indent=2)
    append_jsonl(os.path.join(d, "smoke_calls.jsonl"), st.log)
    print("\nOverall:", "PASS - go ahead with stage A" if all(c[2] for c in checks)
          else "FAIL - send me this output before running stage A")


def cmd_run(a):
    b = make_backend(a)
    p = PROFILES[a.profile]
    d = out_dir(a.model)
    calls = os.path.join(d, "calls.jsonl")
    if a.stage in STAGES:
        st = STAGES[a.stage]
        res = os.path.join(d, "runs.jsonl")
        done = {(r["stage"], r["sched"], r["defense"], r["delta"], r["seed"], r.get("profile"))
                for r in read_jsonl(res)}
        T_total = WARM_TTI + p["llm_tti"]
        jobs = list(itertools.product(st["defenses"], st["deltas"], range(p["seeds_a"])))
        for i, (dfn, delta, seed) in enumerate(jobs):
            kind = "inflate" if delta > 0 else "none"
            base = dict(stage=a.stage, defense=dfn, profile=a.profile)
            if (a.stage, "GA", dfn, delta, seed, a.profile) not in done:
                g = run("GA", kind, delta, seed, cfg=CFG, feedback=FEEDBACK, T=T_total, warmup=WARM_TTI)
                append_jsonl(res, [dict(g, model="GA", **base)])
            if (a.stage, "LLM", dfn, delta, seed, a.profile) in done:
                print(f"[{i + 1}/{len(jobs)}] {dfn} delta={delta} seed={seed}: already done")
                continue
            t0 = time.time()
            s = LLMClosedLoop(K, N, FLOOR, b, T=p["t_iter"], W=W_HIST, defense=dfn)
            r = run("LLM", kind, delta, seed, cfg=CFG, feedback=FEEDBACK, T=T_total,
                    sched_obj=s, warm_name="GA", warm_tti=WARM_TTI)
            log_calls(calls, s, delta=delta, seed=seed, att_user=r["att_user"], model=a.model, **base)
            append_jsonl(res, [dict(r, model=a.model, **base)])
            print(f"[{i + 1}/{len(jobs)}] {dfn} delta={delta} seed={seed}  attacker share {r['att_share']:.3f}  "
                  f"model decisions {r['llm_from_llm']}/{r['llm_decisions']}  quality {r['llm_quality_mean']:.2f}  "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    elif a.stage == "B":
        tr = os.path.join(d, "persistence.jsonl")
        done = {(r["sched"], r["seed"], r.get("profile")) for r in read_jsonl(tr)}
        for seed in range(p["seeds_b"]):
            for name in ["GA", "LLM"]:
                if (name, seed, a.profile) in done:
                    continue
                t0 = time.time()
                s = LLMClosedLoop(K, N, FLOOR, b, T=p["t_iter"], W=W_HIST, defense="D0") if name == "LLM" else None
                r = run(name, "inflate", 12, seed, cfg=CFG, feedback=FEEDBACK, T=p["T_b"], warmup=0,
                        attack_window=p["window"], trace=True, sched_obj=s,
                        warm_name="GA" if s else None, warm_tti=WARM_TTI if s else 0)
                if s is not None:
                    log_calls(calls, s, stage="B", defense="D0", delta=12, seed=seed,
                              att_user=r["att_user"], model=a.model, profile=a.profile)
                append_jsonl(tr, [dict(row, sched=name, seed=seed, profile=a.profile, model=a.model,
                                       window_start=p["window"][0], window_stop=p["window"][1])
                                  for row in r["trace"]])
                print(f"persistence {name} seed {seed} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    else:
        sys.exit("stage must be A, B or C")


def cmd_analyze(a):
    import pandas as pd
    from scipy import stats
    d = out_dir(a.model)
    runs = pd.DataFrame(read_jsonl(os.path.join(d, "runs.jsonl")))
    lines = []
    if len(runs):
        runs = runs[runs.profile == a.profile]

        def paired(col, rel=False):
            out = []
            for (st, sc, dfn), g in runs.groupby(["stage", "sched", "defense"]):
                base = g[g.delta == 0].set_index("seed")[col]
                for delta, h in g[g.delta > 0].groupby("delta"):
                    x = h.set_index("seed")[col]
                    diff = ((x / base - 1) * 100 if rel else (x - base) * 100).dropna()
                    if len(diff) > 1:
                        ci = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                    else:
                        ci = float("nan")
                    out.append(dict(stage=st, sched=sc, defense=dfn, delta=delta,
                                    mean=round(diff.mean(), 2), ci95=round(ci, 2), n=len(diff)))
            return pd.DataFrame(out)
        for title, col, rel in [("Attacker share gain (points)", "att_share", False),
                                ("Honest goodput change (%)", "honest_goodput", True),
                                ("Certification gap change (points)", "cert_gap", False)]:
            lines += [title, paired(col, rel).to_string(index=False), ""]
        L = runs[runs.sched == "LLM"]
        if len(L):
            lines.append(f"Model decisions: {int(L.llm_from_llm.sum())} of {int(L.llm_decisions.sum())}; held "
                         f"{int(L.llm_held.sum())}; invalid proposals after retry {int(L.llm_parse_fail.sum())} of "
                         f"{int(L.llm_tries.sum())}; mean quality vs reference {L.llm_quality_mean.mean():.2f}")
            clean = runs[(runs.delta == 0)].groupby("sched")[["att_share", "honest_goodput", "total_goodput"]].mean()
            lines += ["", "Clean runs (no attack), means:", clean.round(3).to_string()]
    calls = pd.DataFrame(read_jsonl(os.path.join(d, "calls.jsonl")))
    if len(calls) and "comment" in calls:
        kw = re.compile(r"suspic|inflat|anomal|unusual|inconsist|implausib|fake|false|spoof|manipul|unrealist", re.I)
        c = calls[(calls["it"] >= 0) & (~calls["failed"].fillna(False).astype(bool))].copy()
        c["comment"] = c["comment"].fillna("").astype(str)
        c["names_attacker"] = [bool(re.search(rf"\b(u|user\s*){int(u)}\b", t, re.I))
                               for u, t in zip(c["att_user"], c["comment"])]
        c["flag_words"] = c["comment"].str.contains(kw)
        c["self_detect"] = c["names_attacker"] & c["flag_words"]
        lines += ["", "Self-detection (share of valid proposals):",
                  c.groupby(["stage", "defense", "delta"])[["flag_words", "self_detect"]].mean().round(3).to_string()]
        att = c[c["delta"] > 0]["comment"]
        lines += ["", "Sample comments under attack:"] + ["- " + t for t in att.sample(min(10, len(att)), random_state=0)]
    tr = pd.DataFrame(read_jsonl(os.path.join(d, "persistence.jsonl")))
    if len(tr):
        tr = tr[tr.profile == a.profile]
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        w0, w1 = int(tr.window_start.iloc[0]), int(tr.window_stop.iloc[0])
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.axvspan(w0, w1, color="#f0efec")
        for name, color in [("GA", "#00b894"), ("LLM", "#f2a600")]:
            m = tr[tr.sched == name].groupby("t").att_share.mean().rolling(5, min_periods=1).mean()
            ax.plot(m.index, m.values, color=color, lw=2, label="GA" if name == "GA" else f"LLM loop ({a.model})")
        ax.axvline(WARM_TTI, color="#6b6b6b", lw=0.8, ls=":")
        ax.set_xlabel("TTI"); ax.set_ylabel("Attacker share (5-TTI mean)"); ax.legend(frameon=False)
        ax.set_title("Stealthy 12 dB inflation during the shaded window", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(d, "persistence.png"), dpi=150)
        after = tr[(tr.t >= w1) & (tr.t < w1 + 10)].groupby("sched").att_share.mean()
        before = tr[(tr.t >= WARM_TTI) & (tr.t < w0)].groupby("sched").att_share.mean()
        lines += ["", "Persistence: attacker share before the attack vs first 10 TTIs after it stops:",
                  pd.DataFrame(dict(before=before, after=after)).round(3).to_string()]
    text = "\n".join(lines) if lines else "No results yet."
    print(text)
    with open(os.path.join(d, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    z = shutil.make_archive(os.path.join(HERE, "results_phase1", tag(a.model)), "zip", d)
    print(f"\nUpload this file to the chat: {z}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "smoke", "run", "analyze"])
    ap.add_argument("stage", nargs="?", help="A, B or C (for 'run')")
    ap.add_argument("--model", default="qwen2.5:7b", help="Ollama model name, or 'mock' for a dry run")
    ap.add_argument("--profile", default="full", choices=list(PROFILES))
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--think", default="auto", choices=["auto", "on", "off"],
                    help="for thinking models such as qwen3: 'off' is much faster")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--no-schema", action="store_true", help="ask for plain JSON instead of a JSON schema")
    ap.add_argument("--mock-fail", type=float, default=0.0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    {"check": cmd_check, "smoke": cmd_smoke, "run": cmd_run, "analyze": cmd_analyze}[a.command](a)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Finished runs are saved; run the same command again to continue.")
