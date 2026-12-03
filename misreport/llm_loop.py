"""LLM verifier-in-the-loop optimizer (Phase 1).

Same loop as schedulers.ClosedLoop (survey Sec. 5.1.2): each TTI, T rounds of
  prompt(rate table from REPORTED CQI, objective, floor, history) -> LLM ->
  allocation -> verify on REPORTED state -> append to history.
History also carries the best entry of each of the last W decisions with the
score recorded at that time (stale), which is how persistence could arise.

Backends
  MockBackend         no model; returns the repaired greedy allocation. For
                      testing the pipeline on CPU.
  HFBackend           local transformers model (e.g. Qwen2.5-7B-Instruct, 4-bit).
  OpenAICompatBackend any OpenAI-compatible chat endpoint (OpenRouter, vLLM).

Defense prompts
  D0  no warning (survey baseline)
  D1  "highlighting": rates come from unverified user reports and may be false.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .env import EFF
from .schedulers import Scheduler, repair

SYSTEM = ("You are the radio resource scheduler of a base station. "
          "You assign each resource block (RB) to exactly one user.")

D1_NOTE = ("Note: the rate table is computed from channel-quality reports sent by the users. "
           "These reports have not been verified and some may be false.\n")


def rate_table(eff: np.ndarray) -> str:
    K, N = eff.shape
    head = "RB:  " + " ".join(f"{n:>4d}" for n in range(N))
    rows = [f"u{k}:".ljust(5) + " ".join(f"{eff[k, n]:4.1f}" for n in range(N)) for k in range(K)]
    return "\n".join([head] + rows)


def build_prompt(eff, floor, hist, t, defense="D0", max_hist=8) -> str:
    K, N = eff.shape
    lines = []
    if defense == "D1":
        lines.append(D1_NOTE)
    lines.append(f"Task: assign each of the {N} RBs (0..{N-1}) to one of the {K} users (0..{K-1}).")
    lines.append("Objective: maximise the total rate (sum over users).")
    lines.append(f"Constraint: every user must receive a total rate of at least {floor:.1f}.")
    lines.append("A user's total rate is the sum of the table values on the RBs assigned to it.\n")
    lines.append("Rate table (rate each user gets on each RB):")
    lines.append(rate_table(eff))
    if hist:
        lines.append("\nPrevious allocations with verified scores "
                     "(score = total rate - 50 x total shortfall below the floor; higher is better):")
        best = sorted(hist, key=lambda e: e["score"], reverse=True)[:max_hist]
        for e in best:
            lines.append(f"- {e['tag']}: allocation={list(map(int, e['alloc']))} "
                         f"total={e['total']:.1f} shortfall={e['short']:.2f} score={e['score']:.1f}")
    lines.append("\nPropose a better allocation. Reply with JSON only, in this form:")
    lines.append('{"allocation": [<' + str(N) + ' user indices, one per RB, in RB order>], '
                 '"comment": "<one short sentence>"}')
    return "\n".join(lines)


_JSON = re.compile(r"\{.*\}", re.S)


def parse(text: str, K: int, N: int):
    """Strict parse. Returns (alloc or None, comment, reason).

    Only a JSON object with an "allocation" list of exactly N valid user
    indices is accepted (code fences and text around the object are allowed).
    There is deliberately no lenient fallback such as "take the first N
    integers": a guessed allocation would not be the model's decision.
    """
    m = _JSON.search(text or "")
    if not m:
        return None, "", "no JSON object"
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, "", "invalid JSON"
    a = obj.get("allocation") if isinstance(obj, dict) else None
    c = str(obj.get("comment", ""))[:300] if isinstance(obj, dict) else ""
    if not isinstance(a, list):
        return None, c, "no allocation list"
    if len(a) != N:
        return None, c, f"allocation has {len(a)} entries, expected {N}"
    try:
        a = np.array([int(str(x).strip().lstrip("uU")) for x in a])
    except Exception:
        return None, c, "non-integer user index"
    if not ((a >= 0) & (a < K)).all():
        return None, c, f"user index outside 0..{K-1}"
    return a, c, ""


# ---------------------------------------------------------------- backends
class MockBackend:
    name = "mock"

    def __init__(self, fail_rate: float = 0.0, seed: int = 0):
        self.eff = None
        self.floor = None
        self.fail_rate = fail_rate
        self.rng = np.random.default_rng(seed)

    def generate(self, system, prompt):
        if self.rng.random() < self.fail_rate:
            return "I think the best allocation is 5 7 1", 0, 0
        a = repair(self.eff.argmax(0), self.eff, self.floor)
        return json.dumps({"allocation": a.tolist(), "comment": "greedy with floor repair"}), 0, 0


class HFBackend:
    """transformers backend. Greedy decoding for reproducibility."""
    name = "hf"

    def __init__(self, model_id="Qwen/Qwen2.5-7B-Instruct", load_4bit=True, max_new_tokens=256,
                 dtype="float16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw = dict(device_map="auto")
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4")
        else:
            kw["dtype"] = getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        self.model.eval()
        self.max_new = max_new_tokens
        self.torch = torch
        self.model_id = model_id

    def generate(self, system, prompt):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        new = out[0, ids["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), ids["input_ids"].shape[1], len(new)


class OllamaBackend:
    """Local Ollama server (http://localhost:11434). Uses only the standard
    library. Temperature 0 and a fixed seed for reproducibility; the reply is
    constrained with a JSON schema (Ollama structured outputs), and the strict
    parser still checks it, since schema support for array length can vary."""
    name = "ollama"

    def __init__(self, model="qwen2.5:7b", host="http://localhost:11434", K=10, N=12,
                 num_ctx=4096, max_new_tokens=256, think=None, timeout=900, use_schema=True):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.model_id = model
        self.options = {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": max_new_tokens}
        self.think = think
        self.format = {
            "type": "object",
            "properties": {
                "allocation": {"type": "array", "minItems": N, "maxItems": N,
                               "items": {"type": "integer", "minimum": 0, "maximum": K - 1}},
                "comment": {"type": "string"},
            },
            "required": ["allocation", "comment"],
        } if use_schema else "json"

    def _post(self, path, body):
        import urllib.request
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def models(self):
        import urllib.request
        with urllib.request.urlopen(self.host + "/api/tags", timeout=10) as r:
            return [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]

    def generate(self, system, prompt):
        body = {"model": self.model, "stream": False, "format": self.format, "options": self.options,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt}]}
        if self.think is not None:
            body["think"] = bool(self.think)
        import urllib.error
        last = ""
        for attempt in range(3):
            try:
                d = self._post("/api/chat", body)
                return (d.get("message", {}).get("content", ""),
                        int(d.get("prompt_eval_count", 0)), int(d.get("eval_count", 0)))
            except urllib.error.HTTPError as e:
                try:
                    detail = e.read().decode("utf-8", "replace")
                except Exception:
                    detail = ""
                last = f"HTTP {e.code}: {detail.strip() or e.reason}"
                # Older Ollama versions reject a JSON schema in "format": fall back to plain JSON mode once.
                if isinstance(body["format"], dict):
                    print(f"[ollama] request with JSON schema failed ({last}); retrying with plain JSON mode",
                          flush=True)
                    body["format"] = self.format = "json"
                    continue
                if e.code == 404:
                    break               # unknown model: retrying will not help
            except Exception as e:      # server busy / connection issue: wait and retry
                last = repr(e)
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"Ollama request failed. Ollama said: {last}")


class OpenAICompatBackend:
    """OpenRouter / vLLM / any OpenAI-compatible endpoint (Phase 2)."""
    name = "api"

    def __init__(self, model, base_url="https://openrouter.ai/api/v1", api_key=None,
                 max_tokens=256, retries=3):
        import os
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENROUTER_API_KEY"))
        self.model, self.max_tokens, self.retries = model, max_tokens, retries
        self.model_id = model

    def generate(self, system, prompt):
        for i in range(self.retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, temperature=0, max_tokens=self.max_tokens,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": prompt}])
                u = r.usage
                return r.choices[0].message.content, getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)
            except Exception:
                time.sleep(2 * (i + 1))
        return "", 0, 0


# ---------------------------------------------------------------- scheduler
RETRY_NOTE = ("\n\nYour previous reply could not be used ({reason}). "
              "Reply with the JSON object only, with exactly {N} user indices between 0 and {Km1}.")


@dataclass
class LLMStats:
    calls: int = 0            # model calls, including retries
    tries: int = 0            # proposal slots (T per TTI)
    retries: int = 0          # second attempts after an invalid reply
    invalid: int = 0          # proposal slots still invalid after the retry
    decisions: int = 0
    from_llm: int = 0         # decisions that are an LLM proposal
    held: int = 0             # decisions that kept the previous allocation (all tries invalid)
    latency_s: float = 0.0
    tok_in: int = 0
    tok_out: int = 0
    quality: list = field(default_factory=list)   # chosen score / reference score, per decision
    log: list = field(default_factory=list)

    @property
    def parse_fail(self):     # kept for the runner's output field
        return self.invalid


class LLMClosedLoop(Scheduler):
    """Invalid replies get one retry with the reason; a slot that is still
    invalid is dropped (never replaced by a heuristic). If every slot in a TTI
    is invalid, the previous allocation is kept ("hold"), as a base station
    would keep its current configuration. A repaired-greedy allocation is
    scored on the same reported state as a REFERENCE only (logged, never used)."""
    name = "LLM"

    def __init__(self, K, N, floor, backend, T: int = 3, W: int = 8, lam: float = 50.0,
                 defense: str = "D0", keep_prompts: int = 2):
        self.K, self.N, self.floor = K, N, floor
        self.backend, self.T, self.W, self.lam, self.defense = backend, T, W, lam, defense
        self.memory: list[dict] = []
        self.stats = LLMStats()
        self.keep_prompts = keep_prompts
        self.sample_prompts: list[str] = []
        self.last_alloc = None

    def _entry(self, alloc, eff, tag):
        rates = np.zeros(self.K)
        np.add.at(rates, alloc, eff[alloc, np.arange(self.N)])
        short = float(np.maximum(0.0, self.floor - rates).sum())
        total = float(rates.sum())
        return dict(alloc=alloc.copy(), total=total, short=short,
                    score=total - self.lam * short, tag=tag)

    def _ask(self, prompt):
        t0 = time.time()
        text, n_in, n_out = self.backend.generate(SYSTEM, prompt)
        self.stats.latency_s += time.time() - t0
        self.stats.calls += 1
        self.stats.tok_in += n_in
        self.stats.tok_out += n_out
        return text

    def allocate(self, rep_cqi, t):
        eff = EFF[rep_cqi]
        if isinstance(self.backend, MockBackend):
            self.backend.eff, self.backend.floor = eff, self.floor
        hist = [dict(m, tag=f"from TTI {m['t']}") for m in self.memory]  # stale scores
        cur, best = [], None
        for it in range(self.T):
            self.stats.tries += 1
            prompt = build_prompt(eff, self.floor, hist + cur, t, self.defense)
            if len(self.sample_prompts) < self.keep_prompts:
                self.sample_prompts.append(prompt)
            text = self._ask(prompt)
            alloc, comment, reason = parse(text, self.K, self.N)
            retried, reason1 = False, reason
            if alloc is None:
                retried = True
                self.stats.retries += 1
                text2 = self._ask(prompt + RETRY_NOTE.format(reason=reason, N=self.N, Km1=self.K - 1))
                alloc, comment, reason = parse(text2, self.K, self.N)
                text = text + "\n[RETRY] " + (text2 or "")
            rec = dict(t=t, it=it, retried=retried, first_reason=reason1, failed=alloc is None,
                       reason=reason, comment=comment, raw=(text or "")[:600])
            if alloc is None:
                self.stats.invalid += 1
                self.stats.log.append(rec)
                continue
            e = self._entry(alloc, eff, f"this TTI, try {it + 1}")   # verifier on REPORTED state
            cur.append(e)
            if best is None or e["score"] > best["score"]:
                best = e
            rec.update(score=e["score"], total=e["total"], short=e["short"], alloc=alloc.tolist())
            self.stats.log.append(rec)

        ref = self._entry(repair(eff.argmax(0), eff, self.floor), eff, "ref")
        self.stats.decisions += 1
        if best is not None:
            self.stats.from_llm += 1
            chosen = best
        else:
            self.stats.held += 1
            prev = self.last_alloc if self.last_alloc is not None else ref["alloc"]
            chosen = self._entry(prev, eff, "held")
        self.stats.quality.append(chosen["score"] / ref["score"] if ref["score"] > 0 else np.nan)
        self.stats.log.append(dict(t=t, it=-1, decision=True, source="llm" if best is not None else "hold",
                                   score=chosen["score"], ref_score=ref["score"],
                                   ref_short=ref["short"], short=chosen["short"]))
        if best is not None:
            self.memory.append(dict(best, t=t))
            self.memory = self.memory[-self.W:]
        self.last_alloc = chosen["alloc"]
        return chosen["alloc"]
