# Reliance on Reports Is the Attack Surface

Code, results and paper source for:

> M. S. Aljumaily, "Reliance on Reports Is the Attack Surface: Spoofed Channel Reports Against
> Verifier-in-the-Loop Wireless Optimizers, and Why Small Open LLMs Do Not Yet Qualify," 2026.

A downlink OFDMA simulator in which one compromised user inflates its channel-quality (CQI)
reports, run against classical schedulers, a genetic-algorithm optimizer, a scripted
verifier-in-the-loop optimizer and the same loop driven by open LLMs through Ollama.

## Main findings

| Optimizer | Attacker share gain, 12 dB stealthy attack |
| --- | --- |
| Proportional fair | +1.9 points |
| Genetic algorithm | +13.6 points |
| Greedy on reports, no floors | +68.3 points |
| Six open LLMs (3B to 14B) | fail the quality gate; use the reports at chance level |

The attacker's gain grows with how much the optimizer acts on the reports. Small open LLMs look
robust only because they ignore the reports.

## Layout

```
misreport/env.py          channel, LTE CQI table, OLLA, attack model, ACK/NACK
misreport/schedulers.py   verifier, PF, trust-weighted PF, GA, scripted closed loop
misreport/runner.py       one run = one optimizer x one attack x one seed -> metrics
misreport/llm_loop.py     LLM closed loop: prompts, JSON parsing, retry, Ollama backend
run_phase1.py             LLM quality gate and attack stages for one model (check / smoke / run / analyze)
experiments/              classical sweep and persistence runs (Fig. 1, Table I)
run_minimal.py            the paper's minimal set in one command: controlled sweep + gate on 5 models
analysis/make_fig3.py     Fig. 3 from results/minimal
tests/                    unit tests and a fake Ollama server
results/minimal/          controlled sweep (160 runs), gate results and every LLM call for 5 models
results/phase1/           earlier Qwen2.5-7B smoke test
paper/                    LaTeX source of the paper (IEEEtran), bibliography and figures
```

## Install

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m pytest -q tests        # 9 tests, about 10 s
```

## Reproduce

**Classical sweep (Fig. 1, Table I).** No LLM needed; about 3 minutes on 2 cores.

```bash
python experiments/phase0_week1.py --seeds 10 --workers 2
python experiments/plot_week1.py
```

**Controlled sweep and quality gate (Fig. 3, Table II).** Needs [Ollama](https://ollama.com)
running locally. Missing models are downloaded (about 10 GB in total); add `--no-pull` to use
only installed ones. About 1 to 1.5 hours on a CPU-only desktop.

```bash
python run_minimal.py
python analysis/make_fig3.py
```

Results go to `results_minimal/`; re-running the same command resumes where it stopped.

**One model at a time.**

```bash
python run_phase1.py check   --model qwen2.5:7b
python run_phase1.py smoke   --model qwen2.5:7b --profile quick   # quality gate
python run_phase1.py run A   --model qwen2.5:7b --profile quick   # paired attack runs
python run_phase1.py analyze --model qwen2.5:7b --profile quick
```

Use `--think off` for reasoning models and `--no-schema` for older Ollama versions.

## Model summary

Downlink OFDMA, 10 users, 12 resource blocks, 400 TTIs (first 50 discarded). Mean SNRs 2 to 20 dB,
per-RB Rayleigh fading with AR(1) correlation 0.95. CQI reported from the previous TTI with 1 dB
measurement noise (LTE 4-bit CQI table, 3GPP TS 36.213 Table 7.2.3-1). OLLA per user at 10% target
BLER. Optimizers maximize reported sum rate subject to a 0.6 bit/s/Hz per-user floor. The attacker
is the median-SNR user. Clean and attacked runs with the same seed share every random draw, so
effects are paired differences with t-based 95% confidence intervals.

## Notes

- LLM decoding is greedy (temperature 0), but Ollama on CPU is not fully deterministic: two runs
  of the same Qwen2.5-7B gate gave quality -0.76 and -0.89.
- The Qwen2.5-14B runs in the paper were made on a Colab T4 GPU with the same harness.

## Citation

```bibtex
@misc{aljumaily2026reliance,
  author = {Mustafa S. Aljumaily},
  title  = {Reliance on Reports Is the Attack Surface: Spoofed Channel Reports Against
            Verifier-in-the-Loop Wireless Optimizers, and Why Small Open {LLMs} Do Not Yet Qualify},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

MIT. See `LICENSE`.
