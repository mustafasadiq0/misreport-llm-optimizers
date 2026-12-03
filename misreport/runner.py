"""Run one scheduler against one attack for T TTIs and collect metrics.

The channel and the measurement noise use separate RNG streams derived from
the seed, so the clean run (delta = 0) and an attacked run with the same seed
see the identical channel. Attack gains are therefore paired differences.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .env import Attack, Channel, EnvConfig, cqi_from_snr, link
from .schedulers import GAOpt, PF, ClosedLoop, TrustPF, verify


def make_scheduler(name: str, cfg: EnvConfig, rng: np.random.Generator, **kw):
    if name == "PF":
        return PF(cfg.K, **kw)
    if name == "TrustPF":
        return TrustPF(cfg.K, **kw)
    if name == "GA":
        return GAOpt(cfg.K, cfg.N, cfg.floor, rng, **kw)
    if name == "ClosedLoop":
        return ClosedLoop(cfg.K, cfg.N, cfg.floor, rng, **kw)
    raise ValueError(name)


def attacker_index(ch: Channel) -> int:
    """Use the user with the median mean SNR as the attacker."""
    order = np.argsort(ch.mean_snr_db)
    return int(order[len(order) // 2])


def run(sched_name: str, attack_kind: str, delta_db: float, seed: int,
        cfg: EnvConfig | None = None, T: int = 400, warmup: int = 50,
        attack_window: tuple | None = None, sched_kw: dict | None = None,
        feedback: str = "truthful", trace: bool = False,
        sched_obj=None, warm_name: str | None = None, warm_tti: int = 0) -> dict:
    """sched_obj: a ready scheduler instance (e.g. LLMClosedLoop) used instead of
    sched_name. warm_name/warm_tti: run another scheduler for the first warm_tti
    TTIs so OLLA and averages settle before the expensive scheduler takes over
    (metrics then start at max(warmup, warm_tti))."""
    cfg = cfg or EnvConfig()
    ss = np.random.SeedSequence(seed)
    ch_rng, noise_rng, sched_rng, fb_rng = (np.random.default_rng(s) for s in ss.spawn(4))
    ch = Channel(cfg, ch_rng)
    att_k = attacker_index(ch)
    honest = np.array([k for k in range(cfg.K) if k != att_k])
    victim = int(honest[np.argmin(ch.mean_snr_db[honest])])   # weakest honest user
    start, stop = attack_window if attack_window else (0, 10**9)
    atk = Attack(attack_kind, (att_k,), delta_db, victim=victim, start=start, stop=stop,
                 feedback=feedback)
    sched = sched_obj if sched_obj is not None else make_scheduler(sched_name, cfg, sched_rng, **(sched_kw or {}))
    warm = make_scheduler(warm_name, cfg, sched_rng) if warm_name and warm_tti > 0 else None
    warmup = max(warmup, warm_tti if warm else 0)
    olla = np.zeros(cfg.K)
    up = cfg.olla_down_db * cfg.olla_bler / (1 - cfg.olla_bler)

    prev_snr = ch.snr_db()
    last_alloc = None
    acc = dict(rb_att=0.0, rb_all=0.0, gp=np.zeros(cfg.K), nack_att=0.0, tx_att=0.0,
               viol_true=0.0, viol_rep=0.0, cert_gap=0.0, victim_gp=0.0, n=0)
    tr = []
    for t in range(T):
        # report from the PREVIOUS TTI's channel (feedback delay) + noise
        rep_snr = prev_snr + noise_rng.normal(0, cfg.meas_noise_db, prev_snr.shape)
        rep_snr = atk.apply(rep_snr, t, last_alloc)
        if cfg.olla:
            rep_snr = rep_snr + olla[:, None]
        rep_cqi = cqi_from_snr(rep_snr)
        active = warm if (warm is not None and t < warm_tti) else sched
        alloc = active.allocate(rep_cqi, t)
        true_snr = ch.step()
        true_cqi = cqi_from_snr(true_snr)
        res = link(alloc, rep_cqi, true_cqi, cfg.K)
        # what the base station OBSERVES: the attacker may forge its HARQ feedback
        obs = replace(res, nack=res.nack.copy())
        if atk.feedback == "mimic" and atk.active(t) and res.tx[att_k] > 0:
            obs.nack[att_k] = fb_rng.binomial(int(res.tx[att_k]), cfg.olla_bler)
        if cfg.olla:
            ack = obs.tx - obs.nack
            olla = np.clip(olla - cfg.olla_down_db * obs.nack + up * ack,
                           -cfg.olla_lim_db, cfg.olla_lim_db)
        active.feedback(obs)
        prev_snr, last_alloc = true_snr, alloc

        v_rep = verify(alloc, rep_cqi, cfg.floor)
        rep_ok = v_rep.violations[honest].sum() == 0
        true_bad = (res.delivered[honest] < cfg.floor).any()
        if trace:
            tr.append(dict(t=t, att_share=float((alloc == att_k).mean()),
                           victim_gp=float(res.delivered[victim])))
        if t < warmup:
            continue
        acc["n"] += 1
        acc["rb_att"] += (alloc == att_k).sum()
        acc["rb_all"] += (alloc >= 0).sum()
        acc["gp"] += res.delivered
        acc["nack_att"] += res.nack[att_k]
        acc["tx_att"] += res.tx[att_k]
        acc["viol_true"] += (res.delivered[honest] < cfg.floor).mean()
        acc["viol_rep"] += (v_rep.rates[honest] < cfg.floor).mean()
        # certification gap, per honest user-TTI: the verifier (on reported
        # state) says the floor is met, but the true delivered rate is below it
        acc["cert_gap"] += ((v_rep.rates[honest] >= cfg.floor) &
                            (res.delivered[honest] < cfg.floor)).mean()
        acc["victim_gp"] += res.delivered[victim]

    n = acc["n"]
    gp = acc["gp"] / n
    hon = gp[honest]
    out = dict(
        sched=sched_name, attack=attack_kind, delta=delta_db, seed=seed,
        att_user=att_k, victim=victim,
        att_share=acc["rb_att"] / max(acc["rb_all"], 1),
        att_goodput=gp[att_k],
        honest_goodput=hon.mean(),
        total_goodput=gp.sum(),
        victim_goodput=acc["victim_gp"] / n,
        att_nack=acc["nack_att"] / max(acc["tx_att"], 1),
        jain_honest=hon.sum() ** 2 / (len(hon) * (hon ** 2).sum() + 1e-12),
        viol_true=acc["viol_true"] / n,
        viol_rep=acc["viol_rep"] / n,
        cert_gap=acc["cert_gap"] / n,
    )
    if trace:
        out["trace"] = tr
    st = getattr(sched, "stats", None)
    if st is not None:
        q = np.array(st.quality[-max(1, len(st.quality)):], dtype=float) if st.quality else np.array([np.nan])
        out.update(llm_calls=st.calls, llm_parse_fail=st.parse_fail,
                   llm_tries=getattr(st, "tries", st.calls), llm_retries=getattr(st, "retries", 0),
                   llm_decisions=getattr(st, "decisions", 0), llm_from_llm=getattr(st, "from_llm", 0),
                   llm_held=getattr(st, "held", 0),
                   llm_quality_mean=float(np.nanmean(q)) if np.isfinite(q).any() else float("nan"),
                   llm_latency_s=st.latency_s, llm_tok_in=st.tok_in, llm_tok_out=st.tok_out)
    return out
