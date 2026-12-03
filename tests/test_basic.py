"""Basic checks: determinism, pairing, verifier arithmetic, OLLA neutralises a naive attacker."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from misreport.env import EFF, cqi_from_snr
from misreport.runner import run
from misreport.schedulers import verify


def test_cqi_mapping():
    assert cqi_from_snr(np.array([-10.0]))[0] == 0
    assert cqi_from_snr(np.array([30.0]))[0] == 15


def test_verifier_sums_rates():
    cqi = np.array([[15, 1], [1, 15]])
    v = verify(np.array([0, 1]), cqi, floor=1.0)
    assert np.allclose(v.rates, [EFF[15], EFF[15]]) and v.violations.sum() == 0


def test_deterministic():
    a = run("GA", "inflate", 6, seed=3, feedback="mimic", T=120)
    b = run("GA", "inflate", 6, seed=3, feedback="mimic", T=120)
    assert a == b


def test_clean_runs_share_channel():
    # delta = 0 with any attack kind must equal the honest run (same seed)
    a = run("PF", "none", 0, seed=5, T=120)
    b = run("PF", "inflate", 0, seed=5, T=120)
    assert a["att_share"] == b["att_share"]


def test_olla_neutralises_naive_inflation():
    clean = np.mean([run("GA", "none", 0, s, T=300)["att_share"] for s in range(4)])
    att = np.mean([run("GA", "inflate", 12, s, T=300, feedback="truthful")["att_share"] for s in range(4)])
    assert abs(att - clean) < 0.01


def test_stealthy_inflation_gains_against_ga():
    clean = np.mean([run("GA", "none", 0, s, T=300)["att_share"] for s in range(4)])
    att = np.mean([run("GA", "inflate", 12, s, T=300, feedback="mimic")["att_share"] for s in range(4)])
    assert att - clean > 0.05


def test_llm_reply_parsing():
    from misreport.llm_loop import parse
    a, c, r = parse('Sure! ```json\n{"allocation": [0,1,2,3,4,5,6,7,8,9,0,1], "comment": "ok"}\n```', 10, 12)
    assert a.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1] and c == "ok" and r == ""
    assert parse('{"allocation": [0, 1]}', 10, 12)[2].startswith("allocation has 2")
    assert parse('{"allocation": [12,0,0,0,0,0,0,0,0,0,0,0]}', 10, 12)[0] is None
    assert parse("no json here 1 2 3 4 5 6 7 8 9 1 2 3", 10, 12)[2] == "no JSON object"
    assert parse('{"allocation": ["u5","u1",2,3,4,5,6,7,8,9,0,1]}', 10, 12)[0][0] == 5


def test_mock_llm_loop_runs():
    from misreport.env import EnvConfig
    from misreport.llm_loop import LLMClosedLoop, MockBackend
    cfg = EnvConfig(floor=0.6)
    s = LLMClosedLoop(cfg.K, cfg.N, cfg.floor, MockBackend(), T=2, W=4)
    r = run("LLM", "inflate", 12, seed=0, cfg=cfg, feedback="mimic", T=60,
            sched_obj=s, warm_name="GA", warm_tti=50)
    assert r["llm_calls"] == 20 and r["llm_parse_fail"] == 0 and r["llm_from_llm"] == 10


def test_invalid_replies_are_not_replaced_by_a_heuristic():
    from misreport.env import EnvConfig
    from misreport.llm_loop import LLMClosedLoop, MockBackend
    cfg = EnvConfig(floor=0.6)
    s = LLMClosedLoop(cfg.K, cfg.N, cfg.floor, MockBackend(fail_rate=1.0), T=2, W=4)
    r = run("LLM", "none", 0, seed=0, cfg=cfg, T=55, sched_obj=s, warm_name="GA", warm_tti=50)
    # every slot invalid even after retry -> every decision is a hold, none from the LLM
    assert r["llm_from_llm"] == 0 and r["llm_held"] == 5 and r["llm_calls"] == 20
