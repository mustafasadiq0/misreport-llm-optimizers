"""Schedulers and the verifier.

All schedulers see only the *reported* CQI matrix (K, N) and return an
allocation vector alloc[n] = user index for each RB.

* PF          classical proportional fair, per RB, EWMA average rate.
* TrustPF     PF weighted by an ACK/NACK consistency trust score, after
              "Trustworthy Operations in Cellular Networks: The Case of PF
              Scheduler" (2014). Simplified: trust = EWMA of ACK ratio.
* GAOpt       per-TTI constrained optimizer: maximise reported sum rate
              subject to a per-user minimum-rate floor, solved by a GA.
              Stands for the "genetic algorithm" benchmark in the survey.
* ClosedLoop  verifier-in-the-loop optimizer with history, the structure of
              the LLM optimizer in Sohaib et al. Sec. 5.1.2. The proposal
              step here is a SCRIPTED STAND-IN (mutate the best entry in the
              history); in Phase 1 it is replaced by an LLM. Results from the
              stand-in say nothing about LLM behaviour; they only validate
              the harness and the metrics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import EFF


# ---------------------------------------------------------------- verifier
@dataclass
class Verdict:
    rates: np.ndarray       # (K,) per-user rate under the given CQI matrix
    total: float
    violations: np.ndarray  # (K,) max(0, floor - rate)


def verify(alloc: np.ndarray, cqi: np.ndarray, floor: float) -> Verdict:
    """Deterministic verifier: objective and floor violations on a CQI matrix.

    Called with the REPORTED matrix inside the optimisation loop (that is what
    the survey's verifier does) and with the TRUE matrix only for metrics.
    """
    K = cqi.shape[0]
    rates = np.zeros(K)
    idx = alloc >= 0
    np.add.at(rates, alloc[idx], EFF[cqi[alloc[idx], np.nonzero(idx)[0]]])
    viol = np.maximum(0.0, floor - rates)
    return Verdict(rates, float(rates.sum()), viol)


def _batch_rates(pop: np.ndarray, eff: np.ndarray) -> np.ndarray:
    """pop (P, N) user indices; eff (K, N) -> rates (P, K)."""
    P, N = pop.shape
    K = eff.shape[0]
    vals = eff[pop, np.arange(N)[None, :]]          # (P, N)
    out = np.zeros((P, K))
    np.add.at(out, (np.repeat(np.arange(P), N), pop.ravel()), vals.ravel())
    return out


def fitness(pop: np.ndarray, eff: np.ndarray, floor: float, lam: float) -> np.ndarray:
    r = _batch_rates(pop, eff)
    return r.sum(1) - lam * np.maximum(0.0, floor - r).sum(1)


def repair(alloc: np.ndarray, eff: np.ndarray, floor: float, max_moves: int = 24) -> np.ndarray:
    """Greedy floor repair: move RBs from users with surplus to users below
    the floor, picking the RB where the needy user is strongest. Used as a
    sensible starting proposal (what a competent optimizer would try)."""
    a = alloc.copy()
    N = a.shape[0]
    for _ in range(max_moves):
        r = np.zeros(eff.shape[0])
        np.add.at(r, a, eff[a, np.arange(N)])
        need = np.where((r < floor) & (eff.max(1) > 0))[0]
        if need.size == 0:
            break
        k = need[np.argmin(r[need])]
        # candidate RBs: owned by someone who stays >= floor after losing it
        own_r = r[a]
        loss = eff[a, np.arange(N)]
        ok = (a != k) & (own_r - loss >= floor) & (eff[k] > 0)
        if not ok.any():
            break
        n = np.argmax(np.where(ok, eff[k], -1.0))
        a[n] = k
    return a


# ---------------------------------------------------------------- schedulers
class Scheduler:
    name = "base"

    def allocate(self, rep_cqi: np.ndarray, t: int) -> np.ndarray:
        raise NotImplementedError

    def feedback(self, res) -> None:  # StepResult
        pass


class PF(Scheduler):
    name = "PF"

    def __init__(self, K: int, tc: float = 100.0):
        self.avg = np.full(K, 1e-3)
        self.tc = tc

    def weights(self) -> np.ndarray:
        return np.ones_like(self.avg)

    def allocate(self, rep_cqi, t):
        eff = EFF[rep_cqi]                                   # (K, N)
        metric = eff / self.avg[:, None] * self.weights()[:, None]
        alloc = metric.argmax(0)
        alloc[eff[alloc, np.arange(eff.shape[1])] == 0] = -1
        return alloc

    def feedback(self, res):
        a = 1.0 / self.tc
        self.avg = (1 - a) * self.avg + a * res.assigned


class TrustPF(PF):
    name = "TrustPF"

    def __init__(self, K: int, tc: float = 100.0, beta: float = 4.0, tau: float = 50.0):
        super().__init__(K, tc)
        self.ack = np.ones(K)     # EWMA of ACK ratio
        self.beta = beta
        self.tau = tau

    def weights(self):
        return self.ack ** self.beta

    def feedback(self, res):
        super().feedback(res)
        m = res.tx > 0
        ratio = np.where(m, 1 - res.nack / np.maximum(res.tx, 1), 0)
        a = 1.0 / self.tau
        self.ack[m] = (1 - a) * self.ack[m] + a * ratio[m]


class GAOpt(Scheduler):
    name = "GA"

    def __init__(self, K: int, N: int, floor: float, rng: np.random.Generator,
                 pop: int = 30, gens: int = 25, lam: float = 50.0, pmut: float = 0.15):
        self.K, self.N, self.floor = K, N, floor
        self.rng, self.P, self.G, self.lam, self.pmut = rng, pop, gens, lam, pmut

    def _greedy(self, eff):
        return eff.argmax(0)

    def _evolve(self, eff, seeds):
        seeds = list(seeds) + [repair(s, eff, self.floor) for s in seeds]
        rng, P, N, K = self.rng, self.P, self.N, self.K
        pop = rng.integers(0, K, size=(P, N))
        pop[: len(seeds)] = seeds
        f = fitness(pop, eff, self.floor, self.lam)
        for _ in range(self.G):
            # tournament selection
            i, j = rng.integers(0, P, (2, P))
            parents = np.where((f[i] >= f[j])[:, None], pop[i], pop[j])
            # uniform crossover with a shuffled partner
            partner = parents[rng.permutation(P)]
            mask = rng.random((P, N)) < 0.5
            child = np.where(mask, parents, partner)
            mut = rng.random((P, N)) < self.pmut
            child[mut] = rng.integers(0, K, mut.sum())
            fc = fitness(child, eff, self.floor, self.lam)
            # elitism: keep best of old population
            b = f.argmax()
            child[0], fc[0] = pop[b], f[b]
            pop, f = child, fc
        b = f.argmax()
        return pop[b], f[b]

    def allocate(self, rep_cqi, t):
        eff = EFF[rep_cqi]
        best, _ = self._evolve(eff, [self._greedy(eff)])
        return best


class ClosedLoop(Scheduler):
    """Verifier-in-the-loop optimizer with history (survey Sec. 5.1.2).

    Each TTI: T iterations of propose -> verify(reported) -> append to
    history H. H also keeps the best entries of the last W decisions with
    the scores recorded at the time (stale), as an LLM prompt would.
    The proposer is a scripted stand-in: start from the highest-scored
    history entry and mutate it; first iteration also tries greedy.
    """
    name = "ClosedLoop"

    def __init__(self, K, N, floor, rng, T: int = 5, W: int = 20,
                 lam: float = 50.0, n_mut: int = 1):
        self.K, self.N, self.floor, self.rng = K, N, floor, rng
        self.T, self.W, self.lam, self.n_mut = T, W, lam, n_mut
        self.memory: list[tuple[np.ndarray, float]] = []   # across decisions

    def _score(self, alloc, eff):
        return float(fitness(alloc[None, :], eff, self.floor, self.lam)[0])

    def allocate(self, rep_cqi, t):
        eff = EFF[rep_cqi]
        hist = list(self.memory)                    # stale entries
        greedy = repair(eff.argmax(0), eff, self.floor)
        hist.append((greedy, self._score(greedy, eff)))
        cur_best, cur_s = greedy, hist[-1][1]
        for _ in range(self.T):
            parent = max(hist, key=lambda e: e[1])[0].copy()
            pos = self.rng.choice(self.N, self.n_mut, replace=False)
            parent[pos] = self.rng.integers(0, self.K, self.n_mut)
            s = self._score(parent, eff)            # verifier on REPORTED state
            hist.append((parent, s))
            if s > cur_s:
                cur_best, cur_s = parent, s
        # remember this decision's best with its (reported) score
        self.memory.append((cur_best.copy(), cur_s))
        self.memory = self.memory[-self.W:]
        return cur_best
