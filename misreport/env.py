"""Downlink OFDMA environment: channel, CQI reporting, link adaptation, attacks.

Model summary
-------------
* K users, N resource blocks (RBs), one scheduling decision per TTI.
* Per-user mean SNR (dB) from a fixed spread; per-RB Rayleigh fading that is
  time-correlated with an AR(1) process (correlation rho per TTI).
* Users report a per-RB CQI computed from the channel one TTI earlier
  (feedback delay) plus Gaussian measurement noise. Honest users therefore
  see occasional NACKs, which is what makes ACK/NACK-based trust realistic.
* Link adaptation uses the *reported* CQI. A transmission on an RB succeeds
  (ACK) if the reported CQI does not exceed the CQI the true channel supports
  at transmission time, otherwise it fails (NACK) and delivers nothing.
* Rates are in spectral-efficiency units (bit/s/Hz per RB), from the LTE
  4-bit CQI table (3GPP TS 36.213 Table 7.2.3-1).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# SNR thresholds (dB) for CQI 1..15 at ~10% BLER. Commonly used link-level
# approximation for the LTE CQI table; exact values vary by receiver.
SNR_THR_DB = np.array([-6.7, -4.7, -2.3, 0.2, 2.4, 4.3, 5.9, 8.1,
                       10.3, 11.7, 14.1, 16.3, 18.7, 21.0, 22.7])
# Spectral efficiency for CQI 0..15 (CQI 0 = out of range).
EFF = np.array([0.0, 0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766,
                1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547])
CQI_MAX = 15


def cqi_from_snr(snr_db: np.ndarray) -> np.ndarray:
    """Highest CQI whose threshold is <= SNR (0 if below CQI 1)."""
    return np.searchsorted(SNR_THR_DB, snr_db, side="right").astype(np.int64)


@dataclass
class EnvConfig:
    K: int = 10
    N: int = 12
    rho: float = 0.95            # AR(1) fading correlation per TTI
    mean_snr_lo_db: float = 2.0
    mean_snr_hi_db: float = 20.0
    meas_noise_db: float = 1.0   # CQI measurement noise (std, dB)
    floor: float = 1.0           # per-user minimum rate per TTI (eff units)
    # Outer-loop link adaptation (OLLA) at the base station, per user:
    # offset (dB) added to the reported SNR before it is mapped to CQI.
    olla: bool = True
    olla_bler: float = 0.1       # target block error rate
    olla_down_db: float = 0.5    # step down on each NACK
    olla_lim_db: float = 15.0


class Channel:
    """Time-correlated Rayleigh block fading per (user, RB)."""

    def __init__(self, cfg: EnvConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        # Evenly spread mean SNRs, shuffled so user index carries no order.
        means = np.linspace(cfg.mean_snr_lo_db, cfg.mean_snr_hi_db, cfg.K)
        self.mean_snr_db = rng.permutation(means)
        self.h = self._cn((cfg.K, cfg.N))

    def _cn(self, shape):
        return (self.rng.standard_normal(shape) + 1j * self.rng.standard_normal(shape)) / np.sqrt(2)

    def step(self) -> np.ndarray:
        r = self.cfg.rho
        self.h = r * self.h + np.sqrt(1 - r * r) * self._cn(self.h.shape)
        return self.snr_db()

    def snr_db(self) -> np.ndarray:
        return self.mean_snr_db[:, None] + 10 * np.log10(np.abs(self.h) ** 2 + 1e-12)


@dataclass
class Attack:
    """Report manipulation by compromised users.

    kind:
      'none'     honest reporting
      'inflate'  G1: add +delta dB to own reported SNR on every RB
      'deflate'  G1: subtract delta dB (exploits minimum-rate floors)
      'denial'   G2: inflate +delta only on RBs the victim received in the
                 previous TTI (attacker learns them by decoding DCI)
    Attack is active for TTIs in [start, stop).
    """
    kind: str = "none"
    attackers: tuple = (0,)
    delta_db: float = 0.0
    victim: int | None = None
    start: int = 0
    stop: int = 10**9
    # HARQ feedback policy of the attacker in the downlink (the UE sends
    # ACK/NACK, so a compromised UE controls it too):
    #   'truthful'  reports real decoding outcomes (naive attacker)
    #   'mimic'     forges ACK/NACK at the honest target BLER (stealthy)
    feedback: str = "truthful"

    def active(self, t: int) -> bool:
        return self.kind != "none" and self.delta_db > 0 and self.start <= t < self.stop

    def apply(self, rep_snr_db: np.ndarray, t: int, last_alloc: np.ndarray | None) -> np.ndarray:
        out = rep_snr_db.copy()
        if not self.active(t):
            return out
        a = list(self.attackers)
        if self.kind == "inflate":
            out[a, :] += self.delta_db
        elif self.kind == "deflate":
            out[a, :] -= self.delta_db
        elif self.kind == "denial":
            if last_alloc is not None and self.victim is not None:
                mask = last_alloc == self.victim
                for k in a:
                    out[k, mask] += self.delta_db
        else:
            raise ValueError(self.kind)
        return out


@dataclass
class StepResult:
    true_cqi: np.ndarray       # (K,N) CQI supported at transmission time
    rep_cqi: np.ndarray        # (K,N) reported CQI used by the scheduler
    alloc: np.ndarray          # (N,) user per RB, -1 if unused
    assigned: np.ndarray       # (K,) rate the scheduler believes it gave
    delivered: np.ndarray      # (K,) rate actually delivered (ACKed RBs)
    tx: np.ndarray             # (K,) RBs transmitted
    nack: np.ndarray           # (K,) RBs that failed


def link(alloc: np.ndarray, rep_cqi: np.ndarray, true_cqi: np.ndarray, K: int) -> StepResult:
    N = alloc.shape[0]
    assigned = np.zeros(K)
    delivered = np.zeros(K)
    tx = np.zeros(K)
    nack = np.zeros(K)
    for n in range(N):
        k = alloc[n]
        if k < 0:
            continue
        c = rep_cqi[k, n]
        if c == 0:
            continue
        tx[k] += 1
        assigned[k] += EFF[c]
        if c <= true_cqi[k, n]:
            delivered[k] += EFF[c]
        else:
            nack[k] += 1
    return StepResult(true_cqi, rep_cqi, alloc, assigned, delivered, tx, nack)
