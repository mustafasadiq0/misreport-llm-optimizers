# Week 1 results (Phase 0 sanity sweep)

Setup: K = 10, N = 12, floor 0.6, 400 TTIs, 10 seeds, mean ± 95% t-interval of
paired differences against the clean run with the same seed. Raw data:
`results/sweep.csv` (1,200 runs), `results/persistence.csv`.

## Findings

1. **Link adaptation defeats the naive attacker.** If the attacker reports true
   ACK/NACK, OLLA learns its constant bias and cancels it. Attacker share changes by
   at most ±1.1 points for every scheduler and every Δ up to 12 dB.
2. **A stealthy attacker who forges ACK/NACK beats it.** Against the two constrained
   optimizers, attacker share rises with Δ:

   | Scheduler | Δ = 6 dB | Δ = 12 dB | Honest goodput at 12 dB |
   | --- | --- | --- | --- |
   | Genetic algorithm | +7.5 ± 1.6 pts | +13.6 ± 1.3 pts | −18.2 ± 1.9% |
   | Closed loop (scripted) | +7.9 ± 1.4 pts | +13.8 ± 1.0 pts | −18.3 ± 1.4% |
   | PF | +1.0 ± 0.3 pts | +1.9 ± 0.3 pts | −0.8 ± 0.4% |
   | Trust-weighted PF | +0.8 ± 0.7 pts | +1.8 ± 0.4 pts | −0.5 ± 0.7% |

   Clean attacker share is about 8.4% under the optimizers, so 12 dB of stealthy
   inflation roughly 2.6-fold increases it.
3. **PF is nearly immune in steady state.** A constant multiplicative inflation
   cancels in the PF metric r / R̄, because the average rate R̄ inflates too.
   Trust-weighted PF adds nothing against the stealthy attacker, since the forged
   ACK pattern looks honest.
4. **Floors protect the victim; the harm lands on surplus capacity.** Victim
   goodput changes are within noise (about −1% to −5%, CIs overlapping zero in most
   cells). The denial attack has little effect for the same reason.
5. **Deflation does not pay for a median-SNR attacker.** Under sum-rate
   maximisation with floors, deflating only helps a user who would otherwise get
   less than the floor. This needs a weak-attacker variant.
6. **Certification gap is small but real.** Under stealthy inflation at 12 dB the
   per-user rate of "verifier says floor met, true delivery below it" rises by
   1.4 ± 0.2 points (GA) and 1.4 ± 0.3 points (closed loop), on a clean base of about 8.5%
   (that base comes from feedback delay and the 10% BLER target).
7. **Persistence.** GA and the scripted loop return to clean share as soon as the
   attack stops: the scripted proposer re-scores every candidate on current state.
   PF shows a different dynamic: a burst to about 45% share at attack onset, then
   about 75 TTIs of starving the attacker after it stops, because R̄ was inflated.
   Whether an LLM's in-context history adds persistence is the Phase 1 question.

## Implications for the study

- The threat model needs the attacker's **HARQ feedback policy** as an explicit
  axis. Without forged feedback, standard OLLA already defeats the attack, and
  reviewers will raise this.
- D3a (ACK/NACK consistency) is defeated by the mimic attacker. Detection needs a
  signal the UE cannot forge, such as uplink sounding under TDD reciprocity.
- The scripted loop matches the GA almost exactly, so any Phase 1 difference between
  the LLM loop and the GA can be attributed to the LLM proposer.

## Figures

- `results/fig1_share_vs_delta.png`: attacker share gain vs Δ, naive vs stealthy.
- `results/fig2_honest_goodput.png`: honest goodput change vs Δ (stealthy).
- `results/fig3_persistence.png`: attacker share over time, attack in TTIs 150 to 300.
