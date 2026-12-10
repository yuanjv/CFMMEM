# CFMMEM closing draft

Drafts for README §9–§10 and the closing paragraph. `{…}` = fill from `band.py` / `bridge_analyze.py` output. Nothing here
states a result that has not been produced.

## A. Pre-registration (commit this file BEFORE running RUNBOOK §1–§3)

Date registered: {YYYY-MM-DD}. Scored afterwards including failures (B4).

| id | prediction | pass rule |
|---|---|---|
| R1 | Model A uniform-t 12k + 3k flat correntropy, 4 seeds: sampled gain ∈ [+0.15, +0.17], CONTENT σ0 ≥ 0.20, absent σ0 ≥ 0.93 | across-seed means in range |
| R2 | uniform-t base beats tilted-t base on gain (n=4 vs n=4) | Welch 95% CI of the difference excludes 0 |
| R3 | LRU arm (eval-time, 4 Model B checkpoints): strength − LRU CONTENT σ0 > 0 and dF_b(strength) − dF_b(LRU) > 0 | across-seed t95 CI (df 3) excludes 0 |
| R4 | σ-curve: sampled absent rises monotonically as σ falls; ≥ 0.95 at σ = 0.02 in 4/4 (disclosure, near-tautological given σ0) | as stated |
| R5 (revised E) | merge − **reset**: raw gist to the nearest resident related item, evicted probes, > 0 | across-seed t95 CI excludes 0 |
| R6 | merge − reset: own-item cos of merge-host items < 0 (the cost of merging) | across-seed t95 CI < 0 |
| R7 | ghost: reset − strength own cos of evicted items < 0 (overwrite leaves a trace of the evicted item) | report; no rule |

**Revision note for E.** §10-E registered "own-item fidelity falls, gist stays high" with no comparator, and compared merge
against *overwrite*. As implemented, overwrite rotates the victim row 1.0 rad toward the new item and keeps the evicted
item's component: a numpy mirror of `run_episode` gives cos(reused row, evicted item) = 0.49 under overwrite vs 0.15 after a
reset to the anchor (the new item sits at 0.89 vs 0.84). Merge-vs-overwrite therefore mixes "ghost removed" with "item merged".
R5/R6 compare against the `reset` arm; the original contrast is reported as P1, labelled confounded.

## B. §9 replacements

**Model A — recommended default (banded, n=4)** — *fill the numbers from `band.py`; the three-way mismatch below is why this
block is being rewritten.* v1.0.0 quoted CONTENT 0.186 ± 0.010 (n=4, the tilted-t row), gain +0.082 (§9) vs +0.091 (§0.3, equal
to the seed-0 value), under a command with `--p_uniform 1.0`.
```
# stage 1 (uniform t)
--alloc anchor --writer heur --theta_write 1.0 --surprise_src novelty --p_uniform 1.0 --lam_v 0 --steps 12000 --fixed_eval
# stage 2 (identical flags to Model B except T/tau)
adv.py --load CK --lam_adv 0 --lam_cor 0.5 --cor_flat --T 20 --K 32 --theta_write 1.0 --surprise_src novelty --steps 3000 --sel_seed 998
```
mem σ0 {…}, sampled {…}, gain {…} (SD {…}, t95 ±{…}), CONTENT σ0 {…}, absent σ0 {…}, n=4.

**Single-seed best (not the headline).** graded θ̄0.85 + flat correntropy (36k + 3k): sampled 0.966, gain +0.171, absent σ0 0.946,
n=1; prediction registered (+0.16…+0.18), not scored; superseded by the banded default. Open problem C is closed by demotion.

## C. §10 replacement

| | disposition |
|---|---|
| A. sampled absent gate | **Closed by disclosure.** Reported as a σ-curve (RUNBOOK §2b); σ0 passes 4/4. The registered σ = 0.02 test restates the σ0 result and is labelled so. No weight tuning. |
| B. q4 variance bump | **Unresolved, not pursued.** Two hypotheses stand: multiplicative `w`, or eviction-threshold bimodality. The second is checkable from the bridge dump (q4 std among resident-only vs mixed probes): {result or "not run"}. It is not declared a feature. |
| C. band the 36k graded config | **Closed by demotion** (§9). |
| D. q2 raw-cos peak / gist retention | **Resolved by the taxonomy** (§D below), base and post stages: {…}. |
| E. merge-on-evict | **Resolved for the heuristic floor** by R5/R6 with the `reset` control, 4 seeds: {…}. Adaptation need: {Δ after 2k steps vs strength-adaptation control, or "not run"}. |
| F. T = 80 | {exploratory, 1 seed: dF_b / gain / absent σ0} or **not run (deferred to the successor)**. |
| G. do not re-open | unchanged. |

**Taxonomy results block.** Five classes, not four (exact, cue-echo, gist-intrusion, degraded-own, confabulation): with q1
frac>0.9 = 0.275 most outputs are none of the four named in the plan. Thresholds: exact cos(u,z) ≥ 0.90; echo cos(u,q) ≥ 0.95
(the absent-gate value); gist/own/confab by cue-residualized cosines against a null floor (95th percentile of random corpus
passages). Composition tables from `bridge_{base,post}.md`: {…}.

## D. Closing paragraph (edit after the runs; every claim carries its n and interval type)

CFMMEM is a closed research line, superseded by the successor and retained as the engineered floor and evaluation apparatus
(v1.1.0; default-off bridge; v1.0.0 behaviour bit-identical). **Established:** a zero-parameter geometric writer beats learned
writers at θ1.5 (CONTENT 0.179 vs 0.111, n=4 each, pre-F43 probe sets, Welch 95% CI of the difference [+0.011, +0.125]) with
~10× lower seed variance; decoupling importance from the timestep distribution raises Model A gain {+0.0xx → +0.1xx, n=4 vs 4,
CI […]} [CONFIRM after RUNBOOK §1: with n=1 vs n=4 this is p ≈ 0.15]; importance-shaped persistence is a capacity effect: Model B
over 4 seeds gives gain +0.100 (SD 0.002), CONTENT 0.1236 (SD 0.0012), absent σ0 0.957 (SD 0.002), dF_b +0.120 with dC_b > 0, and
the strength-vs-LRU contrast is {banded over 4 seeds with the eval-time LRU arm: …} [until then: one trained pair]; the eviction
policy's CONTENT/HEADROOM against the τ-aligned importance oracle is {0.98x, n=4, t95 […]} (n=3 so far: 0.988, [0.949, 1.027]).
**Falsified and retracted** (§8.6, unchanged): read-step scaling, reader noise fragility, CONTENT compression past 12k, the
4.8:1 exchange-rate cliff, the adversarial refinement, graded write fidelity at T ≤ K, the θ̄ 0.85 sweet spot, the middle-bin
oracle shortfall; and the v1.0.0 ledger inconsistencies corrected in this release. **Measured for the successor:** the heuristic
floor's numbers on the new metrics — taxonomy composition for evicted/resident/merge-host probes, the merge-vs-reset contrasts,
and {reader adaptation need}. **Deliberately handed off:** merge dynamics, a learned eviction/merge policy, gist targets for
the reader (v1.0.0 post-training targets evicted items as if resident; `--evict_aware` exists, default off), dynamic occupancy
(under eviction anchor allocation has a single free slot, so its locality mechanism is inactive), and graded rather than
binary persistence. This list is the successor's opening spec.
