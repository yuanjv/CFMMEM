# CFMMEM closing record (paste-ready; every number comes from `band.py`, `bridge_analyze.py`, `arc_diag.py` output)

Conventions: `SD` = sample SD over seeds (ddof=1); `t95` = 95% t-interval over n=4 seeds (±1.59·SD); `book-CI` = home-book
cluster bootstrap of the seed-averaged per-probe difference. All seeds read the same 30 eval books (fixed `Random(999)`
stream), so a seed-only interval is conditional on those books; a contrast PASSES only if both intervals exclude 0.

## 0. Status line (README line 5) and version line

> **Status: closed research line, superseded by the successor, retained as the engineered floor and evaluation apparatus (v1.1.0, feature-frozen; repro fixes only).**

## 1. §0.3 / §9 — banded headline configurations (replace the Model A rows and the §9 Model A block)

**Model A, recommended default** — floor, uniform t, 12k, reader surprise, + banded correntropy 1500 steps (`adv.py --lam_adv 0 --lam_cor 0.5 --steps 1500 --sel_seed 998`), **n=4 seeds**:

| stage | mem σ0 | mem sampled | gain | CONTENT σ0 | absent σ0 |
|---|---|---|---|---|---|
| base (uniform t) | 0.9675 (SD 0.0051) | 0.9223 (SD 0.0115) | +0.1275 (SD 0.0112; t95 ±0.0178) | 0.1909 (SD 0.0125) | 0.9135 (SD 0.0275) |
| **+ post-training** | **0.9752** (SD 0.0036) | **0.9425** (SD 0.0079) | **+0.1480** (SD 0.0074; t95 ±0.0118) | **0.1981** (SD 0.0092; t95 ±0.0147) | 0.9073 (SD 0.0250) |
| tilted-t base (pre-`p_uniform` flag, same recipe otherwise) | 0.9627 (SD 0.0048) | 0.8773 (SD 0.0078) | +0.0823 (SD 0.0078) | 0.1864 (SD 0.0102) | 0.9165 (SD 0.0234) |

Uniform − tilted (base, n=4 vs 4, Welch): gain **+0.0452** [+0.0280, +0.0625], p = 0.001; CONTENT σ0 +0.0044 [−0.0155, +0.0244] (n.s.);
absent sampled −0.0248 [−0.0455, −0.0040]. **The decoupling claim is about the sampled-read gain, not CONTENT.**
Ledger corrections: v1.0.0 §9 quoted the tilted n=4 means (CONTENT 0.186 ± 0.010, gain +0.082) beside a `--p_uniform 1.0` command; §0.3 mixed the seed-0 gain (+0.091) with the n=4 CONTENT mean. The old uniform n=1 point (gain 0.144, CONTENT 0.2075) overstated the band.

**Single-seed best (not the headline).** graded θ̄ 0.85 + flat correntropy (36k + 3k): sampled 0.966, gain +0.171, n=1. Prediction was registered, never banded. Open problem C closed by demotion.

**Pre-registered R1 (Model A post-trained: gain +0.15…+0.17, CONTENT ≥ 0.20, absent σ0 ≥ 0.93) was MISSED** on all three (+0.148, 0.198, 0.907). R1 was written for a flat/novelty 3k recipe; the run used the banded 1500-step reader recipe. The prediction was not edited.

**Model B** (T=40, K=32, 12k + 3k flat correntropy, oracle scoring `--tau_r 120 --teacher_sel importance`), **n=4**:

| stage | mem σ0 | gain | CONTENT σ0 | CONTENT/HEADROOM | absent σ0 | dF_b / dC_b |
|---|---|---|---|---|---|---|
| base | 0.8698 (SD 0.0019) | +0.0260 (SD 0.0027) | 0.0723 (SD 0.0016) | 0.819 (SD 0.0121) | 0.9820 (SD 0.0008) | +0.0882 / +0.0158 |
| **post** | **0.9155** (SD 0.0013) | **+0.1008** (SD 0.0017) | **0.1236** (SD 0.0012) | **0.990** (SD 0.0136; t95 [0.968, 1.012]) | 0.9565 (SD 0.0019) | **+0.1189 / +0.0352** |

(Under default teacher scoring v1.0.0 reported dF_b +0.120; the oracle-scored value is +0.119. The two scorings are different teachers; quote the one you used.)
CONTENT/HEADROOM against the τ-aligned importance oracle is 0.990 at n=4 and its interval includes 1.0; it is a ratio, not a bounded fraction.

## 2. New §8.7 — closing measurements: eviction policy arms on the four Model B checkpoints (eval-only)

Arms, same probes and read noise: `strength` (v1.0.0, overwrite in place), `reset` (same victim, row returned to its anchor), `merge` (reset + victim slerped into its most-similar survivor, φ = s_v/(s_v+s_h)), `lru` (pure recency). Dumps, taxonomy and contrasts: `bridge_{post,base}.md`, `arc_{post,base}.md`.

| contrast (post stage unless noted) | estimate | intervals |
|---|---|---|
| **R3** dF_b strength − lru (reader fixed) | **+0.125** (dC_b +0.045) | t95 [+0.112, +0.138]; base stage +0.095 [+0.092, +0.098] |
| R3 CONTENT σ0 strength − lru | +0.0059 | t95 [+0.0048, +0.0071]; **book-CI [+0.0001, +0.0121]** (marginal) |
| `reset` − `strength`: dF_b / dC_b / CONTENT | +0.029 / +0.006 / +0.0023 | dF_b t95 [+0.026, +0.031] (4/4 seeds) |
| `reset` − `strength`: own cos, resident (new) items | +0.0050 | book-CI [+0.0039, +0.0060] |
| `merge` − `reset`: dF_b / dC_b | +0.001 / −0.013 | dF_b t95 [−0.012, +0.013] (tie); dC_b [−0.017, −0.009] |
| **R5** `merge` − `reset`: raw gist to nearest resident related item, evicted | +0.0317 | t95 [+0.016, +0.047]; book-CI [+0.013, +0.053] — passes as registered |
| `merge` − `reset`: evicted `f_own` (cue-normalised own-item retrieval) | **+0.188** (base +0.091) | t95 [+0.166, +0.210] |
| `merge` − `reset`: `g` (movement toward the related item beyond cue AND own item), evicted | +0.018 (base +0.012) | t95 [−0.001, +0.036] — **not significant post**; ≤ 0.02 cosine units in both stages |
| **R6** `merge` − `reset`: own cos of merge-host items | **−0.0748** (base −0.0371) | t95 [−0.084, −0.065]; book-CI [−0.087, −0.068] — passes |
| ghost (R7): evicted `f_own`, `reset` − `strength` | −0.021 (base −0.015) | t95 [−0.028, −0.015]: overwrite leaves a small trace of the evicted item |

Reading. (i) Importance-shaped persistence is a capacity effect: swapping only the eviction policy at eval time, with the reader fixed, moves dF_b from +0.119 to −0.006, and the effect is already present in the stage-1 reader (+0.095). (ii) **Merge-on-evict does not produce gist.** The raw gist gain is almost entirely own-item recovery: merge raises evicted-item `f_own` from a median 0.11 to 0.30 (resident median 0.61), and the cue-and-item-corrected gist `g` is ≤ 0.02. The registered prediction "own-item fidelity falls, gist survives" is falsified; the evicted item is *partly kept*, and the cost lands on the host rows (own cos −0.075). In aggregate merge ties `reset` on dF_b and CONTENT and is worse on dC_b; the reader needed **no adaptation** to read merged rows (aggregate within 0.001–0.002 of reset), so the planned 1–3k adaptation run was not needed. (iii) The shipped overwrite is not the tightest zero-parameter policy: `reset` beats it on every aggregate. v1.1.0 keeps overwrite as the default (feature freeze, bit-identical regression); the successor should be compared against `reset` as well. (iv) Post-training raised evicted-item `f_own` under `strength` from 0.08 (base) to 0.13 (post) and the merge effect on it from +0.09 to +0.19. v1.0.0 `adv.py` trains evicted probes toward the *true* item (stage 1 trains them toward the cue), so part of this is trained in; the `--evict_aware` ablation exists in `adv.py` and was **not run**.

**Gate A (σ curve, Model B post, n=4).** Sampled absent cos(u,q) ≥ 0.951 at σ ≤ 0.03 in 4/4 seeds (0.954–0.958 at σ ≤ 0.02) and 0.937–0.940 at the training σ = 0.05; σ0 passes 4/4 (0.954–0.958). Monotone in σ for every seed. The "gate" failure is a read-noise level, not missing capacity. Registered R4 passes; it is close to a restatement of the σ0 result and is reported as such.

## 3. §10 replacement — dispositions

| | disposition |
|---|---|
| A. sampled absent gate | **Closed by disclosure** (σ curve above). No weight tuning. |
| B. q4 variance bump | **Eviction-threshold bimodality rejected; multiplicative-`w` stays open; not pursued.** Evicted probes sit almost entirely in the lowest importance quintiles (mean n per quintile 57/20/1/0/0), so q4 contains none; the q4-q3 std bump is present among resident-only probes in 4/4 seeds (sampled +0.020..+0.042; sigma0 +0.035..+0.050). Not called a feature. |
| C. band the 36k graded config | **Closed by demotion**: +0.171 is a single-seed best; the banded cheap pipeline (+0.148, n=4) is the official Model A result. |
| D. gist / intrusion taxonomy | **Resolved for the heuristic floor.** Evicted items are mostly cue-echo (post `f_own` median 0.13 vs resident 0.61); gist beyond cue and own item is ≤ 0.02 cosine. The 5-class taxonomy's cue-echo/exact boundary is unreliable because the cue and item are only cos 0.795 apart; use `f_own` and `g`. |
| E. merge-on-evict | **Resolved** (§8.7): partial own-item preservation at host cost; ties `reset` in aggregate; no adaptation needed. |
| F. T = 80 | **Not run; deferred to the successor.** |
| G. | untouched. |

## 4. Closing paragraph (README §13)

CFMMEM is a closed research line, superseded by the successor and retained as the engineered floor and evaluation apparatus (v1.1.0; feature-frozen; the default-off bridge keeps v1.0.0 bit-identical, regression-tested on the smoke run and on the T>K eviction path).
**Established, with n=4 seeds unless noted.** A zero-parameter geometric writer beats learned writers at θ1.5 (CONTENT 0.179 vs 0.111, Welch 95% CI of the difference [+0.011, +0.125], pre-F43 probe sets) with roughly 10× lower seed variance. Drawing the flow timestep uniformly rather than importance-tilted raises sampled-read gain by +0.045 (Welch [+0.028, +0.063], p = 0.001) without changing CONTENT. The recommended Model A (uniform t, 12k + 1500-step banded correntropy) reaches gain +0.148 (SD 0.007), CONTENT 0.198 (SD 0.009). Importance-shaped persistence is a capacity effect and causal against recency: with the reader fixed, swapping the eviction policy to pure LRU takes dF_b from +0.119 to −0.006 (difference +0.125, t95 [+0.112, +0.138]), already at the stage-1 reader (+0.095); the CONTENT edge over LRU is small (+0.006, book-CI [+0.0001, +0.0121]). CONTENT/HEADROOM against the τ-aligned importance oracle is 0.990 (SD 0.014, t95 [0.968, 1.012]).
**Falsified or retracted.** Everything in §8.6, plus: the +0.171 single-seed headline (demoted); "uniform t raises CONTENT" (it does not); the pre-registered post-training magnitudes R1 (missed); the registered merge prediction "own-item fidelity falls, gist survives" (the evicted item is partly kept and gist beyond it is ≤ 0.02 cosine); and the expectation that overwrite is the cleanest policy (`reset` beats it on every aggregate). The v1.0.0 ledger inconsistencies (Model A band label, seed-0/n=4 mixing, the mislabelled "strength, seed 0" row, ±-conventions) are corrected in this release.
**Measured for the successor** (the floor's numbers on the new metrics): the policy-arm table in §8.7 (dF_b, dC_b, CONTENT, own and gist coordinates for resident, evicted and merge-host probes, base and post stages) in `bridge_*.md`/`arc_*.md`.
**Deliberately handed off:** merge dynamics (φ, host choice, strength inheritance), a learned eviction/merge policy, gist targets for the reader (v1.0.0 post-training targets evicted items as resident; the `--evict_aware` ablation is untested), dynamic occupancy (under eviction anchor allocation has one free slot, so its locality mechanism is inactive), graded rather than binary persistence, and a cue-normalised retrieval metric (`f_own`, whose empirical ceiling is ≈ 0.6) in place of raw cosine. This list is the successor's opening spec.
