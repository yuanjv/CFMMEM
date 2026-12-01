# CFMMEM — Spec & Research Log

**Version:** v0.2.1 · **Code patch:** 25 (F40 — slot exclusion) · **Date:** 2026-12-02
**Status:** CONTENT unlocked. Allocation was the binding constraint. Enforcing one item per slot (exclusion) lifted content from ~2–7% of headroom to **~53–61%**, on all four seeds, with collapsed seed variance. Remaining gaps: read-noise robustness and per-slot write fidelity.

---

## 0. Headline result (patch 25, `--alloc excl`, `--lam_v 0`, TEACH off)

| run | CONTENT σ0 | HEADROOM σ0 | ratio | mem cos σ0 |
|---|---|---|---|---|
| v0.1/v0.2 era, p19–p23 (12 runs) | 0.0005 – 0.0100 | 0.09 – 0.15 | ~2–7% | ≤ 0.80 |
| **p25_excl_s0** | **0.0889** | 0.1449 | **61%** | 0.872 |
| **p25_excl_s1** | **0.0889** | 0.1470 | **60%** | 0.870 |
| **p25_excl_s2** | **0.0800** | 0.1517 | **53%** | 0.854 |
| **p25_excl_s3** | **0.0800** | 0.1517 | **53%** | 0.860 |
| p25_excl_smoke (3000 steps) | 0.0365 | 0.1093 | 33% | 0.822 |

Three facts summarize the patch:

1. **Content is now ~60% of the perfect-state ceiling**, vs ~3–7% for every configuration from p19 to p23. The only change was making slot collisions infeasible.
2. **Seed variance collapsed.** v0.2 content was bistable (0.0005–0.0100 across seeds, SD ≈ 0.0040 on mean 0.0046); v0.2.1 sits in a tight band (0.080–0.089). Allocation is no longer an RNG lottery.
3. **At σ=0 the written state beats the cue itself**: mem cos σ0 ≈ 0.85–0.87 vs identity cos(q,z) ≈ 0.787 (+0.07 to +0.085), ~60% of the way from W_init (0.786) to teacher (0.930–0.938). Under sampling noise (σ=0.05) the absolute gain disappears (sampled gain ≈ −0.02 to −0.04): that gap is open problem A (§9).

---

## 1. What this is

CFMMEM is a sequential episodic memory built from two learned **velocity fields** (flow matching):

- A **writer** compresses a stream of item embeddings `z_1 … z_T` (unit vectors, d=384 MiniLM) into a fixed-capacity state matrix `W ∈ R^{K×d}` (K=32 rows = slots), by integrating small bounded geodesic steps on the sphere, one item at a time, causally.
- A **reader** later reconstructs a target `z` from a noisy cue `q` by integrating its own velocity field from `x_0 = q + σξ`, attending to the rows of `W`.

The research question is not "can it memorize" but: **does the written state carry episode-specific content that the reader can exploit, beyond what the cue or an unwritten state already gives?** That question is answered by the generic / CONTENT / HEADROOM decomposition (§6), evaluated with clustered-bootstrap CIs and hard gates.

The v0.2.1 answer, for the first time, is substantively yes.

---

## 2. Design principles (accumulated, enforced by evidence)

1. **Constraints, not losses, for structure.** Properties that are structural — rows must not collapse, slots must not collide — are enforced as hard constraints (hinges, masks), never as soft penalties competing with other gradients. Every soft-penalty attempt in v0.1 saturated at a degenerate optimum.
2. **Allocation is a constraint, not a loss.** The writer must be *forbidden* from double-booking a slot, not *rewarded* for choosing well. Fidelity objectives only make sense once each item owns a distinct slot (F40, patch 25 — the result of this release).
3. **Delete degenerate minima; don't out-train them.** The v0.1 collision state was the *global minimum* of the storage loss as written (pile items onto the already-matching row). No weight tuning moves that minimum; removing it from the feasible set does.
4. **Derived references, no magic numbers.** `cbar_ref`, `rank1_mid`, `cbar_mid` are computed from the actual initial random frame at startup (F35/F37).
5. **Magnitude is the wrong lever.** Raising the per-item write budget (`theta_write` 0.5 → 1.5 → 3.0) destroyed rank and content (p22). Under collision, bigger writes erase neighbors faster. Under exclusion this can be revisited (§9-B).
6. **The reader is solved; writer-side structure is the lever.** ReaderVelocity has been stable since patch 6 and reads perfect-slot states at cos ≈ 0.93–0.96. Do not touch it casually.
7. **Diagnose before prescribing.** The fix came from a probe (argmax-cos assignment on the trained state) showing ~2.8 of 32 rows used and one row best-matching ~18/20 items — not from another loss term.
8. **Every claim ships with a CI and a falsifiable prediction.** Paired contrasts, home-book-clustered bootstrap (2000×), RANK/CONTENT gates.
9. **Related memories should live near each other — but distinctly.** Collisions are intended *only* as late consolidation of related, already-fading traces — never on arrival. Exclusion converts destructive merge-on-arrival into nearby-but-distinct placement; a similarity-graded, fading-based merge is future work (§9-G), and is only meaningful once separation exists.

---

## 3. Architecture and math

### 3.1 State and geometry

- `W ∈ R^{K×d}`, K=32 slots, d=384. Rows live on the sphere of radius `cap_c = 1.0` (`cap_sphere`; `proj`/`tanh` alternatives exist).
- `W_init`: fixed random frame (learn_winit=False). Padding rows for episodes shorter than K reuse `W_init` slices (or random, `--rand_pad`).
- `wdev = mean ||W − W_init||`: total written deviation.

### 3.2 Write path

Per item `z_t`, the writer runs `S_w = 3` substeps. Each substep computes a velocity `v = writer(W, t, z)` and applies a **bounded geodesic step** (`sphere_exp`):

```
u  = normalize(W)                          # radial unit per row
v  = v − (v·u) u                           # tangent projection
n  = ||v||
θ  = θ_max · tanh(n / θ_max)               # angle gate, θ_max = tmax = theta_write / S_w
W' = cap_c · ( cos θ · u + sin θ · v/n )   # exact-norm geodesic step
```

Properties: exact norm; identity at v=0; the tanh saturates so arbitrarily large velocities still move each row by at most `tmax = 0.1667` rad per substep (`theta_write = 0.5` rad total per item ≈ 28.6°). **`ggate = mean(1 − tanh²(n/tmax)) → 0` means the model is pushing against the angle cap** — the velocity direction is used, the magnitude is clipped.

The writer velocity has two branches per block:

- **wh branch (item-addressed):** `WriteHead` transposed attention — query = item `z`, keys = rows `W`, values = item `z`, softmax over the K rows; output injected into the selected row(s). Branch normalized by mean row norm (`bnorm`). This is the content path.
- **mlp branch (item-agnostic):** an AdaLN+MLP of `W` and time only. It produces the episode-generic/session transform (the `xep`-shared component).

`WriterVelocity` stacks 2 blocks; `wscale` scales the `W` input; `ls_init` scales per-branch gates g1/g2/g3.

### 3.3 Slot allocation — `attn` vs `excl` (F40, the v0.2.1 change)

**`--alloc attn` (v0.1/v0.2):** the write head attends freely over all rows. Dynamics: the head selects the row already closest to the item, writes into it, making it closer — a rich-get-richer positive feedback. Measured consequence (p23 probe): ~2.8 of 32 rows used per episode; one row best-matches ~18/20 items; addressing accuracy on perfect slots ≈ 2× chance. The storage loss *wants* this: with m items on one row at the angle cap, per-item cos ≈ cos(θ)·(1/√m-ish mixture), and reusing a warm row is locally cheaper than warming a cold one.

**`--alloc excl` (v0.2.1):** an occupancy mask `occ ∈ {0,1}^{B×K}` is owned by the episode loop:

```
occ = zeros(B,K); lock = None
for each item t:
    free = ~occ if lock is None else lock
    logits = scale · q(z)·k(W);  logits[¬free] = −inf
    a = softmax(logits)
    if first substep:  k* = argmax_k a;  lock = onehot(k*)   # item locked to one free slot
    W = sphere_exp(W, v(W, z, free), cap_c, tmax)            # substeps 1..S_w−1 refine k*
    after last substep: occ |= lock
```

- Substep 0 chooses among **free** rows by learned content similarity; substeps 1..S_w−1 are locked to the chosen row; `occ` is marked after the item. Applied identically at train and eval (`grad=False`). No hyperparameter.
- Collision is unreachable: a row that already holds an item is `−inf` in the allocation softmax.
- The choice among free rows is still content-based, so related items can settle into similar neighborhoods — but never into the same slot. This is the regime in which "similar memories store close and merge only as they fade" becomes a well-posed future extension rather than a failure mode.
- Precedents: DNC usage/allocation weighting (Graves et al. 2016); Slot Attention's competition over slots (Locatello et al. 2020).

T=20 ≤ K=32, so ≥12 rows remain free throughout; the mask never empties.

### 3.4 Read path (unchanged since patch 6)

```
x_0 = q + σ·ξ,  ξ ~ N(0,I),  σ = 0.05
x_{s+1} = x_s + reader(x_s, t_s, q, W)/S_r,   S_r = 6
u = normalize(x_{S_r})
```

The reader queries W's rows with a projection of `(q, x)` (cross-attention, 4 heads). Retrieval quality is `cos(u, z)`. The reader is trained partly on **teacher states** (`teacher_state`: item t placed exactly in row t, probability `p_teach` annealed 1.0 → 0.25), so it learns to exploit well-organized states — which is what makes HEADROOM measurable (§6).

### 3.5 Condition barrier (F35)

```
G    = W Wᵀ ∈ R^{K×K}              # row Gram
cbar = −log det(G + ε I),  ε = 0.1
```

In singular values, `cbar = −Σ_i log(σ_i² + ε)`: it diverges as rows align (any σ_i → 0 in the row span) and is minimized at orthonormal rows, `cbar_ortho = −K·log(1+ε)`. The barrier is a **hinge**:

```
L_cond = lam_cond · relu(cbar − cbar_ref),   cbar_ref = cbar(W_init) (derived at startup)
```

Collapse is forbidden; orthonormality is *not* rewarded — rows stay free to organize. `--no_cond_hinge` restores the always-on barrier (A/B control; it pins W near the frame and suppresses content). Gate midpoint: `cbar_mid = ½(cbar_ortho + cbar_rank1) = 32.4` for K=32, ε=0.1.

---

## 4. Objectives (loss inventory)

| loss | formula (mean over batch/probes) | flag (p25 value) | role |
|---|---|---|---|
| read | `w · ‖reader(x_t,t,q,W) − (z − x_0)‖²`, flow-matching at sampled t | always on | trains reader+writer end-to-end |
| oracle | same error on oracle state (copies/single) | `--lam_or 0.25` | floor reference for the reader |
| scaffold | read error on last n items of the episode, annealed to 0 | `--lam_scaf 1.0` (→0 by ~4300) | early curriculum |
| store | `Σ_k a_k (1 − cos(W_k^post, z))`, attention-weighted direct fidelity, **no reader in path** | `--lam_store 1.0` | writer fidelity; post-warm only |
| id | `w · relu(margin − (e_swap − e_own))`, margin = `ρ_id·relu(e_free − e_or)` | `--lam_id 1.0, --rho_id 0.5` | identifiability hinge |
| cond | `relu(cbar − cbar_ref)` | `--lam_cond 0.02` | collapse forbidden (hinge) |
| v-price | `(ang/tmax)²` or hinged `relu(ang−tmax)²/tmax²` | `--lam_v 0` in p25; `--lam_v_hinge` optional | write-magnitude price (off post-p23) |
| rad | radial fraction of write velocity (direction-only) | `--lam_rad 0` | A/B'd in p21; null |
| teach | writer velocity matched to inner-teacher displacement (normalized geodesic descent, admitted on relative retention gain ≥ `--teach_gain`) | `--lam_teach 0` in p25 | F38 stabilizer; unused here |
| cap | `relu(‖W‖−1)²` | `--lam_cap 1e-3` | norm hygiene |

Item weights for read/id: surprise `s` → `b = eps + norm(s)`, delay kernel `ρ = eps + exp(−δ/τ_r)`, `w = clamp(b·ρ, w_max=5)`; labels `full/unif/scram` for the audit.

Note on `store` semantics across versions: under `attn` its minimum is a collision (superposition onto warm rows); under `excl` it is per-slot fidelity, angle-limited by `theta_write`. The same plateau value (~0.4–0.5) means different things in the two regimes.

---

## 5. Training schedule

- 6000 steps (smoke: 3000), B=16, T grows 4→20 (`--T0 4, --curr_steps 1000`).
- **Warm 1800 steps:** writer LR = 0 (reader-only), no store/cond/id prices.
- Writer LR ramp 200 steps post-warm to 3e-4 (AdamW, group clipping, `--clip group`).
- `p_teach` 1.0 → 0.25 over 1500 post-warm steps.
- Scaffold anneals to 0 over `--scaf_steps 2500`.
- Eval every 500 steps on held-out books (books ≡ 0 mod 10; 270 train / 30 eval).
- **Gates fire at the 2nd post-warm eval (≈ step 2500)**; RANK FINAL after the last step.

---

## 6. Evaluation protocol

**Probes.** Per episode, P=4 probe pairs `(q, z)` per item with margin ≥ 0.1; q is a corrupted cue of z (`cos(q,z) ≈ 0.79` identity baseline).

**Four readout states:** `mem` (written W), `abl` (W_init, no writes), `shuf` (another episode's W), `teach` (perfect slots). For each: `cos(u,z)` sampled (σ=0.05) and at σ=0; error profiles C (early-t) and F (late-t) vs oracle-single.

**Paired contrasts (the decomposition), home-book-clustered bootstrap 2000×:**

- **GENERIC** = mem − W_init: "writing helps at all" (includes shared/session transform).
- **CONTENT** = mem − shuf: "the *right episode's* state helps" — episode-specific memory. **This is the target.**
- **HEADROOM** = teach − W_init: what a perfectly organized state yields; the writer's ceiling given the current reader.
- **Figure of merit:** CONTENT_σ0 / HEADROOM_σ0. Reported separately sampled and σ=0; σ=0 isolates state content from read-noise robustness.

**Gates (2nd post-warm eval):**

- RANK: `cbar_ema < cbar_mid (32.4)` AND `rank1_ema < rank1_mid (~0.525)`, where `rank1 = σ₁²/Σσᵢ²` of W.
- CONTENT: bootstrap CI lower bound > 0.
- RANK FINAL repeats the rank check at the last step (catches late collapse).

**Auxiliary probes:** attention-on-target-row vs padding rows on teacher states (uniform = 1/K = 0.031); gain-by-delay bins (long→short); absent-probe gate (cos(u,q) ≥ 0.95 when item absent); audit `dF_b/dC_b/S_b` over delay-bin × margin-tercile cells.

**Training monitors (every 50 steps):** `nrows` (occupied slots, excl only), `wsel` (write-head max attention mass), `xep` (inter-episode state similarity), `row` (row-row cosine), `rank1`, `cbar`, `wdev`, `lstd` (gate-param spread), `wh` (write-head proj norm), `zdep` (velocity change under Z-roll), `radf` (radial fraction), `bwh/bmlp` (branch norms), `walign` (magnitude-weighted cos(net write, z)), `ggate`, `n/tmax` 50/90 percentiles, `bite`, `hit`, `rdy` (reader readiness: teacher vs init error gap).

---

## 7. Findings and version history

### 7.1 v0.1 (≤ patch 18) — the collision diagnosis

- `store` plateaued at 0.375–0.42 across **every** regularizer configuration — the invariant signature of an optimum, not of a limit.
- The optimum is collision: free attention picks the already-closest row and reinforces it. Probe on trained states (p23): ~2.8/32 rows used; one row best-matches ~18/20 items; write-head addressing accuracy on perfect slots 0.062 vs 0.031 chance.
- CONTENT σ0 ≈ 0.003–0.010 (~3–7% of headroom), bistable across seeds; `xep` ≈ 0.93–0.99 (episodes near-identical — the state was a generic session transform, not content).
- `theta_write` ↑ was catastrophic (anticipating p22): bigger writes into shared slots = faster neighbor erasure.

### 7.2 v0.2 (patches 19–24) — constraints, prices, teacher; content still trapped

**F35 (p19): barrier as hinge.** `L_cond = relu(cbar − cbar_ref)`, ref derived from W_init. RANK stabilized; content unchanged:

| run | CONTENT σ0 | HEADROOM σ0 | ratio |
|---|---|---|---|
| p19 | 0.0042 | 0.1230 | 3.4% |
| p19_nohinge (always-on barrier A/B) | 0.0037 | 0.1269 | 2.9% |
| p19_st3 (store ×3) | 0.0041 | 0.1321 | 3.1% |

Pushing `lam_store` did nothing: the store objective's minimum was still the collision.

**F36/F37 (p20–21): gates on the eval grid; derived rank reference; radial price.** `rank1_mid = (rank1_ref+1)/2`; `--lam_v_hinge`; `--lam_rad` (direction-only radial price). Radial fraction was small (0.1–0.2) — writes are already mostly tangential; `rad` null.

| run | CONTENT σ0 | HEADROOM σ0 | ratio |
|---|---|---|---|
| p21_base (3000 steps) | 0.0021 | 0.0941 | 2.2% |
| p21_rad05 | 0.0043 | 0.1303 | 3.3% |
| p21_rad20 | 0.0039 | 0.1269 | 3.1% |
| p21_v0 (`--lam_v 0`) | **0.0100** | 0.1367 | **7.3%** |

Removing the magnitude price (`lam_v 0`) gave the best v0.2 number — but still ≤ 8% of headroom. Conclusion: prices and gates stabilize rank; they cannot create content. **The allocation, not the price, was the binding constraint.**

**p22 suite (lam_v 0 baseline):**

| run | outcome |
|---|---|
| v0_long (12000 steps) | CONTENT σ0 0.0100 — flat after 6000; more training does not fix allocation |
| th15 (`theta_write 1.5`) | rank1 0.3→0.9 oscillations, cbar spikes to ~65, store *worse* (~0.65–0.75), CONTENT σ0 ≈ 0.0001, gates FAIL |
| th30 (`theta_write 3.0`) | rank1 ~0.6–0.75 sustained, cbar 24–54, CONTENT σ0 ≈ −0.0001 (negative), FAIL |
| v0_teach (old teacher) | teacher mostly skipped; CONTENT σ0 0.0035 |

Magnitude confirmed as the wrong lever under collision: with items stacked in one slot, larger writes overwrite harder.

**p23 (seeds + F38 teacher + allocation probe):**

- Seeds (v0): CONTENT σ0 = 0.0100 / 0.0005 / 0.0034 → bistability established; CONTENT/HEADROOM never exceeds ~7%.
- **F38 (patch 23):** inner teacher rewritten as *normalized geodesic descent* (fixed angle `trust/P` along the unit tangent descent direction; no eta), admitted on relative retention gain (`--teach_gain 0.02`). It now fires every step (|dW| ≈ 0.185–0.243, gain +0.085 → +0.21, skip 0) and stabilizes writer dynamics (raw 1.79 vs 8.06; ggate 0.010 vs 0.000; no grad spikes). But CONTENT σ0 = 0.0041: **the teacher improved the state within the collision basin; it cannot point at an organization the writer has no route to.**
- `v0_st3` (store ×3 under lam_v 0): CONTENT σ0 0.0028 — still null.
- **Allocation probe** (the decisive diagnostic): argmax-cos assignment → ~2.8/32 rows; one row holds ~18/20 items (recency-weighted blend, cos ≈ 0.70 with last item); `attn hits best-cos row = 1.0` (circular, post-write); teacher-state addressing ≈ 2× chance. This probe is what patch 25 was built to answer.

### 7.3 v0.2.1 (patch 25, p25) — exclusion unlocks content

Configuration: `--alloc excl --lam_v 0`, TEACH off, seeds 0–3 at 6000 steps + seed-0 smoke at 3000.

**Mechanics (all four seeds):**

- `nrows` = 20.0 from the first writing step — all T slots occupied, by construction.
- `rank1` 0.06–0.09 throughout; `cbar` within ±1 of its initial reference (~−2); every RANK gate and RANK FINAL passes. (Early post-warm transients — rank1 ≤ 0.3, cbar spikes — appear around steps 1900–2300 on some seeds and self-correct; the mask keeps them recoverable.)
- `xep` falls from 1.0 to ~0.55–0.75: episodes become distinct. `row` cosine → 0.01–0.03 (rows stay near-orthogonal).
- `wsel` climbs to ~0.85–1.0 (one-hot within the free set); `ggate` → 0.000 with `bite` 7–12 ≫ tmax: the write gate is saturated — per-slot fidelity is angle-cap-limited.
- `walign` +0.2…+0.5 (net write aligned with the item), `radf` ~0.1–0.2 (mostly tangential), `bwh ≈ 1.0`, `bmlp ≈ 1.02–1.06` (generic branch still present but no longer dominant).

**Content (final, per seed):**

| seed | CONTENT σ0 [95% CI] | GENERIC σ0 | HEADROOM σ0 | ratio | mem cos sampled / σ0 |
|---|---|---|---|---|---|
| 0 | 0.0889 [0.0831, 0.0958] | 0.0872 | 0.1449 | 61% | 0.770 / 0.872 |
| 1 | 0.0889 [0.0812, 0.0972] | 0.0840 | 0.1470 | 60% | 0.771 / 0.870 |
| 2 | 0.0800 [0.0729, 0.0879] | 0.0739 | 0.1517 | 53% | 0.745 / 0.854 |
| 3 | 0.0800 [0.0729, 0.0879] | 0.0739 | 0.1517 | 53% | 0.757 / 0.860 |

**Dynamics of the unlock:**

- Content matures late and monotonically (seed 0): eval@2500 σ0 = 0.0335 → @5000 0.0657 → final 0.0889. Smoke at 3000 steps: 0.0365 (≈ seed-0's @3000, bitwise — RNG consistency check). **Content was still climbing at the cutoff.**
- Seed 1 failed the CONTENT gate at 2500 (CI lower −0.0021) yet reached 0.0889 at 6000: the gate is an early-warning device, not a verdict.
- Recency skew flattened: gain-by-delay for mem at final ≈ −0.03…−0.00 on the two recent bins (s1: +0.005, +0.003), vs a uniformly steep ramp in v0.2. Overwriting into a shared row is gone; older items now degrade gently instead of being erased.
- Teacher-state attention on target row: 0.97–0.99 at t=0.85; padding attention ≤ 0.006. The reader's competence was never the bottleneck.

**Mechanistic reading.** Exclusion changed the feasible set, so `L_store` + read loss could finally reward per-item fidelity instead of collision. With distinct rows, (a) each slot's cos with its item is independently optimizable, (b) the reader's content-addressed attention has discriminable keys, and (c) the writer's addressing (≈ 2× chance at allocation time) stops mattering for retrieval — any injective assignment is readable as long as rows hold their items. Allocation quality and retrieval correctness decoupled; only injectivity was required.

### 7.4 What v0.2.1 did *not* fix

1. **Sampled absolute gain ≤ 0.** At σ=0, mem cos ≈ 0.86 > identity 0.787; under read noise σ=0.05 it drops to ≈ 0.75–0.77, below identity. The information is present (CONTENT sampled is still +0.09–0.11 vs shuffled); the 6-step readout is not robust to its own injected noise. Cost of noise ≈ 0.09–0.10 cos.
2. **~40% of headroom unclaimed.** teach − mem at σ0 ≈ 0.06–0.08. `ggate → 0` says the per-item angle budget (0.5 rad) is binding: a single locked write cannot rotate a cold row to high fidelity. Under collision, raising the budget collapsed rank; under exclusion the rank guard is structural, so this is now testable (§9-B).
3. **GENERIC ≈ CONTENT.** Much of the benefit is still "a written state beats an unwritten one" (the mlp/session transform); the episode-specific share is roughly half of total gain. Making writes more content-specific is open (§9-E).

---

## 8. Current best configuration

```
--alloc excl --lam_v 0 --step_mode geodesic --theta_write 0.5
--lam_store 1.0 --lam_id 1.0 --lam_cond 0.02 (hinge, ref derived)
--warm_steps 1800 --steps 6000 --clip group
```

(`--lam_teach 0` by default; F38 remains available as a stabilizer. `--alloc attn` is bit-identical to patch 24 and retained as the A/B control.)

---

## 9. Open problems and next experiments (ranked, each falsifiable)

**A. Read-noise robustness — cheapest path to positive absolute gain.**
Close the σ=0 (0.86) vs sampled (0.77) gap. Tests, in order of invasiveness: (1) eval-only `S_r` 6 → 12/18 (no retrain; predicts sampled cos rises toward σ0); (2) eval-only σ anneal; (3) retrain with σ schedule. Prediction: if (1) works, the reader's integration is simply under-resolved for noisy starts; no writer change needed.

**B. Per-slot fidelity under exclusion — the headroom play.**
`--alloc excl` with `theta_write ∈ {0.75, 1.0, 1.5}` (and/or `S_w ∈ {4, 6}`), RANK gate as guard. Prediction: CONTENT σ0 rises toward HEADROOM and `store` falls below 0.38, *without* rank1 leaving the gate — because the collapse channel (shared-slot overwrite) is structurally closed. If rank still collapses, the mlp branch is the culprit and gets gated next. This directly revisits p22's th15/th30 under the one changed assumption that mattered.

**C. Store weight under the new landscape.**
`--alloc excl --lam_store 3.0`. Null under collision (p19/p23); the store objective now measures per-slot fidelity, so its gradient points somewhere new. Prediction: modest CONTENT gain, mostly early-mid training; watch `ggate` and `walign`.

**D. Teacher under exclusion.**
`--alloc excl --lam_teach 1.0`. F38 was a stabilizer without a target; exclusion gives it one (distinct, faithful slots). Prediction: faster content maturation (the 2500–6000 ramp shortens) and possible headroom closure on the recent-delay bins.

**E. Shrink generic-vs-content.**
Reweight store/read by surprise `b`, or price the mlp branch's episode-shared output (`xep` still 0.55–0.75). Prediction: GENERIC σ0 drops while CONTENT σ0 holds → ratio rises above ~0.7.

**F. Longer training.** Content is monotone-rising at step 6000 (smoke-vs-full comparison). 10–12k steps on one seed before committing compute to B–E.

**G. Similarity-graded consolidation (the original memory idea, now well-posed).**
With distinct slots guaranteed, test: (1) does the free-row choice place related items (within-book) into rows with similar keys? (probe: assignment vs within-episode cos structure); (2) add slow activity-dependent decay of unaccessed occupied rows and measure whether related content merges *gracefully* (interference proportional to similarity) rather than catastrophically. Prediction if consolidation is similarity-graded: forgetting rate at fixed delay increases with successor-similarity; if it is pure overwrite, it depends only on lag. This is the design direction for v0.3.

Sequencing: F (cheap) → A(1) (no retrain) → B (the main event) → D/C/E in parallel; G after B settles.

---

## 10. Reproducibility

```bash
cd ~/CFMMEM && micromamba activate lewm

# v0.2.1 headline (p25): exclusion A/B vs matched lam_v-0 controls, 4 seeds
for s in 0 1 2 3; do
  python cfmmem.py --cache gut_minilm.pt --steps 6000 --lam_v 0 --alloc excl --seed $s \
      --save ck_p25_excl_s$s.pt --save_all
done
python cfmmem.py --cache gut_minilm.pt --steps 3000 --lam_v 0 --alloc excl \
    --save ck_p25_excl_smoke.pt

# controls already on disk: ck_p21_v0 (seed 0), ck_p23_v0_s{1,2,3} (--alloc attn)

# next (proposed): B — fidelity under exclusion guard
python cfmmem.py --cache gut_minilm.pt --steps 6000 --lam_v 0 --alloc excl --theta_write 1.0 \
    --save ck_p26_excl_th10.pt --save_all
```

### Config reference (defaults)

| flag | default | meaning |
|---|---|---|
| K, d | 32, 384 | slots, embedding dim |
| S_w, S_r | 3, 6 | write/read substeps |
| theta_write | 0.5 | per-item geodesic budget (tmax = θ/S_w) |
| cap_c / cap_mode | 1.0 / sphere | row radius / cap type |
| **alloc** | **attn** | **attn = free attention · excl = one item per slot (F40)** |
| lam_v / lam_v_hinge | 0.05 / off | magnitude price (0 in all p23–p25 runs) |
| lam_rad | 0.0 | radial-fraction price (null in p21) |
| lam_cond / cond_eps / no_cond_hinge | 0.02 / 0.1 / off | hinged log-det barrier |
| lam_store | 1.0 | direct storage fidelity |
| lam_id / rho_id | 1.0 / 0.5 | identifiability hinge / margin |
| lam_teach / teach_gain / teach_trust / teach_P | 0.0 / 0.02 / 0.3 / 3 | F38 inner teacher |
| sigma / sigma_cue | 0.05 / 0.0 | read noise / cue noise |
| warm_steps | 1800 | writer LR warmup |
| eval_every / match_db / n_boot | 500 / 3 / 2000 | eval cadence / audit bin / bootstrap |

---

## 11. Appendix — log-column glossary

`disp` per-item write displacement · `raw` pre-gate velocity norm · `bite` (raw−tmax)⁺ · `hit` frac clipped · `n/tmax` 50/90 pct of gated angle · `ggate` 1−tanh² gate headroom · `gW` ‖∇_W L‖ · `xep` inter-episode state similarity · `row` mean off-diag row cosine · `rank1` top singular-energy fraction · `cbar` −log det(G+εI) · `wdev` ‖W−W_init‖ · `lstd` gate-param spread · `wh` write-head proj norm · `zdep` velocity change under Z-roll (item dependence) · `wsel` max attention mass · `nrows` occupied slots (excl) · `rdy` reader readiness (teach vs init error gap) · `radf` radial write fraction · `bwh`/`bmlp` branch norms · `walign` magnitude-weighted cos(net write, z) · `s_ema` surprise normalizer.

---

*End of spec v0.2.1. The single sentence of this release: collision was not a tuning problem — it was the objective's easiest answer; delete it from the feasible set and content appears.*