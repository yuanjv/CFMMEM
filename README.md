# CFMMEM — Spec & Research Log

**Version v0.2.1 · Code patch 25 (F40 — slot exclusion) · 2026-12-02**
**Status:** CONTENT unlocked. Every configuration from p19 through p23 sat at CONTENT σ0 ≈ 0.0005–0.0100 (~2–7% of headroom) because the storage objective's easiest answer was slot collision. Making collision infeasible — one item per free slot, enforced by an occupancy mask — lifts CONTENT to **0.069–0.089, i.e. 48–61% of headroom**, on all four seeds, with collapsed seed variance. Remaining gaps: read-noise robustness (problem A) and per-slot write fidelity (problem B).

---

## 0. Headline result (patch 25: `--alloc excl --lam_v 0`, TEACH off)

| run | CONTENT σ0 | HEADROOM σ0 | ratio | mem cos σ0 | sampled gain |
|---|---|---|---|---|---|
| v0.1/v0.2 era (p19–p23, 15 runs) | 0.0005 – 0.0100 | 0.09 – 0.15 | ~2–7% | ≤ 0.80 | ≤ 0 |
| **p25_excl_s0** | **0.0889** | 0.1449 | **61%** | 0.872 | −0.018 |
| **p25_excl_s1** | **0.0889** | 0.1470 | **60%** | 0.870 | −0.017 |
| **p25_excl_s2** | **0.0688** | 0.1447 | **48%** | 0.854 | −0.043 |
| **p25_excl_s3** | **0.0800** | 0.1517 | **53%** | 0.860 | −0.031 |
| p25_excl_smoke (3000 steps) | 0.0365 | 0.1093 | 33% | 0.822 | −0.124 |

Three facts summarize the patch:

1. **CONTENT rose ~8× and now captures about half the perfect-state ceiling.** The only change was making slot collision infeasible.
2. **Seed variance collapsed.** v0.2 content was bistable (0.0100 / 0.0005 / 0.0034 across seeds; SD ≈ 0.0048 on mean 0.0046). v0.2.1 sits in a tight band (0.069–0.089). Allocation is no longer an RNG lottery.
3. **At σ=0 the written state beats the cue itself:** mem cos σ0 = 0.854–0.872 vs identity cos(q,z) = 0.787 (**+0.067 to +0.085**). Under sampled read noise (σ=0.05) the absolute gain disappears (−0.017 to −0.043) — read noise costs ~0.09–0.11 cos. The information is present (sampled CONTENT contrast is still +0.09–0.11); the 6-step readout is not robust to its own injected noise. That is open problem A.

---

## 1. What this is

CFMMEM is a sequential episodic memory built from two learned **velocity fields** (flow matching):

- A **writer** compresses a stream of item embeddings `z_1 … z_T` (unit vectors, d=384 MiniLM) into a fixed-capacity state matrix `W ∈ R^{K×d}` (K=32 rows = slots) by integrating small bounded geodesic steps on the sphere, one item at a time, causally.
- A **reader** reconstructs a target `z` from a noisy cue `q` (cos(q,z) ≈ 0.79) by integrating its own velocity field from `x_0 = q + σξ`, attending to the rows of `W`.

The research question is not "can it memorize" but: **does the written state carry episode-specific content that the reader can exploit, beyond what the cue or an unwritten state already gives?** That question is answered by the generic / CONTENT / HEADROOM decomposition (§6), evaluated with clustered-bootstrap CIs and hard gates.

The v0.2.1 answer is, for the first time, substantively yes.

---

## 2. Design principles

Three tiers, by provenance. Tier A is scar tissue — every entry is the epitaph of a failure. Tier B is craft. Tier C is intent: what the design is *for*, not merely what it must avoid. (Earlier drafts listed these flat; the tiers were added after review — A4 and B2 are explicitly conditional, and C1 is the one principle that did not originate in a test failure.)

### Tier A — Negative constraints (earned by failure)

**A1. Constraints, not losses, for structure.** Every soft-penalty attempt saturated at a degenerate optimum: the always-on barrier pinned W to the frame (p19_nohinge: wdev ~0.55, content 0.0037); `lam_rad` null at 0.05 and 0.2 (p21); `lam_store` null at 3.0 under collision (p19_st3, p23_v0_st3). If a property is structural it goes into the feasible set — as a hinge (conditioning) or a mask (allocation) — never into gradient competition.

**A2. Allocation is a constraint, not a loss.** The writer is *forbidden* from double-booking a slot; it is not *rewarded* for choosing well. Fidelity objectives only become meaningful once each item owns a distinct slot. This is the patch that finally moved CONTENT (F40).

**A3. Delete degenerate minima; don't out-train them.** The collision state was the *global minimum* of the storage loss under free attention (pile items onto the already-matching row). No weight tuning moved it — the store plateau 0.375–0.42 was invariant across every v0.2 configuration, the signature of an optimum rather than a capacity limit. Removing it from the feasible set did.

**A4. Under collision, magnitude is the wrong lever.** `theta_write` 0.5 → 1.5 → 3.0 destroyed rank and *worsened* store (p22). **Conditional:** the mechanism was collision-amplified overwriting; under exclusion the rank guard is structural, and this lever is up for re-grabbing (§9-B).

### Tier B — Craft (earned by practice)

**B1. Derived references, no magic numbers.** `cbar_ref = cbar(W_init)`, `rank1_mid = (rank1_ref+1)/2`, `cbar_mid = ½(cbar_ortho + cbar_rank1)`, computed at startup from the actual random frame — which varies per seed (refs span −1.90 to −2.08 across the p25 seeds).

**B2. The reader is treated as solved; writer-side structure is the lever.** ReaderVelocity has been stable since patch 6; it reads perfect-slot states at cos σ0 ≈ 0.93–0.94 with attention 0.97–0.99 on the target row. **Bounded:** its noisy integration is *not* solved (the σ=0-vs-sampled gap, problem A). The reader is address-competent, not noise-robust.

**B3. Diagnose before prescribing.** Every productive patch followed a probe, not a hunch. The allocation probe (argmax-cos assignment on the trained state: ~2.8 of 32 rows used; one row best-matching ~18/20 items; addressing on teacher states ≈ 2× chance) is what produced F40.

**B4. Every claim ships with a CI and a falsifiable prediction.** Paired contrasts, home-book-clustered bootstrap (2000×), RANK/CONTENT gates. Gates are early-warning devices, not verdicts: p25 s1 **failed** the CONTENT gate at step 2500 (CI lower −0.0021) and reached 0.0889 by step 6000.

### Tier C — Intent (where this is going)

**C1. Related memories live near each other — but distinctly.** Collision is desired only as *late consolidation*: related, already-fading traces merging into a schema. Destructive merge-on-arrival is a bug. Exclusion converts this from aspiration to a well-posed goal: the write head still chooses *which free row* by content similarity, so related items can settle into neighboring slots; merging-by-fading becomes a future process over occupied slots (§9-G) rather than a failure of separation.

**C2. Content is measured against headroom, not against loss.** Losses plateaued for a dozen runs while the real question — how much of the reader's demonstrated ceiling the written state captures — was only answerable via the contrast decomposition. The figure of merit is `CONTENT_σ0 / HEADROOM_σ0`.

---

## 3. Architecture and math

### 3.1 State and geometry

- `W ∈ R^{K×d}`, K=32 slots, d=384. Rows live on the sphere of radius `cap_c = 1.0` (`cap_sphere`; `proj`/`tanh` alternatives).
- `W_init`: fixed random frame (`learn_winit=False`). Padding rows for short episodes reuse `W_init` slices (or random, `--rand_pad`).
- `wdev = mean‖W − W_init‖`: total written deviation (≈ 1.1 in p25).

### 3.2 Write path

Per item `z_t`, the writer runs `S_w = 3` substeps. Each computes a velocity `v = writer(W, s/S_w, z)` and applies the **bounded geodesic step** (`sphere_exp`):

```
u  = normalize(W)                       # per-row radial unit
v  = v − (v·u) u                        # tangent projection
n  = ‖v‖
θ  = θ_max · tanh(n / θ_max)            # angle gate, θ_max = tmax = theta_write/S_w
W′ = cap_c · ( cos θ · u + sin θ · v/n )
```

Properties: exact norm; identity at v=0; the tanh saturates, so arbitrarily large velocities still move each row by at most `tmax = 0.1667` rad per substep (`theta_write = 0.5` rad ≈ 28.6° total per item). The saturation is directly observable: `ggate = mean(1 − tanh²(n/tmax))` reaches 0.000 within ~150 steps of writes turning on, and `n/tmax` climbs to 60–85 by the end of training. **`ggate → 0` means the model pushes against the angle cap: velocity directions are used, magnitudes are clipped.** This is the evidence behind problem B.

The velocity has two branches per WriterBlock (2 blocks):

- **wh branch (item-addressed):** transposed attention — query = item `z`, keys = rows of `W`, values = item `z`, softmax over rows; injected into the selected row(s). The content path.
- **mlp branch (item-agnostic):** AdaLN + MLP of `W` and time only. Produces the episode-generic session transform, visible as `xep` 0.55–0.75 in p25.

Branches are normalized by mean row norm (`bnorm`); per-branch gates g1/g2/g3. Monitors: `bwh ≈ 1.00`, `bmlp ≈ 1.02–1.06` (both active; mlp slightly larger late).

### 3.3 Slot allocation — `attn` vs `excl` (the v0.2.1 change)

**`--alloc attn` (v0.1/v0.2):** the write head attends freely over all rows. Dynamics: select the row already closest to the item, write into it, making it closer — rich-get-richer positive feedback. Measured consequences (p23 allocation probe): ~2.8 of 32 rows used per episode; one attractor row best-matches ~18/20 items (a recency-weighted blend, cos ≈ 0.70 with the last item); `wsel ≈ 1.0` throughout (attention one-hot on the attractor); `xep ≈ 0.93–0.99` (episodes near-identical); write-head addressing accuracy on perfect slots 0.062 vs 0.031 chance. The storage loss *wants* this: reusing a warm row is locally cheaper than warming a cold one, and superposing m ≈ 2–3 items per row lands exactly on the observed 0.38–0.42 store plateau.

**`--alloc excl` (v0.2.1):** the episode loop owns an occupancy mask `occ ∈ {0,1}^{B×K}`:

```
occ ← 0
for each item t:
    free ← ¬occ
    logits ← scale · q(z_t)·k(W) ;  logits[¬free] ← −∞
    a ← softmax(logits)
    substep 0:  k* ← argmax a ;  lock ← onehot(k*)       # allocate among free rows
    substeps 1..S_w−1:  free ← lock                       # refine the locked row
    W ← sphere_exp(W, v(W, z_t, free), cap_c, tmax)
    occ |= lock                                           # mark slot used
```

Properties:

- Substep 0 chooses among **free** rows by learned content similarity; substeps 1..S_w−1 are locked to the chosen row, so the item's full 0.5-rad budget lands in one slot.
- `occ` is updated in place per episode, resets each episode, and applies **identically at train and eval**. No hyperparameter.
- Collision is unreachable: occupied rows are `−∞` in the allocation softmax. With T=20 ≤ K=32 the mask never runs out of free rows.
- Precedents: DNC usage/allocation gating (Graves et al. 2016); Slot Attention's competition over slots (Locatello et al. 2020).
- Allocation quality and retrieval correctness **decouple**: the reader retrieves by content over rows, so any injective assignment works provided each row holds its item. The writer no longer has to be clever about slots — only injective.

### 3.4 Read path (unchanged since patch 6)

```
x_0 = q + σ·ξ,  σ = 0.05
x_{s+1} = x_s + reader(x_s, t_s, q, W) / S_r,   S_r = 6
u = normalize(x_{S_r})
```

The reader queries W's rows with a projection of `(q, x)` (4-head cross-attention). Retrieval quality is `cos(u, z)`. The reader is trained partly on **teacher states** (`teacher_state`: item t placed exactly in row t; probability `p_teach` annealed 1.0 → 0.25), which is what makes HEADROOM measurable and keeps the reader's ceiling honest.

### 3.5 Condition barrier (F35)

```
G    = W Wᵀ ∈ R^{K×K}
cbar = −log det(G + ε I),   ε = 0.1
```

In singular values, `cbar = −Σᵢ log(σᵢ² + ε)`: it diverges as rows align and is minimized at orthonormal rows (`cbar_ortho = −K·log(1+ε)`). Used as a **hinge**:

```
L_cond = lam_cond · relu(cbar − cbar_ref),   cbar_ref = cbar(W_init)  (derived at startup)
```

Collapse is forbidden; orthonormality is *not* rewarded — rows remain free to organize beyond the reference. `--no_cond_hinge` restores the always-on barrier (p19 A/B: it re-pins W to the frame and suppresses content). Gate thresholds: `cbar_mid = ½(cbar_ortho + cbar_rank1) = 32.4` for K=32, ε=0.1; `rank1 = σ₁²/Σσᵢ²` with `rank1_mid = (rank1_ref+1)/2 ≈ 0.525`.

---

## 4. Objectives

| loss | form | flag (p25) | role |
|---|---|---|---|
| read | flow-matching MSE, weighted by surprise×delay | always on | trains reader+writer end-to-end |
| oracle | same error on oracle state (copies/single) | `--lam_or 0.25` | reader floor |
| scaffold | last-n items, annealed to 0 by ~4300 | `--lam_scaf 1.0` | early curriculum |
| store | `Σ_k a_k (1 − cos(W_post_k, z))` | `--lam_store 1.0` | direct fidelity, no reader in path, post-warm |
| id | hinge on `e_swap − e_own` vs margin `ρ_id·relu(e_free − e_or)` | `--lam_id 1.0 --rho_id 0.5` | identifiability |
| cond | `relu(cbar − cbar_ref)` | `--lam_cond 0.02` | collapse forbidden (hinge) |
| v-price | `(ang/tmax)²` or hinged variant | `--lam_v 0` (all p23–p25 runs) | write-magnitude price |
| rad | radial fraction of write velocity | `--lam_rad 0` | A/B'd in p21; null |
| teach | velocity-matching to inner-teacher displacement (F38) | `--lam_teach 0` here | stabilizer; unused in p25 |
| cap | `relu(‖W‖−1)²` | `--lam_cap 1e-3` | norm hygiene |

Item weights: surprise `s` → `b = eps + norm(s)`; delay kernel `ρ = eps + exp(−δ/τ_r)`; `w = clamp(b·ρ, w_max=5)`. Labels `full/unif/scram` feed the audit.

**Regime note:** `store` changed meaning in v0.2.1. Under `attn` its minimum was collision (superposition onto warm rows); under `excl` it is per-slot fidelity, angle-limited by `theta_write`. Similar plateau values (0.38–0.52) in the two regimes have different causes — do not read store across the boundary.

---

## 5. Training schedule

- 6000 steps (smoke: 3000); B=16; curriculum T grows 4→20 over the first 1000 steps.
- **Warm 1800 steps:** writer LR = 0 (reader-only); no store/cond/id prices.
- Writer LR ramps to 3e-4 over 200 post-warm steps (AdamW, group clipping).
- `p_teach` 1.0 → 0.25 over 1500 post-warm steps; scaffold anneals over 2500.
- Eval every 500 steps on held-out books (270 train / 30 eval; books ≡ 0 mod 10 held out).
- Gates fire at the **2nd post-warm eval (~step 2500)**; RANK FINAL after the last step.

---

## 6. Evaluation protocol

**Probes.** P=4 `(q, z)` pairs per item, margin ≥ 0.1; identity baseline cos(q,z) ≈ 0.787–0.797.

**Four readout states:** `mem` (written W), `abl` (W_init), `shuf` (another episode's W), `teach` (perfect slots).

**Paired contrasts (home-book-clustered bootstrap, 2000×):**

- **GENERIC** = mem − abl: "writing helps at all" (includes the shared session transform).
- **CONTENT** = mem − shuf: "the *right episode's* state helps" — episode-specific memory. **The target.**
- **HEADROOM** = teach − abl: what perfect organization yields through the current reader; the writer's ceiling.

**Figure of merit:** `CONTENT_σ0 / HEADROOM_σ0`, reported for sampled (σ=0.05) and deterministic (σ=0) readouts. σ=0 isolates state content from readout noise-robustness; the gap between them is problem A's measure.

**Gates (2nd post-warm eval):** RANK — `cbar_ema < 32.4` AND `rank1_ema < 0.525`; CONTENT — bootstrap CI lower > 0. RANK FINAL repeats at the end.

**Auxiliary:** gain-by-delay bins (recency); absent-probe gate (cos(u,q) ≥ 0.95 when the item is absent); attention probe on teacher states (target-row vs padding mass; uniform = 1/K = 0.031); audit `dF_b/dC_b/S_b` over delay-bin × margin-tercile cells.

**Warmup artifact to expect:** at eval@500 the reader shows a constant-input shortcut (padding attention 0.72–0.86, headroom ≈ 0, `WARNING: headroom ~ 0`); it resolves by ~1000–1500 as teacher-state training lands (target attention 0.62 → 0.96).

---

## 7. Findings and version history

### 7.1 v0.1 (≤ patch 18) — the collision diagnosis

Store plateau 0.375–0.42 invariant across every regularizer configuration; `wsel ≈ 1.0`; `xep ≈ 0.93–0.99`; CONTENT σ0 ≈ 0.003–0.010. The p23 allocation probe made the mechanism visible: ~2.8 of 32 rows used; one row best-matches ~18/20 items; write-head addressing on perfect slots ≈ 2× chance. Conclusion: **allocation, not price, was the binding constraint.**

### 7.2 v0.2 (patches 19–24) — constraints, prices, teacher; content still trapped

| run | change | CONTENT σ0 | HEADROOM σ0 | ratio | verdict |
|---|---|---|---|---|---|
| p19 | F35 hinged barrier | 0.0042 | 0.1230 | 3.4% | rank stable, content flat |
| p19_nohinge | A/B: always-on barrier | 0.0037 | 0.1269 | 2.9% | re-pins W (wdev ~0.55) |
| p19_st3 | store ×3 | 0.0041 | 0.1321 | 3.1% | pushing store under collision: null |
| p21_base (3000) | F36/F37 gates+refs | 0.0021 | 0.0941 | 2.2% | gates moved to eval grid |
| p21_rad05 | lam_rad 0.05 | 0.0043 | 0.1303 | 3.3% | radial fraction small; null |
| p21_rad20 | lam_rad 0.2 | 0.0041 | 0.1285 | 3.2% | null |
| p21_v0 | lam_v 0 | **0.0100** | 0.1367 | **7.3%** | best of era; removing the price helps, doesn't fix |
| p22_v0_long | 12000 steps | 0.0100 | 0.1367 | 7.3% | flat after ~6000: training doesn't fix allocation |
| p22_th15 | theta_write 1.5 | 0.0001 | 0.1179 | ~0% | rank1 oscillates 0.3→0.9, cbar→65, store worsens to 0.65–0.75; CONTENT gate FAIL |
| p22_th30 | theta_write 3.0 | −0.0001 | 0.1140 | ~0% | sustained rank1 0.6–0.75; CONTENT negative (sampled −0.0042); FAIL |
| p22_v0_teach | old teacher | 0.0035 | 0.1341 | 2.6% | teacher skips every step (wrong admission gate) |
| p23_v0_s1 | seed 1 | 0.0100 | 0.1367 | 7.3% | bistability appears |
| p23_v0_s2 | seed 2 | 0.0005 | 0.1376 | 0.4% | |
| p23_v0_s3 | seed 3 | 0.0034 | 0.1404 | 2.4% | |
| p23_teach | F38 teacher | 0.0041 | 0.1304 | 3.1% | fires (gain +0.085→+0.21, skip 0), stabilizes (raw 1.79 vs 8.06), content null |
| p23_v0_st3 | store ×3 under lam_v 0 | 0.0028 | 0.1304 | 2.1% | still null |

Reading across: everything in v0.2 stabilized rank (all RANK gates pass) and nothing moved CONTENT above ~7% of headroom. Prices and gates organize the state; they cannot create content. The F38 teacher improved the state *within* the collision basin — it had no way to point at an organization the writer couldn't reach. Bistability across seeds confirmed allocation was a lottery.

### 7.3 v0.2.1 (patch 25, p25) — exclusion unlocks content

Configuration: `--alloc excl --lam_v 0`, TEACH off, seeds 0–3 × 6000 steps + seed-0 smoke × 3000.

**Mechanics (all four seeds):**

- `nrows = 20.0` from the first writing step — every slot occupied, by construction.
- `rank1` 0.06–0.09 throughout; `cbar` within ±2 of its per-seed reference after one transient; every RANK gate and RANK FINAL passes. The transient: immediately after writes turn on (~steps 1850–2100) some seeds spike briefly (rank1 up to ~0.47, cbar to ~17) and self-heal within ~200 steps; the mask keeps the excursion recoverable.
- `xep` falls 1.0 → 0.55–0.75: episodes become distinct. Row cosine → 0.01–0.03.
- `idg` (identifiability gap) grows 0 → +0.16–0.22: under exclusion, `e_swap − e_own` finally separates — episodes become *identifiable*, which was impossible under collision (idg ≈ 0.01 throughout v0.2).
- `ggate → 0.000`, `n/tmax → 60–85`: the write gate saturates; per-slot fidelity is angle-cap-limited.
- `store` 0.38–0.52 (per-slot fidelity now, not the collision equilibrium); `wsel` 0.7–1.0; `walign` +0.2…+0.5; `radf` 0.1–0.2 (writes mostly tangential).

**Content dynamics (seed 0):** CONTENT σ0 climbs monotonically — 0.0335@2500 → 0.0365@3000 → 0.0486@3500 → 0.0617@4000 → 0.0639@4500 → 0.0657@5000 → 0.0753@5500 → 0.0889@6000. The smoke run (same seed, 3000 steps) matches bitwise through step 3000. **Content is still rising at the cutoff.**

**Gate timing:** 3/4 seeds pass the CONTENT gate at 2500; s1 fails it (CI lower −0.0021) and converges to the same band by 6000 (B4 in action).

**Recency:** gain-by-delay flattens in the recent bins — s0: (−0.032, −0.034, −0.002, −0.003); s1: (−0.043, −0.032, +0.005, +0.003); s3: (−0.063, −0.052, −0.003, −0.005). Recent items are now read at parity with the cue; older items degrade gently instead of being overwritten (v0.2 was uniformly −0.09 to −0.12).

### 7.4 What v0.2.1 did *not* fix

1. **Sampled absolute gain ≤ 0.** mem cos sampled 0.745–0.771 < identity 0.787, while σ=0 is 0.854–0.872. Read noise costs ~0.09–0.11 cos. The state carries the content; the readout is not robust to its own σ.
2. **~40–50% of headroom unclaimed.** teach − mem at σ0 ≈ 0.06–0.09. `ggate` saturation says the per-item angle budget (0.5 rad) is binding.
3. **GENERIC ≈ CONTENT** (σ0 0.069–0.087 vs 0.069–0.089). Much of the benefit is still "a written state beats none" — the mlp/session transform; `xep` 0.55–0.75 shows the episode-shared component remains large.

### 7.5 Mechanistic reading

Exclusion changed the feasible set, so the read/store/id losses could finally reward per-item fidelity instead of collision. With distinct rows: (a) each slot's cos with its item is independently optimizable; (b) the reader's content-addressing has discriminable keys; (c) the identifiability hinge acquires a nonzero gap to push against. Allocation quality and retrieval correctness decoupled — only injectivity was required. This is also why seed variance collapsed: the attractor that used to swallow runs into different basins is gone.

---

## 8. Current best configuration

```
--alloc excl --lam_v 0 --step_mode geodesic --theta_write 0.5
--lam_store 1.0 --lam_id 1.0 --lam_cond 0.02 (hinge, derived ref)
--warm_steps 1800 --steps 6000 --clip group
```

(`--lam_teach 0` by default; F38 remains available as a stabilizer. `--alloc attn` is bit-identical to patch 24 and retained as the A/B control.)

---

## 9. Open problems and next experiments (ranked; each falsifiable)

**A. Read-noise robustness — cheapest path to positive absolute gain.**
Close the σ=0 (0.854–0.872) vs sampled (0.745–0.771) gap. Tests in order of invasiveness: (1) eval-only `S_r` 6 → 12/18 — no retraining; predicts sampled cos rises toward σ0; (2) eval-only σ anneal; (3) retrain with a σ schedule. If (1) works, the reader's integration is simply under-resolved for noisy starts; no writer change needed.

**B. Per-slot fidelity under exclusion — the headroom play.**
`--alloc excl` with `theta_write ∈ {0.75, 1.0, 1.5}` (and/or `S_w ∈ {4, 6}`), RANK gate as guard. Prediction: CONTENT σ0 rises toward HEADROOM and store falls below 0.38 *without* rank1 leaving the gate — because the collapse channel (shared-slot overwrite) is structurally closed. This is a direct re-visit of p22's th15/th30 under the one changed assumption that mattered (A4's condition). If rank still collapses, the mlp branch is the culprit and gets gated next.

**C. Store weight under the new landscape.**
`--alloc excl --lam_store 3.0`. Null under collision (p19/p23); the store objective now measures per-slot fidelity, so its gradient points somewhere new. Prediction: modest CONTENT gain, mostly early-mid training; watch `ggate` and `walign`.

**D. Teacher under exclusion.**
`--alloc excl --lam_teach 1.0`. F38 was a stabilizer without a target; exclusion gives it one (distinct, faithful slots). Prediction: faster content maturation (the 2500→6000 ramp shortens) and possible headroom closure on recent-delay bins.

**E. Shrink generic-vs-content.**
Reweight store/read by surprise `b`, or price the mlp branch's episode-shared output (`xep` still 0.55–0.75). Prediction: GENERIC σ0 drops while CONTENT holds → ratio rises above ~0.7.

**F. Longer training.**
Content is monotone-rising at 6000. Run 10–12k steps on one seed before committing compute to B–E.

**G. Similarity-graded consolidation (intent C1 becomes testable).**
With distinct slots guaranteed: (1) probe whether free-row choice places related (within-book) items into rows with similar keys; (2) add slow activity-dependent decay of unaccessed occupied rows and measure whether related content merges *gracefully* (interference proportional to similarity) rather than catastrophically. Prediction if consolidation is similarity-graded: forgetting rate at fixed delay increases with successor-similarity; if it is pure overwrite, it depends only on lag. This is the v0.3 direction.

Sequencing: F (cheap) → A(1) (no retrain) → B (the main event) → C/D/E in parallel; G after B settles.

---

## 10. Reproducibility

```bash
cd ~/CFMMEM && micromamba activate lewm

# v0.2.1 headline (p25): exclusion, 4 seeds + smoke
for s in 0 1 2 3; do
  python cfmmem.py --cache gut_minilm.pt --steps 6000 --lam_v 0 --alloc excl --seed $s \
      --save ck_p25_excl_s$s.pt --save_all
done
python cfmmem.py --cache gut_minilm.pt --steps 3000 --lam_v 0 --alloc excl \
    --save ck_p25_excl_smoke.pt

# controls already on disk: ck_p21_v0 (seed 0), ck_p23_v0_s{1,2,3} (--alloc attn)

# next (proposed): B — fidelity under the exclusion guard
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

`disp` per-item write displacement · `raw` pre-gate velocity norm · `bite` (raw−tmax)⁺ · `hit` clipped fraction · `n/tmax` 50/90 pct of gated angle · `ggate` 1−tanh² gate headroom · `gW` ‖∇_W L‖ · `xep` inter-episode state similarity · `row` mean off-diag row cosine · `rank1` top singular-energy fraction · `cbar` −log det(G+εI) · `wdev` ‖W−W_init‖ · `lstd` gate-param spread · `wh` write-head proj norm · `zdep` velocity change under Z-roll (item dependence) · `wsel` max attention mass · `nrows` occupied slots (excl) · `rdy` reader readiness (teach vs init error gap) · `radf` radial write fraction · `bwh`/`bmlp` branch norms · `walign` magnitude-weighted cos(net write, z) · `idg` identifiability gap e_swap−e_own · `s_ema` surprise normalizer.

**Patch lineage:** 19 F35 hinged barrier → 20 F36 gates on eval grid, velocity hinge price → 21 F37 derived rank reference, lam_rad → 22 A/B suite (long / th15 / th30 / old teach) → 23 F38 normalized-geodesic inner teacher, seed sweep, allocation probe → 24 F39 design memo ("teach the target structure"; not implemented) → **25 F40 slot exclusion (this release)**.

---

*The single sentence of this release: collision was never a tuning problem — it was the objective's easiest answer; delete it from the feasible set and content appears.*