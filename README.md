# CFMMEM — Spec & Research Log

**Version v1.1.0 · closing release · 2026-12-13**

**Status: closed research line, superseded by the successor, retained as the engineered floor and evaluation apparatus (v1.1.0, feature-frozen; repro fixes only). Banded headline numbers, open-problem dispositions and the closing paragraph are in §13; where §0.3/§9/§10 disagree with §13, §13 governs.**

**Status.** The write side is solved by a **zero-parameter geometric heuristic**. The read side is solved by **conditional flow matching plus a short correntropy post-training**. Adversarial refinement was implemented, calibrated by gradient norm, and **rejected with evidence**. Importance-shaped persistence is achieved by **capacity pressure (eviction)**, not by write-fidelity shaping, and is causally attributed against an LRU control. Two configurations are banded across four seeds.

---

## 0. Three questions

### 0.1 What is the problem to solve?

Build an **episodic memory of fixed size** that a model can write to and read from while processing a stream, satisfying three requirements simultaneously:

1. **Injective storage.** A stream of item embeddings `z_1 … z_T` must be compressed into a fixed state `W ∈ R^{K×d}` (K=32 slots, d=384) with one item per slot — not superposed, not collapsed.
2. **Content-addressed retrieval.** Given a degraded cue `q` (cos(q,z) ≈ 0.79), recover the *right* item, and recover it better than the cue alone.
3. **Importance-graded persistence.** Recent and surprising items should be retrieved precisely and consistently; older, less surprising items may degrade to something vaguer. Not a weighted *sum* that lets one compensate for the other — a **profile**: high mean and low variance at high importance, lower mean and higher variance at low importance.

Two obstacles made this hard:

- **The chicken-and-egg problem.** To learn *where* to put a memory you need retrieval gradients; to get retrieval gradients you need memories already placed sensibly. In v0.1–v0.2 this loop collapsed into slot collision: the writer piled items onto one "warm" row because that was the storage objective's global minimum.
- **The read-noise illusion.** The reader appeared fragile under noise. It was not: the noise scale was mis-specified relative to the dimension (§2.5).

### 0.2 What is the way of solving it?

**Import the geometry; learn only the retrieval.**

| component | mechanism | learnable? |
|---|---|---|
| slot allocation | `argmax` cosine similarity to a fixed random frame (frozen MiniLM metric) | **no** |
| write | bounded geodesic rotation of the chosen row toward the item, full angular budget | **no** |
| read | conditional flow-matching velocity field, cross-attending to memory rows | **yes** |
| persistence | surprise-scaled exponential strength + eviction of the weakest slot when full | **no** |
| refinement | 3k-step post-training: flow-matching anchor + teacher distillation + correntropy | **yes** |

The heuristic writer is a **floor**, not a loss term. Because it contains no parameters, a `heur` run trains the reader only — on non-degenerate states from step 0. That breaks the chicken-and-egg by construction rather than by optimization.

The importance profile is produced by **making low-importance items genuinely absent** (eviction), not by writing them weakly. A strong reader with an informative cue backfills a weak write; it cannot backfill a missing item.

### 0.3 What is the current status?

All numbers below are on the **fixed evaluation set** (F43): 410 probes for T=20, 397 for T=40, margin ≥ 0.1. Pre-F43 numbers (§8.1) used training-history-dependent probe sets and are **not** paired with these.

**Model A — absolute retrieval** (T=20, K=32, identity cos(q,z) = 0.795)

| configuration | steps | mem σ0 | mem sampled | gain | CONTENT σ0 | ratio | absent σ0 | n |
|---|---|---|---|---|---|---|---|---|
| floor θ1.0, tilted t (pre-`p_uniform` flag) | 12k | 0.963 | 0.877 | +0.082 | 0.186 (SD 0.010) | 1.08 | 0.917 | **4** |
| floor θ1.0, **uniform t** | 12k | 0.968 | 0.922 | +0.128 | 0.191 (SD 0.013) | 1.06 | 0.914 | **4** |
| **+ banded correntropy (recommended)** | 12k+1.5k | **0.975** | **0.943** | **+0.148** (SD 0.007) | **0.198** (SD 0.009) | 1.09 | 0.907 | **4** |
| graded θ̄0.85 + flat correntropy (**single-seed best, not banded**) | 36k+3k | 0.980 | 0.966 | +0.171 | 0.1989 | 1.07 | 0.946 | 1 |

Teacher (perfect slots) σ0 = 0.985 → Model A is **0.005 from the ceiling**. Gain over the *actual noised read start* is **+0.399**.

**Model B — importance-shaped persistence** (T=40, K=32, identity 0.797)

| configuration | steps | mem σ0 | gain | CONTENT σ0 | ratio | absent σ0 | dF_b | n |
|---|---|---|---|---|---|---|---|---|
| floor θ1.0, novelty, τ₀120 | 12k | 0.871 | +0.028 | 0.0731 ± 0.0002 | 0.86 | 0.982 | +0.090 | **4** |
| **+ flat correntropy** | 12k+3k | **0.916** | **+0.100 ± 0.002** | **0.1237 ± 0.001** | **1.04** | **0.956** | **+0.120** | **4** |
| same, τ-aligned oracle scoring | eval-only | 0.916 | +0.101 | 0.1236 | **0.990** (SD 0.014; t95 [0.968, 1.012]) | 0.957 | +0.119 | **4** |

Against the τ-aligned offline importance oracle (which sees the whole episode and ranks by the scoring formula `w`), CONTENT/HEADROOM is **0.990** (n=4, SD 0.014, 95% t-interval [0.968, 1.012] — it includes 1.0). The ratio is a CONTENT/HEADROOM quotient, not a bounded fraction of an optimum (it exceeds 1 in the T≤K runs). Rows above use the default teacher; the oracle-scored row uses `--tau_r 120 --teacher_sel importance`, so dF_b differs in the third decimal (+0.119 vs +0.120).

Three facts summarize the release:

1. A **zero-parameter writer beats every learned writer** at equal budget, with ~10× lower seed variance (CONTENT SD 0.003 vs 0.036, no collapses).
2. The largest reader-side win was **decoupling importance from the timestep distribution**: sampled-read gain +0.082 → +0.128 at 12k (n=4 vs 4, Welch 95% CI of the difference [+0.028, +0.063], p = 0.001). CONTENT σ0 does not change (+0.004, CI [−0.016, +0.024]) and absent-sampled falls (−0.025).
3. The importance profile is a **capacity** phenomenon. Graded write fidelity is erased by a strong reader; eviction is not.

---

## 1. The problem, precisely

**Given:** a stream of unit-norm embeddings `z_1 … z_T ∈ S^{d−1}` (d=384, MiniLM), and for each item a set of cues `q` with `cos(q,z) ≈ 0.79` (a related but degraded passage embedding).

**Produce:** a state `W ∈ R^{K×d}`, K=32, updated causally (item t may only depend on items ≤ t), with rows on the sphere of radius `cap_c = 1`.

**Read:** given `(q, W)`, output `u` maximizing `cos(u, z)` for the item the cue refers to. If the item is not resident, output `u ≈ q` (do not hallucinate).

**Why fixed size?** Unbounded attention over history is O(T) memory and O(T²) compute; a vector database offloads the problem rather than solving it. The constraint `K ≪ T` forces the system to decide *what to forget*, which is where the importance semantics live.

**Three failure modes to avoid:**
- **Collision:** multiple items superposed on one row → retrieval returns a blend.
- **Frame collapse:** `W ≈ W_init` for every episode → the state carries no episode-specific content.
- **Cue dominance:** the reader ignores `W` and returns the cue → memory is decorative.

The evaluation (§6) is designed to distinguish all three from genuine memory use.

---

## 2. Math preliminaries (self-contained)

### 2.1 Conditional flow matching

A flow-matching model learns a time-dependent velocity field `v_θ(x,t)` whose ODE `dx/dt = v_θ(x,t)` transports a base distribution `p_0` to a data distribution `p_1`.

Direct regression on the marginal field is intractable. **Conditional** flow matching fixes this: pick a path between paired endpoints. With linear interpolation,

$$x_t = (1-t)\,x_0 + t\,x_1, \qquad \frac{dx_t}{dt} = x_1 - x_0$$

and the loss is

$$L_{\text{CFM}} = \mathbb{E}_{t,\,x_0,\,x_1}\big\|v_\theta(x_t,t) - (x_1-x_0)\big\|^2 .$$

Minimizing this conditional objective has the same gradient as the intractable marginal one, so the learned field transports `p_0 → p_1`. Sampling uses Euler steps:

$$x_{s+1} = x_s + \frac{1}{S}v_\theta\!\left(x_s, \tfrac{s}{S}\right), \quad s = 0 … S-1 .$$

**In CFMMEM:** `x_0 = q + σξ` (noisy cue), `x_1 = z` (target), and the field is *conditioned on memory*: `v_θ = reader(x_t, t, q, W)`. The reader is therefore a **conditional denoising flow**: it moves the cue toward the target using the memory as evidence.

**Consequence of discrete training:** the field is trained as an S-step map, not a resolution-consistent ODE. Increasing S at evaluation is *not* free accuracy — measured to hurt (§8.2).

### 2.2 Sphere geometry

Rows live on `‖W_k‖ = c`. Write `u = W_k/‖W_k‖`.

**Tangent projection** (remove the radial component):
$$P_u(v) = v - (v\cdot u)\,u$$

**Exponential map** — a geodesic step of angle θ along a unit tangent `d̂`:
$$\exp_u(\theta\hat d) = c\big(\cos\theta\; u + \sin\theta\; \hat d\big)$$

**Bounded, saturating step.** Given raw velocity `v`, let `v_t = P_u(v)`, `n = ‖v_t‖`:
$$\theta = \theta_{\max}\tanh\!\left(\frac{n}{\theta_{\max}}\right), \qquad W' = c\left(\cos\theta\,u + \sin\theta\,\frac{v_t}{n}\right)$$

Properties: norm exact; identity at `v=0`; `θ < θ_max` always; monotone in `n`. **Arbitrarily large velocity cannot move a row more than `θ_max` per substep.** With `S_w` substeps the per-item budget is `theta_write = S_w · tmax`.

**Geodesic distance** between unit rows is `arccos(cosine)`. "Similar memories nearby" therefore means small angular distance — which is why locality is placed in the *assignment map*, not by pulling rows parallel (§3.3).

**Interpolation (slerp)** for forgetting: rotate a fraction `φ` toward a target direction, `φ = 1 − e^{−Δt/τ}`, itself bounded by `decay_cap`.

### 2.3 Content-addressed read

The reader forms a query from `(q, x)` and cross-attends over memory rows:

$$\text{qry} = W_q[\,\mathrm{LN}(q)\,\|\,\mathrm{LN}(x)\,], \quad \text{ctx} = \mathrm{Attn}(\text{qry},\ \mathrm{LN}(W),\ \mathrm{LN}(W))$$
$$v = \mathrm{MLP}\big(\mathrm{AdaLN}([\,x\sqrt d\ \|\ q\sqrt d\ \|\ \text{ctx}\,],\ t)\big)$$

Retrieval is by content, so **any injective assignment works** provided each row holds its item. Allocation quality and retrieval correctness are decoupled.

### 2.4 Log-det conditioning barrier

Let `G = W Wᵀ` with singular values `σ_i` of `W`:

$$\mathrm{cbar} = -\log\det(G+\varepsilon I) = -\sum_i \log(\sigma_i^2+\varepsilon)$$

Minimized at orthonormal rows (`−K log(1+ε)`), diverging as rows align. Used as a **hinge**:

$$L_{\text{cond}} = \lambda\,\mathrm{relu}\big(\mathrm{cbar} - \mathrm{cbar}_{\text{ref}}\big), \qquad \mathrm{cbar}_{\text{ref}} = \mathrm{cbar}(W_{\text{init}})$$

Collapse is forbidden; orthonormality is **not** rewarded. An always-on penalty pinned `W` to the frame and suppressed content (v0.2 finding).

### 2.5 Read-noise geometry — why σ is not small

`x_0 = q + σξ` with `ξ ~ N(0,I_d)` and `‖q‖=1`:

$$\mathbb{E}\|x_0\|^2 = 1 + \sigma^2 d, \qquad \cos(x_0,z) \approx \frac{\cos(q,z)}{\sqrt{1+\sigma^2 d}}$$

At d=384, σ=0.05: `σ√d = 0.98` — **the noise vector is as large as the signal**. `‖x_0‖ = 1.400`, so `cos(x_0,z) ≈ 0.787/1.4 = 0.562` (measured 0.568). The equivalent angular perturbation is `atan(σ√d) ≈ 0.775 rad ≈ 44°`.

| σ | ‖x₀‖ | cos(x₀,z) predicted | observed final (6k reader) | gain over **start** |
|---|---|---|---|---|
| 0 | 1.000 | 0.787 | 0.944 | +0.157 |
| 0.01 | 1.019 | 0.772 | 0.941 | +0.169 |
| 0.02 | 1.074 | 0.733 | 0.932 | +0.199 |
| 0.03 | 1.160 | 0.678 | 0.912 | +0.234 |
| 0.04 | 1.271 | 0.619 | 0.864 | **+0.245** |
| 0.05 | **1.400** | **0.562** | 0.751 | +0.189 |

The apparent "noise cliff" is the **start** collapsing, not the reader amplifying noise. Gain-over-start peaks at σ≈0.04. Independently confirmed by cue-noise: `sigma_cue=0.05` predicted 0.562, observed 0.572.

### 2.6 Correntropy (redescending robust loss)

Gaussian kernel on the retrieval error `e = 1 − cos(u,z)`:

$$\kappa_h(e) = \exp\!\left(-\frac{e^2}{2h^2}\right), \qquad L_{\text{cor}} = 1 - \kappa_h(e)$$

Influence function:
$$\psi(e) = \frac{dL}{de} = \frac{e}{h^2}\exp\!\left(-\frac{e^2}{2h^2}\right) \;\xrightarrow[|e|\to\infty]{}\; 0$$

Small errors behave like MSE (`ψ ≈ e/h²`); **large errors contribute almost no gradient**. This is the maximum-correntropy criterion, a redescending M-estimator. It tolerates a badly-wrong low-importance memory instead of letting it dominate the objective.

Bandwidth controls the precision demand: `h_i = h_0/(ε + a_i)` is narrow for important items (near-exact required), wide for unimportant (vagueness tolerated). Redescending estimators need a good initialization — supplied by stage 1. `--cor_flat` uses a single `h_0`.

### 2.7 Hinge GAN with projection discriminator and R1

$$L_D = \mathbb{E}\big[\mathrm{relu}(1-D(z,q))\big] + \mathbb{E}\big[\mathrm{relu}(1+D(u,q))\big] + \tfrac{\gamma}{2}\,\mathbb{E}\|\nabla_z D(z,q)\|^2$$
$$L_G^{\text{adv}} = -\mathbb{E}\big[D(u,q)\big]$$

Projection form: `D(u,q) = head(f(u)) + ⟨f(u), proj(q)⟩/√h`.

**Identity used for diagnosis.** When both hinge terms are active,

$$L_D = 2 + \big(D(u)-D(z)\big) + \tfrac{\gamma}{2}R_1$$

So `L_D = 2.000` means **D(u) ≈ D(z)** — failure to separate — *not* `D ≡ 0`. This distinction mattered (§8.3).

### 2.8 Importance, surprise, and the two time constants

**Surprise** (reader-independent, causal):
$$s_i = 1 - \max_{j<i}\cos(z_i,z_j)$$

**Loss weight** (scoring / training emphasis):
$$w_i = (\varepsilon+s_i)\big(\varepsilon + e^{-\delta_i/\tau_r}\big), \quad \delta_i = T-1-i, \quad \text{clamp } w_{\max}=5$$

**Retention strength** (eviction policy):
$$\text{strength}_i = (1+s_i)\,e^{-\text{age}_i/\tau_i}, \qquad \tau_i = \tau_0(1+\text{decay\_s}\cdot s_i)$$

*(As implemented, the `s_i` inside `strength` and `τ_i` is the normalized, ε-shifted surprise `b_i = ε + s_i/s_ema`, where `s_ema` is a running mean stored in the checkpoint buffer; the eviction policy is therefore "zero-parameter" only given that frozen statistic. `--strength_s 0` alone is NOT pure LRU: `τ_i` still depends on surprise unless `--decay_s 0` too. The release's `--evict_policy lru` evicts the oldest write and is pure recency.)*

These are **different objectives when τ_r ≠ τ₀**. At δ=39: `e^{−39/10} = 0.020` vs `e^{−39/120} = 0.72`. With defaults the *scorer* is recency-dominated and the *policy* is surprise-dominated. Any oracle built from `w` must have `τ_r` aligned to `τ₀` before `mem − oracle` reads as a policy gap.

---

## 3. Architecture

### 3.1 State

`W ∈ R^{K×d}`, rows on the sphere. `W_init` is a fixed random frame (`learn_winit=False`) and doubles as the **anchor codebook**. Monitor `wdev = mean‖W − W_init‖`.

### 3.2 Write path — the heuristic velocity

Per item, `S_w = 3` substeps of the bounded step (§2.2). The velocity is parameter-free:

$$\hat z = \frac{z}{\|z\|},\quad d = \hat z - (\hat z\cdot u)u,\quad \hat d = \frac{d}{\|d\|},\quad v = 8\,t_{\max}\,\hat d \cdot \mathbb{1}[\text{locked row}]$$

Since `tanh(8) ≈ 0.999998`, each substep takes essentially the full `t_max`, so the item receives the whole `theta_write` budget rotating toward itself. `v` contains **no writer parameters**, so writer gradients are identically zero: a `heur` run trains the reader only.

Logged `n/tmax ≈ 8` and `ggate ≈ 0` in these runs is **by design** (gate-saturating write), not pathology.

**Achievable fidelity.** Anchor allocation starts at angle `α_0 = arccos(cos(z, anchor))`. For m free anchors in d dimensions, the expected maximum of m random cosines is `E[max cos] ≈ 0.10` for m≈22, d=384 (simulated, 2×10⁴ draws: 0.097), so `α_0 ≈ 1.47` rad. (The asymptotic bound `√(2 ln m)/√d` gives 0.127 here — it is loose at small m and should not be quoted as the estimate.) After rotating θ toward z:

$$\cos(W_k,z) = \cos(\alpha_0 - \theta)$$

| θ | predicted | simulated E[cos] |
|---|---|---|
| 0.5 | 0.565 | 0.562 |
| 1.0 | 0.891 | 0.890 |
| 1.5 | 0.9996 | — |

Greedy free-anchor choice maximizes fidelity per radian: starting closer means less rotation needed. Note `cos(α_0−θ)` is **concave in θ**, so spreading θ around a mean *loses* mean fidelity (Jensen) — angle-neutral is not fidelity-neutral (§8.4).

### 3.3 Allocation

| mode | rule |
|---|---|
| `attn` | free attention over all rows (v0.1/v0.2 control; collision reachable) |
| `excl` | occupancy mask `occ`; substep 0 attends over `~occ`, locks argmax, substeps 1..S_w−1 locked |
| **`anchor`** | `k* = argmax_{k free} cos(z, W_init[k])` — frozen metric, zero parameters |

**Why exclusion was necessary.** The storage loss `L_store = Σ_k a_k(1 − cos(W_k,z))` with free softmax attention `a` is minimized by reusing the row already closest to z (it is "warm"). Superposing m items on one row yields `cos ≈ 1/√m` to each; the measured plateau 0.38–0.42 matches `1 − 1/√2.6`. **Collision was the objective's global minimum, not a capacity limit.** No weight tuning moved it; making it infeasible did.

**Locality.** Anchor allocation places similar items in similar slot *neighborhoods across episodes* — locality in the assignment map. Pulling rows parallel in row-space would fight the log-det hinge, so it is deliberately not done.

### 3.4 Read path

`x_0 = q + σξ`; `S_r = 6` Euler steps; `u = normalize(x_{S_r})`. Noise geometry in §2.5. `--x0_mode {ambient,unit,geodesic}` exists; **ambient wins** — angle-matched geodesic gave 0.889 vs ambient 0.939, so the off-sphere radial degree of freedom is useful signal.

### 3.5 Eviction (T > K)

Active when `tau0 > 0`. Per-slot bookkeeping:

```
on write:   slot_s[k] = s_i ;  strength[k] = 1 + s_i
each item:  τ_i = tau0·(1 + decay_s·slot_s_i)
            strength_i ← strength_i · exp(−Δt/τ_i)
            W_i ← slerp(W_i, anchor_i, 1 − e^{−Δt/τ_i})   bounded by decay_cap
when full:  evict argmin strength
```

Forgetting drifts toward the frame, which is well-conditioned by construction, so the barrier is not fought. Logged `res = K/T` (residency) and `nrows = K`.

### 3.6 Post-training stage

Initialized from a converged reader; teacher = frozen copy of it.

$$L = \lambda_{fm}L_{\text{CFM}} + \lambda_{dist}\big(1-\cos(u,u_{\text{teach}})\big) + \lambda_{cor}L_{\text{cor}} + \lambda_{adv}L_G^{\text{adv}}$$

The flow-matching term is a **faithfulness anchor**; the distillation term ties the student to the floor; correntropy shapes precision. **`λ_adv = 0` is the default** (§8.3).

---

## 4. Objectives (stage 1)

| loss | form | role |
|---|---|---|
| read | CFM MSE, weighted by `w`, **t uniform** | trains reader end-to-end |
| oracle | same error on oracle state | reader floor |
| scaffold | last-n items, annealed | early curriculum |
| store | `Σ_k a_k(1 − cos(W_post_k,z))` | per-slot fidelity (no writer params in `heur`) |
| id | hinge on `e_swap − e_own` | identifiability |
| cond | `relu(cbar − cbar_ref)` | collapse forbidden |
| cap | `relu(‖W‖−1)²` | norm hygiene |

**The timestep distribution is not an importance knob.** With `t ~ Beta(1+κw, 1)`, `P(t<0.2) = 0.2^{1+κw}`:

| w | P(t<0.2 \| tilt) | overall (p_uniform 0.2) |
|---|---|---|
| 0.1 | 0.145 | **0.156** |
| 1.0 | 0.008 | 0.046 |
| 5.0 | 2×10⁻⁸ | **0.040** |

The most important items received **4× less early-t training** — and `t≈0` is where the reader decides whether to consult memory. Symptom: padding attention 0.196 at t=.15 vs ~0.000 at t=.85. Fix: `--p_uniform 1.0`. Importance weights the **loss**; uniform sampling covers the **field**.

---

## 5. Training schedule

**Stage 1 (reader).** 12k steps, B=16, curriculum T: 4→T over 1000 steps. Warm 1800 (writer LR 0; irrelevant in `heur`). `p_teach` 1.0→0.25 over 1500 post-warm. `--p_uniform 1.0`. Eval every 500 with `--fixed_eval`.

**Stage 2 (post-training).** 3k steps, lr 1e-5, `--lam_cor 0.5 --cor_flat --lam_adv 0`. Bandwidth annealed wide→target over 1000 steps. Save-best on a fixed, margin-filtered CRN eval.

**Diminishing returns measured:** T>K base→3k = **+0.077**; 3k→8k = **+0.005**. Stop at 3k.

---

## 6. Evaluation protocol

**Probes.** P=4 per item, margin ≥ 0.1. **`--fixed_eval` (F43)** resets the eval generators and forks global RNG per eval → identical probes at every eval and every run, independent of training history. Verified: steps-0 vs steps-500 reports bit-identical except training EMAs.

**Four read states.** `mem` (written W), `abl` (W_init), `shuf` (another episode's W), `teach` (perfect slots). Optional fifth: `heur` (the floor, RNG-forked).

**Interval conventions.** A bare `±` over seeds is the sample SD (ddof=1); a 95% interval over n=4 seeds is ±3.18·SD/√n = ±1.59·SD and is labelled `t95`. Bootstrap CIs on a single run are over the 30 fixed eval books and are conditional on them; they do not measure seed variance. `band.py` generates the banded tables from logs.

**Paired contrasts**, home-book-clustered bootstrap 2000×, common random numbers so states share noise draws:

$$\text{GENERIC} = \cos_{\text{mem}}-\cos_{\text{abl}},\quad \text{CONTENT} = \cos_{\text{mem}}-\cos_{\text{shuf}},\quad \text{HEADROOM} = \cos_{\text{teach}}-\cos_{\text{abl}}$$

`ratio = CONTENT / HEADROOM`. GENERIC asks "does writing help at all"; CONTENT asks "does the *right episode's* state help"; HEADROOM is the writer's ceiling through the current reader.

**Teacher selection at T>K (F45).** `recent` keeps the last K — a *policy*. `importance` keeps top-K by `w` — an *oracle*. Align `--tau_r` to `--tau0` first (§2.8).

**Importance profile.** Quintiles of `w`; per bin: mean cos, **raw std**, frac>0.9, **gap vs teach (mean/std)**, correntropy κ(h=0.1). The gap-std column is the **difficulty-controlled** precision measure: raw std confounds importance with intrinsic difficulty.

**Read-start accounting.** `cos(x_0,z)` and `gain over START` logged every eval.

**Audit.** Within delay-bin × margin-tercile cells, `dF_b` (fidelity-by-surprise slope) and `dC_b` (content-by-surprise slope); `S_b = dF_b − dC_b`. Goal: `dF_b > 0` **and** `dC_b ≥ 0` (Model B passes with `dC_b ≈ +0.035`: high-surprise items gain content as well as fidelity). `S_b > 0` driven by `dC_b < 0` is a failure.

**Gates.** RANK (`cbar_ema`, `rank1_ema`) at 2nd post-warm eval and FINAL; CONTENT CI lower > 0; absent `cos(u,q) ≥ 0.95`.

---

## 7. Design principles

### Tier A — negative constraints (earned by failure)

**A1. Constraints, not losses, for structure.** Structural properties go into the feasible set — hinge, mask — never into gradient competition.
**A2. Allocation is a constraint, not a loss.** Double-booking is forbidden, not penalized.
**A3. Delete degenerate minima; don't out-train them.** Collision was the storage objective's global minimum.
**A4. Under collision, magnitude is the wrong lever.** Conditional: re-grabbed under exclusion.
**A5. Importance must not gate the timestep distribution.** (§4.)
**A6. An adversarial objective satisfiable in the metric's null space is not a refinement.** (§8.3.)
**A7. Ambient read noise is not small unless scaled by √d.** (§2.5.)
**A8. Evaluation probes must not depend on training history.** Unseeded global `random` shifted the eval set with step count (410/391/378/408 probes; identity 0.795/0.790/0.787/0.797), seed-independently. Gate margins of 0.005 were smaller than the 0.016 eval-set variation.
**A9. A ceiling must be an oracle for the objective the policy optimizes.** (§2.8, §8.5.)
**A10. Write-fidelity grading is undone by a strong reader when the cue is informative.** At T≤K a row stored at cos≈0.57 reads at **0.970**. (§8.4.)

### Tier B — craft

**B1.** Derived references, no magic numbers (`cbar_ref`, `rank1_mid`, `cbar_mid` from the actual frame).
**B2.** The reader is the lever; the writer is structure. *(Inverted from v0.2.)*
**B3.** Diagnose before prescribing — every productive change followed a probe.
**B4.** Every claim ships with a CI and a falsifiable prediction, **scored afterwards including failures** (§8.6).
**B5.** Calibrate adversarial weight by **gradient-norm ratio**, not by fiat.
**B6.** Report gain against the actual noised start.
**B7.** Difficulty-controlled variance is the profile metric.
**B8.** Device consistency: CPU and CUDA use different RNG streams. σ0 columns identical; sampled shifts ~0.002. Never mix sampled columns across devices.

### Tier C — intent (resolved)

**C1. Related memories near each other, but distinctly.** Achieved via anchor allocation (locality in the assignment map). Merging-by-fading was replaced by eviction.
**C2. Content measured against headroom, not loss.** Extended: at ceiling, contrasts compress because the reader improves on *wrong* states too. Report absolute gain and gain-over-start alongside.
**C3. Importance-shaped persistence.** Achieved under T>K and replicated over 4 seeds. The LRU control of §8.5 is a single trained pair (paired CI is over eval books, not seeds) until the eval-time `--evict_policy lru` arm is banded over the 4 Model B checkpoints.

---

## 8. Findings

### 8.1 The bootstrap — pre-F43 eval sets (378 probes, identity 0.787)

| writer (6000 steps) | mem σ0 | CONTENT σ0 | ratio | seed SD |
|---|---|---|---|---|
| learned `excl` θ0.5 (v0.2.1) | 0.872 | 0.0889 | 61% | 0.008 |
| learned `excl` θ1.5, 4 seeds | 0.838–0.911 | 0.058–0.134 (mean 0.111) | 44–90% | **0.036**, 1 gate FAIL |
| **`anchor+heur` θ1.0, 4 seeds** | 0.941–0.943 | **0.176–0.183 (mean 0.179)** | 108–116% | **0.003** |
| `anchor+heur` θ1.5 | 0.952 | 0.1873 | 117% | n=1 |

`mem − heur = 0.0000` exactly in floor runs (audit integrity). Floor CONTENT positive by eval@1000. **The chicken-and-egg is broken by importing geometry rather than learning it.**

**Residual handoff** (`v = v_heur + α·v_learn`): helps at θ0.5 (0.143 vs floor 0.111), neutral at θ1.0 (0.169 < floor band), **hurts at θ1.5** (mem−heur −0.0177, CI<0). The value of learning scales as 1/budget. It also cures the θ1.5 onset lottery (α≈0 at write-onset).

**Regression:** the 3000-step `excl` smoke run reproduced v0.2.1 bitwise (CONTENT 0.0365), confirming default-off is bit-identical.

### 8.2 The reader — post-F43 (410 probes)

| change | gain | CONTENT σ0 | pad@t=.15 |
|---|---|---|---|
| tilted t, 12k | +0.091 | 0.1887 | 0.196 |
| **uniform t, 12k** | **+0.144** | 0.2075 | **0.080** |
| tilted t, 24k | +0.116 | 0.1956 | 0.167 |
| uniform t + banded correntropy | +0.159 | 0.2110 | 0.076 |
| graded θ̄0.85 36k + **flat** correntropy | **+0.171** | 0.1989 | 0.072 |

**12k with uniform t beats 24k with tilted t on every retrieval axis.** Post-training is the most compute-efficient lever: +0.030 for 1.25k steps vs +0.025 for 12k extra steps.

**Reader resolution falsified.** Eval-only `S_r` 6→12→18 lowered sampled cos (0.770→0.750→0.741) with σ0 flat (0.877→0.878). The reader is a trained 6-step map (§2.1).

**`w_abs` frontier (retired).** ~1:1 trade, no knee: content −0.033 for absent +0.035 across 4 seeds; the sampled absent gate is unreachable by weight. Superseded by capacity pressure.

### 8.3 Adversarial flow-matching — implemented, calibrated, rejected

Diagnostics using the identity of §2.7:

| R1 γ | ‖dD/du‖ | D(z) | D(u) |
|---|---|---|---|
| 1.0 | 0.149 | −0.013 | −0.013 |
| 0.01 | **9.40** | −0.233 | −0.253 |

D is input-sensitive but **uninformative**: `u` is already cos 0.94 to `z`, so the two distributions nearly coincide and the discrimination task is degenerate.

**Calibration.** At λ_adv=0.05: `gnorm fm 1.380, adv 1.633e-2` → share **1.18%**. Calibrated λ = **0.4225** for a 10% share.

| step | student ctrl | student adv | D gap ctrl | D gap adv | ‖dD/du‖ ctrl | adv |
|---|---|---|---|---|---|---|
| 250 | 0.9470 | 0.9469 | 0.020 | 0.005 | 11.4 | 5.91 |
| 750 | 0.9517 | 0.9518 | 0.031 | 0.004 | 12.4 | 3.37 |
| 1250 | 0.9571 | 0.9571 | 0.019 | 0.000 | 12.9 | 3.11 |
| 1500 | 0.9559 | 0.9559 | 0.040 | 0.004 | 14.8 | 3.57 |

At a real 5–16% gradient share, retrieval matches control to **≤1e-4** while the generator **defeats D** (gap ≤0.005, input-gradient suppressed 4×). The objective is satisfied in directions orthogonal to the metric — consistent with the perception–distortion tradeoff. **Verdict: `--lam_adv 0`.** The whole post-training gain comes from CFM anchor + distillation + correntropy.

### 8.4 Graded writes — the mechanism that failed, and why it matters

2×2 factorial (12k, fixed eval, seed 0):

| surprise src | grade | gain | CONTENT σ0 | absent σ0 | q5−q1 mean | q5 vs q1 std |
|---|---|---|---|---|---|---|
| reader | 0 | +0.144 | 0.2075 | 0.880 | −0.021 (inverted) | worse |
| novelty | 0 | +0.141 | 0.2013 | 0.912 | inverted | worse |
| reader | 0.45 | +0.092 | 0.1652 | 0.911 | +0.035 | tighter |
| novelty | 0.45 | +0.097 | 0.1609 | 0.941 | +0.035 | **tighter** |
| novelty | 0.60 | +0.048 | 0.1283 | 0.952 | +0.061 | flat |

Grading **did** flip the profile, but three confounds inflated its cost:

1. **Mis-anchored centering.** Measured `mean_tscale = 0.764` at g=0.30 ⇒ mean importance `ā = 0.107`, so `(2a−1)` silently cut budget 24%. Fixed by `--grade_center` (0.855) then `--grade_norm` (**1.000** exactly).
2. **Jensen.** `cos(α_0−θ)` concave: uniform θ=1.0 → 0.891; θ~U[0.55,1.45] → **0.862**.
3. **Overshoot.** After normalization the top items reached θ=1.754 > α_0=1.471, landing at cos 0.960 — worse than θ=1.5.

With budget exactly neutral the profile **flattened** (q1 0.921 → q5 0.918). After flat-correntropy post-training, q1 read at **0.970** from a row stored at cos≈0.57.

**Conclusion (A10).** At T≤K the cue plus a near-ceiling reader backfills weak writes. Write-fidelity grading cannot produce graded *retrieval*. Retained as an ablation.

**Corollary.** Banded correntropy on a graded store is antagonistic: `dF_b` collapsed 0.1230 → 0.0064 because important items were already saturated, so marginal improvement went to unimportant ones (q1 gap +0.020 vs q5 +0.005). Use `--cor_flat`.

### 8.5 Capacity pressure — the mechanism that worked

**Causal control (T=40):**

| retention rule | CONTENT σ0 | dF_b | dC_b |
|---|---|---|---|
| strength (surprise×recency) | 0.0898 | **+0.1714** | +0.0248 |
| strength init only (decay_s 0) | 0.0784 | +0.1064 | +0.0178 |
| **LRU (recency only)** | 0.0838 | **−0.0235** | −0.0061 |
| K=40 (no pressure) | 0.1813 | +0.0028 | −0.0207 |

Paired strength−LRU: σ0 **+0.0065 [+0.0017, +0.0118]**. Removing the surprise term reverses the effect; removing capacity pressure removes it entirely.

**Grading and capacity do not compose:** graded θ̄0.85 + decay gave gain −0.002 / C0 0.0413; uniform θ1.0 + decay gave +0.022 / 0.0700. Under eviction you need *more* write budget, not less.

**Banded pipeline** (uniform θ1.0, novelty, uniform t, τ₀120/s2, 12k + 3k flat correntropy):

| seed | mem σ0 | gain | CONTENT σ0 | ratio | absent σ0 | dF_b | dC_b |
|---|---|---|---|---|---|---|---|
| 0 | 0.915 | +0.099 | 0.1227 | 1.041 | 0.958 | +0.1159 | +0.0361 |
| 1 | 0.917 | +0.103 | 0.1248 | 1.061 | 0.954 | +0.1222 | +0.0381 |
| 2 | 0.916 | +0.099 | 0.1245 | 1.046 | 0.956 | +0.1152 | +0.0330 |
| 3 | 0.914 | +0.098 | 0.1226 | 1.010 | 0.958 | +0.1257 | +0.0338 |

ratio > 1 in 4/4; absent σ0 ≥ 0.95 in 4/4; audit pass signature (dF_b>0 **and** dC_b>0) in 4/4.

**The Gaussian, difficulty-controlled — gap-std by quintile, 4/4 strictly monotone:**

| seed | q1 | q2 | q3 | q4 | q5 |
|---|---|---|---|---|---|
| 0 | 0.127 | 0.119 | 0.088 | 0.065 | **0.045** |
| 1 | 0.140 | 0.120 | 0.089 | 0.061 | **0.047** |
| 2 | 0.128 | 0.123 | 0.087 | 0.067 | **0.047** |
| 3 | 0.124 | 0.116 | 0.084 | 0.065 | **0.044** |

q5/q1 = **0.35** (SD 0.013, n=4; 95% t-interval ±0.021), invariant to teacher choice.

**τ-aligned oracle scoring (F45 + `--tau_r 120`), 3 seeds:**

| quintile | cos | **raw std** | frac>0.9 | κ(h=0.1) | gap vs oracle |
|---|---|---|---|---|---|
| q1 | 0.835 / 0.838 / 0.835 | 0.085 / 0.083 / 0.086 | 0.275 | 0.365 / 0.371 / 0.365 | −0.001 / +0.002 / +0.001 |
| q2 | 0.887 / 0.887 / 0.883 | 0.083 / 0.089 / 0.086 | 0.595 / 0.595 / 0.532 | 0.595 / 0.604 / 0.581 | −0.011 / −0.008 / −0.011 |
| q3 | 0.926 / 0.922 / 0.920 | 0.053 / 0.057 / 0.065 | 0.785 | 0.757 / 0.737 / 0.742 | −0.016 |
| q4 | 0.916 / 0.914 / 0.913 | 0.086 / 0.091 / 0.098 | 0.785 / 0.785 / 0.848 | 0.745 / 0.734 / 0.747 | −0.022 / −0.021 / −0.016 |
| **q5** | **0.932 / 0.928 / 0.930** | **0.045 / 0.047 / 0.040** | **0.887 / 0.850 / 0.825** | **0.789 / 0.767 / 0.772** | −0.019 / −0.020 / −0.019 |

q5−q1 = **+0.094**; raw std **halved**; near-exact fraction **3×**; κ **2×**. Ratio vs oracle **1.000 / 0.994 / 0.970**.

### 8.6 Metric hygiene, and predictions that failed

| claim | verdict | cause |
|---|---|---|
| more read steps fix noise | **falsified** | trained 6-step map |
| reader is noise-fragile | **falsified** | σ√d ≈ 1; start degradation |
| CONTENT compresses past 12k | **retracted** | eval-set confound; matched, 24k > 12k |
| exchange rate cliffs 4.8:1 past w_abs 2 | **retracted** | eval-set confound; true ≈1:1 |
| w_abs 2 degrades attention → "noise artifact" | **retracted twice** | unmatched σ *and* probe set |
| D collapsed to zero | **corrected** | hinge identity ⇒ D(u)≈D(z) |
| flat bandwidth preserves dF_b | **falsified** | ceiling effect, not banding |
| θ̄ 0.85 is the sweet spot | **falsified** | clamp-ordering artifact |
| oracle shortfall concentrates in middle bins | **falsified** | τ mismatch moved it to q1/q2 |

F43 removed the eval-set confound; F45 + τ alignment removed the objective mismatch. Two retractions came from comparing across devices (B8).

---

## 9. Current best configurations

**Model A — absolute retrieval**
```
# stage 1
--alloc anchor --writer heur --theta_write 0.85 --theta_grade 0.60 --grade_center --grade_norm \
--surprise_src novelty --p_uniform 1.0 --lam_v 0 --steps 36000 --fixed_eval
# stage 2 (matching writer flags)
adv.py --lam_adv 0 --lam_cor 0.5 --cor_flat --steps 3000
```
mem σ0 0.980, sampled 0.966, gain **+0.171**, absent σ0 0.946. n=1.

**Model A, banded (recommended default)**
```
--alloc anchor --writer heur --theta_write 1.0 --surprise_src novelty --p_uniform 1.0 \
--lam_v 0 --steps 12000 --fixed_eval
```
CONTENT σ0 **0.186 ± 0.010**, ratio 1.08, gain +0.082, n=4. Add `adv.py --lam_adv 0 --lam_cor 0.5 --steps 3000` for +0.03.

**Model B — importance-shaped persistence**
```
--alloc anchor --writer heur --theta_write 1.0 --surprise_src novelty --p_uniform 1.0 \
--T 40 --K 32 --tau0 120 --decay_s 2.0 --lam_v 0 --steps 12000 --fixed_eval

adv.py --lam_adv 0 --lam_cor 0.5 --cor_flat --T 40 --K 32 --tau0 120 --decay_s 2.0 --steps 3000

# scoring
--teacher_sel importance --tau_r 120
```
gain **+0.100 ± 0.002**, CONTENT σ0 0.1237 ± 0.001, absent σ0 ≥0.95 (4/4), dF_b +0.120 with dC_b>0 (4/4), **98.8% of the τ-aligned offline oracle**, gap-std monotone 4/4.

---

## 10. Open problems (ranked; each falsifiable)

> **As of v1.1.0 this is the v1.0.0 record. Final dispositions of A–G are in §13.3.**

**A. Sampled absent gate.** σ0 passes (0.954–0.982); sampled sits 0.938–0.944 vs 0.95, consistently ~0.011 short across 4 seeds. Read-σ is self-injected, so report at σ0 and disclose sampled. Test: `--sigma 0.02` eval-only on Model B. Prediction: sampled absent ≥0.95, CONTENT unchanged.

**B. The q4 variance bump.** raw std q4 0.086–0.098 vs q3 0.053–0.065 in 3/3 (~4 SE). Hypothesis: multiplicative `w = (ε+s)(ε+ρ)` squeezes moderate-surprise/moderate-recency items hardest. Test: additive `w = ε + α·s̃ + β·ρ̃`. Prediction: bump disappears; if it survives, it is eviction-threshold bimodality.

**C. Band Model A's best config.** The +0.171 point is n=1. Seeds 1–3 (36k + 3k each). Prediction: gain +0.16…+0.18, absent σ0 ≥0.94.

**D. The q2 raw-cos peak under recency-binned scoring.** q2 beat q5 in 4/4 at τ_r=10. Hypothesis: low-novelty items have related neighbours that backfill a decayed own-row; high-novelty items depend on a single row. Test: `cos(u, z_nearest_related)` for evicted items — the untested **gist-retention** metric.

**E. Merge-on-evict.** Instead of overwriting the weakest slot, slerp it into the most similar surviving row and free the slot. Prediction: for evicted items own-item fidelity falls while gist stays high — schema formation rather than deletion.

**F. Longer T.** Only `res = 0.8` tested. T=80/K=32 (res 0.4). Prediction: dF_b rises, aggregate gain falls, absent σ0 rises.

**G. Do not re-open:** θ sweeps, `w_abs`, `S_r`, adversarial λ, `x0_mode`, graded-write shaping at T≤K. All settled with controls.

---

## 11. Reproducibility

> **Note (v1.1.0).** The banded Model A numbers in §13.1 come from the shipped checkpoints `ck_p30_pu10` (seed 0) and `ck_p32_base_s{1,2,3}` (uniform t, 12k, θ 1.0, *reader* surprise), not from the novelty-surprise command in "Model A, banded" below. Stage 2 and scoring, per seed `s` with `BASE` the matching checkpoint:
> `python adv.py --load BASE.pt --steps 1500 --lam_adv 0 --lam_cor 0.5 --T 20 --K 32 --theta_write 1.0 --seed $s --eval_every 250 --sel_seed 998 --save ck_A_post_s$s.pt`, then
> `python cfmmem.py --cache gut_minilm.pt --load ck_A_post_s$s.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 --seed $s --fixed_eval`.
> The tilted-t band uses `ck_p27_heur_th10_long{,_s1,_s2,_s3}`, trained before the `--p_uniform` flag existed; it is not re-runnable bit-exactly with v1.1.0 defaults, so the checkpoints are shipped. `paired.py` was patched in v1.1.0 (compile-checked only); use `bridge_analyze.py` for paired contrasts.

```bash
# regression: default-off must reproduce v0.2.1 bitwise
python cfmmem.py --cache gut_minilm.pt --steps 3000 --lam_v 0 --alloc excl --save ck_smoke.pt

# Model A, banded
for s in 0 1 2 3; do
  python cfmmem.py --cache gut_minilm.pt --steps 12000 --lam_v 0 --alloc anchor --writer heur \
    --theta_write 1.0 --surprise_src novelty --p_uniform 1.0 --seed $s --fixed_eval \
    --save ck_A_s$s.pt --save_all 2>&1 | tee A_s$s.log
done

# Model B, banded (base + post-training + oracle scoring)
for s in 0 1 2 3; do
  python cfmmem.py --cache gut_minilm.pt --steps 12000 --lam_v 0 --alloc anchor --writer heur \
    --theta_write 1.0 --surprise_src novelty --p_uniform 1.0 --T 40 --K 32 \
    --tau0 120 --decay_s 2.0 --seed $s --fixed_eval --save ck_B_base_s$s.pt --save_all 2>&1 | tee B_base_s$s.log
  python adv.py --load ck_B_base_s$s.pt --steps 3000 --lam_adv 0 --lam_cor 0.5 --cor_flat \
    --theta_write 1.0 --surprise_src novelty --T 40 --K 32 --tau0 120 --decay_s 2.0 --seed $s \
    --eval_every 500 --save ck_B_s$s.pt 2>&1 | tee B_coor_s$s.log
  python cfmmem.py --cache gut_minilm.pt --load ck_B_s$s.pt --steps 0 --alloc anchor --writer heur \
    --theta_write 1.0 --surprise_src novelty --p_uniform 1.0 --T 40 --K 32 --tau0 120 --decay_s 2.0 \
    --tau_r 120 --teacher_sel importance --fixed_eval 2>&1 | tee B_score_s$s.log
done

python summarize.py A_*.log B_*.log
```

### Config reference (new in v1.0.0; defaults preserve v0.2.1)

| flag | default | meaning |
|---|---|---|
| `--alloc` | `attn` | `anchor` = frozen-geometry allocation |
| `--writer` | `learn` | `heur` = zero-parameter write; `resid` = v_heur + α·v_learn |
| `--alpha_steps` | 2000 | resid α ramp, post-warm |
| `--tau0 / --decay_s / --decay_cap` | 0 / 1.0 / 0.05 | forgetting + eviction; τ₀>0 required for T>K |
| `--heur_audit` | off | fifth eval state, RNG-forked |
| `--fixed_eval` | off | **deterministic eval probes/noise — use for all claims** |
| `--p_uniform` | 0.2 | **set 1.0**: decouples importance from t-coverage |
| `--x0_mode` | `ambient` | `unit`/`geodesic` tested and worse |
| `--tau_r` | 10.0 | delay-kernel scale; **align to τ₀ when scoring T>K** |
| `--surprise_src` | `reader` | **`novelty`** = reader-independent (recommended) |
| `--w_abs` | 1.0 | absent-probe weight (retired lever) |
| `--theta_grade / --grade_center / --grade_norm` | 0 / off / off | graded-write ablation |
| `--teacher_sel` | `recent` | **`importance`** = offline oracle at T>K |
| `adv.py --lam_adv` | 0.0 | **keep 0** |
| `adv.py --lam_cor / --cor_flat` | 0.5 / off | correntropy; **use `--cor_flat`** |
| `--evict_policy` (v1.1.0) | `strength` | eval-time eviction policy: `lru` (oldest write), `reset` (strength victim, row returned to its anchor), `merge` (reset + victim slerped into its most-similar survivor, φ = s_v/(s_v+s_h)). Default is bit-identical to v1.0.0 |
| `--dump_probes PATH` (v1.1.0) | off | write per-probe vectors/flags of the final eval to `.npz` (input of `bridge_analyze.py`, `arc_diag.py`, `b_diag.py`) |
| `adv.py --sel_seed` (v1.1.0) | 999 | seed of the save-best probes; 999 = the report probes (v1.0.0 behaviour), use 998 for a separate selection set |
| `adv.py --evict_aware` (v1.1.0) | off | evicted probes target the cue and count as absent (as stage 1 does). **Untested ablation**: v1.0.0 post-training trains evicted probes toward the true item |
| `adv.py --evict_policy` (v1.1.0) | `strength` | policy used for T>K states while adapting the reader. **Compile-checked only, never run** |

---

## 12. Glossary

**State/geometry:** `cbar` = −log det(G+εI) · `rank1` = top singular-energy fraction · `wdev` = mean‖W−W_init‖ · `row` = mean off-diagonal row cosine · `xep` = inter-episode state similarity · `nrows` = occupied slots · `res` = K/T residency.

**Write:** `disp` per-item displacement · `raw` pre-gate tangent norm · `tmax` per-substep angle cap · `n/tmax` gated-angle percentiles · `ggate` = 1−tanh² gate headroom · `walign` magnitude-weighted cos(net write, z) · `mean_tscale` (1.0 = budget-neutral).

**Read:** `read START cos(x₀,z)` · `gain over START` · `rdy` reader readiness · `absent cos(u,q)`.

**Profile:** `importance quintile q1..q5: cos | std | frac>0.9 | gap vs TEACH mean/std | κ`.

**Contrasts:** `GENERIC` mem−abl · `CONTENT` mem−shuf · `HEADROOM` teach−abl · `LEARNED−FLOOR` mem−heur · `FLOOR CONTENT` heur−shuf.

**Audit:** `dF_b`, `dC_b`, `S_b` over delay-bin × margin-tercile cells.

**adv.py:** `lam_adv`, `Dz`, `Du`, `|dD/du|`, `gnorm fm/adv/ratio`, `stu`, `tea`, `delta`.

**Feature lineage:** F40 slot exclusion (v0.2.1) → **F41** bootstrap (anchor / heur / resid / decay / heur_audit) + mask-less-diagnostic fix → **F42** T>K eviction + `res` → **F43** fixed eval → **F44** noise geometry, `p_uniform`, read-start + quintile profile, `tau_r`, novelty, grading → **post-training stage** (CFM anchor + distillation + correntropy + calibrated projection GAN, rejected) → **F45** oracle teacher + τ alignment.

---

*The single sentence of this release: the geometry did not need to be learned — importing it broke the chicken-and-egg, a zero-parameter writer beat every learned one, the reader's largest win was letting importance weight the loss instead of the clock, and the importance-shaped forgetting we wanted was never a write-fidelity problem but a capacity decision, provable against LRU.*

## 13. Closing record (v1.1.0)


Conventions: `SD` = sample SD over seeds (ddof=1); `t95` = 95% t-interval over n=4 seeds (±1.59·SD); `book-CI` = home-book
cluster bootstrap of the seed-averaged per-probe difference. All seeds read the same 30 eval books (fixed `Random(999)`
stream), so a seed-only interval is conditional on those books; a contrast PASSES only if both intervals exclude 0.

### 13.1 Banded headline configurations (supersede the n=1 rows of §0.3 and the Model A block of §9)

**Pre-registration.** The predictions R1–R7 are in `CLOSING.md` exactly as committed in `e793fae`, before any run reported here; its date field was left as a placeholder, so the commit timestamp is the record. R1 was missed.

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
**Selection disclosure.** Model B post-training (v1.0.0 `adv.py`) saved its best checkpoint on the report probes (seed 999); in all four seeds the best step was the final step (3000), so this had no effect. Model A post-training used `--sel_seed 998`. The old seed-0 post-trained point (`ck_p32_coor`: 4000 steps, best at 3750 of a worse final step) was re-run for this band.

CONTENT/HEADROOM against the τ-aligned importance oracle is 0.990 at n=4 and its interval includes 1.0; it is a ratio, not a bounded fraction.

### 13.2 Closing measurements: eviction policy arms on the four Model B checkpoints (eval-only)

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

Reading. (i) Importance-shaped persistence is a capacity effect: swapping only the eviction policy at eval time, with the reader fixed (it was trained under strength-policy states, so the swap also shifts the state distribution; the retrained LRU pair of §8.5, n=1, has the same sign), moves dF_b from +0.119 to −0.006, and the effect is already present in the stage-1 reader (+0.095). (ii) **Merge-on-evict does not produce gist.** The raw gist gain is almost entirely own-item recovery: merge raises evicted-item `f_own` from a median 0.11 to 0.30 (resident median 0.61), and the cue-and-item-corrected gist `g` is ≤ 0.02. The registered prediction "own-item fidelity falls, gist survives" is falsified; the evicted item is *partly kept*, and the cost lands on the host rows (own cos −0.075). In aggregate merge ties `reset` on dF_b and CONTENT and is worse on dC_b; the reader needed **no adaptation** to read merged rows (aggregate within 0.001–0.002 of reset), so the planned 1–3k adaptation run was not needed. (iii) The shipped overwrite is not the tightest zero-parameter policy: `reset` beats it on every aggregate. v1.1.0 keeps overwrite as the default (feature freeze, bit-identical regression); the successor should be compared against `reset` as well. (iv) Post-training raised evicted-item `f_own` under `strength` from 0.08 (base) to 0.13 (post) and the merge effect on it from +0.09 to +0.19. v1.0.0 `adv.py` trains evicted probes toward the *true* item (stage 1 trains them toward the cue), so part of this is trained in; the `--evict_aware` ablation exists in `adv.py` and was **not run**.

**Gate A (σ curve, Model B post, n=4).** Sampled absent cos(u,q) ≥ 0.951 at σ ≤ 0.03 in 4/4 seeds (0.954–0.958 at σ ≤ 0.02) and 0.937–0.940 at the training σ = 0.05; σ0 passes 4/4 (0.954–0.958). Monotone in σ for every seed. The "gate" failure is a read-noise level, not missing capacity. Registered R4 passes; it is close to a restatement of the σ0 result and is reported as such.

### 13.3 Dispositions of the open problems (§10)

| | disposition |
|---|---|
| A. sampled absent gate | **Closed by disclosure** (σ curve above). No weight tuning. |
| B. q4 variance bump | **Eviction-threshold bimodality rejected; multiplicative-`w` stays open; not pursued.** Evicted probes sit almost entirely in the lowest importance quintiles (mean n per quintile 57/20/1/0/0), so q4 contains none; the q4-q3 std bump is present among resident-only probes in 4/4 seeds (sampled +0.020..+0.042; sigma0 +0.035..+0.050). Not called a feature. |
| C. band the 36k graded config | **Closed by demotion**: +0.171 is a single-seed best; the banded cheap pipeline (+0.148, n=4) is the official Model A result. |
| D. gist / intrusion taxonomy | **Resolved for the heuristic floor.** Evicted items are mostly cue-echo (post `f_own` median 0.13 vs resident 0.61); gist beyond cue and own item is ≤ 0.02 cosine. The 5-class taxonomy's cue-echo/exact boundary is unreliable because the cue and item are only cos 0.795 apart; use `f_own` and `g`. |
| E. merge-on-evict | **Resolved** (§13.2): partial own-item preservation at host cost; ties `reset` in aggregate; no adaptation needed. |
| F. T = 80 | **Not run; deferred to the successor.** |
| G. | untouched. |

### 13.4 Closing paragraph

CFMMEM is a closed research line, superseded by the successor and retained as the engineered floor and evaluation apparatus (v1.1.0; feature-frozen; the default-off bridge keeps v1.0.0 bit-identical, regression-tested on the smoke run and on the T>K eviction path).
**Established, with n=4 seeds unless noted.** A zero-parameter geometric writer beats learned writers at θ1.5 (CONTENT 0.179 vs 0.111, Welch 95% CI of the difference [+0.011, +0.125], pre-F43 probe sets) with roughly 10× lower seed variance. Drawing the flow timestep uniformly rather than importance-tilted raises sampled-read gain by +0.045 (Welch [+0.028, +0.063], p = 0.001) without changing CONTENT. The recommended Model A (uniform t, 12k + 1500-step banded correntropy) reaches gain +0.148 (SD 0.007), CONTENT 0.198 (SD 0.009). Importance-shaped persistence is a capacity effect and causal against recency: with the reader fixed, swapping the eviction policy to pure LRU takes dF_b from +0.119 to −0.006 (difference +0.125, t95 [+0.112, +0.138]), already at the stage-1 reader (+0.095); the CONTENT edge over LRU is small (+0.006, book-CI [+0.0001, +0.0121]). CONTENT/HEADROOM against the τ-aligned importance oracle is 0.990 (SD 0.014, t95 [0.968, 1.012]).
**Falsified or retracted.** Everything in §8.6, plus: the +0.171 single-seed headline (demoted); "uniform t raises CONTENT" (it does not); the pre-registered post-training magnitudes R1 (missed); the registered merge prediction "own-item fidelity falls, gist survives" (the evicted item is partly kept and gist beyond it is ≤ 0.02 cosine); and the expectation that overwrite is the cleanest policy (`reset` beats it on every aggregate). The v1.0.0 ledger inconsistencies (Model A band label, seed-0/n=4 mixing, the mislabelled "strength, seed 0" row, ±-conventions) are corrected in this release.
**Measured for the successor** (the floor's numbers on the new metrics): the policy-arm table in §13.2 (dF_b, dC_b, CONTENT, own and gist coordinates for resident, evicted and merge-host probes, base and post stages) in `bridge_*.md`/`arc_*.md`.
**Deliberately handed off:** merge dynamics (φ, host choice, strength inheritance), a learned eviction/merge policy, gist targets for the reader (v1.0.0 post-training targets evicted items as resident; the `--evict_aware` ablation is untested), dynamic occupancy (under eviction anchor allocation has one free slot, so its locality mechanism is inactive), graded rather than binary persistence, and a cue-normalised retrieval metric (`f_own`, whose empirical ceiling is ≈ 0.6) in place of raw cosine. This list is the successor's opening spec.
