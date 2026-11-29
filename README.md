# CFMMEM v0.2 — Specification

**Supersedes v0.1 (patches 1–5).** Two conditional flows on a product of spheres, coupled by an *identifiability* constraint. Every design choice below traces to a measurement from the v0.1 debugging record. All empirical claims are tagged **TO MEASURE**.

---

## Preamble: two corrections before the spec

The research report preceding this spec contains two claims I must correct, because building on them would reproduce the failure.

**1. Hard Stiefel orthogonality is the wrong constraint.** Orthonormal rows do prevent rank collapse, but they also forbid storing near-duplicate content — and `cfmmem_data.py` deliberately draws half of every stream from one *home book* so that items compete as near-neighbours (measured: same-book cos ≫ cross-book cos). Forcing $W^\top W = I$ makes the task geometrically impossible. What the evidence supports is **full rank, softly** (a conditioning barrier), not **orthogonality, hard**. Rows are latent coordinates (§7 of v0.1); a rank-1 state has one slot of capacity regardless of what you want to store. That is the property to protect.

**2. The report missed the actual fault.** The decisive v0.1 result was not writer collapse. It was:

> `teacher − W_init (HEADROOM)` = **+0.0000 [+0.0000, +0.0000]** at every eval from step 500 to 3000, in both `full` and `unif`. All five read conditions — written, init, cross-episode, perfect-slots, oracle — produced identical errors to four decimals.

The reader ignored the state entirely, including when handed perfect slots. Writer collapse, `raw ≈ 12`, and the vacuous `full ≈ unif` audit are **downstream** of that. v0.2 is therefore organised around reader identifiability first, writer distillation second.

The report's reference list `[[1]]–[[25]]` was unverified and several entries are mismatched to the works they name. Nothing below depends on it. Attributions are limited to established results named in plain text (flow matching: Lipman et al.; OT-CFM: Tong et al.; attention rank collapse / token uniformity; ReZero/LayerScale; Riemannian optimisation on spheres).

---

## Part 0 — Evidence base

| # | Measured fact | Number | Consequence for v0.2 |
|---|---|---|---|
| E1 | tanh cap is a contraction, not a cap | predicted step-1 `\|W\|` 0.3624 vs logged 0.363 | gauge must be exact, not soft (F15) |
| E2 | hard ball kills radial gradient; `L_cap` inert | `bite/raw` = 99.4%, `hit` 1.00 | no projection outside a ball |
| E3 | writer stream/branch scale mismatch | state ≈ 4% of internal signal | match scales; identity start at branch output |
| E4 | LayerScale 0.1 does not stop consensus | `row` 0.997, `rank1` 0.997 | scalar gains are the wrong instrument |
| E5 | cos² diversity penalty is **stationary** at collapse | tangent grad 0.027 → 0.0028 → **0** at row 0.5 → 0.999 → 1.0 | penalties must **diverge** at the failure mode |
| E6 | velocity annihilates the state | `raw` ≈ 12–13 at radius 1 ⇒ survival/write ≈ 5×10⁻⁴ | bound the step; transport, not replacement |
| E7 | inner-loop teacher degenerates | `teach \|dW\|` 0.095 → 0.000 | teacher is gated on reader identifiability |
| E8 | **reader is state-blind** | headroom 0.0000, CI [0,0], 2500 steps | identifiability must be enforced, not hoped for |
| E9 | 400 warm-up steps of pure perfect-slot reading did not open the ctx path | ~25.6k probe samples | not a schedule problem |
| E10 | memory-free error is large at all $t$ | 0.41 (t=.06) → 1.32 (t=.75) | the task *does* require memory; no task-design excuse |
| E11 | CRN reads tighten CIs ~70× | ±0.007 → ±0.0001 | keep; promote swap contrast to a loss |
| E12 | `full` ≡ `unif` | content 0.0000 both | causal guard is vacuous until E8 is fixed |

**Design principle derived from E5 + E8:** every anti-degeneracy term must have a **non-vanishing gradient at the degenerate point**. v0.1's `L_cap`, `lam_div`, and LayerScale all failed this test. v0.2 uses two *barriers* that diverge at their respective failure modes.

---

## Part I — Ideas and goals

### §1 The picture

One persistent state $W$, two velocity fields:

- **Writer** $v_\phi$: transports the state along the manifold, conditioned on new information.
- **Reader** $v_\theta$: transports a cue to content, conditioned on the state.

Both are velocity-matched. The reader's target is explicit (CFM-proper). The writer's target is *distilled* from an inner-loop optimiser, and is only admitted once the reader is provably state-sensitive.

### §2 Commitments (revised)

1. **Fixed size.** $W \in \mathbb{R}^{K\times d}$, always.
2. **Exact gauge.** Every row has norm exactly $r$. No cap, no projection, no radial degree of freedom.
3. **Bounded transport.** Each write rotates each row by at most $\theta_{\max}$. Forgetting is caused by writing, never by a clock.
4. **No hand-written retention policy.** No decay, dose, gate, merge rule, or ceiling in the update.
5. **Importance lives in the loss**, never in the update.
6. **Identifiability is a constraint, not a metric.** The state must be recoverable as a difference in the read. Enforced in training.
7. **Barriers, not penalties.** Anti-degeneracy terms diverge at the degenerate point.
8. **Measurement is weight-agnostic** and side-effect-free.

Commitment 6 is new and is the centre of v0.2. Commitment 7 is new and is derived from E5.

### §3 Non-goals

Exact recall; guaranteed capacity; a descent theorem; orthogonal equivariance in $d$; wall-clock recency; hard orthonormality of state rows.

### §4 What success looks like — an identifiability statement

> **Primary (TO MEASURE).** At matched delay and cue margin, the reader's error conditioned on its own episode's state is lower than its error conditioned on a foreign state, by a margin that is **absent** in a cue-only model and **absent** under label scramble.

The v0.1 goal ($S_b > 0$, $\Delta C_b \approx 0$) becomes a *secondary* claim, measurable only after the primary holds. Reporting $S_b$ while headroom is zero is the error v0.1 made for 2500 steps.

---

## Part II — Mathematics

### §5 Geometry: product of spheres, geodesic transport

State space $\mathcal{M} = (S^{d-1}_r)^K$, a product of $K$ spheres of radius $r$. This fixes the gauge that E1/E2 showed to be unidentifiable (both nets LayerNorm rows, so $\|W_k\|$ affects no output).

Writer velocity is projected to the tangent space, then applied by the **Riemannian exponential map**, which on a sphere is closed-form:

$$
u_k = \frac{W_k}{\|W_k\|},\qquad
v_k^\perp = v_k - \langle v_k, u_k\rangle u_k,\qquad
\theta_k = \min\!\left(\frac{\|v_k^\perp\|}{r},\ \theta_{\max}\right)
$$

$$
\boxed{\ \exp_{W_k}(v_k^\perp) = r\cos\theta_k\, u_k + r\sin\theta_k\, \frac{v_k^\perp}{\|v_k^\perp\|}\ }
$$

Properties, all structural rather than learned:

- **Exact norm preservation.** No cap, no `bite`, no dead radial gradient (excludes E1, E2).
- **Identity at $v=0$.** No clock (commitment 3).
- **Bounded edit.** $\theta_k \le \theta_{\max}$, so an item's contribution cannot be annihilated in one write (excludes E6). At $\theta_{\max}=\pi/8$, survival per write $\ge \cos\theta_{\max} = 0.924$, versus the measured $5\times10^{-4}$.
- **Cost $O(Kd)$.** No SVD. The report's $O(Kd^2)$ Stiefel exponential is unnecessary here.

$\theta_{\max}$ is a *step-size trust region*, not a retention policy: it bounds how far any write may move any row, and says nothing about which row.

### §6 Conditioning barrier (replaces `lam_div`)

Let $G = \frac{1}{r^2}WW^\top$ (unit-diagonal Gram) and

$$
\boxed{\ \mathcal{L}_{\mathrm{cond}} = -\log\det\!\left(G + \varepsilon I_K\right)\ }
$$

Gradient: $\partial\mathcal{L}_{\mathrm{cond}}/\partial W = -\tfrac{2}{r^2}(G+\varepsilon I)^{-1}W$. As $W \to$ rank-1, $(G+\varepsilon I)^{-1}$ has eigenvalues $\to 1/\varepsilon$ on the null directions, so the gradient **grows without bound**. Collapse is not a stationary point.

Contrast with the measured cos² penalty (E5): gradient $\propto \text{row}\sqrt{1-\text{row}^2} \to 0$. This is the whole difference between a penalty that can be sat on and a barrier that cannot.

$\mathcal{L}_{\mathrm{cond}}$ protects *capacity* (full rank), not *content diversity*. Near-duplicate items may be stored in a well-conditioned coordinate system; they are not required to be orthogonal. This is the precise reason v0.2 does not use Stiefel.

### §7 Reader: additive state decomposition

The reader's velocity is split into a state-free part and a state-dependent correction:

$$
\boxed{\ v_\theta(x,t,q,W) = \underbrace{v_{\mathrm{free}}(x,t,q)}_{\text{no }W} \;+\; \underbrace{\Delta_\theta(x,t,q,W)}_{\text{zero-init}}\ }
$$

$\Delta_\theta$ has its own normalisation and its own output head (zero-init), so it is not absorbed as a bias by a joint LayerNorm over $[x,q,\mathrm{ctx}]$ — the dilution path identified in v0.1.

This turns an unobservable into a monitor. Define **state reliance**

$$
\mathcal{R} = \frac{\mathbb{E}\|\Delta_\theta\|}{\mathbb{E}\|v_{\mathrm{free}}\|}.
$$

$\mathcal{R}=0$ means the reader is provably state-blind. In v0.1 this quantity was never measured; headroom had to be inferred from eval.

### §8 Identifiability hinge — the central new term

Let $e_\theta(W) = \|v_\theta(x_t,t,q,W) - (z-x_0)\|^2$ on a common $(x_0,t)$ draw, and let $W^{\mathrm{swap}}$ be another episode's state (the existing `W.roll(1,0)`).

$$
\boxed{\ \mathcal{L}_{\mathrm{id}} = \mathbb{E}\Big[\max\!\big(0,\ m_{\mathrm{id}} - \big(\mathrm{sg}[e_\theta(W^{\mathrm{swap}})] - e_\theta(W)\big)\big)\Big]\ }
$$

Three properties:

1. **Non-stationary at the failure mode.** At the memory-free equilibrium $e_\theta(W) = e_\theta(W^{\mathrm{swap}})$, the hinge is active ($=m_{\mathrm{id}}$) and $\partial\mathcal{L}_{\mathrm{id}}/\partial e_\theta(W) = -1$. It cannot be sat on (E5, E8).
2. **No degenerate escape.** The negative is stop-gradient, so the only way to reduce the loss is to make the *own-state* read better. The reader cannot satisfy it by becoming worse on foreign states.
3. **It is the audit, promoted to a loss.** The quantity inside the hinge is exactly the paired `mem − other ep` contrast that CRN made measurable to $\pm 10^{-4}$ (E11). v0.1 measured it and hoped; v0.2 optimises it.

$m_{\mathrm{id}}$ is set from the memory-free error floor (Part II §10): a target of $m_{\mathrm{id}} \approx 0.1$–$0.3$ is well inside the achievable gap of $0.4$–$1.3$.

**Risk (TO MEASURE):** the hinge could in principle be satisfied by $W$ acting as a session identifier that lets the reader memorise training answers. Guard: held-out books, and report the train/eval gap of $\mathcal{L}_{\mathrm{id}}$.

### §9 Writer: velocity matching, gated

Writer target from an inner-loop optimiser on the retention objective, $\theta$ frozen, trust-region projected:

$$
W^{(p+1)} = \Pi_{\mathcal{M}}\!\left(W^{(p)} - \eta\,\nabla_W \textstyle\sum_j w_j\, e_\theta(W^{(p)}; q_j, z_j)\right),\qquad W^\star = W^{(P)}
$$

$$
\mathcal{L}_{\mathrm{write}} = \mathbb{E}_t\left\|v_\phi(\bar W_t, t, Z) - \mathrm{sg}\!\left[W^\star - W_0\right]\right\|^2,\quad \bar W_t = \text{geodesic}(W_0, W^\star; t)
$$

**Admission gate (from E7).** $\nabla_W e_\theta \approx 0$ whenever the reader is state-blind, so $W^\star \to W_0$ and the matching term becomes an explicit no-op objective. Therefore:

$$
\mathcal{L}_{\mathrm{write}} \text{ is active only if } \mathcal{R} > \mathcal{R}_{\min} \ \text{ and } \ \|W^\star - W_0\| > \tau_{\min}.
$$

Otherwise it is skipped and the skip is logged. This is the sequencing answer to "symmetric or asymmetric": **symmetric in form, ordered in training.** The reader earns the writer's target.

### §10 Importance and the precision axis — corrected derivation

Decompose the target: $z - x_0 = (z-q) - \sigma\xi$. Given $q$ with $\rho=\cos(q,z)$, the part of $z$ that memory must supply has squared norm $1-\rho^2$; the part $\sigma\xi$ must be recovered by inverting $x_0 = (x_t - tz)/(1-t)$, which amplifies any error in $z$ by $t/(1-t)$.

Irreducible squared velocity error **without** memory, at $d=384$, $\sigma=0.05$, $\rho=0.797$:

| $t$ | 0.06 | 0.25 | 0.44 | 0.75 | 0.94 |
|---|---|---|---|---|---|
| memory-free error | 0.412 | ~0.70 | 0.942 | 1.321 | 1.075 |
| with exact $z$ | 0 | 0 | 0 | 0 | 0 |

Two conclusions:

- Memory matters **more** at high $t$, not less. The v0.1 §10 Beta tilt is **retained**. (An intermediate hypothesis in this project claimed the tilt was backwards; it ignored that $q$ already reveals ~80% of $z$, and is withdrawn.)
- The gap is large everywhere. There is no task-design excuse for a state-blind reader — which is why §8 is a constraint rather than a curriculum tweak.

Tilt: $t \sim \mathrm{Beta}(1+\kappa w_i, 1)$ with a uniform floor of 0.2; evaluation on a fixed weight-independent grid. $C$ ($t\le0.25$) and $F$ ($t\ge0.75$) windows are justified by the curve above, not by assertion.

### §11 Joint objective

$$
\mathcal{L} = \mathcal{L}_{\mathrm{read}} + \lambda_{\mathrm{id}}\mathcal{L}_{\mathrm{id}} + \lambda_{\mathrm{cond}}\mathcal{L}_{\mathrm{cond}} + \lambda_{\mathrm{write}}\mathcal{L}_{\mathrm{write}}\cdot\mathbb{1}[\text{gate}] + \lambda_{\mathrm{or}}\mathcal{L}_{\mathrm{or}}
$$

Gradient paths: $\mathcal{L}_{\mathrm{read}}, \mathcal{L}_{\mathrm{id}} \to \Delta_\theta \to W \to$ writer unroll $\to \phi$. State conditioning is never detached. $\mathcal{L}_{\mathrm{cond}} \to W \to \phi$ directly, and is the only term that acts on $\phi$ before the gate opens.

### §12 Audit (carried forward, one fix)

Retain: common weight-independent grid; side-effect-free reads; oracle floor as a **single** $z$ token among padding; CRN across conditions; home-book-clustered paired bootstrap; matched strata; headroom gate.

**Fix — recency identifiability.** v0.1 set $\rho_i = \epsilon + \exp(-(T-1-i)/\tau_r)$, an exact function of delay, making $S_\rho$ unidentifiable. v0.2 requires success-based recency, $\rho_i = \epsilon + \exp(-(n_{\mathrm{probe}} - n_{\mathrm{last\text{-}success}_i})/\tau_r)$, with reinforce events logged. Until then, **do not report $S_\rho$**.

**Reporting rule.** $\Delta F_b$ and $\Delta C_b$ are reported separately with CIs. $S_b>0$ driven by $\Delta C_b<0$ is a failure, not a success. No $C/F/S_b$ number is interpretable while headroom $\approx 0$.

---

## Part III — Implementation

### §13 Components

| Component | Shape / role | Change from v0.1 |
|---|---|---|
| Encoder | frozen MiniLM, $d=384$ | unchanged |
| $W$ | $K\times d$, rows on $S^{d-1}_r$ | exact gauge via exp map |
| $v_\phi$ | self-attn($W$) + cross-attn($Z$) + AdaLN($t$), zero-init branch outputs | tangent + bounded exp map |
| $v_{\mathrm{free}}$ | MLP on $(x,t,q)$, no $W$ | **new** |
| $\Delta_\theta$ | cross-attn($x\to W$), own norm, zero-init head | **new** |
| $\mathcal{L}_{\mathrm{id}}$ | paired own/swap read, stop-grad negative | **new** |
| $\mathcal{L}_{\mathrm{cond}}$ | $-\log\det(G+\varepsilon I)$ | replaces cos² penalty |

Defaults: $K=32$, $r=1$, $\theta_{\max}=\pi/8$, $S_w=3$, $S_r=6$, $\varepsilon=10^{-3}$, $m_{\mathrm{id}}=0.2$, $\lambda_{\mathrm{id}}=1.0$, $\lambda_{\mathrm{cond}}=0.05$, $\lambda_{\mathrm{write}}=0.5$, $\mathcal{R}_{\min}=0.05$, $\tau_{\min}=0.02$.

### §14 Pseudocode for the new pieces

```python
def sphere_exp(W, v, theta_max):                  # exact gauge + bounded transport
    u = W / W.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v = v - (v * u).sum(-1, keepdim=True) * u     # tangent
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    th = (n).clamp(max=theta_max)                 # r = 1
    return torch.cos(th) * u + torch.sin(th) * (v / n)

def cond_barrier(W, eps=1e-3):                    # diverges at rank collapse
    G = W @ W.transpose(1, 2)                     # rows unit norm
    return -torch.logdet(G + eps * torch.eye(W.shape[1], device=W.device))

def identifiability(model, W, Wswap, bt, w_item, m=0.2):
    q, z, ab, w = probe_meta(bt, w_item)
    x0 = q + model.sigma * torch.randn_like(q)    # CRN: one draw, both conditions
    t  = model.sample_t(w, ab).unsqueeze(-1)
    e_own   = model.err(expand_state(W,     ...), t, q, z, x0)
    e_swap  = model.err(expand_state(Wswap, ...), t, q, z, x0).detach()
    return (w * (m - (e_swap - e_own)).clamp_min(0)).mean()

class Reader(nn.Module):                          # additive state decomposition
    def forward(self, x, t, q, W):
        base = self.free(x, t, q)                 # no W
        d    = self.delta(x, t, q, W)             # zero-init head, own norm
        return base + d, base.detach().norm(), d.detach().norm()   # for R
```

### §15 Monitors (all first-class)

$\mathcal{R}$ (state reliance) · $\|W^\star-W_0\|$ and gate skips · $\theta$ mean/max · $\sigma_{\min}(W)$ and $\mathcal{L}_{\mathrm{cond}}$ · `xep`, `row`, `rank1` · $\mathcal{L}_{\mathrm{id}}$ train vs eval · headroom with CI.

Retire: `bite`, `hit`, `ls` (mean $|g|$ was insensitive), `lam_cap`.

---

## Part IV — Staged plan with falsifiable gates

Each stage must pass before the next mechanism is admitted. This is the discipline v0.1 lacked.

**Stage A — reader identifiability (writer frozen).**
Train $v_{\mathrm{free}} + \Delta_\theta$ with $\mathcal{L}_{\mathrm{read}} + \lambda_{\mathrm{id}}\mathcal{L}_{\mathrm{id}}$ on perfect-slot states. No writer, no scaffold, no teacher.
**Gate A:** $\mathcal{R} > 0.05$ **and** headroom $> 0.05$ with CI excluding 0.
**If A fails, stop.** The reader objective is the bottleneck; no writer work is justified. Next probe: attention mass on the target row under perfect slots — $\approx 1/K$ means addressing never formed; $\approx 1$ with zero headroom means addressing works and $\Delta$ is discarded.

**Stage B — writer ignition.** Unfreeze $\phi$; $\mathcal{L}_{\mathrm{cond}}$ on; teacher admitted by the §9 gate.
**Gate B:** `rank1` $< 0.3$ sustained; $\sigma_{\min}$ bounded away from 0; `mem − other ep` CI excluding 0; gain-by-delay non-flat.

**Stage C — causal audit.** Run `full`, `unif`, `scram`, `cue-only` with identical seeds.
**Gate C:** $S_b(\text{full}) > 0$ with $\Delta C_b \approx 0$; $S_b(\text{unif}) \approx 0$; $S_b(\text{cue-only}) \approx 0$; scramble separation follows assigned labels.

---

## Part V — What would falsify this redesign

- **Stage A fails with $\mathcal{R}$ pinned at 0.** Then the additive decomposition plus hinge is insufficient, and the reader's conditioning architecture (not the loss) is the object to redesign.
- **$\mathcal{L}_{\mathrm{id}}$ satisfied on train, not eval.** Session-identifier memorisation. Tighten with per-episode state randomisation and more swap negatives.
- **$\mathcal{L}_{\mathrm{cond}}$ fights legitimate near-duplicate storage.** Watch retrieval on home-book probes specifically; if it degrades while `rank1` improves, the barrier is over-weighted — lower $\lambda_{\mathrm{cond}}$ or raise $\varepsilon$.
- **$\theta_{\max}$ too small to forget.** Overload suite (ST4) will show a capacity cliff instead of smooth degradation. Raise $\theta_{\max}$; the trust region is a step size, not a policy.

On diffusion vs. flow matching: the v0.1 failure was identifiability, not ODE-vs-SDE. Switching to a score-based SDE would not fix a reader that ignores its conditioning. Keep CFM (explicit targets, few steps, tractable audit). Optional writer source noise $\sigma_w>0$ is an exploration lever against the consensus attractor, not a central mechanism.

---

**Summary.** v0.2 keeps the two-flow picture and the CFM reader, and changes three things: the state lives on a product of spheres with *bounded geodesic* transport (exact gauge, no annihilation); degeneracy is prevented by *barriers that diverge* at the failure mode rather than penalties that vanish there; and state-dependence is an *enforced identifiability constraint* on the reader, promoted from the audit metric that v0.1 measured and hoped for. The writer's velocity target is admitted only after the reader has earned it. Everything empirical remains **TO MEASURE**, and Stage A is the gate that decides whether any of the rest is worth running.