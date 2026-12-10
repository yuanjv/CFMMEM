"""cfmmem.py -- CFMMEM v0.1 + patch 26.

  python cfmmem.py --cache gut_minilm.pt --steps 6000 --lam_v 0 --save ck.pt --save_all
  python cfmmem.py --cache gut_minilm.pt --steps 6000 --lam_v 0 --alloc excl --save ck.pt --save_all
  python cfmmem.py --cache gut_minilm.pt --steps 6000 --lam_v 0 --alloc anchor --writer heur --heur_audit

======================================================================
F41 -- BOOTSTRAP: IMPORT THE GEOMETRY, THEN HAND OVER (patch 26)
======================================================================
The chicken-and-egg: "similar" and "lasts longer" must be learned from
retrieval gradients, but retrieval gradients need sane writes first.
Break the loop by IMPORTING both as zero-parameter heuristics that live
inside the feasible set, then handing over to the learned fields:

  --alloc anchor   allocation by cos(z, W_init anchor) among free rows.
                   Frozen MiniLM geometry = a trained similarity metric;
                   the fixed frame turns it into a slot code (random-
                   projection LSH). Related items settle in the same slot
                   neighborhoods across episodes, from step 0. Locality
                   lives in the ASSIGNMENT MAP, not in row-space (which
                   would fight the cbar hinge). C1, made mechanical.
  --writer heur    velocity = unit tangent toward z on the locked row,
                   magnitude 8*tmax (gate saturates -> full theta budget).
                   No writer parameters in the path -> writer grads are
                   zero -> reader-only training on non-degenerate states.
                   Allocation is always anchor-based in this mode.
  --writer resid   v = v_heur + alpha * v_learn, alpha ramps 0->1 over
                   --alpha_steps post-warm. The heuristic is a FLOOR the
                   learned field must beat, never a loss it must satisfy
                   (A1/A3). Handoff is gated by the paired audit below.
  --tau0 T         per-slot forgetting: geodesic drift back toward the
                   anchor at rate 1/(T*(1+decay_s*surprise_at_write)).
                   Forgetting toward the frame is barrier-FRIENDLY.
                   Strength bookkeeping + weakest-slot eviction when full
                   (dormant at T<=K; the path to T>K). --decay_cap bounds
                   forgetting rad per item. Requires excl/anchor.
  --heur_audit     5th eval state: the anchor+heur state for the SAME
                   episode, computed under torch.random.fork_rng so the
                   main RNG stream (and CRN pairing with p25) is untouched.
                   Report adds: mem - heur (LEARNED - FLOOR, paired CI)
                   and heur - shuf (FLOOR CONTENT).

DEFAULTS OFF: --alloc attn/excl, --writer learn, --tau0 0, no --heur_audit
is bit-identical to patch 25 (regression: the 3000-step excl smoke run).

PREDICTIONS (falsifiable): floor per-slot cos ~ 0.56 at theta 0.5 and
~0.89 at theta 1.0 (greedy free-anchor start, E[max cos] ~ 0.10 in d=384);
FLOOR CONTENT sigma0 > 0 well before step 2500; resid is trustworthy only
when mem - heur CI lower > 0.

======================================================================
F40 -- ALLOCATION BY EXCLUSION: ONE ITEM PER SLOT (patch 25)
======================================================================
p23 probe RESULT -- the writer's address space has collapsed:
    ~2.8 of 32 rows are used; one attractor row is the best match for
    ~18/20 items; wsel ~ 1.0 throughout. The write head picks the row
    already closest to the item and reinforces it (rich-get-richer), so
    L_store's minimum is a COLLISION (superposition of ~2.6 items per hot
    row, cos ~ 1/sqrt(m)). Every run since p19 sits at this same optimum;
    that is the ~0.004 content floor.

FIX: make collision infeasible by construction. run_episode owns an
    occupancy mask occ (B,K). At each item: substep 0 attends only over
    free rows (~occ) and locks the argmax row; substeps 1..S_w-1 are locked
    to that row; occ is marked at item end. This is the allocation mechanism
    of the Differentiable Neural Computer (Graves et al. 2016: usage +
    allocation weighting) and the competitive softmax of Slot Attention
    (Locatello et al. 2020) -- both enforce ~one content per slot.
    It is a structural constraint, not a loss, so there is no hyperparameter.
    It also preserves the intended memory semantics: the write head still
    CHOOSES which free row by content, so related items settle in nearby-but-
    DISTINCT slots (healthy) instead of merging into one slot (destructive).

PREDICTIONS (falsifiable): nrows -> ~T (was ~2.8). store can no longer sit
    at the collision plateau. content sigma=0 should rise above the
    0.004-0.010 band with LOWER seed variance. If nrows->T but content stays
    ~0.004, the collision was not the binding constraint and the bottleneck
    is reader-side (or cue dominance) -- a decisive result either way.

KEPT: everything from p21-p24. Reader untouched. --alloc attn is
    bit-identical to p24.

======================================================================
F39 -- TEACH THE TARGET STRUCTURE, NOT THE INCREMENT (patch 24)
======================================================================
  (prior direction, retained) inner_teacher is normalized geodesic descent,
  gated on relative retention improvement. The teacher still operates on the
  current W; F40 changes what W can represent.

======================================================================
F38 -- THE TEACHER MUST ACTUALLY FIRE (patch 23)
======================================================================
  inner_teacher = NORMALIZED GEODESIC DESCENT: step a fixed angle trust/P in
  the unit tangent descent direction (no eta hyperparameter). Admission gated
  on RELATIVE retention improvement (--teach_gain), not |dW|. RANK FINAL
  check after the last report catches late collapse.

======================================================================
F37 -- DERIVED REFERENCES; RADIAL NULL SPACE AS A LOSS (patch 21)
======================================================================
  rank1_mid = (rank1_ref+1)/2 mirrors cbar_mid, both DERIVED from the initial
  frame. --lam_rad prices the squared radial fraction (direction-only,
  scale-invariant); default 0.

======================================================================
F36 -- GATES ON THE EVAL GRID; VELOCITY PRICE AS CONSTRAINT (patch 20)
======================================================================
  RANK + CONTENT gates at the 2nd post-warm eval. --lam_v_hinge prices only
  velocity ABOVE tmax. Monitors: radf, bwh/bmlp, walign, n/tmax 50/90, ggate.

======================================================================
F35 -- THE BARRIER MUST BE A CONSTRAINT, NOT A TARGET (patch 19)
======================================================================
  L_cond = lam_cond * relu(cbar - cbar_ref), cbar_ref DERIVED from W_init.
  Collapse forbidden; orthonormality not rewarded. store is causal (p18) but
  its plateau was the collision optimum (p23) -- addressed by F40.
"""
import argparse, copy, math, random
import torch, torch.nn as nn, torch.nn.functional as F
from torch.distributions import Beta
from cfmmem_data import Episodes

# ---------------------------------------------------------------- primitives
class TimeEmb(nn.Module):
    def __init__(self, d_t=128):
        super().__init__()
        f = torch.exp(torch.linspace(0, math.log(32), d_t // 2)) * 2 * math.pi
        self.register_buffer("f", f)
        self.mlp = nn.Sequential(nn.Linear(d_t, d_t), nn.SiLU(), nn.Linear(d_t, d_t))

    def forward(self, t):
        a = t * self.f
        return self.mlp(torch.cat([a.sin(), a.cos()], -1))

class AdaLN(nn.Module):
    def __init__(self, d, d_t):
        super().__init__()
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.proj = nn.Linear(d_t, 2 * d)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)

    def forward(self, x, e):
        g, b = self.proj(e).chunk(2, -1)
        if x.dim() == 3:
            g, b = g.unsqueeze(1), b.unsqueeze(1)
        return self.ln(x) * (1 + g) + b

def bnorm(x):
    """F30: normalize a branch by MEAN ROW NORM (per sample). Preserves row selectivity."""
    scale = x.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp_min(1e-12)
    return x / scale

class WriteHead(nn.Module):
    """F24: item selects its ROW. query Z, keys W, values Z, softmax over K rows.
    F40: `free` (B,K) bool masks occupied slots BEFORE the softmax."""
    def __init__(self, d, heads=4, logit_scale=10.0):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.scale = nn.Parameter(torch.tensor(float(logit_scale)))

    def forward(self, W, Z, return_attn=False, free=None):
        B, K, d = W.shape
        sp = lambda x, f: f(x).view(B, -1, self.h, self.dh).transpose(1, 2)
        q, k, v = sp(Z, self.q), sp(W, self.k), sp(Z, self.v)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        logits = (q @ k.transpose(-1, -2)) * self.scale
        if free is not None:                                  # F40: exclusion
            logits = logits.masked_fill(~free[:, None, None, :], float('-inf'))
        a = logits.softmax(-1)
        inj = (a.transpose(-1, -2) @ v).transpose(1, 2).reshape(B, K, d)
        out = self.o(inj)
        return (out, a) if return_attn else out

class WriterBlock(nn.Module):
    def __init__(self, d, d_t, heads=4, ls_init=1.0, use_sa=False, zinit=True,
                 write_head="transposed"):
        super().__init__()
        self.n1, self.n2, self.n3 = AdaLN(d, d_t), AdaLN(d, d_t), AdaLN(d, d_t)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True) if use_sa else None
        self.wh = WriteHead(d, heads) if write_head == "transposed" else None
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True) if write_head == "legacy" else None
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.use_sa = use_sa
        if zinit:
            if self.sa is not None:
                nn.init.zeros_(self.sa.out_proj.weight); nn.init.zeros_(self.sa.out_proj.bias)
            if self.ca is not None:
                nn.init.zeros_(self.ca.out_proj.weight); nn.init.zeros_(self.ca.out_proj.bias)
            nn.init.zeros_(self.mlp[-1].weight);     nn.init.zeros_(self.mlp[-1].bias)
        self.g1 = nn.Parameter(torch.full((d,), ls_init))
        self.g2 = nn.Parameter(torch.full((d,), ls_init))
        self.g3 = nn.Parameter(torch.full((d,), ls_init))

    def forward(self, W, Z, e, attn_out=None, free=None):
        if self.use_sa:
            h = self.n1(W, e)
            W = W + self.g1 * bnorm(self.sa(h, h, h, need_weights=False)[0])
        h = self.n2(W, e)
        if self.wh is not None:
            if attn_out is None:
                W = W + self.g2 * bnorm(self.wh(h, Z, free=free))
            else:
                inj, a = self.wh(h, Z, return_attn=True, free=free)
                attn_out.append(a)
                W = W + self.g2 * bnorm(inj)
        else:
            # F40 note: legacy cross-attn path ignores `free`.
            W = W + self.g2 * bnorm(self.ca(h, Z, Z, need_weights=False)[0])
        return W + self.g3 * bnorm(self.mlp(self.n3(W, e)))

class WriterVelocity(nn.Module):
    def __init__(self, d, d_t=128, layers=2, ls_init=1.0, wscale=1.0, use_sa=False,
                 zinit=True, write_head="transposed"):
        super().__init__()
        self.t = TimeEmb(d_t)
        self.zin = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.blocks = nn.ModuleList(
            WriterBlock(d, d_t, ls_init=ls_init, use_sa=use_sa, zinit=zinit,
                        write_head=write_head)
            for _ in range(layers))
        self.nf = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.s = wscale

    def forward(self, W, t, Z, attn_out=None, free=None):
        e, Z = self.t(t), self.zin(Z)
        H = W * self.s
        for i, blk in enumerate(self.blocks):
            H = blk(H, Z, e, attn_out if i == 0 else None, free=free)
        return self.out(self.nf(H))

class ReaderVelocity(nn.Module):
    """Unchanged since patch 6. SOLVED and robust. DO NOT TOUCH."""
    def __init__(self, d, d_t=128, hidden=512, heads=4):
        super().__init__()
        self.t = TimeEmb(d_t)
        self.nq, self.nx, self.nw = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qp = nn.Linear(2 * d, d)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ada = AdaLN(3 * d, d_t)
        self.mlp = nn.Sequential(nn.Linear(3 * d, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, d))
        self.s = d ** 0.5

    def forward(self, x, t, q, W, return_attn=False):
        Wn = self.nw(W)
        qry = self.qp(torch.cat([self.nq(q), self.nx(x)], -1)).unsqueeze(1)
        if return_attn:
            ctx, aw = self.ca(qry, Wn, Wn, need_weights=True, average_attn_weights=False)
            h = torch.cat([x * self.s, q * self.s, ctx.squeeze(1)], -1)
            return self.mlp(self.ada(h, self.t(t))), aw
        ctx = self.ca(qry, Wn, Wn, need_weights=False)[0].squeeze(1)
        h = torch.cat([x * self.s, q * self.s, ctx], -1)
        return self.mlp(self.ada(h, self.t(t)))

# ---------------------------------------------------------------- state geometry
def _tnorm(v):
    return v.pow(2).sum(-1, keepdim=True).add(1e-12).sqrt()

def sphere_exp(W, v, r, theta_max):
    """bounded geodesic step, norm EXACT, identity at v=0; th=tmax*tanh(n/tmax)."""
    u = F.normalize(W, dim=-1)
    v = v - (v * u).sum(-1, keepdim=True) * u
    n = _tnorm(v)
    th = theta_max * torch.tanh(n / theta_max)
    return r * (torch.cos(th) * u + torch.sin(th) * (v / n))

def cap_sphere(W, c):
    return F.normalize(W, dim=-1) * c

def cap_proj(W, c):
    n = W.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return W * (c / n).clamp(max=1.0)

def cap_tanh(W, c):
    n = W.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return W * (c * torch.tanh(n / c) / n)

CAPS = {"sphere": cap_sphere, "proj": cap_proj, "tanh": cap_tanh}

def cond_barrier(W, eps=0.1):
    """-log det(G + eps I), G = W W^T. Minimum -K*log(1+eps) at G=I; diverges as rows align."""
    G = W @ W.transpose(1, 2)
    K = W.shape[1]
    eye = torch.eye(K, device=W.device, dtype=W.dtype).unsqueeze(0)
    L = torch.linalg.cholesky(G + eps * eye)
    return -2.0 * torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(-1).mean()

def diversity_loss(W):
    Wn = F.normalize(W, dim=-1)
    G = Wn @ Wn.transpose(1, 2)
    K = W.shape[1]
    return ((G.pow(2).sum((1, 2)) - G.diagonal(dim1=1, dim2=2).pow(2).sum(1)) / (K * (K - 1))).mean()

def storage_term(W_post, Z, attn):
    """F34 DIRECT storage fidelity: sum_k a_k * (1 - cos(W_post_k, z)). No reader in path."""
    a = attn.mean(1).mean(1)
    z = F.normalize(Z.mean(1), dim=-1).unsqueeze(1)
    cos = (F.normalize(W_post, dim=-1) * z).sum(-1)
    return (a * (1.0 - cos)).sum(-1).mean()

# ---------------------------------------------------------------- model
class CFMMEM(nn.Module):
    def __init__(self, K=32, d=384, S_w=3, S_r=6, kappa=2.0, eps=0.1, sigma=0.05,
                 p_uniform=0.2, tau_r=10.0, w_max=5.0, cap_c=1.0, cap_mode="sphere",
                 tangent=True, ls_init=1.0, wscale=1.0, use_sa=False, zinit=True,
                 step_mode="geodesic", theta_write=0.5, rand_pad=False,
                 write_head="transposed", learn_winit=False, alloc="attn",
                 writer_mode="learn", tau0=0.0, decay_s=1.0, decay_cap=0.05, w_abs=1.0, strength_s=1.0):
        super().__init__()
        self.K, self.d, self.S_w, self.S_r = K, d, S_w, S_r
        self.kappa, self.eps, self.sigma, self.cap_c = kappa, eps, sigma, cap_c
        self.p_uniform, self.tau_r, self.w_max = p_uniform, tau_r, w_max
        self.cap, self.tangent = CAPS[cap_mode], tangent
        self.step_mode, self.theta_write = step_mode, theta_write
        self.rand_pad, self.alloc = rand_pad, alloc
        # F41: bootstrap config (plain attrs; state_dict unchanged, old ckpts load)
        self.writer_mode, self.alpha = writer_mode, 0.0
        self.tau0, self.decay_s, self.decay_cap = tau0, decay_s, decay_cap
        self.w_abs = w_abs
        self.strength_s = strength_s
        self.W_init = nn.Parameter(F.normalize(torch.randn(K, d), dim=-1),
                                   requires_grad=learn_winit)
        self.writer = WriterVelocity(d, ls_init=ls_init, wscale=wscale, use_sa=use_sa,
                                     zinit=zinit, write_head=write_head)
        self.reader = ReaderVelocity(d)
        self.register_buffer("s_ema", torch.ones(()))

    def _heur_v(self, W, Z, lock):
        """F41: parameter-free write velocity. Unit tangent toward z on the locked
        row, magnitude 8*tmax -> tanh gate ~1 -> full per-substep angle budget."""
        u = F.normalize(W, dim=-1)
        z = F.normalize(Z.mean(1), dim=-1).unsqueeze(1)
        d = z - (z * u).sum(-1, keepdim=True) * u
        d = d / _tnorm(d)
        tmax = self.theta_write * getattr(self, "_tscale", 1.0) / self.S_w
        return d * (8.0 * tmax) * lock.float().unsqueeze(-1)

    def decay_step(self, W, occ, slot_s):
        """F41: forgetting = geodesic drift toward the anchor, rate 1/tau,
        tau = tau0*(1 + decay_s*surprise_at_write). Bounded by decay_cap.
        Unoccupied rows: v=0 -> identity. Frame-ward drift is barrier-friendly."""
        if self.tau0 <= 0:
            return W
        tau = self.tau0 * (1.0 + self.decay_s * slot_s)
        frac = 1.0 - torch.exp(-1.0 / tau)                      # (B,K), dt = 1 item
        u = F.normalize(W, dim=-1)
        a = F.normalize(self.W_init.detach(), dim=-1).unsqueeze(0)
        d = a - (a * u).sum(-1, keepdim=True) * u
        d = d / _tnorm(d)
        v = d * (frac * occ.float()).unsqueeze(-1)
        return sphere_exp(W, v, self.cap_c, self.decay_cap)

    def write(self, W, Z, stats=None, store_out=None, occ=None):
        """F40: when occ (B,K) bool is given, each item is LOCKED to a single
        free slot. Substep 0 chooses among ~occ; substeps 1..S_w-1 stay locked;
        occ is marked in-place after the item. With occ=None, unchanged.
        F41: --alloc anchor chooses the slot by cos(z, W_init) (frozen metric);
        --writer heur replaces the learned velocity with the tangent-to-z
        heuristic (allocation then always anchor-based); --writer resid uses
        v = v_heur + alpha * v_learn."""
        tmax = self.theta_write * getattr(self, "_tscale", 1.0) / self.S_w
        B, K = W.shape[0], W.shape[1]
        wm = getattr(self, "writer_mode", "learn")
        anchor = getattr(self, "alloc", "attn") == "anchor"
        lock = None
        for s in range(self.S_w):
            t = torch.full((B, 1), s / self.S_w, device=W.device)
            free = None
            if occ is not None:
                free = lock if lock is not None else (~occ)
            if occ is not None and lock is None and (anchor or wm == "heur"):
                # F41: parameter-free allocation by frozen geometry vs anchors
                sim = F.normalize(Z.mean(1), dim=-1) @ F.normalize(self.W_init.detach(), dim=-1).t()
                sim = sim.masked_fill(occ, float("-inf"))
                lock = F.one_hot(sim.argmax(-1), K).bool()
                free = lock
            elif occ is None and lock is None and wm in ("heur", "resid"):
                # F41 fix: diagnostic write (no occupancy) still needs a locked row
                sim = F.normalize(Z.mean(1), dim=-1) @ F.normalize(self.W_init.detach(), dim=-1).t()
                lock = F.one_hot(sim.argmax(-1), K).bool()
            attns = None
            if wm == "heur":
                v = self._heur_v(W, Z, lock)
            else:
                attns = [] if (store_out is not None or (occ is not None and s == 0)) else None
                v = self.writer(W, t, Z, attn_out=attns, free=free) / self.S_w
                if occ is not None and lock is None and attns:
                    k = attns[0].mean(1).mean(1).argmax(-1)     # fix: m_tok-safe
                    lock = F.one_hot(k, K).bool()
                if wm == "resid":
                    v = self.alpha * v + self._heur_v(W, Z, lock)
            u = F.normalize(W, dim=-1)
            vr = (v * u).sum(-1, keepdim=True)
            if stats is not None:
                stats["rad"].append((vr.pow(2) / _tnorm(v).pow(2).clamp_min(1e-12)).mean())
            if self.step_mode == "geodesic":
                vt = v - vr * u
                n = _tnorm(vt)
                if stats is not None:
                    stats["raw"].append(n.mean().detach())
                    stats["bite"].append((n - tmax).clamp_min(0).mean().detach())
                    stats["hit"].append((n > tmax).float().mean().detach())
                    stats["ang"].append(n.mean())
                    nd = (n / tmax).detach().flatten()
                    stats["n50"].append(nd.median())
                    stats["n90"].append(nd.quantile(0.9))
                    stats["ggate"].append((1.0 - torch.tanh(n / tmax).pow(2)).mean().detach())
                W = sphere_exp(W, v, self.cap_c, tmax)
            else:
                if self.tangent:
                    v = v - vr * u
                W = self.cap(W + v, self.cap_c)
                if stats is not None:
                    stats["ang"].append(_tnorm(v).mean())
                    stats["raw"].append(_tnorm(v).mean().detach())
                    stats["bite"].append(torch.zeros((), device=W.device))
                    stats["hit"].append(torch.zeros((), device=W.device))
                    stats["n50"].append(torch.zeros((), device=W.device))
                    stats["n90"].append(torch.zeros((), device=W.device))
                    stats["ggate"].append(torch.zeros((), device=W.device))
            if store_out is not None:
                if attns:
                    store_out.append(storage_term(W, Z, attns[0]))
                elif wm == "heur" and lock is not None:
                    store_out.append(storage_term(W, Z, lock.float()[:, None, None, :]))
        if occ is not None and lock is not None:
            occ |= lock
        return W

    def x0_of(self, q, sigma=None):
        """F44: read-start noise. ambient = q + s*xi (legacy; ||s*xi|| ~ s*sqrt(d)).
        unit = normalize(q + s*xi). geodesic = angle s*sqrt(d) on the sphere.
        ALWAYS draws xi so the RNG stream is unchanged at s=0 (CRN-safe)."""
        s = self.sigma if sigma is None else sigma
        mode = getattr(self, "x0_mode", "ambient")
        xi = torch.randn_like(q)
        if mode == "unit":
            return F.normalize(q + s * xi, dim=-1)
        if mode == "geodesic":
            u = F.normalize(q, dim=-1)
            xt = xi - (xi * u).sum(-1, keepdim=True) * u
            th = math.atan(s * (q.shape[-1] ** 0.5))   # angle-matched to ambient
            return math.cos(th) * u + math.sin(th) * F.normalize(xt, dim=-1)
        return q + s * xi

    def err(self, W, t, q, z, x0):
        xt = (1 - t) * x0 + t * z
        return ((self.reader(xt, t, q, W) - (z - x0)) ** 2).sum(-1)

    @torch.no_grad()
    def read(self, W, q, sigma=None, x0=None):
        if x0 is None:
            s0 = self.sigma if sigma is None else sigma
            x0 = self.x0_of(q, s0)
        x = x0.clone()
        for s in range(self.S_r):
            t = torch.full((q.shape[0], 1), s / self.S_r, device=q.device)
            x = x + self.reader(x, t, q, W) / self.S_r
        return F.normalize(x, dim=-1)

    def sample_t(self, w, absent):
        tilt = Beta(1 + self.kappa * w, torch.ones_like(w)).sample()
        mix = (torch.rand_like(w) < self.p_uniform) | absent
        return torch.where(mix, torch.rand_like(w), tilt)

    @torch.no_grad()
    def surprise(self, W_pre, zc, z):
        x0 = self.x0_of(zc)
        e = 0
        for t in (0.125, 0.375, 0.625, 0.875):
            e = e + self.err(W_pre, torch.full((z.shape[0], 1), t, device=z.device), zc, z, x0)
        return e / 4

    def norm_surprise(self, raw):
        if self.training:
            self.s_ema.mul_(0.95).add_(0.05 * raw.mean())
        return raw / self.s_ema

    def item_weights(self, s, label):
        B, T = s.shape
        b = self.eps + s
        delta = torch.arange(T - 1, -1, -1, device=s.device).float()
        rho = self.eps + torch.exp(-delta / self.tau_r)
        w = b * rho
        if label == "unif":
            w = torch.ones_like(w)
        elif label == "scram":
            w = w.gather(1, torch.rand(B, T, device=s.device).argsort(1))
        return w.clamp(max=self.w_max), b

def _padding(model, B, n, d, dev):
    if n <= 0:
        return None
    if getattr(model, "rand_pad", False):
        return F.normalize(torch.randn(B, n, d, device=dev), dim=-1)
    return model.W_init[:n].detach().unsqueeze(0).expand(B, -1, -1)

def teacher_state(model, Z):
    B, T, d = Z.shape
    if T > model.K:                       # F42: best possible K-slot state = last K items
        Z, T = Z[:, -model.K:], model.K
    pad = _padding(model, B, model.K - T, d, Z.device)
    return Z if pad is None else torch.cat([Z, pad], 1)

def oracle_state(model, z, mode="single"):
    if mode == "copies":
        return z.unsqueeze(1).expand(-1, model.K, -1)
    N, d = z.shape
    pad = _padding(model, N, model.K - 1, d, z.device)
    return z.unsqueeze(1) if pad is None else torch.cat([z.unsqueeze(1), pad], 1)

# ---------------------------------------------------------------- one episode
def _evict_rewrite(model, W, kmin, full, strength, owner, hosted, pol):
    """Closing-release (default OFF): eval-only eviction policies. 'strength' (the default)
    never reaches this function. 'reset' = victim row returned to its anchor before the new write
    (removes the ghost of the evicted item). 'merge' = reset + the victim row is first slerped into
    its most-cosine-similar surviving row with phi = s_v/(s_v+s_h) (zero free parameters)."""
    B = W.shape[0]
    ar = torch.arange(B, device=W.device)
    W = W.clone()
    if pol == "merge":
        Wn = F.normalize(W, dim=-1)
        uv = Wn[ar, kmin]
        c = torch.einsum("bkd,bd->bk", Wn, uv)
        c[ar, kmin] = -2.0
        host = c.argmax(-1)
        uh = Wn[ar, host]
        om = torch.acos(c[ar, host].clamp(-1 + 1e-6, 1 - 1e-6))
        sv, sh = strength[ar, kmin], strength[ar, host]
        phi = sv / (sv + sh).clamp_min(1e-9)
        sn = torch.sin(om).clamp_min(1e-6)
        mrg = (torch.sin((1 - phi) * om) / sn).unsqueeze(-1) * uh + (torch.sin(phi * om) / sn).unsqueeze(-1) * uv
        mrg = F.normalize(mrg, dim=-1) * model.cap_c
        W[ar[full], host[full]] = mrg[full]
        hosted[ar[full], owner[ar[full], host[full]]] = True
    W[ar[full], kmin[full]] = F.normalize(model.W_init.detach()[kmin[full]], dim=-1) * model.cap_c
    return W

def run_episode(model, bt, L, label, grad, memory=True, m_tok=1,
                cond_where="write", cond_eps=0.1, p_early=0.5, want_store=False):
    Z, Zc = bt["Z"], bt["Zc"]
    Zt = bt.get("Ztok", None)
    assert m_tok <= 1 or Zt is not None
    B, T, d = Z.shape
    early = bool(torch.rand(()).item() < p_early)
    W = model.W_init.unsqueeze(0).expand(B, -1, -1)
    excl = getattr(model, "alloc", "attn") in ("excl", "anchor")
    occ = torch.zeros(B, model.K, dtype=torch.bool, device=Z.device) if excl else None
    # F41: strength bookkeeping (only when forgetting is on)
    track = occ is not None and getattr(model, "tau0", 0.0) > 0
    strength = torch.zeros(B, model.K, device=Z.device) if track else None
    slot_s = torch.zeros(B, model.K, device=Z.device) if track else None
    owner = torch.full((B, model.K), -1, dtype=torch.long, device=Z.device) if track else None
    hosted = torch.zeros(B, T, dtype=torch.bool, device=Z.device) if track else None   # closing: merge-host flag
    raw, disp, last, cbars, stores = [], [], None, [], []
    _tsc = []
    stats = {"bite": [], "hit": [], "raw": [], "ang": [], "rad": [],
             "n50": [], "n90": [], "ggate": []}
    for t in range(T):
        with torch.no_grad():
            if getattr(model, "surprise_src", "reader") == "novelty":
                if t == 0:
                    raw.append(torch.ones(B, device=Z.device))
                else:
                    pv = F.normalize(Z[:, :t], dim=-1)
                    cc = (pv * F.normalize(Z[:, t:t+1], dim=-1)).sum(-1).max(-1).values
                    torch.randn_like(Zc[:, t])  # match reader-surprise RNG consumption
                    raw.append((1.0 - cc).clamp_min(0.0))
            else:
                raw.append(model.surprise(W.detach(), Zc[:, t], Z[:, t]))
        if not memory:
            continue
        if track:
            full = occ.all(-1)                                # F41: evict weakest when full
            if bool(full.any()):
                pol = getattr(model, "evict_policy", "strength")      # default == previous behaviour
                kmin = owner.argmin(-1) if pol == "lru" else strength.argmin(-1)
                if pol in ("reset", "merge"):
                    assert not grad, "--evict_policy reset/merge is eval-time only (use adv.py to adapt)"
                    W = _evict_rewrite(model, W, kmin, full, strength, owner, hosted, pol)
                occ[full, kmin[full]] = False
                owner[full, kmin[full]] = -1          # F42: evicted item loses residency
            occ_prev = occ.clone()
        Zi = Z[:, t:t + 1] if m_tok <= 1 else Zt[:, t]
        win = grad and (t == T - 1 or ((t < L) if early else (t >= T - L)))
        st = [] if (win and want_store) else None
        with torch.set_grad_enabled(win):
            g = getattr(model, "theta_grade", 0.0)
            if g > 0:
                with torch.no_grad():
                    b_t = model.eps + raw[-1] / model.s_ema.clamp_min(1e-6)
                    rho = model.eps + math.exp(-(T - 1 - t) / model.tau_r)
                    a_t = (b_t * rho).clamp(max=model.w_max) / model.w_max
                    if getattr(model, "grade_center", False):
                        if not hasattr(model, "a_ema"):
                            model.register_buffer("a_ema", torch.tensor(0.3, device=Z.device))
                        if model.training:
                            model.a_ema.mul_(0.99).add_(0.01 * a_t.mean())
                        c = model.a_ema.clamp_min(0.05)
                        _ts = (1.0 + g * (a_t - c) / c).clamp(0.4, 1.5)
                        if getattr(model, "grade_norm", False):
                            _ts = _ts / _ts.mean().clamp_min(1e-6)
                        model._tscale = _ts[:, None, None]
                    else:
                        model._tscale = (1.0 + g * (2.0 * a_t - 1.0)).clamp(0.4, 1.5)[:, None, None]
            if g > 0:
                _tsc.append(float(model._tscale.mean()))
            W1 = model.write(W, Zi, stats if win else None, store_out=st, occ=occ)
            model._tscale = 1.0
            if track:
                new = occ & ~occ_prev
                owner[torch.arange(B, device=Z.device), new.float().argmax(-1)] = t
                b_t = (model.eps + raw[-1].detach() / model.s_ema.clamp_min(1e-6))
                slot_s[new] = b_t.unsqueeze(-1).expand(B, model.K)[new]
                strength[new] = (1.0 + model.strength_s * b_t).unsqueeze(-1).expand(B, model.K)[new]
                W1 = model.decay_step(W1, occ, slot_s)
                tau = model.tau0 * (1.0 + model.decay_s * slot_s)
                strength = strength * torch.where(occ, torch.exp(-1.0 / tau),
                                                  torch.ones_like(strength))
        if win:
            disp.append((W1 - W).norm(dim=-1).mean().detach())
            if cond_where == "write":
                cbars.append(cond_barrier(W1, cond_eps))
            if st:
                stores.extend(st)
        if t == T - 1:
            last = (W, W1, Zi)
        W = W1
    w, b = model.item_weights(model.norm_surprise(torch.stack(raw, 1)), label)
    if grad and memory and W.requires_grad:
        W.retain_grad()
    if cbars:
        cbar = torch.stack(cbars).mean()
    elif grad and memory and W.requires_grad:
        cbar = cond_barrier(W, cond_eps)
    else:
        cbar = torch.zeros((), device=Z.device)
    if track:                                             # F42: item still resident?
        valid = owner >= 0
        resident = (F.one_hot(owner.clamp_min(0), T).bool() & valid.unsqueeze(-1)).any(1)
    else:
        resident = None
    if _tsc and not grad:
        print(f"  [grade] mean_tscale {sum(_tsc)/len(_tsc):.3f} (1.0 = budget-neutral)")
    nrows = occ.float().sum(-1).mean() if occ is not None else torch.zeros((), device=Z.device)
    mean = lambda xs: torch.stack(xs).mean() if xs else torch.zeros((), device=Z.device)
    return W, dict(w=w, b=b, disp=mean(disp), bite=mean(stats["bite"]),
                   hit=mean(stats["hit"]), raw=mean(stats["raw"]),
                   ang=mean(stats["ang"]), rad=mean(stats["rad"]),
                   n50=mean(stats["n50"]), n90=mean(stats["n90"]),
                   ggate=mean(stats["ggate"]), nrows=nrows,
                   cbar=cbar, store=mean(stores), last=last, resident=resident,
                   hosted=hosted if track else None)

# ---------------------------------------------------------------- losses
def probe_meta(bt, w_item, w_abs=1.0):
    d = bt["q"].shape[-1]
    q, z, ab = bt["q"].reshape(-1, d), bt["z"].reshape(-1, d), bt["absent"].reshape(-1)
    w = w_item.gather(1, bt["t_idx"].clamp_min(0)).masked_fill(bt["absent"], w_abs).reshape(-1)
    return q, z, ab, w

def expand_state(W, B, P):
    K, d = W.shape[1], W.shape[2]
    return W.unsqueeze(1).expand(B, P, K, d).reshape(B * P, K, d)

def retention_loss(model, W, bt, w_item, x0=None, t=None):
    B, P, _ = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item, getattr(model, "w_abs", 1.0))
    if x0 is None:
        x0 = model.x0_of(q)
    if t is None:
        t = model.sample_t(w, ab).unsqueeze(-1)
    return (w * model.err(expand_state(W, B, P), t, q, z, x0)).mean()

def identifiability_loss(model, W, bt, w_item, rho_id=0.5):
    B, P, _ = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item, getattr(model, "w_abs", 1.0))
    x0 = model.x0_of(q)
    t = model.sample_t(w, ab).unsqueeze(-1)
    e_own = model.err(expand_state(W, B, P), t, q, z, x0)
    e_swap = model.err(expand_state(W.roll(1, 0), B, P), t, q, z, x0).detach()
    with torch.no_grad():
        Wi = expand_state(model.W_init.unsqueeze(0).expand(B, -1, -1), B, P)
        e_free = model.err(Wi, t, q, z, x0)
        e_or = model.err(oracle_state(model, z, "single"), t, q, z, x0)
        margin = rho_id * (e_free - e_or).clamp_min(0)
    gap = e_swap - e_own
    return (w * (margin - gap).clamp_min(0)).mean(), gap.mean().detach()

def probe_terms(model, W, bt, w_item, p_teach=0.0, oracle_train="copies", p_single=0.0):
    if p_teach > 0:
        use = torch.rand(W.shape[0], 1, 1, device=W.device) < p_teach
        W = torch.where(use, teacher_state(model, bt["Z"]), W)
    B, P, _ = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item, getattr(model, "w_abs", 1.0))
    x0 = model.x0_of(q)
    t = model.sample_t(w, ab).unsqueeze(-1)
    L_read = (w * model.err(expand_state(W, B, P), t, q, z, x0)).mean()
    if oracle_train == "single" or p_single <= 0.0:
        Wo = oracle_state(model, z, oracle_train)
    elif p_single >= 1.0:
        Wo = oracle_state(model, z, "single")
    else:
        us = torch.rand(z.shape[0], 1, 1, device=z.device) < p_single
        Wo = torch.where(us, oracle_state(model, z, "single"), oracle_state(model, z, "copies"))
    L_or = model.err(Wo, torch.rand_like(t), q, z, x0).mean()
    return L_read, L_or

def scaffold_loss(model, W, bt, n):
    B, T, d = bt["Z"].shape
    n = min(n, T)
    q, z = bt["Zc"][:, -n:].reshape(-1, d), bt["Z"][:, -n:].reshape(-1, d)
    x0 = model.x0_of(q)
    t = torch.rand(B * n, 1, device=W.device)
    return model.err(expand_state(W, B, n), t, q, z, x0).mean()

def reflow_loss(model, last):
    W0, W1, Zl = last
    t = torch.rand(W0.shape[0], 1, 1, device=W0.device)
    Wbar = (1 - t) * W0.detach() + t * W1.detach()
    return ((model.writer(Wbar, t.squeeze(-1), Zl) - (W1.detach() - W0.detach())) ** 2).mean()

def inner_teacher(model, W0, bt, w_item, P=3, trust=0.3):
    """F38: NORMALIZED GEODESIC DESCENT. Step a fixed angle trust/P in the unit
    tangent descent direction (no eta hyperparameter); gate on relative improvement."""
    W0 = W0.detach()
    q, z, ab, w = probe_meta(bt, w_item, getattr(model, "w_abs", 1.0))
    x0 = model.x0_of(q)
    t = model.sample_t(w, ab).unsqueeze(-1)
    rp = list(model.reader.parameters())
    req = [p.requires_grad for p in rp]
    for p in rp:
        p.requires_grad_(False)
    try:
        with torch.no_grad():
            L0 = retention_loss(model, W0, bt, w_item, x0=x0, t=t)
        W, th = W0.clone(), trust / P
        for _ in range(P):
            W = W.detach().requires_grad_(True)
            L = retention_loss(model, W, bt, w_item, x0=x0, t=t)
            g, = torch.autograd.grad(L, W)
            u = F.normalize(W.detach(), dim=-1)
            gt = g - (g * u).sum(-1, keepdim=True) * u
            d = -gt / _tnorm(gt).clamp_min(1e-12)
            W = model.cap(math.cos(th) * u + math.sin(th) * d, model.cap_c)
        D = W.detach() - W0
        n = D.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        Wstar = model.cap(W0 + D * (trust / n).clamp(max=1.0), model.cap_c)
        with torch.no_grad():
            L1 = retention_loss(model, Wstar, bt, w_item, x0=x0, t=t)
        gain = ((L0 - L1) / L0.clamp_min(1e-9)).detach()
    finally:
        for p, r in zip(rp, req):
            p.requires_grad_(r)
    return Wstar.detach(), D.norm(dim=-1).mean().detach(), gain

def teach_loss(model, last, Wstar):
    W0, _, Zl = last
    t = torch.rand(W0.shape[0], 1, 1, device=W0.device)
    Wbar = (1 - t) * W0.detach() + t * Wstar
    return ((model.writer(Wbar, t.squeeze(-1), Zl) - (Wstar - W0.detach())) ** 2).mean()

def to_dev(bt, dev):
    return {k: v.to(dev) for k, v in bt.items()}

# ---------------------------------------------------------------- probes
@torch.no_grad()
def reader_readiness(model, bt, w_item):
    B, P, d = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item, getattr(model, "w_abs", 1.0))
    x0 = model.x0_of(q)
    t = model.sample_t(w, ab).unsqueeze(-1)
    Wi = expand_state(model.W_init.unsqueeze(0).expand(B, -1, -1), B, P)
    Wt = expand_state(teacher_state(model, bt["Z"]), B, P)
    ei = (w * model.err(Wi, t, q, z, x0)).mean()
    et = (w * model.err(Wt, t, q, z, x0)).mean()
    return ((ei - et) / ei.clamp_min(1e-6)).item()

@torch.no_grad()
def z_dependence(model, W, Z):
    B = W.shape[0]
    if B < 2:
        return float("nan")
    t0 = torch.zeros(B, 1, device=W.device)
    v1 = model.writer(W, t0, Z)
    v2 = model.writer(W, t0, Z.roll(1, 0))
    return ((v1 - v2).norm() / v1.norm().clamp_min(1e-6)).item()

@torch.no_grad()
def write_selectivity(model, W, Z):
    blk = model.writer.blocks[0]
    if blk.wh is None:
        return float("nan")
    e = model.writer.t(torch.zeros(W.shape[0], 1, device=W.device))
    h = blk.n2(W * model.writer.s, e)
    _, a = blk.wh(h, model.writer.zin(Z), return_attn=True)
    return a.max(-1).values.mean().item()

@torch.no_grad()
def write_diagnostics(model, W, Z):
    """F36 monitors (allocation-free). radf: radial fraction of writer velocity.
    bwh/bmlp: block-0 branch norms. walign: magnitude-weighted cos(net write, z)."""
    B = W.shape[0]
    t0 = torch.zeros(B, 1, device=W.device)
    v = model.writer(W, t0, Z)
    u = F.normalize(W, dim=-1)
    vr = (v * u).sum(-1, keepdim=True) * u
    radf = (vr.norm(dim=-1).mean() / v.norm(dim=-1).mean().clamp_min(1e-12)).item()
    blk = model.writer.blocks[0]
    if blk.wh is None:
        return radf, float("nan"), float("nan"), float("nan")
    e = model.writer.t(t0)
    H = W * model.writer.s
    if blk.use_sa:
        h = blk.n1(H, e)
        H = H + blk.g1 * bnorm(blk.sa(h, h, h, need_weights=False)[0])
    wh_b = blk.g2 * bnorm(blk.wh(blk.n2(H, e), model.writer.zin(Z)))
    mlp_b = blk.g3 * bnorm(blk.mlp(blk.n3(H + wh_b, e)))
    d = model.write(W, Z) - W
    z = F.normalize(Z.mean(1), dim=-1).unsqueeze(1)
    mag = d.norm(dim=-1)
    align = (F.normalize(d, dim=-1) * z).sum(-1)
    walign = ((align * mag).sum(-1) / mag.sum(-1).clamp_min(1e-12)).mean().item()
    return radf, wh_b.norm(dim=-1).mean().item(), mlp_b.norm(dim=-1).mean().item(), walign

def _wproj_norm(model):
    vs = [(blk.wh.o.weight if blk.wh is not None else blk.ca.out_proj.weight).detach().norm()
          for blk in model.writer.blocks]
    return torch.stack(vs).mean().item()

@torch.no_grad()
def attn_probe(model, bt, dev, grid=(0.15, 0.50, 0.85)):
    B, P, d = bt["q"].shape
    Tc = bt["Z"].shape[1]
    Wp = expand_state(teacher_state(model, bt["Z"]), B, P)
    q, z = bt["q"].reshape(-1, d), bt["z"].reshape(-1, d)
    ti = bt["t_idx"].reshape(-1) - max(0, Tc - Wp.shape[1])   # F42: teacher = last K
    keep = ti >= 0
    if keep.sum() == 0:
        return torch.full((2 * len(grid),), float("nan"), device=dev)
    x0 = model.x0_of(q)
    tgt_out, pad_out = [], []
    for tv in grid:
        t = torch.full((q.shape[0], 1), tv, device=dev)
        xt = (1 - t) * x0 + t * z
        _, aw = model.reader(xt, t, q, Wp, return_attn=True)
        mass = aw.mean(1).squeeze(1)
        tgt = mass.gather(1, ti.clamp_min(0).unsqueeze(1)).squeeze(1)
        tgt_out.append(tgt[keep].mean())
        pad_out.append(mass[:, min(Tc, Wp.shape[1]):].sum(1)[keep].mean())
    return torch.stack(tgt_out + pad_out)

def teacher_state_sel(model, Z, w=None, mode="recent"):
    """F45: at T>K, 'recent' keeps the last K (a recency POLICY);
    'importance' keeps the top-K by importance (offline ORACLE ceiling).
    T<=K is unchanged either way."""
    B, T, d = Z.shape
    if T <= model.K or mode != "importance" or w is None:
        return teacher_state(model, Z)
    idx = w.topk(model.K, dim=1).indices.sort(dim=1).values
    return torch.gather(Z, 1, idx.unsqueeze(-1).expand(-1, -1, d))

@torch.no_grad()
def _collect_dump(R, model, ep, bt, info, q, z, ab, keep, u, u0, bi, dev):
    """Closing-release (default OFF; only when args.dump_probes). Per-probe vectors for the
    gist/intrusion taxonomy. Draws NO global RNG (null set uses a private generator)."""
    B, P, d = bt["q"].shape
    T = bt["Z"].shape[1]
    ti = bt["t_idx"].clamp_min(0)
    Zn = F.normalize(bt["Z"], dim=-1)
    zt = Zn.gather(1, ti.unsqueeze(-1).expand(-1, -1, d))
    sim = torch.einsum("bpd,btd->bpt", zt, Zn).masked_fill(F.one_hot(ti, T).bool(), -2.0)
    res = info.get("resident")
    res = torch.ones(B, T, dtype=torch.bool, device=dev) if res is None else res
    hst = info.get("hosted")
    hst = torch.zeros(B, T, dtype=torch.bool, device=dev) if hst is None else hst
    j_any = sim.argmax(-1)
    j_res = sim.masked_fill(~res.unsqueeze(1), -2.0).argmax(-1)
    take = lambda j: Zn.gather(1, j.unsqueeze(-1).expand(-1, -1, d)).reshape(B * P, d)
    items = dict(U=u, U0=u0, Q=q, ZT=F.normalize(z, dim=-1),
                 ZR_any=take(j_any), ZR_res=take(j_res),
                 res_probe=res.gather(1, ti).reshape(-1), host_probe=hst.gather(1, ti).reshape(-1),
                 t_idx=bt["t_idx"].reshape(-1))
    for k, v in items.items():
        R.setdefault("D_" + k, []).append(v[keep])
    R.setdefault("A_U", []).append(u[ab]); R.setdefault("A_U0", []).append(u0[ab])
    R.setdefault("A_Q", []).append(q[ab])
    if bi == 0:                                    # null set: 64 random corpus passages, private RNG
        g = torch.Generator().manual_seed(4242)
        idx = torch.randint(ep.z.shape[0], (64,), generator=g)
        R["D_ZN"] = [F.normalize(ep.z[idx].to(dev), dim=-1)]

# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, ep, args, dev, n_batches=8, n_xi=4, m_min=0.1):
    model.eval()
    grid = torch.tensor([.06, .19, .31, .44, .56, .69, .81, .94], device=dev)
    lo, hi = grid <= .25, grid >= .75
    heur_audit = getattr(args, "heur_audit", False) and not args.no_memory
    dump = bool(getattr(args, "dump_probes", ""))
    names = ("mem", "abl", "shuf", "teach") + (("heur",) if heur_audit else ())
    R = {k: [] for k in ("cos_q", "seg", "delay", "margin", "b", "cl",
                         "absent_cos", "absent_cos0", "attn", "K")}
    for c in names:
        for k in ("cos_", "cos0_", "C_", "F_"):
            R[k + c] = []
    for bi in range(n_batches):
        bt = to_dev(ep.batch(args.B), dev)
        W, info = run_episode(model, bt, args.L, args.label, grad=False,
                              memory=not args.no_memory, m_tok=args.m_tok)
        B, P, d = bt["q"].shape
        rep = lambda X: expand_state(X, B, P)
        q, z, ab = bt["q"].reshape(-1, d), bt["z"].reshape(-1, d), bt["absent"].reshape(-1)
        mar = bt["margin"].reshape(-1)
        keep = mar >= m_min
        conds = {"mem": rep(W), "abl": rep(model.W_init.unsqueeze(0).expand(B, -1, -1)),
                 "shuf": rep(W.roll(1, 0)), "teach": rep(teacher_state_sel(model, bt["Z"], info["w"], getattr(args, "teacher_sel", "recent")))}
        x0s = [model.x0_of(q) for _ in range(n_xi)]
        xr = model.x0_of(q)
        if heur_audit:
            # F41: floor state for the SAME episode. RNG forked AFTER the main
            # x0 draws, so the main stream (and CRN pairing with p25) is intact.
            with torch.random.fork_rng(devices=[dev] if dev == "cuda" else []):
                wm0, am0 = model.writer_mode, model.alloc
                model.writer_mode, model.alloc = "heur", "anchor"
                Wh, _ = run_episode(model, bt, args.L, args.label, grad=False,
                                    memory=True, m_tok=args.m_tok)
                model.writer_mode, model.alloc = wm0, am0
            conds["heur"] = rep(Wh)

        def profile(Wc):
            e = torch.zeros(q.shape[0], len(grid), device=dev)
            for x0 in x0s:
                for g, t in enumerate(grid):
                    e[:, g] += model.err(Wc, t.expand(q.shape[0], 1), q, z, x0)
            return e / n_xi

        e_or = profile(oracle_state(model, z, args.oracle_eval))
        for c in names:
            tl = profile(conds[c]) - e_or
            u = model.read(conds[c], q, x0=xr)
            u0 = model.read(conds[c], q, x0=q)
            R["C_" + c].append(tl[:, lo].mean(1)[keep]); R["F_" + c].append(tl[:, hi].mean(1)[keep])
            R["cos_" + c].append((u * z).sum(-1)[keep]); R["cos0_" + c].append((u0 * z).sum(-1)[keep])
            if c == "mem":
                R["absent_cos"].append((u * q).sum(-1)[ab]); R["absent_cos0"].append((u0 * q).sum(-1)[ab])
                if dump:
                    _collect_dump(R, model, ep, bt, info, q, z, ab, keep, u, u0, bi, dev)
        R["cos_q"].append((q * z).sum(-1)[keep])
        R["seg"].append(torch.arange(P, device=dev).expand(B, P).reshape(-1)[keep])
        R["delay"].append(bt["delay"].reshape(-1)[keep])
        R["margin"].append(mar[keep])
        R["cl"].append(bt["home"].unsqueeze(1).expand(B, P).reshape(-1)[keep])
        R["b"].append(info["b"].gather(1, bt["t_idx"].clamp_min(0)).reshape(-1)[keep])
        R.setdefault("w", []).append(info["w"].gather(1, bt["t_idx"].clamp_min(0)).reshape(-1)[keep])
        R.setdefault("cos_x0", []).append((F.normalize(xr, dim=-1) * z).sum(-1)[keep])
    R["attn"].append(attn_probe(model, bt, dev))
    R["K"].append(torch.tensor([float(args.K)], device=dev))
    model.train()
    return {k: torch.cat(v) for k, v in R.items()}

def eval_fixed(model, ep, args, dev):
    """F43: fixed eval probes + read noise, independent of training history.
    Default off so existing runs stay bit-identical."""
    if not getattr(args, "fixed_eval", False):
        return evaluate(model, ep, args, dev)
    st_py = random.getstate()
    with torch.random.fork_rng(devices=[dev] if dev == "cuda" else []):
        random.seed(999); torch.manual_seed(999)
        ep.rng = random.Random(999); ep.g = torch.Generator().manual_seed(999)
        try:
            return evaluate(model, ep, args, dev)
        finally:
            random.setstate(st_py)

# ---------------------------------------------------------------- audit helpers
def cluster_ci(x, y, cl, n_boot=2000, seed=0):
    if x.numel() < 2:
        return float("nan"), float("nan"), float("nan")
    dv = (x - y).double()
    ids, inv = torch.unique(cl, return_inverse=True)
    n = int(ids.numel())
    if n < 2:
        return dv.mean().item(), float("nan"), float("nan")
    z0 = torch.zeros(n, dtype=torch.float64, device=dv.device)
    s = z0.clone().index_add_(0, inv, dv)
    k = z0.clone().index_add_(0, inv, torch.ones_like(dv))
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(n, (n_boot, n), generator=g).to(dv.device)
    bs = s[idx].sum(1) / k[idx].sum(1).clamp_min(1e-9)
    qq = torch.quantile(bs, torch.tensor([0.025, 0.975], dtype=torch.float64, device=dv.device))
    return dv.mean().item(), qq[0].item(), qq[1].item()

def did(Fe, Ce, lab, delay, mar, db=3, min_cell=8):
    nan = (float("nan"), float("nan"), 0, 0)
    if Fe.numel() < min_cell:
        return nan
    qm = torch.quantile(mar, torch.tensor([1 / 3, 2 / 3], device=mar.device))
    mb = torch.bucketize(mar, qm)
    dbin = torch.div(delay, db, rounding_mode="floor")
    sF = sC = n = 0.0
    cells = 0
    for k in dbin.unique():
        for j in range(3):
            c = (dbin == k) & (mb == j)
            if c.sum() < min_cell:
                continue
            high = lab[c] > lab[c].median()
            if high.all() or (~high).all():
                continue
            sF += ((Fe[c][~high].mean() - Fe[c][high].mean()) * c.sum()).item()
            sC += ((Ce[c][~high].mean() - Ce[c][high].mean()) * c.sum()).item()
            n += c.sum().item(); cells += 1
    return (sF / n, sC / n, cells, int(n)) if n else nan

def report(R, P, tag, db=3, n_boot=2000):
    cq = R["cos_q"]
    Kv = int(R["K"][0].item()) if "K" in R and R["K"].numel() else 32
    print(f"\n[{tag}] {cq.numel()} probes (margin >= 0.1) | identity u=q: cos(q,z) = {cq.mean():.3f}")
    print(f"  {'state used at read':<26}{'cos(u,z)':>9}{'cos s=0':>9}{'gain':>8}{'C':>9}{'F':>9}")
    rows = [("mem", "W (written)"), ("abl", "W_init (no writes)"),
            ("shuf", "W of other episode"), ("teach", "teacher (perfect slots)")]
    if "cos_heur" in R:
        rows.append(("heur", "heur (geometry floor)"))
    for c, nm in rows:
        cz = R["cos_" + c]
        print(f"  {nm:<26}{cz.mean():9.3f}{R['cos0_' + c].mean():9.3f}{(cz - cq).mean():8.3f}"
              f"{R['C_' + c].mean():9.3f}{R['F_' + c].mean():9.3f}")
    ncl = R["cl"].unique().numel()
    print(f"  paired contrasts, home-book-clustered bootstrap {n_boot}x, {ncl} clusters (CRN reads):")
    stats = {}
    for c, nm in (("abl", "mem - W_init  (generic)"), ("shuf", "mem - other ep (CONTENT)")):
        a, al, ah = cluster_ci(R["cos_mem"], R["cos_" + c], R["cl"], n_boot)
        b, bl, bh = cluster_ci(R["cos0_mem"], R["cos0_" + c], R["cl"], n_boot)
        stats[c] = dict(a=a, lo=al, hi=ah, b=b, blo=bl, bhi=bh)
        print(f"    {nm:<26} sampled {a:+.4f} [{al:+.4f},{ah:+.4f}]   sigma=0 {b:+.4f} [{bl:+.4f},{bh:+.4f}]")
    h, hl, hh = cluster_ci(R["cos0_teach"], R["cos0_abl"], R["cl"], n_boot)
    stats["headroom"] = h
    print(f"    {'teacher - W_init (HEADROOM)':<26} sigma=0 {h:+.4f} [{hl:+.4f},{hh:+.4f}]")
    if "cos_heur" in R:
        # F41: the handoff ratchet. mem - heur > 0 (CI) = learned beats floor.
        a, al, ah = cluster_ci(R["cos_mem"], R["cos_heur"], R["cl"], n_boot)
        b, bl, bh = cluster_ci(R["cos0_mem"], R["cos0_heur"], R["cl"], n_boot)
        stats["floor_gap"] = dict(a=a, lo=al, hi=ah, b=b, blo=bl, bhi=bh)
        print(f"    {'mem - heur (LEARNED-FLOOR)':<26} sampled {a:+.4f} [{al:+.4f},{ah:+.4f}]   sigma=0 {b:+.4f} [{bl:+.4f},{bh:+.4f}]")
        b, bl, bh = cluster_ci(R["cos0_heur"], R["cos0_shuf"], R["cl"], n_boot)
        stats["heur"] = dict(b=b, blo=bl, bhi=bh)
        print(f"    {'heur - other ep (FLOOR CONTENT)':<26} sigma=0 {b:+.4f} [{bl:+.4f},{bh:+.4f}]")
    if "attn" in R and R["attn"].numel() >= 2:
        a = R["attn"].tolist(); nh = len(a) // 2
        tg, pd = a[:nh], a[nh:]
        print("  attn on TARGET row  (perfect slots, t=.15/.50/.85): "
              + " ".join(f"{x:.3f}" for x in tg) + f"   [uniform 1/K = {1.0/Kv:.3f}]")
        print("  attn on PADDING rows (constant W_init):             "
              + " ".join(f"{x:.3f}" for x in pd))
        if sum(pd) / nh > 0.8 and sum(tg) / nh < 0.05:
            print("    -> CONSTANT-INPUT SHORTCUT: reader locks onto W_init padding. Try --rand_pad.")
    if not (h > 0.02):
        print("    WARNING: headroom ~ 0 -> reader not state-sensitive yet; C/F and S_b NOT interpretable.")
    if R["C_mem"].numel() and R["C_mem"].mean().item() < 0:
        print("    NOTE: mean C_mem < 0 -> the oracle 'floor' is not yet a floor.")
    for c in ("mem", "abl", "teach"):
        g = [(R["cos_" + c] - cq)[R["seg"] == k].mean().item() for k in range(P)]
        print(f"  gain by delay (long->short), {c}: " + " ".join(f"{x:6.3f}" for x in g))
    if R.get("cos_x0") is not None and R["cos_x0"].numel():
        cx = R["cos_x0"]
        print(f"  read START cos(x0,z) = {cx.mean():.3f} (clean cue {cq.mean():.3f}) | "
              f"gain over START: mem {(R['cos_mem'] - cx).mean():+.3f}")
    if R.get("w") is not None and R["w"].numel():
        wq = torch.quantile(R["w"], torch.tensor([.2, .4, .6, .8], device=R["w"].device))
        wb = torch.bucketize(R["w"], wq)
        print("  importance quintile (low->high): cos | std | frac>0.9 | gap vs TEACH mean/std | kappa h=0.1")
        for k in range(5):
            m = wb == k
            if int(m.sum()) < 5:
                continue
            c = R["cos_mem"][m]; e = 1.0 - c
            kap = torch.exp(-e.pow(2) / 0.02).mean()
            g = c - R["cos_teach"][m]
            print(f"    q{k+1}: {c.mean():.3f} | {c.std():.3f} | "
                  f"{(c > 0.9).float().mean():.3f} | {g.mean():+.3f}/{g.std():.3f} | "
                  f"{kap:.3f}  (n={int(m.sum())})")
    if R["absent_cos"].numel():
        a, a0 = R["absent_cos"].mean().item(), R["absent_cos0"].mean().item()
        print(f"  absent probes: cos(u,q) sample {a:.3f} | sigma=0 {a0:.3f}   gate (>= 0.95): {'PASS' if a >= 0.95 else 'not yet'}")
    dF, dC, cells, n = did(R["F_mem"], R["C_mem"], R["b"], R["delay"], R["margin"], db)
    print(f"  audit (delay bin {db} x margin tercile; {cells} cells, n={n}): "
          f"dF_b = {dF:.4f}  dC_b = {dC:.4f}  S_b = {dF - dC:.4f}")
    print("    goal needs dF_b > 0 AND dC_b ~ 0; S_b > 0 driven by dC_b < 0 is a FAILURE."
          " Compare full / unif / scram / cue-only.")
    print("    rho == f(delay) in item_weights -> S_rho not identifiable; do not report it.")
    return stats

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="gut_minilm.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--S_w", type=int, default=3)
    ap.add_argument("--S_r", type=int, default=6)
    ap.add_argument("--kappa", type=float, default=2.0)
    ap.add_argument("--grade_norm", action="store_true",
                    help="renormalize tscale to batch mean 1 -> exact budget neutrality")
    ap.add_argument("--grade_center", action="store_true",
                    help="center grading on an EMA of importance -> mean_tscale ~ 1 (budget-neutral)")
    ap.add_argument("--theta_grade", type=float, default=0.0,
                    help="D1: grade per-item write angle by importance; 0 = uniform (bit-identical)")
    ap.add_argument("--surprise_src", choices=["reader","novelty"], default="reader",
                    help="D2: novelty = 1 - max cos to prior items (reader-independent)")
    ap.add_argument("--p_uniform", type=float, default=0.2,
                    help="F44: prob of uniform t. 1.0 decouples importance from t-coverage")
    ap.add_argument("--x0_mode", choices=["ambient","unit","geodesic"], default="ambient",
                    help="F44: read-start noise geometry (ambient is legacy)")
    ap.add_argument("--tau_r", type=float, default=10.0,
                    help="delay-kernel scale in items; scale with T to deconfound recency")
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--sigma_cue", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_w", type=float, default=3e-4)
    ap.add_argument("--lr_warm_ramp", type=int, default=200)
    ap.add_argument("--cap_c", type=float, default=1.0)
    ap.add_argument("--cap_mode", choices=["sphere", "proj", "tanh"], default="sphere")
    ap.add_argument("--no_tangent", action="store_true")
    ap.add_argument("--step_mode", choices=["geodesic", "euler"], default="geodesic")
    ap.add_argument("--theta_write", type=float, default=0.5)
    ap.add_argument("--lam_v", type=float, default=0.05)
    ap.add_argument("--lam_v_hinge", action="store_true",
                    help="F36: price only velocity ABOVE tmax (constraint); free movement below the cap")
    ap.add_argument("--lam_rad", type=float, default=0.0,
                    help="F37: penalize squared radial fraction of writer velocity (direction-only)")
    ap.add_argument("--alloc", choices=["attn", "excl", "anchor"], default="attn",
                    help="F40: excl = one item per slot via occupancy mask; "
                         "F41: anchor = allocate by cos(z, W_init) (frozen geometry)")
    ap.add_argument("--writer", choices=["learn", "heur", "resid"], default="learn",
                    help="F41: heur = parameter-free tangent-to-z write (reader-only training); "
                         "resid = v_heur + alpha*v_learn with alpha ramp")
    ap.add_argument("--alpha_steps", type=int, default=2000,
                    help="F41: resid alpha 0->1 over this many post-warm steps")
    ap.add_argument("--tau0", type=float, default=0.0,
                    help="F41: forgetting half-life scale in items (0 = off); drift toward anchor")
    ap.add_argument("--decay_s", type=float, default=1.0,
                    help="F41: surprise scaling of half-life: tau = tau0*(1+decay_s*s)")
    ap.add_argument("--decay_cap", type=float, default=0.05,
                    help="F41: max forgetting angle (rad) per item")
    ap.add_argument("--heur_audit", action="store_true",
                    help="F41: add the anchor+heur floor as a 5th eval state (RNG-forked, CRN-safe)")
    ap.add_argument("--teacher_sel", choices=["recent","importance"], default="recent",
                    help="F45: T>K teacher = recency policy (recent) or offline oracle (importance)")
    ap.add_argument("--fixed_eval", action="store_true",
                    help="F43: identical eval probes/noise at every eval and run")
    ap.add_argument("--strength_s", type=float, default=1.0,
                    help="F42: surprise weight in initial eviction strength; 0 = pure LRU")
    ap.add_argument("--w_abs", type=float, default=1.0,
                    help="weight on absent probes (stay-on-cue); 1.0 = bit-identical")
    ap.add_argument("--write_head", choices=["transposed", "legacy"], default="transposed")
    ap.add_argument("--ls_init", type=float, default=1.0)
    ap.add_argument("--wscale", type=float, default=1.0)
    ap.add_argument("--no_zinit", action="store_true")
    ap.add_argument("--sa", action="store_true")
    ap.add_argument("--learn_winit", action="store_true")
    ap.add_argument("--lam_cond", type=float, default=0.02)
    ap.add_argument("--cond_eps", type=float, default=0.1)
    ap.add_argument("--cond_where", choices=["write", "endpoint"], default="write")
    ap.add_argument("--no_cond_hinge", action="store_true",
                    help="F35 A/B: restore the always-on barrier (drives W to a fixed orthonormal frame)")
    ap.add_argument("--p_early", type=float, default=0.5)
    ap.add_argument("--lam_div", type=float, default=0.0)
    ap.add_argument("--lam_store", type=float, default=1.0)
    ap.add_argument("--lam_id", type=float, default=1.0)
    ap.add_argument("--rho_id", type=float, default=0.5)
    ap.add_argument("--oracle_train", choices=["copies", "single"], default="copies")
    ap.add_argument("--oracle_eval", choices=["copies", "single"], default="single")
    ap.add_argument("--oracle_mode", choices=["copies", "single"], default=None)
    ap.add_argument("--oracle_anneal", type=int, default=0)
    ap.add_argument("--rand_pad", action="store_true")
    ap.add_argument("--m_tok", type=int, choices=[1, 3], default=1)
    ap.add_argument("--clip", choices=["group", "joint"], default="group")
    ap.add_argument("--lam_cap", type=float, default=1e-3)
    ap.add_argument("--lam_or", type=float, default=0.25)
    ap.add_argument("--lam_str", type=float, default=0.0)
    ap.add_argument("--warm_steps", type=int, default=1800)
    ap.add_argument("--p_teach", type=float, default=1.0)
    ap.add_argument("--p_teach_min", type=float, default=0.25)
    ap.add_argument("--teach_steps", type=int, default=1500)
    ap.add_argument("--lam_teach", type=float, default=0.0)
    ap.add_argument("--teach_P", type=int, default=3)
    ap.add_argument("--teach_trust", type=float, default=0.3)
    ap.add_argument("--teach_start", type=int, default=500)
    ap.add_argument("--teach_min", type=float, default=0.02,
                    help="deprecated: admission now uses --teach_gain (F38)")
    ap.add_argument("--teach_gain", type=float, default=0.02,
                    help="F38: admit writer target on RELATIVE retention improvement")
    ap.add_argument("--lam_scaf", type=float, default=1.0)
    ap.add_argument("--scaf_steps", type=int, default=2500)
    ap.add_argument("--n_scaf", type=int, default=3)
    ap.add_argument("--T0", type=int, default=4)
    ap.add_argument("--curr_steps", type=int, default=1000)
    ap.add_argument("--match_db", type=int, default=3)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--label", choices=["full", "unif", "scram"], default="full")
    ap.add_argument("--no_memory", action="store_true")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--abort_on_collapse", action="store_true")
    ap.add_argument("--save", default="")
    ap.add_argument("--save_all", action="store_true")
    ap.add_argument("--load", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evict_policy", choices=["strength", "lru", "reset", "merge"], default="strength",
                    help="closing release, eval-time: strength = unchanged default; lru = oldest write; "
                         "reset = strength victim, row reset to anchor; merge = reset + slerp victim into nearest survivor")
    ap.add_argument("--dump_probes", default="",
                    help="closing release: write per-probe vectors/flags of the FINAL eval to this .npz")
    args = ap.parse_args()
    assert args.P <= args.T0 <= args.T
    assert args.T <= args.K or (args.tau0 > 0 and args.alloc in ("excl", "anchor")), \
        "T>K requires eviction: --tau0>0 and --alloc excl/anchor"
    assert args.theta_write > 0 and args.cond_eps > 0 and args.wscale > 0
    assert 0.0 <= args.p_early <= 1.0 and 0.0 <= args.rho_id <= 1.0
    # F41/F40 guards: exclusion/anchor need the transposed head (legacy ignores
    # `free` and would silently disable the mask); heur/resid need a locked row.
    if args.alloc in ("excl", "anchor"):
        assert args.write_head == "transposed", "--alloc excl/anchor requires --write_head transposed"
    if args.writer in ("heur", "resid"):
        assert args.alloc in ("excl", "anchor"), "--writer heur/resid requires --alloc excl or anchor"
    if args.tau0 > 0:
        assert args.alloc in ("excl", "anchor"), "--tau0 requires occupancy (--alloc excl or anchor)"
    assert args.tau0 >= 0 and args.decay_cap > 0 and args.alpha_steps >= 0
    if args.oracle_mode is not None:
        args.oracle_train = args.oracle_eval = args.oracle_mode
    if args.no_memory:
        args.p_teach, args.lam_scaf, args.lam_teach = 0.0, 0.0, 0.0
        args.lam_id = args.lam_store = 0.0
        args.lam_div = args.lam_cond = args.lam_v = args.lam_rad = 0.0
        args.warm_steps, args.p_teach_min = 0, 0.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    cbar_orth = -args.K * math.log(1.0 + args.cond_eps)
    cbar_rank1 = -(math.log(args.K + args.cond_eps) + (args.K - 1) * math.log(args.cond_eps))
    cbar_mid = 0.5 * (cbar_orth + cbar_rank1)
    tmax = args.theta_write / args.S_w

    tr = Episodes(args.cache, T=args.T, n_probe=args.P, sigma_cue=args.sigma_cue, seed=args.seed)
    ev = copy.copy(tr)
    ev.rng, ev.g = random.Random(999), torch.Generator().manual_seed(999)
    held = {b for b in tr.books if b % 10 == 0}
    ev.books, ev.big = [b for b in tr.books if b in held], [b for b in tr.big if b in held]
    tr.books, tr.big = [b for b in tr.books if b not in held], [b for b in tr.big if b not in held]
    assert tr.big and ev.big

    model = CFMMEM(K=args.K, S_w=args.S_w, S_r=args.S_r, kappa=args.kappa, sigma=args.sigma, tau_r=args.tau_r,
                   cap_c=args.cap_c, cap_mode=args.cap_mode, tangent=not args.no_tangent,
                   ls_init=args.ls_init, wscale=args.wscale, use_sa=args.sa,
                   zinit=not args.no_zinit, step_mode=args.step_mode,
                   theta_write=args.theta_write, rand_pad=args.rand_pad,
                   write_head=args.write_head, learn_winit=args.learn_winit,
                   alloc=args.alloc, writer_mode=args.writer, tau0=args.tau0,
                   decay_s=args.decay_s, decay_cap=args.decay_cap, w_abs=args.w_abs, strength_s=args.strength_s).to(dev)
    # F35/F37: references DERIVED from the actual initial random frame (no magic numbers).
    with torch.no_grad():
        Wi0 = model.W_init.detach().unsqueeze(0)
        cbar_ref = float(cond_barrier(Wi0, args.cond_eps))
        sv0 = torch.linalg.svdvals(Wi0)
        rank1_ref = float((sv0[:, 0] ** 2 / (sv0 ** 2).sum(1).clamp_min(1e-12)).mean())
    if args.no_cond_hinge:
        cbar_ref = 0.0
    rank1_mid = 0.5 * (rank1_ref + 1.0)
    if args.load:
        ck = torch.load(args.load, map_location=dev, weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if missing or unexpected:
            print(f"load note: missing={list(missing)} unexpected={list(unexpected)}")
        print(f"loaded WEIGHTS from {args.load} (step {ck.get('step','?')}); schedules RESTART")
    wp = list(model.writer.parameters())
    wids = {id(p) for p in wp}
    rtp = [p for p in model.parameters() if id(p) not in wids]
    opt = torch.optim.AdamW([{"params": rtp, "lr": args.lr},
                             {"params": wp, "lr": args.lr_w}], weight_decay=0.0)
    mode = "cue-only (no_memory)" if args.no_memory else f"memory, label={args.label}"
    print(f"{mode} | sigma {args.sigma} | WRITE_HEAD {args.write_head} sa {args.sa} "
          f"bnorm True W_init {'LEARNED' if args.learn_winit else 'FIXED'} alloc {args.alloc} "
          f"writer {args.writer} tau0 {args.tau0:.1f} heur_audit {args.heur_audit} "
          f"| STEP {args.step_mode} theta_write {args.theta_write:.4f} tmax {tmax:.4f} "
          f"lam_v {args.lam_v} {'relu(ang-tmax)^2' if args.lam_v_hinge else '(ang/tmax)^2'} "
          f"| RAD lam {args.lam_rad} "
          f"| COND lam {args.lam_cond} eps {args.cond_eps} "
          f"WHERE {args.cond_where} HINGE {not args.no_cond_hinge} ref {cbar_ref:.2f} "
          f"| STORE lam {args.lam_store} | ID lam {args.lam_id} rho {args.rho_id} "
          f"| TEACH lam {args.lam_teach} gain {args.teach_gain} "
          f"| wscale {args.wscale} ls {args.ls_init} m_tok {args.m_tok} rand_pad {args.rand_pad} "
          f"| ORACLE train {args.oracle_train} eval {args.oracle_eval} | clip {args.clip} "
          f"lr_w {args.lr_w} ramp {args.lr_warm_ramp} p_early {args.p_early} "
          f"| warm {args.warm_steps} p_teach {args.p_teach}->{args.p_teach_min} "
          f"over {args.teach_steps} | cbar_mid {cbar_mid:.1f} rank1_mid {rank1_mid:.3f} "
          f"| device {dev} | train books {len(tr.books)}, eval books {len(ev.books)} "
          f"| p_uniform {args.p_uniform} tau_r {args.tau_r} decay_s {args.decay_s} strength_s {args.strength_s} "
          f"teacher_sel {args.teacher_sel} evict_policy {args.evict_policy} sigma_eval {args.sigma} seed {args.seed}")

    model.theta_grade = args.theta_grade
    model.grade_center = args.grade_center
    model.grade_norm = args.grade_norm
    model.surprise_src = args.surprise_src
    model.x0_mode = args.x0_mode
    model.evict_policy = args.evict_policy
    model.p_uniform = args.p_uniform
    cbar_ema = cbar_ref
    rank1_ema = rank1_ref
    n_post_eval = 0
    for step in range(1, args.steps + 1):
        T_cur = args.T if args.curr_steps <= 0 else min(args.T, args.T0 + int((args.T - args.T0) * step / args.curr_steps))
        tr.T, tr.n_home = T_cur, int(T_cur * tr.p_home)
        bt = to_dev(tr.batch(args.B), dev)
        want_store = args.lam_store > 0 and step > args.warm_steps
        W, info = run_episode(model, bt, min(args.L, T_cur), args.label, grad=True,
                              memory=not args.no_memory, m_tok=args.m_tok,
                              cond_where=args.cond_where, cond_eps=args.cond_eps,
                              p_early=args.p_early, want_store=want_store)
        btr = bt                                              # F42: training probe set
        if info.get("resident") is not None:
            ti = bt["t_idx"]
            evic = (ti >= 0) & ~info["resident"].gather(1, ti.clamp_min(0))
            btr = dict(bt)
            btr["z"] = torch.where(evic.unsqueeze(-1), bt["q"], bt["z"])
            btr["absent"] = bt["absent"] | evic
        warm = step <= args.warm_steps
        # F41: residual handoff ramp (only used when --writer resid)
        model.alpha = 0.0 if warm else min(1.0, (step - args.warm_steps) / max(1, args.alpha_steps))
        if warm:
            opt.param_groups[1]["lr"] = 0.0
        else:
            ramp = min(1.0, (step - args.warm_steps) / max(1, args.lr_warm_ramp))
            opt.param_groups[1]["lr"] = args.lr_w * ramp
        if warm:
            p_t = 1.0
        elif args.teach_steps <= 0:
            p_t = args.p_teach
        else:
            frac = max(0.0, 1.0 - (step - args.warm_steps) / args.teach_steps)
            p_t = args.p_teach_min + (args.p_teach - args.p_teach_min) * frac
        p_single = 0.0
        if args.oracle_anneal > 0 and args.oracle_train == "copies":
            p_single = min(1.0, max(0.0, (step - args.warm_steps) / args.oracle_anneal))
        L_read, L_or = probe_terms(model, W, btr, info["w"], p_t,
                                   oracle_train=args.oracle_train, p_single=p_single)
        L_cap = (W.norm(dim=-1) - 1).clamp_min(0).pow(2).sum(-1).mean()
        lam_s = 0.0 if warm else args.lam_scaf * max(0.0, 1.0 - (step - args.warm_steps) / max(1, args.scaf_steps))
        L_sc = scaffold_loss(model, W, bt, args.n_scaf) if lam_s > 0 else torch.zeros((), device=dev)
        zero = torch.zeros((), device=dev)
        if args.lam_id > 0 and not warm:
            L_id, idg = identifiability_loss(model, W, btr, info["w"], args.rho_id)
        else:
            L_id, idg = zero, zero
        L_st = info["store"] if want_store else zero
        loss = (L_read + args.lam_or * L_or + args.lam_cap * L_cap + lam_s * L_sc
                + args.lam_id * L_id + args.lam_store * L_st)
        if args.lam_v > 0 and not warm:
            if args.lam_v_hinge:
                loss = loss + args.lam_v * ((info["ang"] - tmax).clamp_min(0) / tmax) ** 2
            else:
                loss = loss + args.lam_v * (info["ang"] / tmax) ** 2
        if args.lam_rad > 0 and not warm:
            loss = loss + args.lam_rad * info["rad"]
        if args.lam_cond > 0 and not warm:
            if args.no_cond_hinge:
                loss = loss + args.lam_cond * info["cbar"]
            else:
                loss = loss + args.lam_cond * (info["cbar"] - cbar_ref).clamp_min(0)
        if args.lam_div > 0 and not warm:
            loss = loss + args.lam_div * diversity_loss(W)
        if args.lam_str > 0 and info["last"] is not None:
            loss = loss + args.lam_str * reflow_loss(model, info["last"])
        tn = torch.zeros((), device=dev); tg = torch.zeros((), device=dev); tskip = 0
        if args.lam_teach > 0 and not warm and step >= args.teach_start and info["last"] is not None:
            Wstar, tn, tg = inner_teacher(model, info["last"][0], btr, info["w"], args.teach_P, args.teach_trust)
            if float(tg) >= args.teach_gain:
                loss = loss + args.lam_teach * teach_loss(model, info["last"], Wstar)
            else:
                tskip = 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g_w = sum(p.grad.norm() ** 2 for p in wp if p.grad is not None) ** 0.5
        gW = W.grad.norm().item() if W.grad is not None else 0.0
        if warm:
            for p in wp:
                if p.grad is not None:
                    p.grad.zero_()
        if args.clip == "group":
            torch.nn.utils.clip_grad_norm_(rtp, 1.0)
            torch.nn.utils.clip_grad_norm_(wp, 1.0)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        cbv = float(info["cbar"].detach())
        cbar_ema = 0.9 * cbar_ema + 0.1 * cbv
        if step % 50 == 0 or step == 1:
            Wd = W.detach()
            B_, K_ = Wd.shape[0], Wd.shape[1]
            if B_ > 1:
                Wf = F.normalize(Wd.flatten(1), dim=-1); G = Wf @ Wf.T
                xep = ((G.sum() - G.diag().sum()) / (B_ * (B_ - 1))).item()
            else:
                xep = float("nan")
            Wn_ = F.normalize(Wd, dim=-1); Gr = Wn_ @ Wn_.transpose(1, 2)
            rowcos = ((Gr.sum((1, 2)) - Gr.diagonal(dim1=1, dim2=2).sum(1)) / (K_ * (K_ - 1))).mean().item()
            sv = torch.linalg.svdvals(Wd)
            top1 = (sv[:, 0] ** 2 / (sv ** 2).sum(1).clamp_min(1e-12)).mean().item()
            rank1_ema = 0.9 * rank1_ema + 0.1 * top1
            gains = [p.detach().flatten() for n_, p in model.writer.named_parameters()
                     if n_.endswith(("g1", "g2", "g3"))]
            lstd = torch.cat(gains).std().item()
            san = torch.stack([blk.sa.out_proj.weight.detach().norm()
                               for blk in model.writer.blocks if blk.sa is not None]).mean().item() \
                  if any(blk.sa is not None for blk in model.writer.blocks) else 0.0
            whn = _wproj_norm(model)
            Zl = bt["Z"][:, -1:] if args.m_tok <= 1 else bt["Ztok"][:, -1]
            zdep = z_dependence(model, Wd, Zl)
            wsel = write_selectivity(model, Wd, Zl)
            rdy = reader_readiness(model, bt, info["w"])
            wdev = (Wd - model.W_init.detach().unsqueeze(0)).norm(dim=-1).mean().item()
            radf, bwh, bmlp, walign = write_diagnostics(model, Wd, Zl)
            print(f"step {step:5d} T {T_cur:2d} | read {L_read.item():7.3f} oracle {L_or.item():7.3f} "
                  f"scaf {L_sc.item():7.3f} store {float(L_st.detach()):.3f} id {L_id.item():6.3f} "
                  f"idg {float(idg):+.4f} | disp {float(info['disp']):.4f} raw {float(info['raw']):.4f} "
                  f"bite {float(info['bite']):.4f} hit {float(info['hit']):.2f} "
                  f"n/tmax {float(info['n50']):.1f}/{float(info['n90']):.1f} ggate {float(info['ggate']):.3f} "
                  f"|grad phi| {float(g_w):.4f} "
                  f"gW {gW:.5f} |W| {W.norm(dim=-1).mean().item():.3f} xep {xep:.3f} row {rowcos:.3f} "
                  f"rank1 {top1:.3f} cbar {cbv:7.2f} wdev {wdev:.3f} lstd {lstd:.4f} sa {san:.3f} "
                  f"wh {whn:.3f} zdep {zdep:.3f} wsel {wsel:.3f} nrows {float(info['nrows']):.1f} rdy {rdy:+.3f} "
                  f"radf {radf:.3f} bwh {bwh:.4f} bmlp {bmlp:.4f} walign {walign:+.3f} "
                  f"| s_ema {model.s_ema.item():.2f}"
                  + (f" | teach |dW| {float(tn):.3f} gain {float(tg):+.4f} skip {tskip}" if args.lam_teach > 0 else "")
                  + (f" | alpha {model.alpha:.3f}" if args.writer == "resid" else "")
                  + (f" | res {float(info['resident'].float().mean()):.3f}" if info.get("resident") is not None else "")
                  + ("  WARM" if warm else ""))
        if step % args.eval_every == 0 and step != args.steps:
            st = report(eval_fixed(model, ev, args, dev), args.P, f"eval @ {step}", args.match_db, args.n_boot)
            if step > args.warm_steps:
                n_post_eval += 1
            if n_post_eval == 2:                                   # RANK gate, 2nd post-warm eval (settled)
                ok = (cbar_ema < cbar_mid) and (rank1_ema < rank1_mid)
                print(f"  [RANK GATE @ {step}] cbar_ema {cbar_ema:.1f} < {cbar_mid:.1f} "
                      f"and rank1_ema {rank1_ema:.3f} < {rank1_mid:.3f}  ->  {'PASS' if ok else 'FAIL'}")
                if not ok and args.abort_on_collapse:
                    raise SystemExit("rank collapse -- aborting.")
            if n_post_eval == 2:                                   # CONTENT gate, second post-warm eval
                ok = st["shuf"]["lo"] > 0.0
                print(f"  [CONTENT GATE @ {step}] CONTENT CI lower {st['shuf']['lo']:+.4f} > 0"
                      f"  ->  {'PASS' if ok else 'FAIL'}")
                if not ok and args.abort_on_collapse:
                    raise SystemExit("no significant CONTENT -- aborting.")
            if args.save and args.save_all:
                torch.save({"model": model.state_dict(), "args": vars(args), "step": step},
                           f"{args.save}.{step}")
    Rf = eval_fixed(model, ev, args, dev)
    report(Rf, args.P, "final", args.match_db, args.n_boot)
    if args.dump_probes:
        import numpy as np
        np.savez_compressed(args.dump_probes, **{k: v.detach().cpu().numpy() for k, v in Rf.items()})
        print(f"dumped {len(Rf)} arrays -> {args.dump_probes}")
    okf = (cbar_ema < cbar_mid) and (rank1_ema < rank1_mid)
    print(f"  [RANK FINAL] cbar_ema {cbar_ema:.1f} < {cbar_mid:.1f} "
          f"and rank1_ema {rank1_ema:.3f} < {rank1_mid:.3f}  ->  {'PASS' if okf else 'FAIL'}")
    if args.save:
        torch.save({"model": model.state_dict(), "args": vars(args), "step": args.steps}, args.save)
        print(f"saved {args.save}")

if __name__ == "__main__":
    main()