"""cfmmem.py -- CFMMEM v0.1 + patch 5: model (S8-S12), training (S21), audit (S16, S23-24).

  python cfmmem.py --cache gut_minilm.pt --steps 3000                       # full model, fixed
  python cfmmem.py --cache gut_minilm.pt --steps 3000 --label unif          # M_unif (w = 1)
  python cfmmem.py --cache gut_minilm.pt --steps 3000 --label scram         # M_scram (placebo)
  python cfmmem.py --cache gut_minilm.pt --no_memory --sigma 0.05           # cue-only gate
  python cfmmem.py --cache gut_minilm.pt --steps 3000 --no_sa               # F18 fallback
  python cfmmem.py --cache gut_minilm.pt --cap_mode tanh --cap_c 1.5 --no_tangent --lr_w 1e-4 \
      --teach_steps 0 --clip joint --no_wscale --oracle_mode copies --warm_steps 0 \
      --p_teach 0.5 --lam_div 0 --no_zinit                                  # ~ patch-1 behaviour

======================================================================
FINDINGS FIXED SO FAR (each was measured, not assumed)
======================================================================
F15  patch-1's tanh cap n -> c*tanh(n/c) is a CONTRACTION for every n>0, applied at every
     Euler step: an unwritten exponential forgetting clock inside the core (commitments 3/6).
     At |W|~0.95 it multiplied row content AND the writer's gradient by 0.693 per write.
     Fingerprint: writer out is zero-init, so patch-1 step-1 |W| = tanh^(3*T0)(W_init rows)
     = 0.3624 for T0=4; the log said 0.363.
     Fix: cap_mode=sphere (fix the radial gauge, which is UNIDENTIFIABLE -- both nets LayerNorm
     state rows) + tangent-space velocity. A hard ball was not enough: outside it the
     projection Jacobian is (c/n)(I - u u^T), the radial gradient is EXACTLY ZERO, and
     L_cap == (c-1)^2 is a constant, so --lam_cap is inert. Verified after the fix:
     disp 0.1247 == 0.5/4, bite 0.0416 == 0.5/12, bite == sqrt(1+raw^2)-1 (pure geometry).
F16  The writer added branch outputs to the RAW W (rows O(1)) while every branch reads
     AdaLN(W) (row norm sqrt(d) ~ 19.6) and emits at that scale: self-attn ~13.9,
     cross-attn(m=1) ~8.0, mlp ~5.1. The incoming state was ~4% of the writer's internal
     signal, i.e. v_phi ~ f(Z), not f(W,Z). Fix: scale the writer's residual stream by
     sqrt(d) (what ReaderVelocity.s already does) -- --no_wscale to disable.
F17  probe_terms used K IDENTICAL copies of z, making ctx query-independent: it trained
     "copy ctx", not "address ctx". S16b says a SINGLE token. oracle_mode=single (default)
     puts z in one row among W_init padding, in BOTH the training term and the eval floor.
     Do not compare C/F across oracle modes.
F18  LayerScale alone did NOT stop K-token collapse. Measured at step 50:
       patch3 (no F16): raw 0.246, row 0.997, rank1 0.997
       patch4 (F16):    raw 0.796, row 0.904, rank1 0.909   <- collapse eased, erasure WORSE
       patch4 + m_tok3: raw 1.169, row 0.894, rank1 0.903   <- m>1 bought nothing
     Content survival per write = (1+raw^2)^-1.5: 0.879 -> 0.479 -> 0.275.
     Mechanism identified by SIGNATURE: row ~ rank1 is CONSENSUS (self-attention token
     uniformity), not a shared-out power iteration. A sweep of 24 iterations gave
     power iteration alone: row ~ 0.00, rank1 0.21-0.35; self-attn averaging at gain 0.1:
     row = rank1 = 0.999. With near-orthogonal rows and default init, attention weights are
     near-uniform, so sa(h,h,h) ~ the row mean. A scalar gain of 0.1 does not help because
     weak averaging compounded 24 times is still complete consensus.
     Fix: identity start at the BRANCH OUTPUT (zero-init sa.out_proj / ca.out_proj /
     mlp[-1]), so self-attention is used only if the task pays for it. --no_zinit disables;
     --no_sa drops the self-attn branch entirely (fallback if consensus persists).
     Plus a loss-side anti-consensus term (--lam_div): ~1/d = 0.0026 when rows are
     near-orthogonal, ~0.82 at the observed collapse. Permutation-equivariant, lives in the
     loss, not the update (commitments 3/4 hold). This is a DESIGN ADDITION, not a spec item.
IGN  Ignition was wired backwards. p_teach annealed DOWN from 0.5, and once the scaffold
     annealed off the writer had ~no task gradient: reader state-blind (headroom exactly
     0.0000), L_cap == 0 under sphere at c=1, L_or detached from W, teacher skipped.
     Nothing resisted consensus while `out` grew unchecked under Adam.
     Fix: --warm_steps with p_teach = 1.0 and phi FROZEN (lr 0 + grads zeroed, scaffold off,
     diversity off), then hand over: phi unfreezes, p_teach anneals 1 -> 0 over --teach_steps,
     and the inner teacher can now produce W* != W0 because grad_W retention is meaningful.

======================================================================
CORRECTIONS TO EARLIER CLAIMS (kept for the record)
======================================================================
 *  The `ls` monitor (mean |g|) was INSENSITIVE: zero-mean gain motion of sd 0.01 leaves
    mean|g| at 0.1000 to four decimals. `ls 0.100` never meant the gains froze. Replaced
    by lstd = std over all gain entries (0.0000 at init, moves immediately).
 *  The shared-out power-iteration hypothesis is RULED OUT by the row ~ rank1 signature.
 *  m_tok 3 gave no improvement -> the m=1 common-mode injection is not the collapse driver.
    Do not spend a re-prep on token-level Z for this. (--m_tok kept as an A/B.)
 *  Adding g1/g2/g3 in patch 4 shifted RNG consumption, so patch-3 vs patch-4 runs were NOT
    seed-matched (step-1 |grad phi| 69.2 -> 22.8 with no relevant change). patch 5 adds no
    new parameters and zeros_() consumes no RNG, so patch-4-run-1 vs patch-5 ARE matched.
 *  60-step runs found four real bugs and that was their job. They CANNOT answer ignition:
    in the original 3000-step run the reader only became state-sensitive around step
    1000-1500 (headroom 0 -> +0.125). Read the table at 1500 and 3000.

OTHER CARRIED-FORWARD FIXES
 *  Common random numbers in read(): all eval conditions share one x0 -> PAIRED contrasts.
    Measured ~70x tighter CIs.
 *  Per-group gradient clipping (--clip group); --lr_w default 3e-4.
 *  Inner-teacher no-op guard (--teach_start, --teach_min): observed teach |dW| 0.095 -> 0.000;
    when W* == W0, matching to sg[W*-W0] == 0 is an explicit NO-OP WRITER objective (F2).
 *  Monitors: xep, row, rank1 (random init ~ 1/K = 0.031), lstd, sa, cap bite/hit/raw.
 *  Headroom gate: teacher - W_init at sigma=0. If ~0, C/F and S_b are NOT interpretable.
 *  Bootstrap clusters on the HOME BOOK (30), not the episode (128).

EXPECTED STEP-1 LINE: |W| 1.000, disp 0.1247, bite 0.0416, raw 0.0000, hit 0.00,
row 0.000, rank1 0.050, lstd 0.0000, sa 0.000, scaf 0.000 (warm-up), oracle ~2.715.
`read` differs from patch 4 because p_teach = 1.0 during warm-up.
PREDICTION: rank1 stays ~0.05 and row ~0.00 through step 400 (phi frozen). The open
question is what happens AFTER unfreezing -- that is the experiment.

WARNING (unchanged): item_weights sets rho = eps + exp(-(T-1-i)/tau_r), an exact function of
delay, so the recency channel is NOT identifiable. S_rho is not reported. Decoupling requires
success-based recency (S11: n_probe - n_last_success).

Needs cfmmem_data.py with the Zc, home and Ztok fields.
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

    def forward(self, t):                                   # t: (B,1)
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

class WriterBlock(nn.Module):                               # F8: self-attn(W) + cross-attn(Z); no PE on W
    def __init__(self, d, d_t, heads=4, ls_init=1.0, use_sa=True, zinit=True):
        super().__init__()
        self.n1, self.n2, self.n3 = AdaLN(d, d_t), AdaLN(d, d_t), AdaLN(d, d_t)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.use_sa = use_sa
        if zinit:
            # F18: identity start at the BRANCH OUTPUT. A scalar gain is not enough: near-
            # orthogonal rows + default init => near-uniform attention => sa() ~ row mean,
            # and weak averaging compounded 3*T times is still complete consensus.
            nn.init.zeros_(self.sa.out_proj.weight); nn.init.zeros_(self.sa.out_proj.bias)
            nn.init.zeros_(self.ca.out_proj.weight); nn.init.zeros_(self.ca.out_proj.bias)
            nn.init.zeros_(self.mlp[-1].weight);     nn.init.zeros_(self.mlp[-1].bias)
        self.g1 = nn.Parameter(torch.full((d,), ls_init))
        self.g2 = nn.Parameter(torch.full((d,), ls_init))
        self.g3 = nn.Parameter(torch.full((d,), ls_init))

    def forward(self, W, Z, e):
        if self.use_sa:
            h = self.n1(W, e); W = W + self.g1 * self.sa(h, h, h, need_weights=False)[0]
        h = self.n2(W, e); W = W + self.g2 * self.ca(h, Z, Z, need_weights=False)[0]
        return W + self.g3 * self.mlp(self.n3(W, e))

class WriterVelocity(nn.Module):                            # v_phi: conditional neural ODE field (F1)
    def __init__(self, d, d_t=128, layers=2, ls_init=1.0, wscale=True, use_sa=True, zinit=True):
        super().__init__()
        self.t = TimeEmb(d_t)
        self.zin = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.blocks = nn.ModuleList(
            WriterBlock(d, d_t, ls_init=ls_init, use_sa=use_sa, zinit=zinit) for _ in range(layers))
        self.nf = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)   # identity start
        self.s = d ** 0.5 if wscale else 1.0                # F16: match stream to branch scale

    def forward(self, W, t, Z):                             # W:(B,K,d) t:(B,1) Z:(B,m,d)
        e, Z = self.t(t), self.zin(Z)
        H = W * self.s                                      # stream at LayerNorm scale
        for blk in self.blocks:
            H = blk(H, Z, e)
        return self.out(self.nf(H))

class ReaderVelocity(nn.Module):                            # v_theta: CFM field; cond differentiable (F3)
    def __init__(self, d, d_t=128, hidden=512, heads=4):
        super().__init__()
        self.t = TimeEmb(d_t)
        self.nq, self.nx, self.nw = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qp = nn.Linear(2 * d, d)                       # address from cue AND current x_t
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ada = AdaLN(3 * d, d_t)
        self.mlp = nn.Sequential(nn.Linear(3 * d, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, d))
        self.s = d ** 0.5

    def forward(self, x, t, q, W):                          # x,q:(N,d) t:(N,1) W:(N,K,d)
        Wn = self.nw(W)
        qry = self.qp(torch.cat([self.nq(q), self.nx(x)], -1)).unsqueeze(1)
        ctx = self.ca(qry, Wn, Wn, need_weights=False)[0].squeeze(1)
        h = torch.cat([x * self.s, q * self.s, ctx], -1)
        return self.mlp(self.ada(h, self.t(t)))

# ---------------------------------------------------------------- state gauge / cap (F15)
def cap_sphere(W, c):
    """Rows on the sphere of radius c. Fixes the radial gauge, which is unidentifiable.
    Identity when the row already has norm c -> no clock, no decay without writing."""
    return F.normalize(W, dim=-1) * c

def cap_proj(W, c):
    """Ball projection: identity for ||W_k|| <= c. Outside, the radial gradient is zero."""
    n = W.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return W * (c / n).clamp(max=1.0)

def cap_tanh(W, c):
    """patch-1 behaviour, kept for A/B. Contraction for all n>0 == decay clock."""
    n = W.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return W * (c * torch.tanh(n / c) / n)

CAPS = {"sphere": cap_sphere, "proj": cap_proj, "tanh": cap_tanh}

def diversity_loss(W):
    """F18: loss-side anti-consensus pressure. ~1/d when rows are near-orthogonal (negligible),
    ~0.8 at the observed collapse (real pressure). Permutation-equivariant; in the loss, not
    the update. DESIGN ADDITION, not a spec item."""
    Wn = F.normalize(W, dim=-1)
    G = Wn @ Wn.transpose(1, 2)
    K = W.shape[1]
    return ((G.pow(2).sum((1, 2)) - G.diagonal(dim1=1, dim2=2).pow(2).sum(1)) / (K * (K - 1))).mean()

# ---------------------------------------------------------------- model
class CFMMEM(nn.Module):
    def __init__(self, K=32, d=384, S_w=3, S_r=6, kappa=2.0, eps=0.1, sigma=0.05,
                 p_uniform=0.2, tau_r=10.0, w_max=5.0, cap_c=1.0, cap_mode="sphere",
                 tangent=True, ls_init=1.0, wscale=True, use_sa=True, zinit=True):
        super().__init__()
        self.K, self.d, self.S_w, self.S_r = K, d, S_w, S_r
        self.kappa, self.eps, self.sigma, self.cap_c = kappa, eps, sigma, cap_c
        self.p_uniform, self.tau_r, self.w_max = p_uniform, tau_r, w_max
        self.cap, self.tangent = CAPS[cap_mode], tangent    # sigma fixed (learned sigma -> 0)
        self.W_init = nn.Parameter(torch.randn(K, d) * 0.5 / d ** 0.5)
        self.writer = WriterVelocity(d, ls_init=ls_init, wscale=wscale, use_sa=use_sa, zinit=zinit)
        self.reader = ReaderVelocity(d)
        self.register_buffer("s_ema", torch.ones(()))

    def write(self, W, Z, stats=None):                      # S_w Euler steps; source is the state
        for s in range(self.S_w):
            t = torch.full((W.shape[0], 1), s / self.S_w, device=W.device)
            v = self.writer(W, t, Z)
            if self.tangent:                                # F15: drop the dead radial direction
                u = W / W.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                v = v - (v * u).sum(-1, keepdim=True) * u
            Wn = W + v / self.S_w                           # pre-gauge
            Wc = self.cap(Wn, self.cap_c)
            if stats is not None:
                nn_, nc_ = Wn.norm(dim=-1), Wc.norm(dim=-1)
                stats["bite"].append((Wn - Wc).norm(dim=-1).mean().detach())
                stats["hit"].append(((nn_ - nc_) > 0.1 * self.cap_c).float().mean().detach())
                stats["raw"].append((Wn - W).norm(dim=-1).mean().detach())
            W = Wc
        return W

    def err(self, W, t, q, z, x0):                          # ||v - (z - x0)||^2 at times t:(N,1)
        xt = (1 - t) * x0 + t * z
        return ((self.reader(xt, t, q, W) - (z - x0)) ** 2).sum(-1)

    @torch.no_grad()
    def read(self, W, q, sigma=None, x0=None):              # x0 lets eval share noise draws (CRN)
        if x0 is None:
            s0 = self.sigma if sigma is None else sigma
            x0 = q + s0 * torch.randn_like(q)
        x = x0.clone()
        for s in range(self.S_r):
            t = torch.full((q.shape[0], 1), s / self.S_r, device=q.device)
            x = x + self.reader(x, t, q, W) / self.S_r
        return F.normalize(x, dim=-1)

    def sample_t(self, w, absent):                          # F4: Beta tilt + uniform floor; TRAIN ONLY
        tilt = Beta(1 + self.kappa * w, torch.ones_like(w)).sample()
        mix = (torch.rand_like(w) < self.p_uniform) | absent
        return torch.where(mix, torch.rand_like(w), tilt)

    @torch.no_grad()
    def surprise(self, W_pre, zc, z):
        """F5: once, pre-write, detached. Own PARTIAL cue zc against full z (a self-cue would
        measure denoising, not novelty)."""
        x0 = zc + self.sigma * torch.randn_like(zc)
        e = 0
        for t in (0.125, 0.375, 0.625, 0.875):
            e = e + self.err(W_pre, torch.full((z.shape[0], 1), t, device=z.device), zc, z, x0)
        return e / 4

    def norm_surprise(self, raw):
        if self.training:
            self.s_ema.mul_(0.95).add_(0.05 * raw.mean())
        return raw / self.s_ema

    def item_weights(self, s, label):                       # log w = log b + log rho (F12)
        B, T = s.shape
        b = self.eps + s
        delta = torch.arange(T - 1, -1, -1, device=s.device).float()   # NOTE: rho == f(delay)
        rho = self.eps + torch.exp(-delta / self.tau_r)
        w = b * rho
        if label == "unif":
            w = torch.ones_like(w)
        elif label == "scram":
            w = w.gather(1, torch.rand(B, T, device=s.device).argsort(1))
        return w.clamp(max=self.w_max), b

def teacher_state(model, Z):
    """Perfect storage: the stream's Z rows + W_init padding to K rows. Bypasses write(),
    so it is unaffected by the gauge/cap -- which is why the teacher row is delay-flat."""
    B, T, d = Z.shape
    assert T <= model.K, "teacher state needs T <= K"
    pad = model.W_init[: model.K - T].detach().unsqueeze(0).expand(B, -1, -1)
    return torch.cat([Z, pad], 1)

def oracle_state(model, z, mode="single"):
    """S16b floor: the target as a SINGLE token, padded with W_init. F17: K identical copies
    make ctx query-independent, which trains 'copy ctx' rather than 'address ctx'."""
    if mode == "copies":
        return z.unsqueeze(1).expand(-1, model.K, -1)
    N = z.shape[0]
    pad = model.W_init[1:model.K].detach().unsqueeze(0).expand(N, -1, -1)
    return torch.cat([z.unsqueeze(1), pad], 1)

# ---------------------------------------------------------------- one episode
def run_episode(model, bt, L, label, grad, memory=True, m_tok=1):
    """No-grad prefix + grad window (F9). phi is shared across positions, so window gradient
    transfers to prefix writes -- provided the gauge does not delete it."""
    Z, Zc = bt["Z"], bt["Zc"]
    Zt = bt.get("Ztok", None)
    assert m_tok <= 1 or Zt is not None, "--m_tok 3 needs cfmmem_data.py with Ztok"
    B, T, d = Z.shape
    W = model.W_init.unsqueeze(0).expand(B, -1, -1)
    raw, disp, last = [], [], None
    stats = {"bite": [], "hit": [], "raw": []}
    for t in range(T):
        with torch.no_grad():
            raw.append(model.surprise(W.detach(), Zc[:, t], Z[:, t]))
        if not memory:
            continue
        Zi = Z[:, t:t + 1] if m_tok <= 1 else Zt[:, t]      # (B,1,d) or (B,3,d)
        win = grad and t >= T - L
        with torch.set_grad_enabled(win):
            W1 = model.write(W, Zi, stats if win else None)
        if win:
            disp.append((W1 - W).norm(dim=-1).mean().detach())
        if t == T - 1:
            last = (W, W1, Zi)
        W = W1
    w, b = model.item_weights(model.norm_surprise(torch.stack(raw, 1)), label)
    mean = lambda xs: torch.stack(xs).mean() if xs else torch.zeros((), device=Z.device)
    return W, dict(w=w, b=b, disp=mean(disp), bite=mean(stats["bite"]),
                   hit=mean(stats["hit"]), raw=mean(stats["raw"]), last=last)

# ---------------------------------------------------------------- losses
def probe_meta(bt, w_item):
    d = bt["q"].shape[-1]
    q, z, ab = bt["q"].reshape(-1, d), bt["z"].reshape(-1, d), bt["absent"].reshape(-1)
    w = w_item.gather(1, bt["t_idx"].clamp_min(0)).masked_fill(bt["absent"], 1.0).reshape(-1)
    return q, z, ab, w

def expand_state(W, B, P):
    K, d = W.shape[1], W.shape[2]
    return W.unsqueeze(1).expand(B, P, K, d).reshape(B * P, K, d)

def retention_loss(model, W, bt, w_item, x0=None, t=None):
    """Delayed weighted retrieval objective. Shared by training and the inner teacher."""
    B, P, _ = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item)
    if x0 is None:
        x0 = q + model.sigma * torch.randn_like(q)
    if t is None:
        t = model.sample_t(w, ab).unsqueeze(-1)
    return (w * model.err(expand_state(W, B, P), t, q, z, x0)).mean()

def probe_terms(model, W, bt, w_item, p_teach=0.0, oracle_mode="single"):
    if p_teach > 0:                                         # per-episode teacher-slot mixing
        use = torch.rand(W.shape[0], 1, 1, device=W.device) < p_teach
        W = torch.where(use, teacher_state(model, bt["Z"]), W)   # grad reaches writer only where ~use
    B, P, _ = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item)
    x0 = q + model.sigma * torch.randn_like(q)
    t = model.sample_t(w, ab).unsqueeze(-1)
    L_read = (w * model.err(expand_state(W, B, P), t, q, z, x0)).mean()
    Wo = oracle_state(model, z, oracle_mode)                # F17: single token -> trains addressing
    L_or = model.err(Wo, torch.rand_like(t), q, z, x0).mean()
    return L_read, L_or

def scaffold_loss(model, W, bt, n):
    """S21 scaffolding: probe the last n written items (delay 0..n-1), written W only.
    Disabled during warm-up: with phi frozen the written state has no content, so scaffolding
    would teach the reader to IGNORE ctx -- the opposite of what warm-up is for."""
    B, T, d = bt["Z"].shape
    n = min(n, T)
    q, z = bt["Zc"][:, -n:].reshape(-1, d), bt["Z"][:, -n:].reshape(-1, d)
    x0 = q + model.sigma * torch.randn_like(q)
    t = torch.rand(B * n, 1, device=W.device)
    return model.err(expand_state(W, B, n), t, q, z, x0).mean()

def reflow_loss(model, last):                               # F2: endpoints detached
    W0, W1, Zl = last
    t = torch.rand(W0.shape[0], 1, 1, device=W0.device)
    Wbar = (1 - t) * W0.detach() + t * W1.detach()
    return ((model.writer(Wbar, t.squeeze(-1), Zl) - (W1.detach() - W0.detach())) ** 2).mean()

# ---------------------------------------------------------------- S26 inner-loop teacher (opt-in)
def inner_teacher(model, W0, bt, w_item, P=3, trust=0.3):
    """W* = projected GD on the retention objective, theta frozen, no second-order graph.
    Common (x0, t) across inner steps so the direction is not resampling noise.
    If the reader cannot use the state, grad_W ~ 0 and W* ~ W0: the caller MUST skip the
    matching term in that case, else it trains v == 0 (F2 re-entering)."""
    W0 = W0.detach()
    q, z, ab, w = probe_meta(bt, w_item)
    x0 = q + model.sigma * torch.randn_like(q)
    t = model.sample_t(w, ab).unsqueeze(-1)
    rp = list(model.reader.parameters())
    req = [p.requires_grad for p in rp]
    for p in rp:
        p.requires_grad_(False)
    try:
        W = W0.clone()
        for _ in range(P):
            W = W.detach().requires_grad_(True)
            L = retention_loss(model, W, bt, w_item, x0=x0, t=t)
            g, = torch.autograd.grad(L, W)
            W = model.cap(W - g, model.cap_c)               # stay in the feasible set
        D = W.detach() - W0
        n = D.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        Wstar = model.cap(W0 + D * (trust / n).clamp(max=1.0), model.cap_c)
    finally:
        for p, r in zip(rp, req):
            p.requires_grad_(r)
    return Wstar.detach(), D.norm(dim=-1).mean().detach()

def teach_loss(model, last, Wstar):
    """Velocity-match v_phi to sg[W* - W0] on the straight path (same shape as reflow)."""
    W0, _, Zl = last
    t = torch.rand(W0.shape[0], 1, 1, device=W0.device)
    Wbar = (1 - t) * W0.detach() + t * Wstar
    return ((model.writer(Wbar, t.squeeze(-1), Zl) - (Wstar - W0.detach())) ** 2).mean()

def to_dev(bt, dev):
    return {k: v.to(dev) for k, v in bt.items()}

# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, ep, args, dev, n_batches=8, n_xi=4, m_min=0.1):
    model.eval()
    grid = torch.tensor([.06, .19, .31, .44, .56, .69, .81, .94], device=dev)   # common, weight-independent
    lo, hi = grid <= .25, grid >= .75
    names = ("mem", "abl", "shuf", "teach")
    R = {k: [] for k in ("cos_q", "seg", "delay", "margin", "b", "cl", "absent_cos", "absent_cos0")}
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
        keep = mar >= m_min                                 # NaN (absent) compares False
        conds = {"mem": rep(W), "abl": rep(model.W_init.unsqueeze(0).expand(B, -1, -1)),
                 "shuf": rep(W.roll(1, 0)), "teach": rep(teacher_state(model, bt["Z"]))}
        x0s = [q + model.sigma * torch.randn_like(q) for _ in range(n_xi)]      # CRN for profiles
        xr = q + model.sigma * torch.randn_like(q)                              # CRN for reads

        def profile(Wc):
            e = torch.zeros(q.shape[0], len(grid), device=dev)
            for x0 in x0s:
                for g, t in enumerate(grid):
                    e[:, g] += model.err(Wc, t.expand(q.shape[0], 1), q, z, x0)
            return e / n_xi

        e_or = profile(oracle_state(model, z, args.oracle_mode))
        for c in names:
            tl = profile(conds[c]) - e_or                   # memory-attributable excess error
            u = model.read(conds[c], q, x0=xr)              # same noise for every condition
            u0 = model.read(conds[c], q, x0=q)              # sigma = 0
            R["C_" + c].append(tl[:, lo].mean(1)[keep]); R["F_" + c].append(tl[:, hi].mean(1)[keep])
            R["cos_" + c].append((u * z).sum(-1)[keep]); R["cos0_" + c].append((u0 * z).sum(-1)[keep])
            if c == "mem":
                R["absent_cos"].append((u * q).sum(-1)[ab]); R["absent_cos0"].append((u0 * q).sum(-1)[ab])
        R["cos_q"].append((q * z).sum(-1)[keep])
        R["seg"].append(torch.arange(P, device=dev).expand(B, P).reshape(-1)[keep])
        R["delay"].append(bt["delay"].reshape(-1)[keep])
        R["margin"].append(mar[keep])
        R["cl"].append(bt["home"].unsqueeze(1).expand(B, P).reshape(-1)[keep])   # cluster = home book
        R["b"].append(info["b"].gather(1, bt["t_idx"].clamp_min(0)).reshape(-1)[keep])
    model.train()
    return {k: torch.cat(v) for k, v in R.items()}

# ---------------------------------------------------------------- audit helpers
def cluster_ci(x, y, cl, n_boot=2000, seed=0):
    """Paired difference with a home-book-clustered bootstrap CI (ratio estimator, so the
    point estimate is the probe-weighted mean)."""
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
    qq = torch.quantile(bs, torch.tensor([0.025, 0.975], dtype=torch.float64, device=bs.device))
    return dv.mean().item(), qq[0].item(), qq[1].item()

def did(Fe, Ce, lab, delay, mar, db=3, min_cell=8):
    """DiD within (delay bin x margin tercile). rho is a function of delay here, so delay
    bins absorb it; the recency channel is NOT separately identifiable (see header)."""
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
    print(f"\n[{tag}] {cq.numel()} probes (margin >= 0.1) | identity u=q: cos(q,z) = {cq.mean():.3f}")
    print(f"  {'state used at read':<26}{'cos(u,z)':>9}{'cos s=0':>9}{'gain':>8}{'C':>9}{'F':>9}")
    rows = (("mem", "W (written)"), ("abl", "W_init (no writes)"),
            ("shuf", "W of other episode"), ("teach", "teacher (perfect slots)"))
    for c, nm in rows:
        cz = R["cos_" + c]
        print(f"  {nm:<26}{cz.mean():9.3f}{R['cos0_' + c].mean():9.3f}{(cz - cq).mean():8.3f}"
              f"{R['C_' + c].mean():9.3f}{R['F_' + c].mean():9.3f}")
    ncl = R["cl"].unique().numel()
    print(f"  paired contrasts, home-book-clustered bootstrap {n_boot}x, {ncl} clusters (CRN reads):")
    for c, nm in (("abl", "mem - W_init  (generic)"), ("shuf", "mem - other ep (CONTENT)")):
        a, al, ah = cluster_ci(R["cos_mem"], R["cos_" + c], R["cl"], n_boot)
        b, bl, bh = cluster_ci(R["cos0_mem"], R["cos0_" + c], R["cl"], n_boot)
        print(f"    {nm:<26} sampled {a:+.4f} [{al:+.4f},{ah:+.4f}]   sigma=0 {b:+.4f} [{bl:+.4f},{bh:+.4f}]")
    h, hl, hh = cluster_ci(R["cos0_teach"], R["cos0_abl"], R["cl"], n_boot)
    print(f"    {'teacher - W_init (HEADROOM)':<26} sigma=0 {h:+.4f} [{hl:+.4f},{hh:+.4f}]")
    if not (h > 0.02):
        print("    WARNING: headroom ~ 0 -> reader not state-sensitive yet; C/F and S_b NOT interpretable.")
    if R["C_mem"].numel() and R["C_mem"].mean().item() < 0:
        print("    NOTE: mean C_mem < 0 -> the oracle 'floor' is not yet a floor; excess errors uninterpretable.")
    for c in ("mem", "abl", "teach"):
        g = [(R["cos_" + c] - cq)[R["seg"] == k].mean().item() for k in range(P)]
        print(f"  gain by delay (long->short), {c}: " + " ".join(f"{x:6.3f}" for x in g))
    if R["absent_cos"].numel():
        a, a0 = R["absent_cos"].mean().item(), R["absent_cos0"].mean().item()
        print(f"  absent probes: cos(u,q) sample {a:.3f} | sigma=0 {a0:.3f}   gate (>= 0.95): {'PASS' if a >= 0.95 else 'not yet'}")
    dF, dC, cells, n = did(R["F_mem"], R["C_mem"], R["b"], R["delay"], R["margin"], db)
    print(f"  audit (delay bin {db} x margin tercile; {cells} cells, n={n}): "
          f"dF_b = {dF:.4f}  dC_b = {dC:.4f}  S_b = {dF - dC:.4f}")
    print("    goal needs dF_b > 0 AND dC_b ~ 0; S_b > 0 driven by dC_b < 0 is a FAILURE."
          " Compare full / unif / scram / cue-only.")
    print("    rho == f(delay) in item_weights -> S_rho not identifiable; do not report it.")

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
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--sigma_cue", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_w", type=float, default=3e-4, help="writer (phi) lr; was 1e-4 in patch 1")
    ap.add_argument("--cap_c", type=float, default=1.0, help="state row radius (sphere) or bound (proj/tanh)")
    ap.add_argument("--cap_mode", choices=["sphere", "proj", "tanh"], default="sphere",
                    help="sphere = fixed radial gauge (F15); proj = ball; tanh = patch-1 decay clock")
    ap.add_argument("--no_tangent", action="store_true", help="allow a radial component in v_phi")
    ap.add_argument("--ls_init", type=float, default=1.0, help="LayerScale init (branches start at 0 via zinit)")
    ap.add_argument("--no_wscale", action="store_true", help="F16: do NOT scale the writer stream by sqrt(d)")
    ap.add_argument("--no_zinit", action="store_true", help="F18: do NOT zero-init branch output projections")
    ap.add_argument("--no_sa", action="store_true", help="F18 fallback: drop the writer self-attn branch")
    ap.add_argument("--lam_div", type=float, default=0.1, help="F18 anti-consensus loss weight (0 = off)")
    ap.add_argument("--oracle_mode", choices=["single", "copies"], default="single",
                    help="F17: single token (S16b, trains addressing) vs K copies (patch 1-3)")
    ap.add_argument("--m_tok", type=int, choices=[1, 3], default=1,
                    help="writer info tokens per item; 3 uses Ztok (ruled out as the collapse driver)")
    ap.add_argument("--clip", choices=["group", "joint"], default="group")
    ap.add_argument("--lam_cap", type=float, default=1e-3, help="inert under sphere with cap_c=1")
    ap.add_argument("--lam_or", type=float, default=0.25)
    ap.add_argument("--lam_str", type=float, default=0.0)
    ap.add_argument("--warm_steps", type=int, default=400,
                    help="IGN: p_teach=1 and phi FROZEN for this many steps (0 = off)")
    ap.add_argument("--p_teach", type=float, default=1.0, help="teacher-mix prob at the start of hand-over")
    ap.add_argument("--teach_steps", type=int, default=1500,
                    help="anneal p_teach to 0 over this many steps AFTER warm-up (0 = constant)")
    ap.add_argument("--lam_teach", type=float, default=0.0, help="S26 inner-loop teacher weight (0 = off)")
    ap.add_argument("--teach_P", type=int, default=3)
    ap.add_argument("--teach_trust", type=float, default=0.3, help="max row displacement of teacher target")
    ap.add_argument("--teach_start", type=int, default=500, help="enable the inner teacher from this step")
    ap.add_argument("--teach_min", type=float, default=0.02, help="skip matching if |W*-W0| is below this")
    ap.add_argument("--lam_scaf", type=float, default=1.0)
    ap.add_argument("--scaf_steps", type=int, default=1000, help="anneal length AFTER warm-up")
    ap.add_argument("--n_scaf", type=int, default=3)
    ap.add_argument("--T0", type=int, default=4)
    ap.add_argument("--curr_steps", type=int, default=1000)
    ap.add_argument("--match_db", type=int, default=3, help="audit delay-bin width")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--label", choices=["full", "unif", "scram"], default="full")
    ap.add_argument("--no_memory", action="store_true")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert args.T <= args.K and args.P <= args.T0 <= args.T, "need P <= T0 <= T <= K"
    if args.no_memory:                                      # keep the cue-only control pure
        args.p_teach, args.lam_scaf, args.lam_teach = 0.0, 0.0, 0.0
        args.lam_div, args.warm_steps = 0.0, 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    tr = Episodes(args.cache, T=args.T, n_probe=args.P, sigma_cue=args.sigma_cue, seed=args.seed)
    ev = copy.copy(tr)                                      # shares tensors; disjoint books
    ev.rng, ev.g = random.Random(999), torch.Generator().manual_seed(999)
    held = {b for b in tr.books if b % 10 == 0}
    ev.books, ev.big = [b for b in tr.books if b in held], [b for b in tr.big if b in held]
    tr.books, tr.big = [b for b in tr.books if b not in held], [b for b in tr.big if b not in held]
    assert tr.big and ev.big, "book split left an empty split"

    model = CFMMEM(K=args.K, S_w=args.S_w, S_r=args.S_r, kappa=args.kappa, sigma=args.sigma,
                   cap_c=args.cap_c, cap_mode=args.cap_mode, tangent=not args.no_tangent,
                   ls_init=args.ls_init, wscale=not args.no_wscale,
                   use_sa=not args.no_sa, zinit=not args.no_zinit).to(dev)
    wp = list(model.writer.parameters())
    wids = {id(p) for p in wp}
    rtp = [p for p in model.parameters() if id(p) not in wids]
    opt = torch.optim.AdamW([{"params": rtp, "lr": args.lr},
                             {"params": wp, "lr": args.lr_w}], weight_decay=0.0)
    mode = "cue-only (no_memory)" if args.no_memory else f"memory, label={args.label}"
    print(f"{mode} | sigma {args.sigma} | cap {args.cap_mode}(c={args.cap_c}) tangent {not args.no_tangent} "
          f"| wscale {not args.no_wscale} zinit {not args.no_zinit} sa {not args.no_sa} ls {args.ls_init} "
          f"lam_div {args.lam_div} m_tok {args.m_tok} oracle {args.oracle_mode} | clip {args.clip} "
          f"| lr_w {args.lr_w} | warm {args.warm_steps} p_teach {args.p_teach} anneal {args.teach_steps} "
          f"| lam_teach {args.lam_teach} from {args.teach_start} | device {dev} "
          f"| train books {len(tr.books)}, eval books {len(ev.books)}")

    for step in range(1, args.steps + 1):
        T_cur = args.T if args.curr_steps <= 0 else min(args.T, args.T0 + int((args.T - args.T0) * step / args.curr_steps))
        tr.T, tr.n_home = T_cur, int(T_cur * tr.p_home)
        bt = to_dev(tr.batch(args.B), dev)
        W, info = run_episode(model, bt, min(args.L, T_cur), args.label, grad=True,
                              memory=not args.no_memory, m_tok=args.m_tok)
        # ---- IGN: warm-up (reader learns to address; phi cannot drift into consensus) ----
        warm = step <= args.warm_steps
        opt.param_groups[1]["lr"] = 0.0 if warm else args.lr_w
        if warm:
            p_t = 1.0
        elif args.teach_steps <= 0:
            p_t = args.p_teach
        else:
            p_t = args.p_teach * max(0.0, 1.0 - (step - args.warm_steps) / args.teach_steps)
        L_read, L_or = probe_terms(model, W, bt, info["w"], p_t, oracle_mode=args.oracle_mode)
        L_cap = (W.norm(dim=-1) - 1).clamp_min(0).pow(2).sum(-1).mean()
        lam_s = 0.0 if warm else args.lam_scaf * max(0.0, 1.0 - (step - args.warm_steps) / max(1, args.scaf_steps))
        L_sc = scaffold_loss(model, W, bt, args.n_scaf) if lam_s > 0 else torch.zeros((), device=dev)
        loss = L_read + args.lam_or * L_or + args.lam_cap * L_cap + lam_s * L_sc
        if args.lam_div > 0 and not warm:
            loss = loss + args.lam_div * diversity_loss(W)
        if args.lam_str > 0 and info["last"] is not None:
            loss = loss + args.lam_str * reflow_loss(model, info["last"])
        tn = torch.zeros((), device=dev); tskip = 0
        if args.lam_teach > 0 and not warm and step >= args.teach_start and info["last"] is not None:
            Wstar, tn = inner_teacher(model, info["last"][0], bt, info["w"], args.teach_P, args.teach_trust)
            if float(tn) >= args.teach_min:
                loss = loss + args.lam_teach * teach_loss(model, info["last"], Wstar)
            else:
                tskip = 1                                   # W* ~ W0: matching would train v == 0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g_w = sum(p.grad.norm() ** 2 for p in wp if p.grad is not None) ** 0.5
        if warm:                                            # freeze phi; no stale Adam momentum
            for p in wp:
                if p.grad is not None:
                    p.grad.zero_()
        if args.clip == "group":
            torch.nn.utils.clip_grad_norm_(rtp, 1.0)
            torch.nn.utils.clip_grad_norm_(wp, 1.0)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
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
            gains = [p.detach().flatten() for n_, p in model.writer.named_parameters()
                     if n_.endswith(("g1", "g2", "g3"))]
            lstd = torch.cat(gains).std().item()            # NOT mean|g|: that is insensitive
            san = torch.stack([blk.sa.out_proj.weight.detach().norm()
                               for blk in model.writer.blocks]).mean().item()
            print(f"step {step:5d} T {T_cur:2d} | read {L_read.item():7.3f} oracle {L_or.item():7.3f} "
                  f"scaf {L_sc.item():7.3f} | disp {float(info['disp']):.4f} raw {float(info['raw']):.4f} "
                  f"bite {float(info['bite']):.4f} hit {float(info['hit']):.2f} |grad phi| {float(g_w):.4f} "
                  f"|W| {W.norm(dim=-1).mean().item():.3f} xep {xep:.3f} row {rowcos:.3f} rank1 {top1:.3f} "
                  f"lstd {lstd:.4f} sa {san:.3f} | s_ema {model.s_ema.item():.2f}"
                  + (f" | teach |dW| {float(tn):.3f} skip {tskip}" if args.lam_teach > 0 else "")
                  + ("  WARM" if warm else ""))
        if step % args.eval_every == 0 and step != args.steps:
            report(evaluate(model, ev, args, dev), args.P, f"eval @ {step}", args.match_db, args.n_boot)
    report(evaluate(model, ev, args, dev), args.P, "final", args.match_db, args.n_boot)

if __name__ == "__main__":
    main()