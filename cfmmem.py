"""cfmmem.py -- CFMMEM v0.1 + patch 11.

  python cfmmem.py --cache gut_minilm.pt --steps 6000 --save ck.pt --save_all   # FIXED default
  python cfmmem.py --cache gut_minilm.pt --steps 6000 --lam_cond 0.1            # stronger barrier
  python cfmmem.py --cache gut_minilm.pt --steps 6000 --warm_steps 400 --cond_where endpoint
                                                                              # patch 10
  python cfmmem.py --cache gut_minilm.pt --load ck.pt --steps 0                 # probe a checkpoint

======================================================================
F26 -- THE INSTRUMENTS WERE RIGHT; THE PLACEMENT AND TIMING WERE WRONG
======================================================================
Patch 10 applied the log-det barrier to the ENDPOINT only and unfroze the writer at step
400. Both choices defeated it.

(1) ENDPOINT-ONLY IS STRUCTURALLY TOO LATE. By the time the barrier sees collapse, the
    writer's INPUTS are identical rows. Equivariance then forces identical velocity, so
    d(velocity difference)/d(params) ~ 0. The barrier can push on W; the writer cannot act
    differentially on that push. Fix: --cond_where write (default) applies the barrier
    INSIDE the unroll, at every window write, while rows are still distinguishable.
    Cost: L=6 Cholesky of 32x32 per batch element -- negligible. Only window writes carry
    grad, but phi is shared, so the policy transfers (F9's argument).

(2) THE WRITER UNFROZE INTO A STILL-BLIND READER. Headroom crosses 0.02 at:
      cond run   @500 -0.0015  @1000 +0.0002  @1500 +0.0247  @2000 +0.0488  -> ~1400
      no_sa run  @500 +0.0013  @1000 +0.0007  @1500 +0.0057  @2000 +0.0371  -> ~1730
    warm_steps was 400. The writer trained for 1000-1330 steps against NO retrieval
    signal, collapsed, and the reader arrived later to find an absorbing state.
    Fix: --warm_steps default 1800. New monitor `rdy` (relative read-error reduction from
    perfect slots vs W_init on the training batch) makes this checkable AT unfreeze.
    I applied the earned-gate principle to the inner teacher (F22) and never to the writer.

THE PROOF OF MECHANISM (patch 10, no_sa run, step 600):
    step 550:  rank1 0.992  cbar 65.64  zdep 0.001  wsel 0.049
    step 600:  rank1 0.580  cbar 19.07  zdep 0.398  wsel 0.137   <- BARRIER WORKED
    step 650:  rank1 0.995  cbar 67.01  zdep 0.129  wsel 0.034   <- re-collapsed
When rows spread, Z-dependence jumps 400x (0.001 -> 0.398) and write selectivity triples.
The transposed head, the geodesic step, the price -- all of it functions. The single
obstacle is that collapse wins in the first ~50 optimizer steps and is absorbing.
Also: --no_sa alone did NOT prevent collapse (rank1 0.993 at 450), so wh at near-uniform
is ALSO a consensus driver. Removing self-attention is not sufficient.

BARRIER NUMERICS VERIFIED: cbar at init = -1.90 (random unit rows have Marchenko-Pastur
spread lambda in [0.51,1.66], NOT exact orthogonality which would give -3.05). At
rho=0.992: lambda_max+eps = 31.852 (ln 3.461), lambda_min+eps = 0.108 x31 (-68.99) -> 65.53.
Logs read 65.5-66.9 throughout. At lam_cond 0.02 the penalty is 1.31 against a total loss
~2.7: comparable, NOT dominant. Raise --lam_cond 0.1 if it still loses.

RULE FOR THE SPEC: an anti-degeneracy term must act AT THE POINT WHERE THE DEGENERACY
FORMS, and a downstream module must not be trained before its upstream signal exists.
Every failure of the last four patches was a violation of one half of that rule.

======================================================================
F25 -- RANK-1 IS ABSORBING, AND PERMUTATION EQUIVARIANCE GUARANTEES IT
======================================================================
Every component is row-equivariant: sa(h,h,h), WriteHead (softmax over rows), the row-wise
mlp, and the geodesic step. IDENTICAL ROWS => identical outputs => identical velocity =>
identical rotation => rank-1 preserved EXACTLY. The all-rows-equal configuration is an
INVARIANT MANIFOLD of the flow. No equivariant map can escape it. And cos^2 (lam_div) has
zero gradient exactly there (F18), so the diagonal is absorbing AND unpenalised.
Hence cond_barrier = -log det(G + eps I), which DIVERGES as rows align:
    row rho    eps=1e-3    eps=0.1     cos^2 tangent grad
    0.00         -0.03      -3.05      0.0271 (at rho=0.5)
    0.90         67.7       46.5       0.0245
    0.99        136.4       65.0       0.0087
    1.00        210.7       67.9       0        <- cos^2 VANISHES, log-det DIVERGES
Repulsive gradient scale 1/(lambda_min+eps): 0.91 -> 5.0 -> 9.1 -> 10.0 at eps=0.1.
eps=0.1 (not 1e-3, which gives gradient 1000 and is over-stiff). Spectrum of G+eps I lies
in [0.1, 32.1], condition 321 -- fp32-safe, and Cholesky always succeeds since G is PSD.

======================================================================
F24 -- THE WRITE-SIDE ATTENTION COULD NOT BE SELECTIVE (fixed in patch 9)
======================================================================
    legacy:  ca(h, Z, Z)  query from W (K rows), keys = Z (m=1) -> softmax over ONE key == 1
             output_k = V(Z_0) for EVERY k -> identical injection into all rows
    reader:  ca(qry, Wn, Wn)  keys = W (K=32) -> softmax over 32 -> SELECTIVE
WriteHead transposes it: query from Z, keys from W, values from Z, softmax over K ROWS.
The item chooses its row. Cosine attention, learnable scale 10, output proj zero-init.
Verified at init: wsel 0.166-0.184 = 5-6x uniform. wsel = 1/K is FORCED once rank1.
m_tok 3 was a NULL LEVER: Ztok = [z, pre, suf] are ~0.8-correlated views of the SAME item.
Real token-level Z (S26/F7) means different WORDS and needs a re-prep.

======================================================================
READER: SOLVED AND ROBUST. STOP TOUCHING IT.
======================================================================
Survived 5500 steps of a collapsed writer without degrading. patch 10 final headroom(s=0)
+0.1075 / +0.1150; attn TARGET 0.889/0.935 at t=.50, 0.956/0.981 at t=.85. patch 1 ref +0.123.
F19 mechanism: attn = 0.000, NOT 1/K, in the 'single' arm -> the reader locked onto the
    W_init PADDING, constant across episodes: a CONSTANT-INPUT SHORTCUT.
        oracle_state('single') = [z x 1] + [W_init x 31]   <- 31/32 constant
        oracle_state('copies') = [z x 32]                  <-  0/32 constant
    'copies' removes it. --oracle_train copies / --oracle_eval single (S16b). I introduced
    this regression in F17 and misdiagnosed it as an architectural fact.
F21 --p_teach_min 0.25: annealing to exactly 0 at step 1900 decayed the reader.

======================================================================
OTHER CARRIED-FORWARD FINDINGS
======================================================================
F22  A hard clamp has a DEAD MAGNITUDE GRADIENT: theta = min(n,tmax) -> dtheta/dn = 0 above
     the bound. --lam_v prices the MEAN angle per radian. Selective writing (0.5 rad into
     1 of 32 rows -> mean 0.016) costs 0.0008 at lam_v 0.05; uniform shouting (mean 7)
     costs 0.35. Keep it.
F20  Bounded geodesic step (sphere exp, tangent v, clamped angle). Norm exact, identity at
     v=0, no cap, no dead RADIAL gradient.
F15  tanh cap n -> c*tanh(n/c) is a CONTRACTION for every n>0, applied every Euler step: an
     unwritten forgetting clock. Fingerprint: writer out zero-init, so patch-1 step-1 |W| =
     tanh^(3*T0)(W_init rows) = 0.3624 for T0=4; the log said 0.363.
F16  Writer added branch outputs to RAW W (rows O(1)) while branches read AdaLN(W) (row norm
     sqrt(d) ~ 19.6): the state was ~4% of the internal signal. Fix: scale by sqrt(d).
F18  Zero-init branch OUTPUT projections is the identity start that works; a scalar gain is
     not. lam_div (cos^2) is STATIONARY at consensus -- superseded by cond_barrier.
E10  Memory-free irreducible error at cos(q,z)=0.797: 0.412 at t=.06, 0.942 at .44, 1.321 at
     .75, 1.075 at .94; with exact z it is 0 at EVERY t. Memory matters MORE at high t. The
     S10 Beta tilt is RETAINED.
CRN  All eval conditions share one x0 -> paired contrasts, ~70x tighter CIs.
AUDIT Bootstrap clusters on the HOME BOOK (30), not the episode (128). Headroom gate. With
     mem-shuf at 0 there is no content to allocate, so S_b measures item difficulty, NOT
     allocation. The consistently negative dF_b is not a refutation of the hypothesis.

CORRECTIONS KEPT FOR THE RECORD
 *  `ls` (mean |g|) was INSENSITIVE; replaced by lstd = std over gain entries.
 *  The shared-out power-iteration hypothesis is RULED OUT by the row ~ rank1 signature.
 *  60-step runs cannot answer ignition; patch 1's reader turned state-sensitive ~1000-1500.

WARNING: item_weights sets rho = eps + exp(-(T-1-i)/tau_r), an exact function of delay, so
the recency channel is NOT identifiable. S_rho is not reported.

MONITORS: raw = pre-clamp angle (rad); bite = excess angle; hit = clamp fraction;
    ang = pre-clamp angle, LIVE (priced by --lam_v); disp = net ||W1-W0|| per write;
    zdep = ||v(Z)-v(Z_shuffled)||/||v(Z)|| (~0 => content-blind);
    wh = write-path output projection norm; wsel = write-head max attention over rows
    (1/K = no placement, FORCED once rank1);
    cbar = the barrier value THE LOSS USES (window mean under --cond_where write,
           endpoint under --cond_where endpoint);
    rdy  = relative read-error reduction, perfect slots vs W_init, on the training batch.
PASS AT THE FIRST LOG AFTER UNFREEZE: rank1 < 0.3, cbar < 20, zdep > 0.05.
The step-600 transient shows those numbers are reachable together.
EXPECTED STEP-1: |W| 1.000 disp 0.1247 raw 0.0000 hit 0.00 row 0.000 rank1 0.050
cbar ~ -1.9 sa 0.000 wh 0.000 zdep 0.000 wsel ~0.17 rdy ~0.00 gW 0.00000 WARM.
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

class WriteHead(nn.Module):
    """F24: the ITEM selects its ROW. query from Z, keys from W, values from Z,
    softmax over K rows -> selective placement. Permutation-equivariant over rows.
    Cosine attention with a learnable scale so selectivity exists at init.
    Output projection zero-init: identity start (F18)."""
    def __init__(self, d, heads=4, logit_scale=10.0):
        super().__init__()
        assert d % heads == 0, "d must be divisible by heads"
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.scale = nn.Parameter(torch.tensor(float(logit_scale)))

    def forward(self, W, Z, return_attn=False):        # W (B,K,d), Z (B,m,d)
        B, K, d = W.shape
        sp = lambda x, f: f(x).view(B, -1, self.h, self.dh).transpose(1, 2)
        q, k, v = sp(Z, self.q), sp(W, self.k), sp(Z, self.v)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        a = ((q @ k.transpose(-1, -2)) * self.scale).softmax(-1)   # (B,h,m,K) over ROWS
        inj = (a.transpose(-1, -2) @ v).transpose(1, 2).reshape(B, K, d)
        out = self.o(inj)
        return (out, a) if return_attn else out

class WriterBlock(nn.Module):
    def __init__(self, d, d_t, heads=4, ls_init=1.0, use_sa=True, zinit=True,
                 write_head="transposed"):
        super().__init__()
        self.n1, self.n2, self.n3 = AdaLN(d, d_t), AdaLN(d, d_t), AdaLN(d, d_t)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.wh = WriteHead(d, heads) if write_head == "transposed" else None
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True) if write_head == "legacy" else None
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.use_sa = use_sa
        if zinit:
            nn.init.zeros_(self.sa.out_proj.weight); nn.init.zeros_(self.sa.out_proj.bias)
            if self.ca is not None:
                nn.init.zeros_(self.ca.out_proj.weight); nn.init.zeros_(self.ca.out_proj.bias)
            nn.init.zeros_(self.mlp[-1].weight);     nn.init.zeros_(self.mlp[-1].bias)
        self.g1 = nn.Parameter(torch.full((d,), ls_init))
        self.g2 = nn.Parameter(torch.full((d,), ls_init))
        self.g3 = nn.Parameter(torch.full((d,), ls_init))

    def forward(self, W, Z, e):
        if self.use_sa:
            h = self.n1(W, e); W = W + self.g1 * self.sa(h, h, h, need_weights=False)[0]
        h = self.n2(W, e)
        if self.wh is not None:
            W = W + self.g2 * self.wh(h, Z)                 # F24: softmax over ROWS
        else:
            W = W + self.g2 * self.ca(h, Z, Z, need_weights=False)[0]
        return W + self.g3 * self.mlp(self.n3(W, e))

class WriterVelocity(nn.Module):
    def __init__(self, d, d_t=128, layers=2, ls_init=1.0, wscale=True, use_sa=True, zinit=True,
                 write_head="transposed"):
        super().__init__()
        self.t = TimeEmb(d_t)
        self.zin = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.blocks = nn.ModuleList(
            WriterBlock(d, d_t, ls_init=ls_init, use_sa=use_sa, zinit=zinit, write_head=write_head)
            for _ in range(layers))
        self.nf = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.s = d ** 0.5 if wscale else 1.0                # F16

    def forward(self, W, t, Z):
        e, Z = self.t(t), self.zin(Z)
        H = W * self.s
        for blk in self.blocks:
            H = blk(H, Z, e)
        return self.out(self.nf(H))

class ReaderVelocity(nn.Module):
    """Unchanged since patch 6. SOLVED and robust."""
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
    """F20: bounded geodesic step. Norm preserved EXACTLY, identity at v=0."""
    u = F.normalize(W, dim=-1)
    v = v - (v * u).sum(-1, keepdim=True) * u
    n = _tnorm(v)
    th = n.clamp(max=theta_max)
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
    """F25/F26: -log det(G + eps I), G = W W^T. DIVERGES as rows align.
    Cholesky rather than logdet: G is PSD so G+eps I is SPD and the factorisation always
    succeeds; at eps=0.1 the spectrum lies in [eps, K+eps], condition ~321 (fp32-safe).
    F26: apply this INSIDE the unroll (--cond_where write), not just at the endpoint --
    once rows are identical the writer cannot act differentially on the barrier's push."""
    G = W @ W.transpose(1, 2)
    K = W.shape[1]
    eye = torch.eye(K, device=W.device, dtype=W.dtype).unsqueeze(0)
    L = torch.linalg.cholesky(G + eps * eye)
    return -2.0 * torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(-1).mean()

def diversity_loss(W):
    """F18: cos^2. STATIONARY at exact consensus. Kept for A/B only."""
    Wn = F.normalize(W, dim=-1)
    G = Wn @ Wn.transpose(1, 2)
    K = W.shape[1]
    return ((G.pow(2).sum((1, 2)) - G.diagonal(dim1=1, dim2=2).pow(2).sum(1)) / (K * (K - 1))).mean()

# ---------------------------------------------------------------- model
class CFMMEM(nn.Module):
    def __init__(self, K=32, d=384, S_w=3, S_r=6, kappa=2.0, eps=0.1, sigma=0.05,
                 p_uniform=0.2, tau_r=10.0, w_max=5.0, cap_c=1.0, cap_mode="sphere",
                 tangent=True, ls_init=1.0, wscale=True, use_sa=True, zinit=True,
                 step_mode="geodesic", theta_write=0.5, rand_pad=False, write_head="transposed"):
        super().__init__()
        self.K, self.d, self.S_w, self.S_r = K, d, S_w, S_r
        self.kappa, self.eps, self.sigma, self.cap_c = kappa, eps, sigma, cap_c
        self.p_uniform, self.tau_r, self.w_max = p_uniform, tau_r, w_max
        self.cap, self.tangent = CAPS[cap_mode], tangent
        self.step_mode, self.theta_write = step_mode, theta_write
        self.rand_pad = rand_pad
        self.W_init = nn.Parameter(torch.randn(K, d) * 0.5 / d ** 0.5)
        self.writer = WriterVelocity(d, ls_init=ls_init, wscale=wscale, use_sa=use_sa,
                                     zinit=zinit, write_head=write_head)
        self.reader = ReaderVelocity(d)
        self.register_buffer("s_ema", torch.ones(()))

    def write(self, W, Z, stats=None):
        tmax = self.theta_write / self.S_w
        for s in range(self.S_w):
            t = torch.full((W.shape[0], 1), s / self.S_w, device=W.device)
            v = self.writer(W, t, Z) / self.S_w
            if self.step_mode == "geodesic":
                u = F.normalize(W, dim=-1)
                vt = v - (v * u).sum(-1, keepdim=True) * u
                n = _tnorm(vt)
                if stats is not None:
                    stats["raw"].append(n.mean().detach())
                    stats["bite"].append((n - tmax).clamp_min(0).mean().detach())
                    stats["hit"].append((n > tmax).float().mean().detach())
                    stats["ang"].append(n.mean())                             # LIVE (F22)
                W = sphere_exp(W, v, self.cap_c, tmax)
            else:
                if self.tangent:
                    u = W / W.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    v = v - (v * u).sum(-1, keepdim=True) * u
                Wr = W + v
                Wc = self.cap(Wr, self.cap_c)
                if stats is not None:
                    nn_, nc_ = Wr.norm(dim=-1), Wc.norm(dim=-1)
                    stats["bite"].append((Wr - Wc).norm(dim=-1).mean().detach())
                    stats["hit"].append(((nn_ - nc_) > 0.1 * self.cap_c).float().mean().detach())
                    stats["raw"].append((Wr - W).norm(dim=-1).mean().detach())
                    stats["ang"].append(_tnorm(v).mean())
                W = Wc
        return W

    def err(self, W, t, q, z, x0):
        xt = (1 - t) * x0 + t * z
        return ((self.reader(xt, t, q, W) - (z - x0)) ** 2).sum(-1)

    @torch.no_grad()
    def read(self, W, q, sigma=None, x0=None):
        if x0 is None:
            s0 = self.sigma if sigma is None else sigma
            x0 = q + s0 * torch.randn_like(q)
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
        x0 = zc + self.sigma * torch.randn_like(zc)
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
        delta = torch.arange(T - 1, -1, -1, device=s.device).float()   # rho == f(delay)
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
    assert T <= model.K, "teacher state needs T <= K"
    pad = _padding(model, B, model.K - T, d, Z.device)
    return Z if pad is None else torch.cat([Z, pad], 1)

def oracle_state(model, z, mode="single"):
    if mode == "copies":
        return z.unsqueeze(1).expand(-1, model.K, -1)
    N, d = z.shape
    pad = _padding(model, N, model.K - 1, d, z.device)
    return z.unsqueeze(1) if pad is None else torch.cat([z.unsqueeze(1), pad], 1)

# ---------------------------------------------------------------- one episode
def run_episode(model, bt, L, label, grad, memory=True, m_tok=1,
                cond_where="write", cond_eps=0.1):
    Z, Zc = bt["Z"], bt["Zc"]
    Zt = bt.get("Ztok", None)
    assert m_tok <= 1 or Zt is not None, "--m_tok 3 needs cfmmem_data.py with Ztok"
    B, T, d = Z.shape
    W = model.W_init.unsqueeze(0).expand(B, -1, -1)
    raw, disp, last, cbars = [], [], None, []
    stats = {"bite": [], "hit": [], "raw": [], "ang": []}
    for t in range(T):
        with torch.no_grad():
            raw.append(model.surprise(W.detach(), Zc[:, t], Z[:, t]))
        if not memory:
            continue
        Zi = Z[:, t:t + 1] if m_tok <= 1 else Zt[:, t]
        win = grad and t >= T - L
        with torch.set_grad_enabled(win):
            W1 = model.write(W, Zi, stats if win else None)
        if win:
            disp.append((W1 - W).norm(dim=-1).mean().detach())
            if cond_where == "write":
                cbars.append(cond_barrier(W1, cond_eps))    # F26: LIVE, at the point of formation
        if t == T - 1:
            last = (W, W1, Zi)
        W = W1
    w, b = model.item_weights(model.norm_surprise(torch.stack(raw, 1)), label)
    if grad and memory and W.requires_grad:
        W.retain_grad()
    if cbars:
        cbar = torch.stack(cbars).mean()
    elif grad and memory and W.requires_grad:
            cbar = cond_barrier(W, cond_eps)                # endpoint mode
    else:
        cbar = torch.zeros((), device=Z.device)
    mean = lambda xs: torch.stack(xs).mean() if xs else torch.zeros((), device=Z.device)
    return W, dict(w=w, b=b, disp=mean(disp), bite=mean(stats["bite"]),
                   hit=mean(stats["hit"]), raw=mean(stats["raw"]),
                   ang=mean(stats["ang"]), cbar=cbar, last=last)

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
    B, P, _ = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item)
    if x0 is None:
        x0 = q + model.sigma * torch.randn_like(q)
    if t is None:
        t = model.sample_t(w, ab).unsqueeze(-1)
    return (w * model.err(expand_state(W, B, P), t, q, z, x0)).mean()

def probe_terms(model, W, bt, w_item, p_teach=0.0, oracle_train="copies", p_single=0.0):
    if p_teach > 0:
        use = torch.rand(W.shape[0], 1, 1, device=W.device) < p_teach
        W = torch.where(use, teacher_state(model, bt["Z"]), W)
    B, P, _ = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item)
    x0 = q + model.sigma * torch.randn_like(q)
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
    x0 = q + model.sigma * torch.randn_like(q)
    t = torch.rand(B * n, 1, device=W.device)
    return model.err(expand_state(W, B, n), t, q, z, x0).mean()

def reflow_loss(model, last):
    W0, W1, Zl = last
    t = torch.rand(W0.shape[0], 1, 1, device=W0.device)
    Wbar = (1 - t) * W0.detach() + t * W1.detach()
    return ((model.writer(Wbar, t.squeeze(-1), Zl) - (W1.detach() - W0.detach())) ** 2).mean()

def inner_teacher(model, W0, bt, w_item, P=3, trust=0.3):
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
            W = model.cap(W - g, model.cap_c)
        D = W.detach() - W0
        n = D.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        Wstar = model.cap(W0 + D * (trust / n).clamp(max=1.0), model.cap_c)
    finally:
        for p, r in zip(rp, req):
            p.requires_grad_(r)
    return Wstar.detach(), D.norm(dim=-1).mean().detach()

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
    """F26: relative read-error reduction, perfect slots vs W_init, on the TRAINING batch.
    The writer must not be trained before this is meaningfully positive. Cheap: 2 forwards."""
    B, P, d = bt["q"].shape
    q, z, ab, w = probe_meta(bt, w_item)
    x0 = q + model.sigma * torch.randn_like(q)
    t = model.sample_t(w, ab).unsqueeze(-1)
    Wi = expand_state(model.W_init.unsqueeze(0).expand(B, -1, -1), B, P)
    Wt = expand_state(teacher_state(model, bt["Z"]), B, P)
    ei = (w * model.err(Wi, t, q, z, x0)).mean()
    et = (w * model.err(Wt, t, q, z, x0)).mean()
    return ((ei - et) / ei.clamp_min(1e-6)).item()

@torch.no_grad()
def z_dependence(model, W, Z):
    """F23: ||v(W,Z) - v(W,Z_shuffled)|| / ||v(W,Z)||. ~0 => content-blind. Needs B > 1."""
    B = W.shape[0]
    if B < 2:
        return float("nan")
    t0 = torch.zeros(B, 1, device=W.device)
    v1 = model.writer(W, t0, Z)
    v2 = model.writer(W, t0, Z.roll(1, 0))
    return ((v1 - v2).norm() / v1.norm().clamp_min(1e-6)).item()

@torch.no_grad()
def write_selectivity(model, W, Z):
    """F24/F25: mean MAX attention over ROWS, write head of block 0 at t=0.
    1/K is FORCED once rank1. nan in legacy mode."""
    blk = model.writer.blocks[0]
    if blk.wh is None:
        return float("nan")
    e = model.writer.t(torch.zeros(W.shape[0], 1, device=W.device))
    h = blk.n2(W * model.writer.s, e)
    _, a = blk.wh(h, model.writer.zin(Z), return_attn=True)
    return a.max(-1).values.mean().item()

def _wproj_norm(model):
    vs = [(blk.wh.o.weight if blk.wh is not None else blk.ca.out_proj.weight).detach().norm()
          for blk in model.writer.blocks]
    return torch.stack(vs).mean().item()

@torch.no_grad()
def attn_probe(model, bt, dev, grid=(0.15, 0.50, 0.85)):
    """F19: attention mass on the TARGET row and on the PADDING rows, under perfect slots."""
    B, P, d = bt["q"].shape
    Tc = bt["Z"].shape[1]
    Wp = expand_state(teacher_state(model, bt["Z"]), B, P)
    q, z = bt["q"].reshape(-1, d), bt["z"].reshape(-1, d)
    ti = bt["t_idx"].reshape(-1)
    keep = ti >= 0
    if keep.sum() == 0:
        return torch.full((2 * len(grid),), float("nan"), device=dev)
    x0 = q + model.sigma * torch.randn_like(q)
    tgt_out, pad_out = [], []
    for tv in grid:
        t = torch.full((q.shape[0], 1), tv, device=dev)
        xt = (1 - t) * x0 + t * z
        _, aw = model.reader(xt, t, q, Wp, return_attn=True)
        mass = aw.mean(1).squeeze(1)
        tgt = mass.gather(1, ti.clamp_min(0).unsqueeze(1)).squeeze(1)
        tgt_out.append(tgt[keep].mean())
        pad_out.append(mass[:, Tc:].sum(1)[keep].mean())
    return torch.stack(tgt_out + pad_out)

# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, ep, args, dev, n_batches=8, n_xi=4, m_min=0.1):
    model.eval()
    assert n_batches >= 1, "evaluate needs at least one batch"
    grid = torch.tensor([.06, .19, .31, .44, .56, .69, .81, .94], device=dev)
    lo, hi = grid <= .25, grid >= .75
    names = ("mem", "abl", "shuf", "teach")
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
                 "shuf": rep(W.roll(1, 0)), "teach": rep(teacher_state(model, bt["Z"]))}
        x0s = [q + model.sigma * torch.randn_like(q) for _ in range(n_xi)]
        xr = q + model.sigma * torch.randn_like(q)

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
        R["cos_q"].append((q * z).sum(-1)[keep])
        R["seg"].append(torch.arange(P, device=dev).expand(B, P).reshape(-1)[keep])
        R["delay"].append(bt["delay"].reshape(-1)[keep])
        R["margin"].append(mar[keep])
        R["cl"].append(bt["home"].unsqueeze(1).expand(B, P).reshape(-1)[keep])
        R["b"].append(info["b"].gather(1, bt["t_idx"].clamp_min(0)).reshape(-1)[keep])
    R["attn"].append(attn_probe(model, bt, dev))
    R["K"].append(torch.tensor([float(args.K)], device=dev))
    model.train()
    return {k: torch.cat(v) for k, v in R.items()}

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
    qq = torch.quantile(bs, torch.tensor([0.025, 0.975], dtype=torch.float64, device=bs.device))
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
        print("    WARNING: headroom ~ 0 -> reader not state-sensitive; C/F and S_b NOT interpretable.")
    if R["C_mem"].numel() and R["C_mem"].mean().item() < 0:
        print("    NOTE: mean C_mem < 0 -> the oracle 'floor' is not yet a floor.")
    for c in ("mem", "abl", "teach"):
        g = [(R["cos_" + c] - cq)[R["seg"] == k].mean().item() for k in range(P)]
        print(f"  gain by delay (long->short), {c}: " + " ".join(f"{x:6.3f}" for x in g))
    if R["absent_cos"].numel():
        a, a0 = R["absent_cos"].mean().item(), R["absent_cos0"].mean().item()
        print(f"  absent probes: cos(u,q) sample {a:.3f} | sigma=0 {a0:.3f}   gate (>= 0.95): {'PASS' if a >= 0.95 else 'not yet'}")
    dF, dC, cells, n = did(R["F_mem"], R["C_mem"], R["b"], R["delay"], R["margin"], db)
    print(f"  audit (delay bin {db} x margin tercile; {cells} cells, n={n}): "
          f"dF_b = {dF:.4f}  dC_b = {dC:.4f}  S_b = {dF - dC:.4f}")
    print("    goal needs dF_b > 0 AND dC_b ~ 0; S_b > 0 driven by dC_b < 0 is a FAILURE.")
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
    ap.add_argument("--lr_w", type=float, default=3e-4)
    ap.add_argument("--cap_c", type=float, default=1.0)
    ap.add_argument("--cap_mode", choices=["sphere", "proj", "tanh"], default="sphere")
    ap.add_argument("--no_tangent", action="store_true")
    ap.add_argument("--step_mode", choices=["geodesic", "euler"], default="geodesic")
    ap.add_argument("--theta_write", type=float, default=0.5)
    ap.add_argument("--lam_v", type=float, default=0.05)
    ap.add_argument("--write_head", choices=["transposed", "legacy"], default="transposed")
    ap.add_argument("--ls_init", type=float, default=1.0)
    ap.add_argument("--no_wscale", action="store_true")
    ap.add_argument("--no_zinit", action="store_true")
    ap.add_argument("--no_sa", action="store_true")
    ap.add_argument("--lam_cond", type=float, default=0.02)
    ap.add_argument("--cond_eps", type=float, default=0.1)
    ap.add_argument("--cond_where", choices=["write", "endpoint"], default="write",
                    help="F26: write = barrier inside the unroll (act where collapse forms)")
    ap.add_argument("--lam_div", type=float, default=0.0)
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
    ap.add_argument("--warm_steps", type=int, default=1800,
                    help="F26: phi frozen until the reader is state-sensitive (~1400-1730 measured)")
    ap.add_argument("--p_teach", type=float, default=1.0)
    ap.add_argument("--p_teach_min", type=float, default=0.25)
    ap.add_argument("--teach_steps", type=int, default=1500)
    ap.add_argument("--lam_teach", type=float, default=0.0)
    ap.add_argument("--teach_P", type=int, default=3)
    ap.add_argument("--teach_trust", type=float, default=0.3)
    ap.add_argument("--teach_start", type=int, default=500)
    ap.add_argument("--teach_min", type=float, default=0.02)
    ap.add_argument("--lam_scaf", type=float, default=1.0)
    ap.add_argument("--scaf_steps", type=int, default=1000)
    ap.add_argument("--n_scaf", type=int, default=3)
    ap.add_argument("--T0", type=int, default=4)
    ap.add_argument("--curr_steps", type=int, default=1000)
    ap.add_argument("--match_db", type=int, default=3)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--label", choices=["full", "unif", "scram"], default="full")
    ap.add_argument("--no_memory", action="store_true")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--save", default="")
    ap.add_argument("--save_all", action="store_true")
    ap.add_argument("--load", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert args.T <= args.K and args.P <= args.T0 <= args.T, "need P <= T0 <= T <= K"
    assert args.theta_write > 0 and args.cond_eps > 0, "theta_write and cond_eps must be positive"
    if args.oracle_mode is not None:
        args.oracle_train = args.oracle_eval = args.oracle_mode
    if args.no_memory:
        args.p_teach, args.lam_scaf, args.lam_teach = 0.0, 0.0, 0.0
        args.lam_div = args.lam_cond = args.lam_v = 0.0
        args.warm_steps, args.p_teach_min = 0, 0.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    tr = Episodes(args.cache, T=args.T, n_probe=args.P, sigma_cue=args.sigma_cue, seed=args.seed)
    ev = copy.copy(tr)
    ev.rng, ev.g = random.Random(999), torch.Generator().manual_seed(999)
    held = {b for b in tr.books if b % 10 == 0}
    ev.books, ev.big = [b for b in tr.books if b in held], [b for b in tr.big if b in held]
    tr.books, tr.big = [b for b in tr.books if b not in held], [b for b in tr.big if b not in held]
    assert tr.big and ev.big, "book split left an empty split"

    model = CFMMEM(K=args.K, S_w=args.S_w, S_r=args.S_r, kappa=args.kappa, sigma=args.sigma,
                   cap_c=args.cap_c, cap_mode=args.cap_mode, tangent=not args.no_tangent,
                   ls_init=args.ls_init, wscale=not args.no_wscale,
                   use_sa=not args.no_sa, zinit=not args.no_zinit,
                   step_mode=args.step_mode, theta_write=args.theta_write,
                   rand_pad=args.rand_pad, write_head=args.write_head).to(dev)
    if args.load:
        ck = torch.load(args.load, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"loaded WEIGHTS from {args.load} (saved at step {ck.get('step', '?')}); "
              f"schedules RESTART -- not an exact resume")
    wp = list(model.writer.parameters())
    wids = {id(p) for p in wp}
    rtp = [p for p in model.parameters() if id(p) not in wids]
    opt = torch.optim.AdamW([{"params": rtp, "lr": args.lr},
                             {"params": wp, "lr": args.lr_w}], weight_decay=0.0)
    mode = "cue-only (no_memory)" if args.no_memory else f"memory, label={args.label}"
    print(f"{mode} | sigma {args.sigma} | WRITE_HEAD {args.write_head} sa {not args.no_sa} "
          f"| STEP {args.step_mode} theta_write {args.theta_write:.4f} lam_v {args.lam_v} "
          f"| COND lam {args.lam_cond} eps {args.cond_eps} WHERE {args.cond_where} "
          f"(lam_div {args.lam_div}) r {args.cap_c} "
          f"| wscale {not args.no_wscale} zinit {not args.no_zinit} ls {args.ls_init} "
          f"m_tok {args.m_tok} rand_pad {args.rand_pad} "
          f"| ORACLE train {args.oracle_train} eval {args.oracle_eval} | clip {args.clip} "
          f"lr_w {args.lr_w} | warm {args.warm_steps} p_teach {args.p_teach}->{args.p_teach_min} "
          f"over {args.teach_steps} | lam_teach {args.lam_teach} from {args.teach_start} "
          f"| device {dev} | train books {len(tr.books)}, eval books {len(ev.books)}")

    for step in range(1, args.steps + 1):
        T_cur = args.T if args.curr_steps <= 0 else min(args.T, args.T0 + int((args.T - args.T0) * step / args.curr_steps))
        tr.T, tr.n_home = T_cur, int(T_cur * tr.p_home)
        bt = to_dev(tr.batch(args.B), dev)
        W, info = run_episode(model, bt, min(args.L, T_cur), args.label, grad=True,
                              memory=not args.no_memory, m_tok=args.m_tok,
                              cond_where=args.cond_where, cond_eps=args.cond_eps)
        warm = step <= args.warm_steps
        opt.param_groups[1]["lr"] = 0.0 if warm else args.lr_w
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
        L_read, L_or = probe_terms(model, W, bt, info["w"], p_t,
                                   oracle_train=args.oracle_train, p_single=p_single)
        L_cap = (W.norm(dim=-1) - 1).clamp_min(0).pow(2).sum(-1).mean()
        lam_s = 0.0 if warm else args.lam_scaf * max(0.0, 1.0 - (step - args.warm_steps) / max(1, args.scaf_steps))
        L_sc = scaffold_loss(model, W, bt, args.n_scaf) if lam_s > 0 else torch.zeros((), device=dev)
        loss = L_read + args.lam_or * L_or + args.lam_cap * L_cap + lam_s * L_sc
        if args.lam_v > 0 and not warm:
            loss = loss + args.lam_v * info["ang"]           # F22: price per radian
        if args.lam_cond > 0 and not warm:
            loss = loss + args.lam_cond * info["cbar"]       # F26: placement decided in run_episode
        if args.lam_div > 0 and not warm:
            loss = loss + args.lam_div * diversity_loss(W)   # F18: A/B only
        if args.lam_str > 0 and info["last"] is not None:
            loss = loss + args.lam_str * reflow_loss(model, info["last"])
        tn = torch.zeros((), device=dev); tskip = 0
        if args.lam_teach > 0 and not warm and step >= args.teach_start and info["last"] is not None:
            Wstar, tn = inner_teacher(model, info["last"][0], bt, info["w"], args.teach_P, args.teach_trust)
            if float(tn) >= args.teach_min:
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
            lstd = torch.cat(gains).std().item()
            san = torch.stack([blk.sa.out_proj.weight.detach().norm()
                               for blk in model.writer.blocks]).mean().item()
            whn = _wproj_norm(model)
            Zl = bt["Z"][:, -1:] if args.m_tok <= 1 else bt["Ztok"][:, -1]
            zdep = z_dependence(model, Wd, Zl)
            wsel = write_selectivity(model, Wd, Zl)
            rdy = reader_readiness(model, bt, info["w"])                     # F26 sequencing
            print(f"step {step:5d} T {T_cur:2d} | read {L_read.item():7.3f} oracle {L_or.item():7.3f} "
                  f"scaf {L_sc.item():7.3f} | disp {float(info['disp']):.4f} raw {float(info['raw']):.4f} "
                  f"bite {float(info['bite']):.4f} hit {float(info['hit']):.2f} |grad phi| {float(g_w):.4f} "
                  f"gW {gW:.5f} |W| {W.norm(dim=-1).mean().item():.3f} xep {xep:.3f} row {rowcos:.3f} "
                  f"rank1 {top1:.3f} cbar {float(info['cbar']):7.2f} lstd {lstd:.4f} sa {san:.3f} "
                  f"wh {whn:.3f} zdep {zdep:.3f} wsel {wsel:.3f} rdy {rdy:+.3f} "
                  f"| s_ema {model.s_ema.item():.2f}"
                  + (f" | teach |dW| {float(tn):.3f} skip {tskip}" if args.lam_teach > 0 else "")
                  + ("  WARM" if warm else ""))
        if step % args.eval_every == 0 and step != args.steps:
            report(evaluate(model, ev, args, dev), args.P, f"eval @ {step}", args.match_db, args.n_boot)
            if args.save and args.save_all:
                torch.save({"model": model.state_dict(), "args": vars(args), "step": step},
                           f"{args.save}.{step}")
    report(evaluate(model, ev, args, dev), args.P, "final", args.match_db, args.n_boot)
    if args.save:
        torch.save({"model": model.state_dict(), "args": vars(args), "step": args.steps}, args.save)
        print(f"saved {args.save}")

if __name__ == "__main__":
    main()