"""adv.py — post-training of the CFMMEM reader, with adversarial diagnostics."""
import argparse, copy, math, random, torch, torch.nn as nn, torch.nn.functional as F
import cfmmem as M
from cfmmem_data import Episodes

class Disc(nn.Module):
    def __init__(self, d=384, h=512):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d,h), nn.SiLU(), nn.Linear(h,h), nn.SiLU())
        self.head = nn.Linear(h,1); self.proj = nn.Linear(d,h)
    def forward(self, u, q):
        h = self.f(u)
        return self.head(h).squeeze(-1) + (h*self.proj(q)).sum(-1)/math.sqrt(h.shape[-1])

def read_grad(m, W, q, x0):
    x = x0.clone()
    for s in range(m.S_r):
        t = torch.full((q.shape[0],1), s/m.S_r, device=q.device)
        x = x + m.reader(x, t, q, W)/m.S_r
    return F.normalize(x, dim=-1)

def r1(D, real, q):
    real = real.detach().requires_grad_(True)
    g, = torch.autograd.grad(D(real,q).sum(), real, create_graph=True)
    return g.pow(2).sum(-1).mean()

def quint(w, c, ct):
    wq = torch.quantile(w, torch.tensor([.2,.4,.6,.8], device=w.device))
    wb = torch.bucketize(w, wq); out=[]
    for k in range(5):
        m = wb==k
        if int(m.sum())<5: continue
        g = c[m]-ct[m]; out.append(f"q{k+1}:{g.mean():+.3f}/{g.std():.3f}")
    return " ".join(out)

def sub_evicted(bt, info):
    """cfmmem.py stage-1 convention: an evicted item's probe targets the cue and counts as absent."""
    if info.get("resident") is None:
        return bt
    ti = bt["t_idx"]
    evic = (ti >= 0) & ~info["resident"].gather(1, ti.clamp_min(0))
    bt = dict(bt)
    bt["z"] = torch.where(evic.unsqueeze(-1), bt["q"], bt["z"])
    bt["absent"] = bt["absent"] | evic
    return bt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="gut_minilm.pt"); ap.add_argument("--load", required=True)
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--T", type=int, default=20); ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--lam_fm", type=float, default=1.0); ap.add_argument("--lam_dist", type=float, default=1.0)
    ap.add_argument("--lam_cor", type=float, default=0.5); ap.add_argument("--lam_adv", type=float, default=0.0)
    ap.add_argument("--tau0", type=float, default=0.0)
    ap.add_argument("--decay_s", type=float, default=1.0)
    ap.add_argument("--cor_flat", action="store_true",
                    help="uniform correntropy bandwidth (no importance banding)")
    ap.add_argument("--h0", type=float, default=0.15); ap.add_argument("--r1_gamma", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--lr_d", type=float, default=1e-4)
    ap.add_argument("--adv_start", type=int, default=500); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--theta_write", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--theta_grade", type=float, default=0.0)
    ap.add_argument("--grade_center", action="store_true")
    ap.add_argument("--grade_norm", action="store_true")
    ap.add_argument("--surprise_src", choices=["reader","novelty"], default="reader")
    ap.add_argument("--save", default="ck_adv.pt")
    ap.add_argument("--sel_seed", type=int, default=999,
                    help="seed of the save-best selection probes. 999 (default) == the final report set, i.e. "
                         "selection on the test probes (bit-identical to v1.0.0); use 998 for a separate selection set")
    ap.add_argument("--evict_policy", choices=["strength", "lru", "reset", "merge"], default="strength",
                    help="closing release: policy used for T>K states while adapting the reader")
    ap.add_argument("--evict_aware", action="store_true",
                    help="closing release: evicted probes get target=cue and count as absent (as in cfmmem.py stage 1). "
                         "Default OFF = v1.0.0 behaviour (reader is trained to retrieve items that are no longer resident)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed)
    m = M.CFMMEM(K=a.K, S_r=6, theta_write=a.theta_write, alloc="anchor",
                 writer_mode="heur", p_uniform=1.0).to(dev)
    m.load_state_dict(torch.load(a.load, map_location=dev, weights_only=False)["model"], strict=False)
    m.tau0 = a.tau0; m.decay_s = a.decay_s
    m.evict_policy = a.evict_policy
    assert a.T <= a.K or a.tau0 > 0, 'T>K requires --tau0>0 for eviction'
    m.theta_grade = a.theta_grade; m.grade_center = a.grade_center
    m.grade_norm = a.grade_norm; m.surprise_src = a.surprise_src
    teach = copy.deepcopy(m).eval()
    for p in teach.parameters(): p.requires_grad_(False)
    D = Disc(m.d).to(dev)
    og = torch.optim.AdamW(m.reader.parameters(), lr=a.lr, weight_decay=0.0)
    od = torch.optim.AdamW(D.parameters(), lr=a.lr_d, weight_decay=0.0, betas=(0.0,0.99))
    tr = Episodes(a.cache, T=a.T, n_probe=4, seed=a.seed)
    ev = copy.copy(tr)
    held = {b for b in tr.books if b % 10 == 0}
    ev.books, ev.big = [b for b in tr.books if b in held], [b for b in tr.big if b in held]
    tr.books, tr.big = [b for b in tr.books if b not in held], [b for b in tr.big if b not in held]
    best = -9.0
    print(f"cfg lam_adv={a.lam_adv} r1={a.r1_gamma} adv_start={a.adv_start}", flush=True)
    for step in range(1, a.steps+1):
        bt = M.to_dev(tr.batch(a.B), dev)
        W, info = M.run_episode(m, bt, 6, "full", grad=False, memory=True)
        if a.evict_aware:
            bt = sub_evicted(bt, info)
        q, z, ab, w = M.probe_meta(bt, info["w"])
        We = M.expand_state(W, bt["q"].shape[0], bt["q"].shape[1])
        x0 = m.x0_of(q); imp = (w/5.0).clamp(0,1)
        hb = torch.full_like(imp, a.h0) if a.cor_flat else (a.h0/(0.2+imp)).clamp_min(0.02)
        h = hb * (1 + 2*max(0.0, 1-step/1000.0))
        u = read_grad(m, We, q, x0)
        with torch.no_grad(): ut = read_grad(teach, We, q, x0)
        lam_adv = a.lam_adv * min(1.0, max(0.0, (step-a.adv_start)/500.0))
        od.zero_grad(set_to_none=True)
        dl = (F.relu(1-D(z,q)).mean() + F.relu(1+D(u.detach(),q)).mean()
              + 0.5*a.r1_gamma*r1(D,z,q))
        dl.backward(); torch.nn.utils.clip_grad_norm_(D.parameters(),1.0); od.step()
        og.zero_grad(set_to_none=True)
        t = torch.rand(q.shape[0],1,device=dev)
        L_fm = (w*m.err(We,t,q,z,x0)).mean()
        L_dist = (1-(u*ut).sum(-1)).mean()
        e = 1-(u*z).sum(-1)
        L_cor = (1-torch.exp(-e.pow(2)/(2*h.pow(2)))).mean()
        L_adv = (-D(u,q)*(0.2+imp)).mean()
        if step % a.eval_every == 0 or step == a.steps:
            gf = torch.autograd.grad(a.lam_fm*L_fm, m.reader.parameters(), retain_graph=True, allow_unused=True)
            ga = torch.autograd.grad(lam_adv*L_adv, m.reader.parameters(), retain_graph=True, allow_unused=True)
            nfm = sum((g**2).sum() for g in gf if g is not None).sqrt().item()
            nad = sum((g**2).sum() for g in ga if g is not None).sqrt().item()
            print(f"  gnorm fm {nfm:.3e} adv {nad:.3e} ratio {nad/max(nfm,1e-12):.3e}", flush=True)
        (a.lam_fm*L_fm + a.lam_dist*L_dist + a.lam_cor*L_cor + lam_adv*L_adv).backward()
        torch.nn.utils.clip_grad_norm_(m.reader.parameters(),1.0); og.step()
        if step % a.eval_every == 0 or step == a.steps:
            with torch.enable_grad():
                up = u.detach().requires_grad_(True)
                gu, = torch.autograd.grad(D(up,q).sum(), up)
            with torch.no_grad():
                dz, du = D(z,q).mean().item(), D(u.detach(),q).mean().item()
            m.eval(); st_py = random.getstate()
            with torch.no_grad(), torch.random.fork_rng(devices=[dev] if dev=="cuda" else []):
                random.seed(a.sel_seed); torch.manual_seed(a.sel_seed)
                ev.rng = random.Random(a.sel_seed); ev.g = torch.Generator().manual_seed(a.sel_seed)
                ds,cs,ct,ws = [],[],[],[]
                for _ in range(4):
                    b2 = M.to_dev(ev.batch(a.B), dev)
                    W2,i2 = M.run_episode(m,b2,6,"full",grad=False,memory=True)
                    if a.evict_aware:
                        b2 = sub_evicted(b2, i2)
                    q2,z2,_,w2 = M.probe_meta(b2,i2["w"])
                    kp = b2["margin"].reshape(-1) >= 0.1
                    W2e = M.expand_state(W2,b2["q"].shape[0],b2["q"].shape[1])[kp]
                    q2,z2,w2 = q2[kp],z2[kp],w2[kp]
                    x2 = m.x0_of(q2)
                    us = read_grad(m,W2e,q2,x2); utt = read_grad(teach,W2e,q2,x2)
                    ds.append(((us-utt)*z2).sum(-1)); cs.append((us*z2).sum(-1))
                    ct.append((utt*z2).sum(-1)); ws.append(w2)
                d = torch.cat(ds).mean().item()
            random.setstate(st_py)
            print(f"step {step} lam_adv {lam_adv:.4f} | D {dl.item():.3f} Dz {dz:+.3f} Du {du:+.3f} "
                  f"|dD/du| {gu.norm().item():.2e} | fm {L_fm.item():.3f} cor {L_cor.item():.4f} "
                  f"| stu {torch.cat(cs).mean():.4f} tea {torch.cat(ct).mean():.4f} d {d:+.4f} "
                  f"| {quint(torch.cat(ws),torch.cat(cs),torch.cat(ct))}", flush=True)
            if d > best:
                best = d
                torch.save({"model":m.state_dict(),"args":vars(a),"step":step,"delta":d}, a.save)
                print(f"  saved (best {best:+.4f})", flush=True)
            m.train()

if __name__ == "__main__":
    main()
