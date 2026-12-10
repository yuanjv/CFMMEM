# (2) paired A-vs-D on identical probes — save as paired.py, then: python paired.py ck_p29_T40K32.pt ck_p29_LRU.pt
import torch, random, types, sys, copy
import cfmmem as M
from cfmmem_data import Episodes
dev = "cuda" if torch.cuda.is_available() else "cpu"

def load(path):
    ck = torch.load(path, map_location=dev, weights_only=False)
    a = types.SimpleNamespace(**ck["args"])
    if not hasattr(a, "S_w"):
        sys.exit(f"{path}: adv.py checkpoint (no model args). Score it with cfmmem.py --load ... --steps 0 "
                 f"(see README s11) or bridge_analyze.py; paired.py cannot rebuild its model.")
    torch.manual_seed(a.seed)
    m = M.CFMMEM(K=a.K, S_w=a.S_w, S_r=a.S_r, kappa=a.kappa, sigma=a.sigma,
                 cap_c=a.cap_c, cap_mode=a.cap_mode, tangent=not a.no_tangent,
                 ls_init=a.ls_init, wscale=a.wscale, use_sa=a.sa, zinit=not a.no_zinit,
                 step_mode=a.step_mode, theta_write=a.theta_write, rand_pad=a.rand_pad,
                 write_head=a.write_head, learn_winit=a.learn_winit, alloc=a.alloc,
                 writer_mode=a.writer, tau0=a.tau0, decay_s=a.decay_s,
                 decay_cap=a.decay_cap, w_abs=getattr(a, "w_abs", 1.0),
                 strength_s=getattr(a, "strength_s", 1.0)).to(dev)
    m.load_state_dict(ck["model"], strict=False); m.eval()
    # v1.1 fix: main() sets these AFTER construction; omitting them silently evaluates novelty-trained checkpoints
    # with READER surprise (different eviction decisions) and tau_r=10.
    m.surprise_src = getattr(a, "surprise_src", "reader"); m.x0_mode = getattr(a, "x0_mode", "ambient")
    m.p_uniform = getattr(a, "p_uniform", 0.2); m.theta_grade = getattr(a, "theta_grade", 0.0)
    m.grade_center = getattr(a, "grade_center", False); m.grade_norm = getattr(a, "grade_norm", False)
    m.tau_r = getattr(a, "tau_r", 10.0); m.evict_policy = getattr(a, "evict_policy", "strength")
    a.heur_audit = False
    return m, a

def run(m, a):
    ep = Episodes(a.cache, T=a.T, n_probe=a.P, sigma_cue=a.sigma_cue, seed=a.seed)
    held = {b for b in ep.books if b % 10 == 0}
    ep.books = [b for b in ep.books if b in held]; ep.big = [b for b in ep.big if b in held]
    st = random.getstate()
    with torch.random.fork_rng(devices=[dev] if dev == "cuda" else []):
        random.seed(999); torch.manual_seed(999)
        ep.rng = random.Random(999); ep.g = torch.Generator().manual_seed(999)
        try: return M.evaluate(m, ep, a, dev)
        finally: random.setstate(st)

ma, aa = load(sys.argv[1]); mb, ab = load(sys.argv[2])
Ra, Rb = run(ma, aa), run(mb, ab)
assert Ra["cl"].shape == Rb["cl"].shape and torch.equal(Ra["cl"], Rb["cl"]), "probe sets differ"
for k, nm in (("cos0_mem", "sigma=0"), ("cos_mem", "sampled")):
    d, lo, hi = M.cluster_ci(Ra[k], Rb[k], Ra["cl"], 2000)
    print(f"A - B  {nm}: {d:+.4f} [{lo:+.4f},{hi:+.4f}]")
for nm, R in (("A", Ra), ("B", Rb)):
    dF, dC, cells, n = M.did(R["F_mem"], R["C_mem"], R["b"], R["delay"], R["margin"], 3)
    print(f"{nm}: dF_b={dF:+.4f} dC_b={dC:+.4f} S_b={dF-dC:+.4f} ({cells} cells, n={n})")
