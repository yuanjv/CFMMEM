#!/usr/bin/env python3
"""arc_diag.py -- cue-corrected retrieval coordinates (numpy only). Complements the 5-class taxonomy, whose 'echo' class
cannot separate a pure cue-echo from a partial retrieval (q and z are only cos 0.795 apart).

Per present probe, Gram-Schmidt basis  e1 = q,  e2 = unit(z - (z.q)q),  e3 = unit(r - proj_{e1,e2} r)   (r = nearest resident related item):
  f_own = (u0.e2) / sin(angle(q,z))   0 = no movement from the cue toward the item (echo). NOTE the empirical ceiling is ~0.6-0.65, not 1:
                                      resident (well retrieved) probes have median 0.61 because part of the output error is out of the
                                      q-z plane. Read f_own relative to the resident median, not to 1.
  g     = u0.e3                       movement toward the related item that is neither cue nor own item  (gist beyond own)
  rho   = ||u0 - (u0.e1)e1 - (u0.e2)e2 - (u0.e3)e3||   unexplained remainder
Prints quantiles by stratum and arm, and paired seed-level contrasts merge-reset / reset-strength / strength-lru.
  python arc_diag.py --dir dumps --stage post [--seeds 0 1 2 3]
"""
import argparse, os, sys
import numpy as np
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def coords(D):
    q, z, r, u = D["D_Q"], D["D_ZT"], D["D_ZR_res"], D["D_U0"]
    e1 = q
    e2 = unit(z - (z * q).sum(-1, keepdims=True) * q)
    r2 = r - (r * e1).sum(-1, keepdims=True) * e1 - (r * e2).sum(-1, keepdims=True) * e2
    e3 = unit(r2)
    s = np.sqrt(np.maximum(1 - (z * q).sum(-1) ** 2, 1e-9))
    a, b, c = (u * e1).sum(-1), (u * e2).sum(-1), (u * e3).sum(-1)
    rest = np.sqrt(np.maximum(1 - a * a - b * b - c * c, 0))
    return dict(f_own=b / s, g=c, cue=a, rho=rest)

def band(v):
    v = np.asarray(v, float); n = len(v)
    if n < 2: return f"{v.mean():+.4f} (n={n})"
    sd = v.std(ddof=1); hw = T95[n - 1] * sd / np.sqrt(n)
    return f"{v.mean():+.4f} [{v.mean()-hw:+.4f},{v.mean()+hw:+.4f}] SD {sd:.4f} n={n}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="dumps"); ap.add_argument("--stage", default="post")
    ap.add_argument("--arms", nargs="+", default=["strength", "reset", "merge", "lru"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    a = ap.parse_args()
    X = {}
    for arm in a.arms:
        for s in a.seeds:
            p = os.path.join(a.dir, f"dump_{a.stage}_{arm}_s{s}.npz")
            if os.path.exists(p):
                D = {k: v for k, v in np.load(p).items()}; X[(arm, s)] = (D, coords(D))
    seeds = sorted({s for _, s in X}); arms = [x for x in a.arms if any((x, s) in X for s in seeds)]
    strata = {"evicted": lambda D: ~D["D_res_probe"], "resident": lambda D: D["D_res_probe"],
              "merge-host": lambda D: D["D_host_probe"] & D["D_res_probe"]}
    print(f"# arc_diag stage={a.stage} seeds={seeds}\n")
    print("| stratum | arm | n | f_own q10/q50/q90 | P(f_own<0.25) | P(f_own>0.45) | mean g | mean cue | mean remainder |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sn, sf in strata.items():
        for arm in arms:
            cs = {k: [] for k in ("f_own", "g", "cue", "rho")}
            for s in seeds:
                if (arm, s) not in X: continue
                D, C = X[(arm, s)]; m = sf(D)
                for k in cs: cs[k].append(C[k][m])
            if not cs["f_own"]: continue
            c = {k: np.concatenate(v) for k, v in cs.items()}
            if len(c["f_own"]) == 0: continue
            q = np.percentile(c["f_own"], [10, 50, 90])
            print(f"| {sn} | {arm} | {len(c['f_own'])} | {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f} | {np.mean(c['f_own']<0.25):.3f} | "
                  f"{np.mean(c['f_own']>0.45):.3f} | {c['g'].mean():+.4f} | {c['cue'].mean():.3f} | {c['rho'].mean():.3f} |")
    print("\n## paired seed-level contrasts (mean over probes per seed, then across seeds; t95 over seeds)")
    pairs = [("merge", "reset"), ("reset", "strength"), ("merge", "strength"), ("strength", "lru")]
    strata_c = dict(strata, all=lambda D: np.ones(len(D["cl"]), bool))
    for sn, sf in strata_c.items():
        for A, B in pairs:
            if ("lru" in (A, B)) != (sn == "all"):
                continue            # lru has different residency: only the all-probe stratum is paired; others skip lru
            for k in ("f_own", "g"):
                per = []
                for s in seeds:
                    if (A, s) in X and (B, s) in X:
                        DA, CA = X[(A, s)]; DB, CB = X[(B, s)]
                        m = sf(DA) if sn != "evicted" or A != "lru" else sf(DA)
                        if sn == "merge-host" and A != "merge": continue
                        if m.sum() < 5 or len(CA[k]) != len(CB[k]): continue
                        per.append((CA[k][m] - CB[k][m]).mean())
                if per: print(f"{sn:10s} {A:8s}-{B:8s} {k:6s} {band(per)}")

def selftest():
    import tempfile, bridge_analyze as B
    with tempfile.TemporaryDirectory() as td:
        B._synth(td, plant=True)
        sys.argv = ["x", "--dir", td, "--stage", "post"]; main()
if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
