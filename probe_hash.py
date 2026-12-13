#!/usr/bin/env python3
"""probe_hash.py -- pin the fixed-eval probe set (torch, CPU only, seconds).

  python probe_hash.py --cache gut_minilm.pt | tee probe_hash.txt

Reproduces the eval episode stream exactly as cfmmem.py main()/eval_fixed do (held-out books = book id % 10 == 0,
Random(999), 8 batches x B=16) and prints, per T:
  * probes(margin>=0.1) and absent counts -- must equal the README (410 / 397; 89 / 100 absent);
  * a PER-KEY exact-bytes sha256 (sensitive to the torch build: floats that torch computes, e.g. `margin`, can differ in the
    last bits between torch versions even when the probe set is identical);
  * ROBUST sha256: integer/boolean keys as exact bytes, float keys quantised to 1e-4 -- this is the cross-environment pin.
The v1.1.0 pre-release hash (python 3.14 / torch 2.13) differed from python 3.10 / torch 2.14 while the counts agreed: that is
the float-bytes effect, which is why the robust hash exists. Compare ROBUST hashes across environments, never the exact ones.
"""
import argparse, copy, hashlib, platform, random
import torch
from cfmmem_data import Episodes

F_KEYS = ("Z", "Zc", "q", "z", "margin")
I_KEYS = ("absent", "t_idx", "delay", "home")

def sha256_file(p, blk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blk), b""):
            h.update(b)
    return h.hexdigest()

def probe_hash(cache, T, P=4, B=16, n_batches=8, m_min=0.1):
    tr = Episodes(cache, T=T, n_probe=P, sigma_cue=0.0, seed=0)
    ev = copy.copy(tr)
    held = {b for b in tr.books if b % 10 == 0}
    ev.books, ev.big = [b for b in tr.books if b in held], [b for b in tr.big if b in held]
    random.seed(999); torch.manual_seed(999)
    ev.rng, ev.g = random.Random(999), torch.Generator().manual_seed(999)
    exact = {k: hashlib.sha256() for k in F_KEYS + I_KEYS}
    robust = {k: hashlib.sha256() for k in F_KEYS + I_KEYS}
    kept = absent = 0
    for _ in range(n_batches):
        bt = ev.batch(B)
        for k in F_KEYS + I_KEYS:
            v = bt[k].contiguous()
            exact[k].update(str(tuple(v.shape)).encode()); exact[k].update(v.numpy().tobytes())
            if k in F_KEYS:
                q = (v.double() * 1e4).round().to(torch.int64)
            else:
                q = v.to(torch.int64)
            robust[k].update(str(tuple(v.shape)).encode()); robust[k].update(q.numpy().tobytes())
        kept += int((bt["margin"] >= m_min).sum()); absent += int(bt["absent"].sum())
    comb = hashlib.sha256()
    for k in F_KEYS + I_KEYS:
        comb.update(k.encode()); comb.update(robust[k].digest())
    return comb.hexdigest(), kept, absent, {k: exact[k].hexdigest()[:12] for k in exact}, {k: robust[k].hexdigest()[:12] for k in robust}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="gut_minilm.pt")
    a = ap.parse_args()
    print(f"python {platform.python_version()} torch {torch.__version__}")
    print(f"cache sha256 {sha256_file(a.cache)}")
    for T in (20, 40):
        h, kept, ab, ex, rb = probe_hash(a.cache, T)
        print(f"T={T:2d}  probes(margin>=0.1)={kept}  absent={ab}  ROBUST probe-set sha256 {h}")
        print("      per-key exact  :", " ".join(f"{k}={v}" for k, v in ex.items()))
        print("      per-key robust :", " ".join(f"{k}={v}" for k, v in rb.items()))
