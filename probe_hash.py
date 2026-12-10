#!/usr/bin/env python3
"""probe_hash.py -- pin the fixed-eval probe set (run with torch; CPU only, ~seconds).

  python probe_hash.py --cache gut_minilm.pt            # T=20 and T=40
Reproduces the eval episode stream exactly as cfmmem.py main()/eval_fixed do: held-out books (book id % 10 == 0),
Random(999), 8 batches x B=16, then hashes the raw bytes of every probe tensor. Also prints the margin>=0.1 count,
which must equal the README's 410 (T=20) / 397 (T=40) -- that is the cross-check that this script sees the same set.
The hash depends on: the cache file bytes, Python's random algorithms (record python version), torch dtype handling.
"""
import argparse, copy, hashlib, platform, random, sys
import torch
from cfmmem_data import Episodes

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
    h = hashlib.sha256(); kept = absent = 0
    for _ in range(n_batches):
        bt = ev.batch(B)
        for k in ("Z", "Zc", "q", "z", "absent", "t_idx", "delay", "margin", "home"):
            v = bt[k].contiguous()
            h.update(k.encode()); h.update(str(tuple(v.shape)).encode()); h.update(v.numpy().tobytes())
        kept += int((bt["margin"] >= m_min).sum()); absent += int(bt["absent"].sum())
    return h.hexdigest(), kept, absent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="gut_minilm.pt")
    a = ap.parse_args()
    print(f"python {platform.python_version()} torch {torch.__version__}")
    print(f"cache sha256 {sha256_file(a.cache)}")
    for T in (20, 40):
        h, kept, ab = probe_hash(a.cache, T)
        print(f"T={T:2d}  probes(margin>=0.1)={kept}  absent={ab}  probe-set sha256 {h}")
