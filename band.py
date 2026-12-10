#!/usr/bin/env python3
"""band.py -- generate the README's seed-band tables from logs (numpy/stdlib only, no torch).

  python band.py --group "A_uniform=A_s?.log" --group "A_tilted=A_tilt_s?.log" --compare A_uniform A_tilted
  python band.py --group "B_post=B_score_s?.log" --group "B_base=B_base_s?.log"

Every table row is mean, SD (ddof=1), 95% t-interval over SEEDS (df = n-1), min..max, n.
'+-' is never printed without saying which of these it is. A group with n < 4 is flagged: the repo's own standard is
'banded across seeds', so an n=1 row is a single run, not a band.
Reads the same [final] block that summarize.py parses (it imports summarize.parse).
"""
import argparse, glob, math, sys
import numpy as np
from summarize import parse

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
METRICS = [("mem0", "mem s0"), ("mem", "mem sampled"), ("gain", "gain"), ("C0", "CONTENT s0"),
           ("ratio", "ratio C/HEAD"), ("abs0", "absent s0"), ("abs", "absent sampled"), ("id", "identity")]


def band(v):
    v = np.asarray([x for x in v if x is not None], float)
    n = len(v)
    if n == 0:
        return None
    sd = v.std(ddof=1) if n > 1 else float("nan")
    hw = T95[n - 1] * sd / math.sqrt(n) if n > 1 else float("nan")
    return dict(n=n, mean=v.mean(), sd=sd, lo=v.mean() - hw, hi=v.mean() + hw, mn=v.min(), mx=v.max())


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    if va + vb == 0:
        return None
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)) if (va + vb) > 0 else float("nan")
    try:
        from scipy import stats
        tc = stats.t.ppf(0.975, df)
        p = 2 * (1 - stats.t.cdf(abs((a.mean() - b.mean()) / se), df))
    except Exception:
        tc = T95.get(int(round(df)), 2.0)
        p = float("nan")
    d = a.mean() - b.mean()
    return dict(diff=d, se=se, df=df, lo=d - tc * se, hi=d + tc * se, p=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", default=[], help="LABEL=glob")
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"))
    a = ap.parse_args()
    groups = {}
    for g in a.group:
        lab, pat = g.split("=", 1)
        files = sorted(glob.glob(pat))
        if not files:
            print(f"[warn] no files for {lab}: {pat}", file=sys.stderr)
        groups[lab] = [parse(f) for f in files]
    print("| group | n | " + " | ".join(m[1] for m in METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for lab, rows in groups.items():
        cells = []
        for key, _ in METRICS:
            b = band([r.get(key) for r in rows])
            if b is None:
                cells.append("-")
            elif b["n"] < 2:
                cells.append(f"{b['mean']:.4f} (n=1)")
            else:
                cells.append(f"{b['mean']:.4f} (SD {b['sd']:.4f}; t95 ±{b['mean'] - b['lo']:.4f})")
        flag = "" if len(rows) >= 4 else "  **n<4: not a band**"
        print(f"| {lab}{flag} | {len(rows)} | " + " | ".join(cells) + " |")
    for A, B in a.compare:
        print(f"\nWelch {A} - {B} (over seeds):")
        for key, nm in METRICS:
            va = [r.get(key) for r in groups[A] if r.get(key) is not None]
            vb = [r.get(key) for r in groups[B] if r.get(key) is not None]
            w = welch(va, vb)
            if w:
                print(f"  {nm:<16} diff {w['diff']:+.4f}  95% CI [{w['lo']:+.4f},{w['hi']:+.4f}]  df {w['df']:.1f}  p {w['p']:.3f}")
            elif va and vb:
                print(f"  {nm:<16} diff {np.mean(va) - np.mean(vb):+.4f}  (one group has n=1: no interval is possible)")


if __name__ == "__main__":
    main()
