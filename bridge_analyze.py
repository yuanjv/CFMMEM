#!/usr/bin/env python3
"""bridge_analyze.py -- gist / intrusion taxonomy and eviction-policy contrasts (numpy only, no torch).

Input : .npz dumps written by  cfmmem.py --steps 0 --load CK ... --evict_policy P --dump_probes dump_<stage>_<P>_s<seed>.npz
Output: markdown tables on stdout (+ optional --json).

    python bridge_analyze.py --dir dumps --stage post --arms strength reset merge lru --seeds 0 1 2 3
    python bridge_analyze.py --selftest

ARMS (all read the same probes, same read noise; victim choice is identical in strength/reset/merge):
  strength  v1.0.0 behaviour: victim row is overwritten IN PLACE (leaves a ghost of the evicted item)
  reset     same victim, row returned to its anchor before the write      (control for the ghost)
  merge     reset + victim slerped into its most-similar survivor, phi = s_v/(s_v+s_h)
  lru       oldest write evicted (pure recency)

TAXONOMY (per present probe, sigma=0 read u0; q = cue; z = own item; r = nearest RESIDENT other item in the episode)
  cos_perp(a,b) = cosine after removing the cue direction from both  (cue and items are all mutually correlated;
                  raw cosines cannot tell 'moved toward r' from 'stayed at the cue')
  1 exact         cos(u0,z) >= --exact (0.90)
  2 cue-echo      cos(u0,q) >= --echo  (0.95)                    [same threshold as the absent gate]
  3 gist          else, cos_perp(u0,r) >= floor and cos_perp(u0,r) > cos_perp(u0,z)
  4 degraded-own  else, cos_perp(u0,z) >= floor
  5 confabulation else (nothing above the null floor)
  floor = --floor_pct (95th) percentile of cos_perp(u0, random corpus passage), pooled per arm  (derived, not tuned).
  The plan's 4 classes had no 'degraded-own'; with q1 frac>0.9 = 0.275 most outputs are neither exact nor echo.
"""
import argparse, glob, json, os, sys, tempfile
import numpy as np

CLASSES = ["exact", "echo", "gist", "degraded_own", "confab"]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def perp(x, q):
    return x - (x * q).sum(-1, keepdims=True) * q


def cos_perp(a, b, q):
    return (unit(perp(a, q)) * unit(perp(b, q))).sum(-1)


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def per_probe(D, exact, echo, floor_pct):
    U0, Q, ZT, ZR = D["D_U0"], D["D_Q"], D["D_ZT"], D["D_ZR_res"]
    out = {}
    out["own"] = (U0 * ZT).sum(-1)
    out["cue"] = (U0 * Q).sum(-1)
    out["rel_raw"] = (U0 * ZR).sum(-1)
    out["own_perp"] = cos_perp(U0, ZT, Q)
    out["gist"] = cos_perp(U0, ZR, Q)
    null = np.stack([cos_perp(U0, np.broadcast_to(zn, U0.shape), Q) for zn in D["D_ZN"]], 1)
    floor = float(np.percentile(null, floor_pct))
    out["floor"] = floor
    c = np.full(len(U0), 4)                                   # confab
    c[out["own_perp"] >= floor] = 3                           # degraded-own
    c[(out["gist"] >= floor) & (out["gist"] > out["own_perp"])] = 2   # gist
    c[out["cue"] >= echo] = 1
    c[out["own"] >= exact] = 0
    out["cls"] = c
    return out


def cluster_ci(x, cl, n_boot=2000, seed=0):
    """home-book-clustered bootstrap of mean(x); mirrors M.cluster_ci."""
    ids, inv = np.unique(cl, return_inverse=True)
    n = len(ids)
    if n < 2 or len(x) < 2:
        return float(np.mean(x)) if len(x) else np.nan, np.nan, np.nan
    s = np.bincount(inv, weights=x, minlength=n)
    k = np.bincount(inv, minlength=n).astype(float)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    bs = s[idx].sum(1) / np.maximum(k[idx].sum(1), 1e-9)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def lower_median(x):
    return np.sort(x)[(len(x) - 1) // 2]


def did(Fe, Ce, lab, delay, mar, db=3, min_cell=8):
    """numpy port of M.did (torch.median = LOWER median; bucketize(right=False) = searchsorted 'left')."""
    if len(Fe) < min_cell:
        return np.nan, np.nan
    qm = np.quantile(mar, [1 / 3, 2 / 3])
    mb = np.searchsorted(qm, mar, side="left")
    dbin = np.floor_divide(delay, db)
    sF = sC = n = 0.0
    for k in np.unique(dbin):
        for j in range(3):
            c = (dbin == k) & (mb == j)
            if c.sum() < min_cell:
                continue
            high = lab[c] > lower_median(lab[c])
            if high.all() or (~high).all():
                continue
            sF += (Fe[c][~high].mean() - Fe[c][high].mean()) * c.sum()
            sC += (Ce[c][~high].mean() - Ce[c][high].mean()) * c.sum()
            n += c.sum()
    return (sF / n, sC / n) if n else (np.nan, np.nan)


def seed_band(vals):
    v = np.asarray(vals, float)
    n = len(v)
    if n < 2:
        return dict(n=n, mean=float(v.mean()) if n else np.nan, sd=np.nan, lo=np.nan, hi=np.nan)
    sd = v.std(ddof=1)
    hw = T95[n - 1] * sd / np.sqrt(n)
    return dict(n=n, mean=float(v.mean()), sd=float(sd), lo=float(v.mean() - hw), hi=float(v.mean() + hw))


def fmt(b, nd=4):
    return f"{b['mean']:+.{nd}f} [{b['lo']:+.{nd}f},{b['hi']:+.{nd}f}] SD {b['sd']:.{nd}f} n={b['n']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="dumps")
    ap.add_argument("--stage", default="post")
    ap.add_argument("--arms", nargs="+", default=["strength", "reset", "merge", "lru"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--exact", type=float, default=0.90)
    ap.add_argument("--echo", type=float, default=0.95)
    ap.add_argument("--floor_pct", type=float, default=95.0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--json", default="")
    ap.add_argument("--logdir", default="logs", help="dir with dump_<stage>_<arm>_s<seed>.log: dF_b/dC_b are taken from the LOGS (authoritative)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    dumps = {}
    for arm in a.arms:
        for s in a.seeds:
            p = os.path.join(a.dir, f"dump_{a.stage}_{arm}_s{s}.npz")
            if os.path.exists(p):
                dumps[(arm, s)] = load(p)
            else:
                print(f"[missing] {p}", file=sys.stderr)
    have = sorted({s for (_, s) in dumps})
    arms = [x for x in a.arms if any((x, s) in dumps for s in have)]
    pp = {k: per_probe(D, a.exact, a.echo, a.floor_pct) for k, D in dumps.items()}
    res = {}

    # ---- integrity: same probes in every arm; same residency in strength/reset/merge
    for s in have:
        base = next((dumps[(x, s)] for x in arms if (x, s) in dumps), None)
        for x in arms:
            if (x, s) not in dumps:
                continue
            D = dumps[(x, s)]
            assert D["D_Q"].shape == base["D_Q"].shape and np.allclose(D["D_Q"], base["D_Q"]), \
                f"probe sets differ ({x}, seed {s})"
        if ("strength", s) in dumps:
            for x in ("reset", "merge"):
                if (x, s) in dumps:
                    assert np.array_equal(dumps[(x, s)]["D_res_probe"], dumps[("strength", s)]["D_res_probe"]), \
                        f"victim choice differs between strength and {x} (seed {s}); the contrast is not paired"
    print(f"# stage={a.stage} seeds={have} arms={arms}\n")
    print("## 0. Regression anchors (compare with the printed [final] block of the same run)")
    print("| arm | seed | n probes | mean cos(u0,z) | mean cos(u,z) sampled | CONTENT s0 | dF_b | dC_b | evicted frac |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        for s in have:
            if (arm, s) not in dumps:
                continue
            D = dumps[(arm, s)]
            dF, dC = did(D["F_mem"], D["C_mem"], D["b"], D["delay"], D["margin"])
            cont = (D["cos0_mem"] - D["cos0_shuf"]).mean()
            print(f"| {arm} | {s} | {len(D['cl'])} | {D['cos0_mem'].mean():.4f} | {D['cos_mem'].mean():.4f} | "
                  f"{cont:.4f} | {dF:+.4f} | {dC:+.4f} | {1 - D['D_res_probe'].mean():.3f} |")
            res.setdefault("anchors", {})[f"{arm}_s{s}"] = dict(cos0=float(D['cos0_mem'].mean()), content0=float(cont),
                                                                dF=float(dF), dC=float(dC))

    print("\n## 1. Taxonomy composition (pooled over seeds; floor = null 95th pct of cue-residual cosine)")
    strata = {"evicted": lambda D: ~D["D_res_probe"], "resident": lambda D: D["D_res_probe"],
              "merge-host": lambda D: D["D_host_probe"] & D["D_res_probe"]}
    for sname, sf in strata.items():
        print(f"\n**{sname}**\n")
        print("| arm | n | " + " | ".join(CLASSES) + " | mean own | mean gist(perp) | mean cue |")
        print("|---|---|" + "---|" * (len(CLASSES) + 3))
        for arm in arms:
            cls, own, gist, cue = [], [], [], []
            for s in have:
                if (arm, s) not in dumps:
                    continue
                m = sf(dumps[(arm, s)])
                P = pp[(arm, s)]
                cls.append(P["cls"][m]); own.append(P["own"][m]); gist.append(P["gist"][m]); cue.append(P["cue"][m])
            if not cls:
                continue
            cls, own, gist, cue = map(np.concatenate, (cls, own, gist, cue))
            if len(cls) == 0:
                continue
            fr = [np.mean(cls == i) for i in range(len(CLASSES))]
            print(f"| {arm} | {len(cls)} | " + " | ".join(f"{x:.3f}" for x in fr) +
                  f" | {own.mean():.3f} | {gist.mean():+.3f} | {cue.mean():.3f} |")
    print("\nfloors:", {f"{k[0]}_s{k[1]}": round(v['floor'], 3) for k, v in pp.items()})

    # ---- paired contrasts
    def metric(arm, s, name, mask):
        P, D = pp[(arm, s)], dumps[(arm, s)]
        m = mask(D)
        if name in ("own", "cue", "gist", "own_perp", "rel_raw"):
            return P[name][m], D["cl"][m]
        if name.startswith("frac_"):
            return (P["cls"][m] == CLASSES.index(name[5:])).astype(float), D["cl"][m]
        if name == "content0":
            return (D["cos0_mem"] - D["cos0_shuf"])[m], D["cl"][m]
        raise KeyError(name)

    allm = lambda D: np.ones(len(D["cl"]), bool)
    contrasts = [
        # (label, A, B, metric, stratum, registered direction)
        # PRIMARY registered contrast uses the RAW cosine to the nearest resident related item: the cue is identical
        # in every arm, so its contribution cancels in the paired difference. The cue-residual version is a robustness
        # check only (it is unstable when the output is cue-echo and ||u_perp|| -> 0).
        ("E1  gist (raw cos to r), EVICTED: merge - reset   [PRIMARY, registered: > 0]", "merge", "reset", "rel_raw", "evicted", ">0"),
        ("E1b gist (cue-residual), EVICTED: merge - reset   [robustness]", "merge", "reset", "gist", "evicted", ">0"),
        ("E1c P(gist class), EVICTED: merge - reset         [robustness]", "merge", "reset", "frac_gist", "evicted", ">0"),
        ("E2  own cos, EVICTED: merge - reset", "merge", "reset", "own", "evicted", "report"),
        ("E3  own cos, MERGE-HOST (cost of merging): merge - reset", "merge", "reset", "own", "merge-host", "<0"),
        ("E4  own cos, ALL resident: merge - reset", "merge", "reset", "own", "resident", "report"),
        ("G1  ghost: gist (raw) EVICTED: reset - strength", "reset", "strength", "rel_raw", "evicted", "report"),
        ("G2  ghost: own cos EVICTED: reset - strength", "reset", "strength", "own", "evicted", "report"),
        ("G3  ghost: own cos NEW items (resident): reset - strength", "reset", "strength", "own", "resident", "report"),
        ("P1  as originally registered: gist (raw) EVICTED: merge - strength (confounded by ghost)", "merge", "strength", "rel_raw", "evicted", ">0"),
        ("L1  CONTENT s0, ALL: strength - lru", "strength", "lru", "content0", "all", ">0"),
        ("L2  own cos, ALL: strength - lru", "strength", "lru", "own", "all", "report"),
    ]
    strat2 = dict(strata, all=allm)
    print("\n## 2. Paired contrasts (per-seed: home-book cluster bootstrap; across seeds: mean, SD(ddof=1), t95 CI)")
    print("| contrast | across-seed (t95 over seeds) | per-seed means | seeds with CI>0 / CI<0 | book-CI of seed-mean |")
    print("|---|---|---|---|---|")
    for label, A, B, mname, sname, direction in contrasts:
        if A not in arms or B not in arms:
            continue
        if "lru" in (A, B) and sname != "all":
            continue                                  # residency differs between lru and the others: strata are not paired
        per, pos, neg, ok = [], 0, 0, True
        stack, clref = [], None
        for s in have:
            if (A, s) not in dumps or (B, s) not in dumps:
                ok = False
                continue
            fa, cla = metric(A, s, mname, allm)
            fb, clb = metric(B, s, mname, allm)
            assert len(fa) == len(fb) and np.array_equal(cla, clb), f"probe sets differ: {A} vs {B}, seed {s}"
            msk = strat2[sname](dumps[(A, s)])      # stratum defined by arm A only (B may not carry host flags)
            xa, xb, cla = fa[msk], fb[msk], cla[msk]
            if len(xa) < 5:
                continue
            m, lo, hi = cluster_ci(xa - xb, cla, a.n_boot)
            per.append(m); pos += lo > 0; neg += hi < 0
            # full-length diff for the seed-averaged book bootstrap (NaN outside the stratum)
            cfa = cla_full = metric(A, s, mname, allm)[1]
            dd = fa - fb
            if sname != "all":
                dd = np.where(msk, dd, np.nan)
            if clref is None: clref = cfa
            if len(dd) == len(clref) and np.array_equal(cfa, clref): stack.append(dd)
        bk = "n/a (probe sets differ across seeds)" if len(per) >= 2 and len(stack) < len(per) else "n/a"; blo = bhi = None
        if len(stack) >= 2:
            xbar = np.nanmean(np.stack(stack), 0) if not np.all(np.isnan(np.stack(stack))) else None
            if xbar is not None:
                ok_ = ~np.isnan(xbar)
                bm, blo, bhi = cluster_ci(xbar[ok_], clref[ok_], a.n_boot)
                bk = f"{bm:+.4f} [{blo:+.4f},{bhi:+.4f}]"
        if len(per) >= 2:
            b = seed_band(per)
            verdict = ""
            if direction == ">0":
                verdict = "PASS" if (b["lo"] > 0 and blo is not None and blo > 0) else "FAIL"
            elif direction == "<0":
                verdict = "PASS" if (b["hi"] < 0 and bhi is not None and bhi < 0) else "FAIL"
            print(f"| {label} | {fmt(b)} {verdict} | " + ", ".join(f"{x:+.4f}" for x in per) + f" | {pos} / {neg} | {bk} |")
            res.setdefault("contrasts", {})[label] = dict(band=b, per_seed=per, verdict=verdict)
    print("\nDecision rule: a '>0'/'<0' contrast PASSES iff BOTH (i) the across-seed t95 CI (df = n-1) and (ii) the "
          "home-book cluster-bootstrap CI of the seed-averaged per-probe difference exclude 0 in the stated direction. "
          "All seeds read the same probes (CRN), so (i) alone is conditional on the 30 fixed eval books and is "
          "anti-conservative for generalising to other books; (ii) alone ignores training-seed variance.")
    audit_from_logs(a, arms, have)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=float)


def audit_from_logs(a, arms, have):
    """dF_b / dC_b from the run logs (the numpy port of M.did can differ from torch in the 3rd decimal)."""
    import re
    rx = re.compile(r"dF_b = ([-+]?\d+\.\d+)\s+dC_b = ([-+]?\d+\.\d+)")
    V = {}
    for arm in arms:
        for s in have:
            f = os.path.join(a.logdir, f"dump_{a.stage}_{arm}_s{s}.log")
            if os.path.exists(f):
                m = rx.findall(open(f).read())
                if m: V[(arm, s)] = (float(m[-1][0]), float(m[-1][1]))
    if not V:
        print(f"\n## 3. dF_b / dC_b contrasts: no logs found in {a.logdir}")
        return
    print("\n## 3. Audit contrasts from the LOGS (dF_b = fidelity audit, dC_b = content audit); across-seed t95, no probe-level CI")
    print("| arm | dF_b per seed | mean | dC_b mean |")
    print("|---|---|---|---|")
    for arm in arms:
        v = [V[(arm, s)] for s in have if (arm, s) in V]
        if v: print(f"| {arm} | " + ", ".join(f"{x[0]:+.4f}" for x in v) + f" | {np.mean([x[0] for x in v]):+.4f} | {np.mean([x[1] for x in v]):+.4f} |")
    print("\n| contrast | dF_b | dC_b |")
    print("|---|---|---|")
    for A, B in (("strength", "lru"), ("reset", "strength"), ("merge", "reset"), ("merge", "strength")):
        for lab in ("dF_b", "dC_b"): pass
        sd = [s for s in have if (A, s) in V and (B, s) in V]
        if len(sd) >= 2:
            cF = seed_band([V[(A, s)][0] - V[(B, s)][0] for s in sd]); cC = seed_band([V[(A, s)][1] - V[(B, s)][1] for s in sd])
            print(f"| {A} - {B} | {fmt(cF)} | {fmt(cC)} |")

# ------------------------------------------------------------------ self-test on synthetic dumps
def _synth(dirpath, seeds=(0, 1, 2, 3), n=420, d=96, plant=True):
    """Same probes in every seed (as in the real eval: fixed Random(999) stream); only the outputs differ per seed."""
    rb = np.random.default_rng(7)
    cl = rb.integers(0, 30, n)
    Z = unit(rb.standard_normal((n, d)))
    rel = unit(0.55 * Z + rb.standard_normal((n, d)) * 0.8 / np.sqrt(d))
    Q = unit(0.79 * Z + 0.61 * unit(perp(rb.standard_normal((n, d)), Z)))
    ZN = unit(rb.standard_normal((64, d)))
    res = rb.random(n) > 0.22
    host = np.zeros(n, bool)
    host[res] = rb.random(res.sum()) < 0.25
    base = dict(cl=cl, delay=rb.integers(0, 40, n), margin=rb.uniform(0.1, 0.5, n), b=rb.uniform(0.1, 2, n),
                w=rb.uniform(0.1, 5, n), D_Q=Q, D_ZT=Z, D_ZR_res=rel, D_ZR_any=rel, D_ZN=ZN,
                D_res_probe=res, D_host_probe=host, D_t_idx=rb.integers(0, 40, n))
    for s in seeds:
        r = np.random.default_rng(100 + s)
        for arm in ("strength", "reset", "merge", "lru"):
            g = {"strength": 0.10, "reset": 0.10, "merge": 0.35 if plant else 0.10, "lru": 0.10}[arm]
            noise = unit(r.standard_normal((n, d)))
            U0 = np.where(res[:, None], unit(0.93 * Z + 0.25 * noise), unit(0.95 * Q + g * rel + 0.10 * noise))
            hostpen = (arm == "merge" and plant)
            U0 = np.where((host & res)[:, None] & hostpen, unit(0.80 * Z + 0.5 * rel + 0.2 * noise), U0)
            D = dict(base)
            if arm != "merge":
                D["D_host_probe"] = np.zeros(n, bool)
            D.update(D_U0=U0, D_U=U0, cos0_mem=(U0 * Z).sum(-1), cos_mem=(U0 * Z).sum(-1) - 0.03,
                     cos0_shuf=0.2 + 0.05 * r.standard_normal(n), F_mem=r.standard_normal(n) * .1 + .2,
                     C_mem=r.standard_normal(n) * .1 + .1)
            np.savez_compressed(os.path.join(dirpath, f"dump_post_{arm}_s{s}.npz"), **D)
            with open(os.path.join(dirpath, f"dump_post_{arm}_s{s}.log"), "w") as f:
                dF = {"strength": 0.12, "reset": 0.15, "merge": 0.15, "lru": 0.0}[arm] + 0.005 * r.standard_normal()
                f.write(f"  audit (...): dF_b = {dF:+.4f}  dC_b = {0.03:+.4f}  S_b = +0.0000\n")


def selftest():
    # (1) planted effect must be recovered, (2) null must not be.
    for plant in (True, False):
        with tempfile.TemporaryDirectory() as td:
            _synth(td, plant=plant)
            sys.argv = ["x", "--dir", td, "--logdir", td, "--stage", "post", "--n_boot", "400", "--json", os.path.join(td, "o.json")]
            print(f"\n######## SELFTEST plant={plant} ########")
            main()
            out = json.load(open(os.path.join(td, "o.json")))
            c = out["contrasts"]
            e1 = [v for k, v in c.items() if k.startswith("E1  ")][0]
            e3 = [v for k, v in c.items() if k.startswith("E3 ")][0]
            if plant:
                assert e1["verdict"] == "PASS" and e3["verdict"] == "PASS", (e1, e3)
            else:
                assert e1["verdict"] == "FAIL", e1
    print("\nSELFTEST OK: planted gist effect recovered; null correctly not recovered.")


if __name__ == "__main__":
    main()
