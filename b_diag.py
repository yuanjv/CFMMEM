#!/usr/bin/env python3
"""b_diag.py -- open problem B (q4 variance bump) from the bridge dumps (numpy only).
Hypothesis 'eviction-threshold bimodality': the q4 bump in std(cos) is a mixture of resident and evicted items around
the eviction threshold, so it should vanish when probes are split by residency. Alternative ('multiplicative w'): the bump
persists inside the resident-only subset.
  python b_diag.py --dir dumps --stage post [--arm strength]
Quintiles of w are taken over ALL kept probes of a seed (as report() does), then std(cos) is computed per subset."""
import argparse, os
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="dumps"); ap.add_argument("--stage", default="post")
    ap.add_argument("--arm", default="strength"); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--key", default="cos_mem", help="cos_mem (sampled, as report()) or cos0_mem (sigma=0)")
    a = ap.parse_args()
    rows = {"all": [], "resident": [], "evicted": []}
    cnt = {"all": [], "resident": [], "evicted": []}
    for s in a.seeds:
        p = os.path.join(a.dir, f"dump_{a.stage}_{a.arm}_s{s}.npz")
        if not os.path.exists(p): continue
        D = np.load(p); w, c, res = D["w"], D[a.key], D["D_res_probe"]
        wq = np.quantile(w, [.2, .4, .6, .8]); wb = np.searchsorted(wq, w, side="left")
        for name, m in (("all", np.ones_like(res)), ("resident", res), ("evicted", ~res)):
            rows[name].append([c[(wb == k) & m].std(ddof=1) if ((wb == k) & m).sum() > 4 else np.nan for k in range(5)])
            cnt[name].append([int(((wb == k) & m).sum()) for k in range(5)])
    print(f"# b_diag stage={a.stage} arm={a.arm} key={a.key}  (std of cos by importance quintile, mean over {len(rows['all'])} seeds)")
    print("| subset | q1 | q2 | q3 | q4 | q5 | q4-q3 (per seed) | mean n per bin |")
    print("|---|---|---|---|---|---|---|---|")
    for name in rows:
        if not rows[name]: continue
        R = np.array(rows[name]); n = np.array(cnt[name]).mean(0)
        d = R[:, 3] - R[:, 2]
        print(f"| {name} | " + " | ".join(f"{x:.3f}" for x in np.nanmean(R, 0)) + " | " +
              ", ".join(f"{x:+.3f}" for x in d) + " | " + "/".join(f"{x:.0f}" for x in n) + " |")
    print("\nReading: bump present in 'all' AND 'resident' -> not an eviction artefact (multiplicative-w hypothesis stays open). "
          "Bump only in 'all' -> consistent with eviction-threshold bimodality. Evicted bins are small: treat as descriptive.")
if __name__ == "__main__":
    main()
