#!/usr/bin/env python3
"""CFMMEM log extractor.
  python summarize.py p26_*.log                  # table sorted by CONTENT sigma0
  python summarize.py --csv out.csv p26_*.log    # also write CSV
  python summarize.py --traj p26_heur_th10.log   # CONTENT sigma0 at every eval
"""
import re, sys, csv

NUM = r"([-+]?\d+\.\d+)"

def grab(pat, s, cast=float):
    m = re.search(pat, s)
    return cast(m.group(1)) if m else None

def parse(path):
    txt = open(path, errors="ignore").read()
    r = {"log": path.split("/")[-1]}
    m = re.search(r"alloc (\w+) writer (\w+) tau0 ([\d.]+)", txt)
    if m: r["alloc"], r["writer"], r["tau0"] = m.group(1), m.group(2), float(m.group(3))
    r["theta"] = grab(r"theta_write ([\d.]+)", txt)
    r["sigma"] = grab(r"\| sigma ([\d.]+)", txt)
    r["store"] = grab(r"STORE lam ([\d.]+)", txt)
    m = re.search(r"_s(\d)\.log", path); r["seed"] = int(m.group(1)) if m else 0
    i = txt.rfind("[final]")
    fin = txt[i:] if i >= 0 else txt
    r["probes"] = grab(r"(\d+) probes", fin, int)
    r["id"] = grab(r"cos\(q,z\) = " + NUM, fin)
    m = re.search(r"W \(written\)\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM, fin)
    if m: r["mem"], r["mem0"], r["gain"] = (float(x) for x in m.groups())
    m = re.search(r"\(CONTENT\)\s+sampled " + NUM + r" \[" + NUM + r"," + NUM +
                  r"\]\s+sigma=0 " + NUM + r" \[" + NUM + r"," + NUM + r"\]", fin)
    if m: r["C"], r["C_lo"], r["C_hi"], r["C0"], r["C0_lo"], r["C0_hi"] = (float(x) for x in m.groups())
    r["head0"] = grab(r"HEADROOM\) sigma=0 " + NUM, fin)
    m = re.search(r"LEARNED-FLOOR\) sampled " + NUM + r" \[" + NUM + r"," + NUM +
                  r"\]\s+sigma=0 " + NUM + r" \[" + NUM + r"," + NUM + r"\]", fin)
    if m: r["gap"], r["gap0"], r["gap0_lo"] = float(m.group(1)), float(m.group(4)), float(m.group(5))
    r["floor0"] = grab(r"FLOOR CONTENT\) sigma=0 " + NUM, fin)
    m = re.search(r"absent probes: cos\(u,q\) sample " + NUM + r" \| sigma=0 " + NUM, fin)
    if m: r["abs"], r["abs0"] = float(m.group(1)), float(m.group(2))
    r["rank"] = grab(r"RANK FINAL\].*?->\s+(\w+)", fin, str)
    if r.get("C0") is not None and r.get("head0"):
        r["ratio"] = round(r["C0"] / r["head0"], 3)
    return r

def traj(path):
    txt = open(path, errors="ignore").read()
    parts = re.split(r"\[(eval @ \d+|final)\]", txt)
    out = []
    for tag, body in zip(parts[1::2], parts[2::2]):
        m = re.search(r"\(CONTENT\).*?sigma=0 " + NUM, body, re.S)
        if m: out.append((tag, float(m.group(1))))
    return out

if __name__ == "__main__":
    argv = sys.argv[1:]; csv_out = None; do_traj = False; files = []; i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--csv": csv_out = argv[i+1]; i += 2
        elif a == "--traj": do_traj = True; i += 1
        else: files.append(a); i += 1
    if do_traj:
        for f in files:
            print(f"=== {f} ===")
            for tag, c in traj(f): print(f"  {tag:<12} CONTENT sigma0 {c:+.4f}")
        sys.exit()
    rows = [parse(f) for f in files]
    rows.sort(key=lambda r: r.get("C0") if r.get("C0") is not None else -9, reverse=True)
    cols = ["log","alloc","writer","theta","tau0","sigma","seed","mem0","mem","gain",
            "C0","C0_lo","head0","ratio","gap0","floor0","abs0","rank"]
    print(" | ".join(cols))
    for r in rows: print(" | ".join(str(r.get(c, "")) for c in cols))
    if csv_out:
        with open(csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            for r in rows: w.writerow({c: r.get(c, "") for c in cols})
        print(f"wrote {csv_out}")
