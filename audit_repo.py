#!/usr/bin/env python3
"""audit_repo.py -- mechanical release audit (stdlib only). Run in a CLEAN CLONE of the tag:
   git clone --branch v1.1.0 <url> /tmp/chk && cd /tmp/chk && python audit_repo.py
Prints FAIL / WARN / ok. Exit code 1 if any FAIL."""
import os, re, subprocess, sys
S = "\u00a7"
sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout
tracked = sh("git", "ls-files").split("\n"); tracked = [t for t in tracked if t]
fails = warns = 0
def out(level, msg):
    global fails, warns
    fails += level == "FAIL"; warns += level == "WARN"
    print(f"[{level}] {msg}")
def read(f): return open(f, encoding="utf-8", errors="replace").read()
text_files = [f for f in tracked if f.endswith((".py", ".md", ".sh", ".json", ".txt", ".gitignore")) or f == ".gitignore"]

# 1. code compiles
bad = [f for f in tracked if f.endswith(".py") and subprocess.run([sys.executable, "-m", "py_compile", f], capture_output=True).returncode]
out("FAIL" if bad else "ok", f"py_compile: {bad or 'all .py compile'}")
# 2. secrets / binaries / junk
sec = [f for f in text_files if re.search(r"github_pat_\w{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{12,}", read(f))]
out("FAIL" if sec else "ok", f"secrets in tracked files: {sec or 'none'}")
binf = [f for f in tracked if re.search(r"\.(npz|pt|pth|ckpt|tgz|gz|zip|log)$", f)]
out("FAIL" if binf else "ok", f"tracked binaries/logs: {binf[:5] or 'none'}")
junk = [f for f in tracked if f in ("finalize.out", "run_bridge.out", "closing.patch") or (f.startswith("release_") and f != "release_notes.md")]
out("WARN" if junk else "ok", f"scratch files tracked: {junk or 'none'}")
sizes = sorted(((os.path.getsize(f), f) for f in tracked if os.path.exists(f)), reverse=True)[:3]
out("ok", "largest tracked files: " + ", ".join(f"{f} {n//1024}KB" for n, f in sizes))
# 3. placeholders and mangled glyphs
ph = []
for f in [x for x in tracked if x.endswith(".md")]:
    for i, l in enumerate(read(f).split("\n"), 1):
        if re.search(r"\{(fill|YYYY|…|TBD|TODO)[^}]*\}|\{[^}\n]*…[^}\n]*\}", l) and "CLOSING.md" not in f:
            ph.append(f"{f}:{i}")
out("FAIL" if ph else "ok", f"unfilled placeholders in docs: {ph[:6] or 'none'}")
if os.path.exists("CLOSING.md") and re.search(r"\{YYYY-MM-DD\}", read("CLOSING.md")):
    out("WARN", "CLOSING.md (pre-registration) still has the literal '{YYYY-MM-DD}' date placeholder: record the commit date of the pre-registration instead")
moj = [f"{f}:{i}" for f in tracked if f.endswith((".md",)) for i, l in enumerate(read(f).split("\n"), 1) if re.search(r"\u00ef\u00bf\u00bd|\ufffd|\bin _\d|governs\.\*\*.*_\d", l)]
out("FAIL" if moj else "ok", f"mangled characters / '_13' section signs: {moj or 'none'}")
# 4. README structure
R = read("README.md")
heads = set(re.findall(r"^#{1,4}\s*(\d+(?:\.\d+)*)\b", R, re.M))
refs = sorted(set(re.findall(S + r"(\d+(?:\.\d+)*)", R)), key=lambda x: [int(p) for p in x.split(".")])
dang = [r for r in refs if r not in heads and r.split(".")[0] + "." + (r.split(".")[1] if "." in r else "") not in heads]
dang = [r for r in refs if r not in heads]
out("WARN" if dang else "ok", f"section references without a matching heading: {dang or 'none'} (A-style refs like '8.5 table' may be sub-items; inspect)")
out("FAIL" if len(re.findall(r"^## 13\.", R, re.M)) != 1 else "ok", "exactly one '## 13.' section")
stale = [m for m in ("+0.171", "+0.144") if re.search(re.escape(m), R.split("## 13.")[0].split("### 0.3")[1].split("## 1.")[0])]
out("WARN" if stale else "ok", f"superseded n=1 headline numbers still in section 0.3: {stale or 'none'} (fine only if labelled single-seed)")
newflags = [f for f in ("--evict_policy", "--dump_probes", "--sel_seed", "--evict_aware") if f not in R]
out("FAIL" if newflags else "ok", f"v1.1.0 flags documented in README: missing {newflags or 'none'}")
m = re.search(r"Version v([\d.]+).*?(\d{4}-\d{2}-\d{2})", R[:600])
if m:
    d = sh("git", "log", "-1", "--date=short", "--format=%cd").strip()
    out("WARN" if m.group(2) != d else "ok", f"README version date {m.group(2)} vs last commit date {d}")
# 5. docs vs reality
rb = read("RUNBOOK.md") if os.path.exists("RUNBOOK.md") else ""
for pat, why in ((r"ln -s ck_p40_T40K32", "RUNBOOK maps seed 0 to the theta-0.85 graded checkpoint (should be ck_p41_T40_flat.pt)"),
                 (r"--steps 3000 --lam_adv 0 --lam_cor 0\.5 --cor_flat --T 20", "RUNBOOK section 1 describes a Model A recipe that was not the one run (banded 1500-step reader recipe)")):
    if re.search(pat, rb): out("WARN", why)
files_ref = set()
for f in ("README.md", "RUNBOOK.md", "CLOSING.md", "CLOSING_FINAL.md"):
    if os.path.exists(f):
        files_ref |= set(re.findall(r"\b([A-Za-z_][\w\-]*\.(?:py|sh))\b", read(f)))
missing = sorted(x for x in files_ref if x not in tracked and x not in ("gut_minilm.py",))
out("WARN" if missing else "ok", f"scripts named in docs but not tracked: {missing or 'none'}")
ph_txt = os.path.exists("probe_hash.txt") and "ROBUST" in read("probe_hash.txt")
out("ok" if ph_txt else "FAIL", "probe_hash.txt has a ROBUST hash")
for sh_f in [f for f in tracked if f.endswith(".sh")]:
    if not os.access(sh_f, os.X_OK): out("WARN", f"{sh_f} is not executable (mode lost); `bash {sh_f}` still works")
tags = sh("git", "tag", "-l").split()
out("ok" if {"v1.0.0", "v1.1.0"} <= set(tags) else "WARN", f"tags: {tags}")
print(f"\n{fails} FAIL, {warns} WARN")
sys.exit(1 if fails else 0)
