#!/usr/bin/env python3
"""fix_readme.py -- docs-only corrections to README.md after v1.1.0 (idempotent; aborts on any unexpected state).
Makes sections 0.3 / 9-config / 10 / 13 agree with the banded record, removes editorial scaffolding from section 13,
fixes the dangling 'section 8.7' references, documents the v1.1.0 flags, sets the version date from git."""
import re, subprocess, sys
S = "\u00a7"
p = "README.md"
s = open(p, encoding="utf-8").read()
L = s.split("\n")

def find(prefix):
    idx = [i for i, l in enumerate(L) if l.startswith(prefix)]
    if len(idx) != 1:
        sys.exit(f"ABORT: expected exactly one line starting {prefix!r}, found {len(idx)}")
    return idx[0]

if "13.1 Banded headline configurations" in s:
    sys.exit("already applied")

# 1. section 0.3 Model A rows -> banded n=4 rows
L[find("| floor θ1.0, tilted t")] = "| floor θ1.0, tilted t (pre-`p_uniform` flag) | 12k | 0.963 | 0.877 | +0.082 | 0.186 (SD 0.010) | 1.08 | 0.917 | **4** |"
L[find("| floor θ1.0, **uniform t**")] = "| floor θ1.0, **uniform t** | 12k | 0.968 | 0.922 | +0.128 | 0.191 (SD 0.013) | 1.06 | 0.914 | **4** |"
L[find("| + banded correntropy")] = "| **+ banded correntropy (recommended)** | 12k+1.5k | **0.975** | **0.943** | **+0.148** (SD 0.007) | **0.198** (SD 0.009) | 1.09 | 0.907 | **4** |"
L[find("| **graded θ̄0.85 + flat correntropy**")] = "| graded θ̄0.85 + flat correntropy (**single-seed best, not banded**) | 36k+3k | 0.980 | 0.966 | +0.171 | 0.1989 | 1.07 | 0.946 | 1 |"
# 2. oracle row + paragraph (n=4 at oracle scoring)
L[find("| same, τ-aligned oracle scoring")] = "| same, τ-aligned oracle scoring | eval-only | 0.916 | +0.101 | 0.1236 | **0.990** (SD 0.014; t95 [0.968, 1.012]) | 0.957 | +0.119 | **4** |"
L[find("Against the τ-aligned offline importance oracle")] = ("Against the τ-aligned offline importance oracle (which sees the whole episode and ranks by the scoring formula `w`), "
    "CONTENT/HEADROOM is **0.990** (n=4, SD 0.014, 95% t-interval [0.968, 1.012] — it includes 1.0). The ratio is a CONTENT/HEADROOM quotient, "
    "not a bounded fraction of an optimum (it exceeds 1 in the T≤K runs). Rows above use the default teacher; the oracle-scored row uses "
    "`--tau_r 120 --teacher_sel importance`, so dF_b differs in the third decimal (+0.119 vs +0.120).")
# 3. "three facts" #2 (was n=1 vs n=4)
L[find("2. The single largest reader win")] = ("2. The largest reader-side win was **decoupling importance from the timestep distribution**: sampled-read gain +0.082 → +0.128 at 12k "
    "(n=4 vs 4, Welch 95% CI of the difference [+0.028, +0.063], p = 0.001). CONTENT σ0 does not change (+0.004, CI [−0.016, +0.024]) and absent-sampled falls (−0.025).")
s = "\n".join(L)

# 4. config reference: v1.1.0 flags
tail = "| `adv.py --lam_cor / --cor_flat` | 0.5 / off | correntropy; **use `--cor_flat`** |"
assert s.count(tail) == 1, "config table end not found"
s = s.replace(tail, tail + """
| `--evict_policy` (v1.1.0) | `strength` | eval-time eviction policy: `lru` (oldest write), `reset` (strength victim, row returned to its anchor), `merge` (reset + victim slerped into its most-similar survivor, φ = s_v/(s_v+s_h)). Default is bit-identical to v1.0.0 |
| `--dump_probes PATH` (v1.1.0) | off | write per-probe vectors/flags of the final eval to `.npz` (input of `bridge_analyze.py`, `arc_diag.py`, `b_diag.py`) |
| `adv.py --sel_seed` (v1.1.0) | 999 | seed of the save-best probes; 999 = the report probes (v1.0.0 behaviour), use 998 for a separate selection set |
| `adv.py --evict_aware` (v1.1.0) | off | evicted probes target the cue and count as absent (as stage 1 does). **Untested ablation**: v1.0.0 post-training trains evicted probes toward the true item |
| `adv.py --evict_policy` (v1.1.0) | `strength` | policy used for T>K states while adapting the reader. **Compile-checked only, never run** |""")

# 4b. section 11: the Model A command below is not the recipe behind the banded Model A numbers
h11 = "## 11. Reproducibility"
assert s.count(h11) == 1
s = s.replace(h11, h11 + """

> **Note (v1.1.0).** The banded Model A numbers in §13.1 come from the shipped checkpoints `ck_p30_pu10` (seed 0) and `ck_p32_base_s{1,2,3}` (uniform t, 12k, θ 1.0, *reader* surprise), not from the novelty-surprise command in "Model A, banded" below. Stage 2 and scoring, per seed `s` with `BASE` the matching checkpoint:
> `python adv.py --load BASE.pt --steps 1500 --lam_adv 0 --lam_cor 0.5 --T 20 --K 32 --theta_write 1.0 --seed $s --eval_every 250 --sel_seed 998 --save ck_A_post_s$s.pt`, then
> `python cfmmem.py --cache gut_minilm.pt --load ck_A_post_s$s.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 --seed $s --fixed_eval`.
> The tilted-t band uses `ck_p27_heur_th10_long{,_s1,_s2,_s3}`, trained before the `--p_uniform` flag existed; it is not re-runnable bit-exactly with v1.1.0 defaults, so the checkpoints are shipped. `paired.py` was patched in v1.1.0 (compile-checked only); use `bridge_analyze.py` for paired contrasts.""")

# 5. section 10 pointer
h = "## 10. Open problems (ranked; each falsifiable)"
assert s.count(h) == 1
s = s.replace(h, h + f"\n\n> **As of v1.1.0 this is the v1.0.0 record. Final dispositions of A–G are in {S}13.3.**")

# 6. section 13: drop the pasted-instruction scaffolding, fix headings and dangling references
s = re.sub(r"### 0\. Status line \(README line 5\) and version line\n\n> \*\*Status:[^\n]*\n\n", "", s)
rep = {
 f"### 1. {S}0.3 / {S}9 — banded headline configurations (replace the Model A rows and the {S}9 Model A block)": f"### 13.1 Banded headline configurations (supersede the n=1 rows of {S}0.3 and the Model A block of {S}9)",
 f"### 2. New {S}8.7 — closing measurements": f"### 13.2 Closing measurements",
 f"### 3. {S}10 replacement — dispositions": f"### 13.3 Dispositions of the open problems ({S}10)",
 f"### 4. Closing paragraph (README {S}13)": "### 13.4 Closing paragraph",
}
for a, b in rep.items():
    assert s.count(a) == 1, a
    s = s.replace(a, b)
n_before = s.count(f"{S}8.7")
s = s.replace(f"{S}8.7", f"{S}13.2")
# 6b. pre-registration provenance
a13 = f"### 13.1 Banded headline configurations (supersede the n=1 rows of {S}0.3 and the Model A block of {S}9)"
assert s.count(a13) == 1
s = s.replace(a13, a13 + "\n\n**Pre-registration.** The predictions R1–R7 are in `CLOSING.md` exactly as committed in `e793fae`, before any run reported here; its date field was left as a placeholder, so the commit timestamp is the record. R1 was missed.")
# 7. disclosures that were missing
anchor = "CONTENT/HEADROOM against the τ-aligned importance oracle is 0.990 at n=4"
assert s.count(anchor) == 1
s = s.replace(anchor, "**Selection disclosure.** Model B post-training (v1.0.0 `adv.py`) saved its best checkpoint on the report probes (seed 999); in all four seeds the best step was the final step (3000), so this had no effect. Model A post-training used `--sel_seed 998`. The old seed-0 post-trained point (`ck_p32_coor`: 4000 steps, best at 3750 of a worse final step) was re-run for this band.\n\n" + anchor)
anchor2 = "(i) Importance-shaped persistence is a capacity effect: swapping only the eviction policy at eval time, with the reader fixed,"
assert s.count(anchor2) == 1
s = s.replace(anchor2, "(i) Importance-shaped persistence is a capacity effect: swapping only the eviction policy at eval time, with the reader fixed (it was trained under strength-policy states, so the swap also shifts the state distribution; the retrained LRU pair of §8.5, n=1, has the same sign),")
# 8. version date from git
d = subprocess.run(["git", "log", "-1", "--date=short", "--format=%cd"], capture_output=True, text=True).stdout.strip()
s = re.sub(r"\*\*Version v1\.1\.0 · closing release · [0-9-]+\*\*", f"**Version v1.1.0 · closing release · {d or 'unknown'}**", s, count=1)
open(p, "w", encoding="utf-8").write(s)
print(f"ok: replaced {n_before} dangling references; version date {d}")
