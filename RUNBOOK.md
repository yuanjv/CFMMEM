# CFMMEM closure runbook

> **Record of what was executed for v1.1.0** (commands below are the ones run unless marked otherwise):
> step 0 (tag, patch, bit-identity regression on the smoke run and the T>K eviction path); 0c-bis symlinks; section 1-fast (Model A uniform vs tilted, eval-only);
> section 1 (Model A stage 2, four seeds, then scoring); sections 2b, 3 were executed as one script, `run_bridge.sh` (32 dumps, sigma curve, analysis, digest);
> section 2a (seed-3 oracle scoring) was subsumed by `run_bridge.sh`, whose `strength` arm is the oracle-scored run for all four seeds; sections 4 (T=80) and the adaptation
> run in section 3 were **not run**. Release assembly: `finalize.sh`, `package_release.sh`. Audit: `audit_repo.py`. Diagnostics: `bridge_analyze.py`, `arc_diag.py`, `b_diag.py`, `band.py`.


Everything that needs torch is here, in dependency order. Everything else (`band.py`, `bridge_analyze.py`,
`summarize.py`) is numpy/stdlib and was tested without torch. **The torch-side patch was compile-checked only —
the regression in step 0b is what proves it did not change v1.0.0 behaviour. Do not skip it.**

```bash
mkdir -p logs dumps
```

## 0. Freeze, patch, regress  (minutes)

**0a. Tag the floor as it stands (before applying anything).**
```bash
git tag -a v1.0.0 1cf92e3 -m "floor: spec of 2026-12-08, pre-bridge"
git apply closing.patch && git add -A    # do NOT commit/tag v1.1.0 until 0b passes
```

**0b. Default-off must be bit-identical.** The README's smoke run does not touch the eviction block I edited, so run both:
```bash
git worktree add ../cfm_v100 v1.0.0
for CFG in "--steps 3000 --lam_v 0 --alloc excl" \
           "--steps 600 --lam_v 0 --alloc anchor --writer heur --theta_write 1.0 --surprise_src novelty --p_uniform 1.0 --T 40 --K 32 --tau0 120 --decay_s 2.0 --eval_every 200"; do
  (cd ../cfm_v100 && python cfmmem.py --cache ../CFMMEM/gut_minilm.pt $CFG --fixed_eval --save /tmp/o.pt) > /tmp/old.log 2>&1
  python cfmmem.py --cache gut_minilm.pt $CFG --fixed_eval --save /tmp/n.pt > /tmp/new.log 2>&1
  diff <(grep -v '^memory, label\|^saved' /tmp/old.log) <(grep -v '^memory, label\|^saved' /tmp/new.log) && echo "BIT-IDENTICAL: $CFG"
done
```
(Same device and torch build required — B8. The header line is excluded because v1.1 appends config fields to it.)

**0c. Verify what the existing checkpoints actually are** (the v1.0.0 log header did not print these):
```bash
python ckpt_args.py ck_*.pt ck_p29_*.pt > ckpt_manifest.json     # exclude the *.pt.<step> intermediates
python - <<'EOF'
import json; m=json.load(open("ckpt_manifest.json"))
for k,v in m.items(): print(k, {x:v["args"][x] for x in ("p_uniform","strength_s","decay_s","tau0","T","surprise_src","steps")})
EOF
```
Read off: (i) `p_uniform` of the n=4 Model A band (0.2 = tilted, 1.0 = uniform) — this settles ledger item 1;
(ii) `strength_s` and `decay_s` of `ck_p29_LRU.pt` — pure recency needs **both** 0; (iii) whether adv.py-saved best was the last step:
```bash
for f in B_coor_s?.log; do echo $f; grep "saved (best" $f | tail -1; done      # last saved step == 3000 ? no selection leak : leak
```
If any is earlier than 3000, v1.0.0 save-best selected on the report probes (seed 999); re-run that post-training with `--sel_seed 998`.


**0c-bis. Name mapping (confirmed from your manifest).** The `ck_B_*` names in README §11 are a clean-rerun recipe; your real Model B files are:
```bash
ln -s ck_p41_T40_flat.pt     ck_B_base_s0.pt     # NOT ck_p40_T40K32.pt: that one is theta 0.85 graded, a different config
ln -s ck_p44_T40_base_s1.pt  ck_B_base_s1.pt ; ln -s ck_p44_T40_base_s2.pt ck_B_base_s2.pt ; ln -s ck_p44_T40_base_s3.pt ck_B_base_s3.pt
ln -s ck_p43_T40_coor.pt     ck_B_s0.pt          # its `load` field is ck_p41_T40_flat.pt
ln -s ck_p44_T40_coor_s1.pt  ck_B_s1.pt ; ln -s ck_p44_T40_coor_s2.pt ck_B_s2.pt ; ln -s ck_p44_T40_coor_s3.pt ck_B_s3.pt
```
(`ck_p44_T40_coor8k.pt` is seed 0 trained 8000 steps, not part of the 4-seed band.)

**0c-ter. Selection-leak check.** adv.py prints a `step ...` line at each eval and `saved (best ...)` right after an improving one:
```bash
for f in p43_T40_coor.log p44_T40_coor_s?.log p32_coor.log; do echo "== $f"; grep -n "^step\|saved" $f | tail -4; done
```
If the last `saved` line directly follows the last `step` line, best == final and selecting on the report probes cost nothing.

**0d. Pin the probe set.**
```bash
python probe_hash.py --cache gut_minilm.pt | tee probe_hash.txt      # must print probes=410 (T=20) and 397 (T=40)
```

## 1-fast. Model A uniform-vs-tilted from EXISTING checkpoints (eval-only; do this before any retraining)

Tilted = `ck_p27_heur_th10_long{,_s1,_s2,_s3}` (pre-`p_uniform` flag); uniform = `ck_p30_pu10` (seed 0) + `ck_p32_base_s{1,2,3}`.
All 8 are 12k, T=20, anchor+heur, theta 1.0, decay_s 1.0, reader surprise: the only intended difference is `p_uniform`.
```bash
i=0; for ck in ck_p27_heur_th10_long ck_p27_heur_th10_long_s1 ck_p27_heur_th10_long_s2 ck_p27_heur_th10_long_s3; do
  python cfmmem.py --cache gut_minilm.pt --load $ck.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 \
    --seed $i --fixed_eval 2>&1 | tee logs/A_tilt_s$i.log; i=$((i+1)); done
i=0; for ck in ck_p30_pu10 ck_p32_base_s1 ck_p32_base_s2 ck_p32_base_s3; do
  python cfmmem.py --cache gut_minilm.pt --load $ck.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 \
    --seed $i --fixed_eval 2>&1 | tee logs/A_unif_s$i.log; i=$((i+1)); done
python band.py --group "A_tilted=logs/A_tilt_s?.log" --group "A_uniform=logs/A_unif_s?.log" --compare A_uniform A_tilted
```
If the tilted band reproduces CONTENT 0.186 (SD ~0.010) this also confirms which configuration the README's n=4 row was.

## 1. Headline ledger: band the cheap pipeline (stage 2 on the existing uniform bases)

Bases already exist (reader surprise, uniform t, 12k): `ck_p30_pu10` (seed 0), `ck_p32_base_s{1,2,3}`. Stage 2 = the documented
floor recipe: banded correntropy, `lam_adv 0`, `lam_cor 0.5`, `h0 0.15` (adv.py default), theta 1.0, reader surprise (adv.py default,
matches the bases), **1500 steps**. All four seeds are re-run, including seed 0, so every seed uses the same code and the
same selection probes: the old seed-0 checkpoints are not a clean seed (see below).
```bash
i=0; for base in ck_p30_pu10 ck_p32_base_s1 ck_p32_base_s2 ck_p32_base_s3; do
  python adv.py --load $base.pt --steps 1500 --lam_adv 0 --lam_cor 0.5 --T 20 --K 32 --theta_write 1.0 \
    --seed $i --eval_every 250 --sel_seed 998 --save ck_A_post_s$i.pt 2>&1 | tee logs/A_coor_s$i.log
  python cfmmem.py --cache gut_minilm.pt --load ck_A_post_s$i.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 \
    --seed $i --fixed_eval 2>&1 | tee logs/A_post_s$i.log
  i=$((i+1)); done
python band.py --group "A_uniform_base=logs/A_unif_s?.log" --group "A_uniform_post=logs/A_post_s?.log"
```
Sanity check: seed 0 should land near the old n=1 point (sampled gain ~ +0.159). Verify the old recipe first:
`python -c "import json;print(json.load(open('ckpt_manifest.json'))['ck_p33_ctrl.pt']['args'])"` and
`grep -n "^step\|saved" p33_ctrl.log | tail -4` (best expected at step 1250). If its args differ from the flags above, copy its args.

Why re-run seed 0: `ck_p32_coor` is 4000 steps with best at step 3750 and a worse final (0.0198 < 0.0227) — selected on the report probes
(seed 999), and it is not the "1.25k" point the README quotes. Model B post-training is unaffected: best == final (step 3000) in all four seeds.

**Pre-register before running** (CLOSING.md R1): post-trained sampled gain +0.15…+0.17, CONTENT s0 >= 0.20, absent s0 >= 0.93, n=4.

## 2. Model B completion  (eval-only)

**2a. Oracle scoring for seed 3** (the 98.8% is currently n=3):
```bash
s=3; python cfmmem.py --cache gut_minilm.pt --load ck_B_s$s.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 \
  --surprise_src novelty --p_uniform 1.0 --T 40 --K 32 --tau0 120 --decay_s 2.0 --tau_r 120 --teacher_sel importance \
  --fixed_eval 2>&1 | tee B_score_s3.log
```

**2b. Gate A as a disclosure table** (sampled absent vs read noise; σ = 0.05 must reproduce the existing logs):
```bash
for s in 0 1 2 3; do for sg in 0 0.01 0.02 0.03 0.05; do
  python cfmmem.py --cache gut_minilm.pt --load ck_B_s$s.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 \
    --surprise_src novelty --p_uniform 1.0 --T 40 --K 32 --tau0 120 --decay_s 2.0 --tau_r 120 --teacher_sel importance \
    --seed $s --fixed_eval --sigma $sg 2>&1 | tee logs/sig_${sg}_s$s.log
done; done
grep -H "absent probes" logs/sig_*_s?.log
```
Note the prediction "sampled absent ≥ 0.95 at σ = 0.02" is close to a restatement of the σ0 result (σ0 already passes 4/4 and
sampled → σ0 as σ → 0). Report the curve; do not present it as a test that could have failed.

## 3. Bridge experiments  (eval-only: 4 seeds × {base, post} × {strength, reset, merge, lru} = 32 evals)

```bash
for s in 0 1 2 3; do for stage in base post; do
  CK=ck_B_s$s.pt; [ $stage = base ] && CK=ck_B_base_s$s.pt
  for pol in strength reset merge lru; do
    python cfmmem.py --cache gut_minilm.pt --load $CK --steps 0 --alloc anchor --writer heur --theta_write 1.0 \
      --surprise_src novelty --p_uniform 1.0 --T 40 --K 32 --tau0 120 --decay_s 2.0 --tau_r 120 --teacher_sel importance \
      --seed $s --fixed_eval --evict_policy $pol --dump_probes dumps/dump_${stage}_${pol}_s$s.npz 2>&1 \
      | tee logs/dump_${stage}_${pol}_s$s.log
  done
done; done
```
**Regression anchor:** the `strength` arm's `[final]` block must equal your existing `B_score_s$s.log` (σ0 columns exactly, same device).
`bridge_analyze.py` prints the same numbers from the dump, plus `dF_b`/`dC_b` from a numpy port of `M.did` — compare them with the log.

```bash
python bridge_analyze.py --dir dumps --stage post --json bridge_post.json | tee bridge_post.md
python bridge_analyze.py --dir dumps --stage base --json bridge_base.json | tee bridge_base.md
```
Run **both** stages. `adv.py` (v1.0.0) trains the reader on evicted items with the *true* item as target; stage 1 trains them
as cue-echo. Whatever gist the post-trained reader shows is partly trained in; base-vs-post separates that.

**Optional adaptation measurement** (the "how much does the reader need" number), with its control:
```bash
for s in 0 1 2 3; do for pol in merge strength; do
  python adv.py --load ck_B_s$s.pt --steps 2000 --lam_adv 0 --lam_cor 0.5 --cor_flat --T 40 --K 32 --tau0 120 --decay_s 2.0 \
    --surprise_src novelty --theta_write 1.0 --seed $s --eval_every 500 --sel_seed 998 --evict_policy $pol \
    --save ck_B_adapt_${pol}_s$s.pt 2>&1 | tee logs/adapt_${pol}_s$s.log
done; done
# then dump the merge arm for each adapted checkpoint (stage name "adaptmerge" / "adaptctl") and compare to post
```
The `strength` adaptation is the control: it isolates "adapted to merged states" from "2k more post-training".

## 4. Optional exploratory: T = 80 (one seed, label it exploratory)
```bash
python cfmmem.py --cache gut_minilm.pt --steps 12000 --lam_v 0 --alloc anchor --writer heur --theta_write 1.0 \
  --surprise_src novelty --p_uniform 1.0 --T 80 --K 32 --tau0 120 --decay_s 2.0 --seed 0 --fixed_eval \
  --save ck_T80_base_s0.pt 2>&1 | tee T80_base_s0.log
python adv.py --load ck_T80_base_s0.pt --steps 3000 --lam_adv 0 --lam_cor 0.5 --cor_flat --T 80 --K 32 --tau0 120 --decay_s 2.0 \
  --surprise_src novelty --theta_write 1.0 --seed 0 --eval_every 500 --sel_seed 998 --save ck_T80_s0.pt 2>&1 | tee T80_coor_s0.log
```

## 5. Tables, release
```bash
python band.py --group "B_post=B_score_s?.log" --group "B_base=B_base_s?.log" > band_B.md
bash package_release.sh v1.1.0
```
