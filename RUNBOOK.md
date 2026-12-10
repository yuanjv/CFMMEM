# CFMMEM closure runbook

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

**0d. Pin the probe set.**
```bash
python probe_hash.py --cache gut_minilm.pt | tee probe_hash.txt      # must print probes=410 (T=20) and 397 (T=40)
```

## 1. Headline ledger: band Model A  (the only real training compute)

Base = the README §11 command (uniform t). Post-training uses the *same* flags as Model B (`--cor_flat`), plus the flags
the §9 line omitted (`--surprise_src novelty`, `--T 20`, `--theta_write 1.0`). Scoring is a separate `--steps 0` run because
adv.py does not print a `[final]` block.
```bash
for s in 0 1 2 3; do
  python cfmmem.py --cache gut_minilm.pt --steps 12000 --lam_v 0 --alloc anchor --writer heur --theta_write 1.0 \
    --surprise_src novelty --p_uniform 1.0 --seed $s --fixed_eval --save ck_A_s$s.pt --save_all 2>&1 | tee A_s$s.log
  python adv.py --load ck_A_s$s.pt --steps 3000 --lam_adv 0 --lam_cor 0.5 --cor_flat --T 20 --K 32 --theta_write 1.0 \
    --surprise_src novelty --seed $s --eval_every 500 --sel_seed 998 --save ck_A_post_s$s.pt 2>&1 | tee A_coor_s$s.log
  python cfmmem.py --cache gut_minilm.pt --load ck_A_post_s$s.pt --steps 0 --alloc anchor --writer heur --theta_write 1.0 \
    --surprise_src novelty --p_uniform 1.0 --seed $s --fixed_eval 2>&1 | tee A_post_s$s.log
done
```
You need **four** post-training runs, not three: the existing n=1 post-trained point is 12k + 1.25k *banded* correntropy, a different config.

If 0c shows the old n=4 band is tilted (`p_uniform 0.2`), keep it as its own row and give its command explicitly
(`--p_uniform 0.2`); do not retrofit the label. Then:
```bash
python band.py --group "A_uniform_base=A_s?.log" --group "A_uniform_post=A_post_s?.log" \
               --group "A_tilted_base=<glob of the tilted logs>" --compare A_uniform_base A_tilted_base
```
This comparison is the evidence for the "uniform-t decoupling" claim; with uniform n=1 vs tilted n=4 it is not significant
(CONTENT 0.2075 vs 0.186 ± 0.010: t = 1.92, df 3, p ≈ 0.15).

**Pre-register before running** (see CLOSING.md): sampled gain +0.15…+0.17, CONTENT σ0 ≥ 0.20, absent σ0 ≥ 0.93, 4 seeds.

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
